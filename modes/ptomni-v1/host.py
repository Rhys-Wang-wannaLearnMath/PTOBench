"""Sequential, recoverable orchestration for one PTOmni Round."""
from __future__ import annotations

import json
import difflib
import os
from typing import Any, Callable
from pathlib import Path

from .contracts import (AssemblerDecision, CandidateRef, ContractError, EventRef, ExperimentResult,
                        RoundPlan, RoleOutput, RunState, TUNERS, WorkspaceRef)
from .records import Records, RecordsError
from .runner_adapter import RunnerAdapter
from .wiki_reader import WikiError, WikiReader
from .analyzer_adapter import AnalyzerAdapter
from .profile_reader import ProfileReaderToolAdapter, TunerProfileReaderToolAdapter
from .tools import tool_names_by_role


class Host:
    """Run one Round using only the supplied Runner and role-session seams."""

    def __init__(self, records: Records, role_session: Any,
                 runner_factory: Callable[..., Any] | None = None):
        self.records = records
        self.roles = role_session
        self._profile_event_refs: list[EventRef] = []
        self.runner_factory = runner_factory or (
            lambda session_root, state, plan: RunnerAdapter(session_root, state, plan)
        )
    def run_round(self) -> dict[str, Any]:
        state = self.records.read_run_state()
        self._profile_event_refs = [
            EventRef.from_dict(ref)
            for round_id in range(state.round + 1)
            for ref in self.records.read_event_refs(round_id)
            if ref.get("action") == "profile"
        ]
        if state.round_status == "curating":
            result = self._curate(state)
            submission = self.records.round_dir(state.round) / "lead" / "plan_submission.json"
            if submission.is_file() and self.records.read_lead_plan_submission(state.round)["validation"]["status"] == "rejected":
                result["planning_status"] = "rejected"
                result["role_statuses"] = {"Lead": "completed", **result.get("role_statuses", {})}
            return result
        if state.round_status in {"idle", "closed"}:
            state = self.records.start_round()
        if state.round_status != "planning":
            raise RecordsError(f"Host cannot start from RunState {state.round_status}")

        plan_path = self.records.round_dir(state.round) / "round_plan.json"
        submission_path = self.records.round_dir(state.round) / "lead" / "plan_submission.json"
        if plan_path.is_file():
            plan = RoundPlan.from_dict(self.records.read_round_plan(state.round), run_state=state)
        elif submission_path.is_file():
            submission = self.records.read_lead_plan_submission(state.round)
            plan = (RoundPlan.from_dict(submission["raw_plan"], run_state=state)
                    if submission["validation"]["status"] == "valid" else None)
        else:
            plan = self._lead(state)
        if plan is None:
            rejected = (submission_path.is_file()
                        and self.records.read_lead_plan_submission(state.round)["validation"]["status"] == "rejected")
            if rejected:
                self.records.reject_planning()
                return self._finish_rejected_plan(state.round)
            return {"status": "planning", "role_statuses": {"Lead": "incomplete"}}
        self.records.write_round_plan(plan)
        state = self.records.advance("executing")
        runner = self.runner_factory(self.records.session_root, state, plan)
        parent = runner.workspace_ref(plan.parent_candidate_ref, owner="host")

        profile = self._profile(runner, parent)
        if profile.get("event_ref"):
            event = EventRef.from_dict(profile["event_ref"])
            if event not in self._profile_event_refs:
                self._profile_event_refs.append(event)
        if profile["action_status"] != "PASS":
            self._write_incomplete_decision(plan)
            return self._finish_without_tuners(profile, plan)

        role_statuses: dict[str, str] = {}
        tuner_views: list[dict[str, Any]] = []
        policy_violation = False
        for role in plan.selected_tuners:
            try:
                view, _ = self._fork_view(runner, parent, role, state.round)
            except Exception as error:
                role_statuses[role] = "failed"
                self.records.write_stage_status(role, "failed")
                tuner_views.append({"role": role, "status": "failed", "view": None,
                                    "failure": type(error).__name__, "handoff": None, "session_ref": None})
                continue
            tuner_context = {
                "round_id": state.round, "round_plan": plan.to_dict(),
                "shared_profile": profile.get("event_ref"),
                "parent_workspace_ref": parent.to_dict(),
                "workspace_ref": view["workspace_ref"],
                "parent_workspace_path": str(runner.workspace_path(parent)),
                "workspace_path": str(runner.workspace_path(WorkspaceRef.from_dict(view["workspace_ref"]))),
                "candidate_ref": view["candidate_ref"],
                "fork_event_ref": view["fork_event_ref"],
                **self._wiki_context(
                    f"{plan.problem_statement} {plan.tuner_tasks[role].task} "
                    f"{plan.tuner_tasks[role].primary_mechanism} {state.case_ref.case_id}"
                ),
            }
            tool_session = None
            if profile.get("event_ref"):
                try:
                    analyzer = AnalyzerAdapter.open(self.records.session_root, role, profile["event_ref"])
                    tool_session = analyzer.tool_session
                    tuner_context["analyzer_status"] = "available"
                except Exception as error:
                    tuner_context["analyzer_status"] = "unavailable"
                    tuner_context["analyzer_error"] = type(error).__name__
            else:
                tuner_context["analyzer_status"] = "unavailable"
                tuner_context["analyzer_error"] = "profile_event_missing"
            self.records.write_analyzer_binding(role, {
                "role": role, "status": tuner_context["analyzer_status"],
                "profile_event_ref": profile.get("event_ref"),
                "tool_names": list(tool_names_by_role()[role]) if tool_session is not None else [],
                "error": tuner_context.get("analyzer_error"),
            })
            output = self._invoke(
                role, tuner_context, workspace=view["workspace_ref"],
                tool_scope=tool_names_by_role()[role] if tool_session is not None else None,
                tool_session=tool_session,
                profile_event=profile.get("event_ref") if tool_session is not None else None,
            )
            role_statuses[role] = self._status(output)
            self.records.write_stage_status(role, role_statuses[role], session_ref=output.session_ref)
            view = self._updated_view(runner, view)
            self.records.write_workspace_view(role, view)
            violation = self._audit_tuner_actions(runner, role, view, plan)
            experiment = self._write_experiment(runner, role, view, output, profile, plan, violation)
            tuner_views.append({"role": role, "status": role_statuses[role], "view": view,
                                "handoff": output.structured_output, "experiment": experiment,
                                "session_ref": output.session_ref})
            if violation:
                policy_violation = True
                for remaining in plan.selected_tuners[len(tuner_views):]:
                    role_statuses[remaining] = "cancelled"
                    self.records.write_stage_status(remaining, "cancelled")
                    tuner_views.append({"role": remaining, "status": "cancelled", "view": None,
                                        "failure": "policy_violation", "handoff": None, "session_ref": None})
                break

        self.records.advance("assembling")
        dossier_path = self._write_dossier(runner, parent, tuner_views, state.round,
                                           profile.get("event_ref"))
        if policy_violation:
            incomplete = self._incomplete_decision(plan)
            self.records.write_assembler_decision(incomplete)
            self.records.write_stage_status("Assembler", "cancelled")
            role_statuses["Assembler"] = "cancelled"
            self._run_challenger_if_needed(plan, tuner_views, incomplete)
            self.records.advance("verifying")
            self.records.advance("curating", stop_status="stop")
            result = self._curate(self.records.read_run_state())
            result["role_statuses"] = {**role_statuses, **result.get("role_statuses", {})}
            result["profile_status"] = profile["action_status"]
            return result
        assembler_context = {
            "round_id": state.round, "round_plan": plan.to_dict(),
            "shared_profile": profile.get("event_ref"), "tuner_statuses": role_statuses,
            "dossier_mount": ".ptomni_dossier",
        }
        assembler = self._invoke("Assembler", assembler_context, dossier_path=dossier_path)
        composition_view = None
        if (assembler.status == "completed" and isinstance(assembler.structured_output, dict)
                and assembler.structured_output.get("request_composition") is True):
            try:
                composition, _ = self._fork_view(runner, parent, "Assembler", state.round)
                assembler_context = {
                    **assembler_context, "composition_workspace_ref": composition["workspace_ref"],
                    "composition_candidate_ref": composition["candidate_ref"],
                    "composition_workspace_path": str(
                        runner.workspace_path(WorkspaceRef.from_dict(composition["workspace_ref"]))),
                }
                assembler = self._invoke("Assembler", assembler_context,
                                         workspace=composition["workspace_ref"],
                                         dossier_path=dossier_path)
                composition_view = self._updated_view(runner, composition)
                self.records.write_workspace_view("Assembler", composition_view)
            except Exception as error:
                assembler = RoleOutput("Assembler", "failed", None, "", type(error).__name__, None)
        self.records.write_stage_status("Assembler", self._status(assembler),
                                        session_ref=assembler.session_ref)
        role_statuses["Assembler"] = self._status(assembler)
        decision = self._decision(
            assembler, plan, [item["experiment"] for item in tuner_views if item.get("experiment")],
            composition_view,
        )
        self.records.write_assembler_decision(decision)
        self._run_challenger_if_needed(plan, tuner_views, decision)
        self.records.advance("verifying")
        if decision["next_parent_candidate_ref"] is not None:
            self.records.advance(
                "curating", current_candidate=decision["next_parent_candidate_ref"],
                best_candidate=decision["next_parent_candidate_ref"],
            )
        else:
            self.records.advance("curating")
        result = self._curate(self.records.read_run_state(), stop_status="stop" if policy_violation else None)
        result["role_statuses"] = {**role_statuses, **result.get("role_statuses", {})}
        result["profile_status"] = profile["action_status"]
        return result

    def _lead(self, state: RunState) -> RoundPlan | None:
        context = {
            "round_id": state.round, "run_state": state.to_dict(),
            "case_memory_summary": self._case_memory_summary(),
            **self._wiki_context(f"{state.case_ref.case_id} PyPTO kernel optimization"),
        }
        if state.round > 0:
            context["previous_round_ref"] = f"rounds/round_{state.round - 1:03d}/round_plan.json"
            context["previous_round_summary"] = self.records.read_round_context(state.round - 1)
        output = self._invoke("Lead", context)
        self.records.write_stage_status("Lead", self._status(output), session_ref=output.session_ref)
        if output.status != "completed" or output.structured_output is None:
            return None
        try:
            plan = RoundPlan.from_dict(output.structured_output, run_state=state)
        except ContractError as error:
            rejected = {
                "round_id": state.round, "raw_plan": output.structured_output,
                "validation": {"status": "rejected", "error_code": error.code,
                                "message": str(error)},
            }
            self.records.write_lead_plan_submission(rejected)
            return None
        self.records.write_lead_plan_submission({
            "round_id": state.round, "raw_plan": output.structured_output,
            "validation": {"status": "valid", "error_code": None, "message": "RoundPlan accepted."},
        })
        return plan

    def _case_memory_summary(self, limit: int = 2000) -> str:
        memory = self.records.read_case_memory()
        start_marker, end_marker = "<!-- current-summary:start -->", "<!-- current-summary:end -->"
        if start_marker in memory and end_marker in memory:
            start = memory.index(start_marker) + len(start_marker)
            end = memory.index(end_marker, start)
            memory = memory[start:end].strip()
        return memory[:limit]

    def _finish_rejected_plan(self, round_id: int) -> dict[str, Any]:
        result = self._curate(self.records.read_run_state(), stop_status="stop")
        result["planning_status"] = "rejected"
        result["role_statuses"] = {"Lead": "completed", **result.get("role_statuses", {})}
        return result

    def _profile(self, runner: Any, parent: WorkspaceRef) -> dict[str, Any]:
        try:
            outcome = runner.profile(parent, {"role": "Host", "action": "parent_profile"})
        except Exception as error:
            state = self.records.read_run_state()
            value = {
                "action": "profile", "action_status": "FAIL", "error_code": "infrastructure_error",
                "event_ref": None, "profile_event_id": None, "event_seq": None,
                "workspace_ref": parent.to_dict(),
                "candidate_sha256": state.current_candidate.candidate_sha256,
                "remaining_hardware_actions": None, "message": str(error) or type(error).__name__,
            }
            self.records.write_shared_profile(value)
            return value
        event = outcome.event_ref.to_dict() if outcome.event_ref else None
        value = {
            "action": "profile", "action_status": outcome.status, "error_code": outcome.error_code,
            "event_ref": event, "profile_event_id": outcome.event_ref.event_id if outcome.event_ref else None,
            "event_seq": outcome.event_ref.event_seq if outcome.event_ref else None,
            "workspace_ref": parent.to_dict(),
            "candidate_sha256": outcome.candidate_sha256 or self.records.read_run_state().current_candidate.candidate_sha256,
            "remaining_hardware_actions": outcome.remaining_hardware_actions,
            "message": outcome.message,
        }
        self.records.write_shared_profile(value)
        return value

    def _decision(self, output: RoleOutput, plan: RoundPlan, experiments: list[dict[str, Any]],
                  composition_view: dict[str, Any] | None) -> dict[str, Any]:
        if output.status == "completed" and output.structured_output is not None:
            try:
                decision = AssemblerDecision.from_dict(output.structured_output)
            except ContractError:
                pass
            else:
                known = {CandidateRef.from_dict(item["candidate_ref"]): item for item in experiments}
                if set(decision.source_candidates) != set(known):
                    return self._incomplete_decision(plan)
                selected = decision.selected_candidate_ref
                if selected is not None and selected not in known:
                    if composition_view is None or not decision.composition_attempted:
                        return self._incomplete_decision(plan)
                    workspace = WorkspaceRef.from_dict(composition_view["workspace_ref"])
                    candidate = CandidateRef.from_dict(composition_view["candidate_ref"])
                    event = decision.composition_evaluate_ref
                    if (selected != candidate or decision.selected_workspace_ref != workspace
                            or decision.composition_workspace_ref != workspace or event is None
                            or candidate.candidate_sha256 == plan.parent_candidate_ref.candidate_sha256
                            or event.candidate_sha256 != candidate.candidate_sha256
                            or not event.passing_evaluate):
                        return self._incomplete_decision(plan)
                elif selected is not None:
                    experiment = known[selected]
                    expected_workspace = WorkspaceRef.from_dict(experiment["workspace_ref"])
                    if (experiment["status"] != "pass"
                            or decision.selected_workspace_ref != expected_workspace):
                        return self._incomplete_decision(plan)
                if decision.composition_attempted:
                    if composition_view is None:
                        return self._incomplete_decision(plan)
                    composition_workspace = WorkspaceRef.from_dict(composition_view["workspace_ref"])
                    composition_candidate = CandidateRef.from_dict(composition_view["candidate_ref"])
                    if (decision.composition_workspace_ref != composition_workspace
                            or decision.composition_evaluate_ref is None
                            or composition_candidate.candidate_sha256 == plan.parent_candidate_ref.candidate_sha256
                            or decision.composition_evaluate_ref.candidate_sha256 != composition_candidate.candidate_sha256):
                        return self._incomplete_decision(plan)
                if decision.next_parent_candidate_ref is not None and decision.status != "pass":
                    return self._incomplete_decision(plan)
                return decision.to_dict()
        return self._incomplete_decision(plan)

    def _incomplete_decision(self, plan: RoundPlan) -> dict[str, Any]:
        return {
            "selected_candidate_ref": None, "selected_workspace_ref": None,
            "source_candidates": [plan.parent_candidate_ref.to_dict()],
            "composition_attempted": False, "composition_workspace_ref": None,
            "composition_evaluate_ref": None,
            "decision_reason": "No verified Assembler decision was returned.",
            "evidence_refs": [], "next_parent_candidate_ref": None, "status": "incomplete",
        }

    def _write_incomplete_decision(self, plan: RoundPlan) -> None:
        self.records.advance("assembling")
        self.records.write_assembler_decision(self._incomplete_decision(plan))
        self.records.advance("verifying")
        self.records.advance("curating")

    def _finish_without_tuners(self, profile: dict[str, Any], plan: RoundPlan) -> dict[str, Any]:
        stop_status = "budget_exhausted" if profile["error_code"] == "budget_exceeded" else "stop"
        self._run_challenger_if_needed(plan, [], self.records.read_assembler_decision(plan.round_id))
        result = self._curate(self.records.read_run_state(), stop_status=stop_status)
        result["profile_status"] = profile["action_status"]
        result["role_statuses"] = {}
        return result

    def _wiki_context(self, query: str) -> dict[str, Any]:
        reader = self._wiki_reader()
        if reader is None:
            return {"wiki_available": False}
        try:
            result = reader.search(query, {"case_id": self.records.read_run_state().case_ref.case_id},
                                   limit=2, max_chars=1800)
        except WikiError:
            return {"wiki_available": False, "wiki_context": {"status": "corrupt", "hits": [],
                                                                 "source_refs": []}}
        return {
            "wiki_available": result["status"] not in {"corrupt", "unavailable"},
            "wiki_context": result,
        }

    def _wiki_reader(self, round_id: int | None = None) -> WikiReader | None:
        manifest = self.records.read_wiki_manifest()
        if manifest is None:
            return None
        if round_id is None:
            round_id = self.records.read_run_state().round
        try:
            return WikiReader(manifest, exposure_log=self.records.round_dir(round_id) / "wiki_reads.jsonl")
        except WikiError:
            return None

    def _curate(self, state: RunState, *, stop_status: str | None = None) -> dict[str, Any]:
        round_id = state.round
        recovery = self.records.recover()
        if recovery["resume"] == "close_round":
            self.records.advance("closed", stop_status=stop_status)
            return {"status": "closed", "resume": "close_round"}
        if recovery["resume"] == "write_case_memory":
            self.records.append_case_memory(self.records.read_case_memory_update())
            self.records.advance("closed", stop_status=stop_status)
            return {"status": "closed", "resume": "close_round"}
        context = {
            "round_id": round_id,
            "case_memory": self.records.read_case_memory(),
            "round_records": self.records.read_round_context(round_id),
        }
        submission = self.records.round_dir(round_id) / "lead" / "plan_submission.json"
        if submission.is_file():
            context["lead_plan_submission"] = self.records.read_lead_plan_submission(round_id)
        output = self._invoke("Curator", context)
        status = self._status(output)
        self.records.write_stage_status("Curator", status, session_ref=output.session_ref)
        if status != "completed" or output.structured_output is None:
            return {"status": "curating", "role_statuses": {"Curator": status}}
        try:
            self.records.append_case_memory(output.structured_output)
        except RecordsError:
            return {"status": "curating", "role_statuses": {"Curator": "failed"}}
        except OSError:
            return {"status": "curating", "role_statuses": {"Curator": status}}
        self.records.advance("closed", stop_status=stop_status)
        return {"status": "closed", "resume": "close_round"}

    def _run_challenger_if_needed(self, plan: RoundPlan, tuner_views: list[dict[str, Any]],
                                  decision: dict[str, Any]) -> None:
        """Run the read-only Challenger once, before the Round enters verifying."""
        if self.records.read_challenger_review(plan.round_id) is not None:
            return
        reasons = []
        if plan.challenger_trigger.strip():
            reasons.append(plan.challenger_trigger.strip())
        observations: dict[str, set[str]] = {}
        for item in tuner_views:
            experiment = item.get("experiment") or {}
            for evidence in experiment.get("observed_evidence", []):
                observation = evidence.get("observation", evidence) if isinstance(evidence, dict) else None
                if (isinstance(observation, dict) and isinstance(observation.get("claim"), str)
                        and "value" in observation):
                    claim = observation["claim"]
                    observations.setdefault(claim, set()).add(str(observation["value"]))
        for claim, values in observations.items():
            if len(values) > 1:
                reasons.append(f"Tuner evidence conflicts for {claim}: {', '.join(sorted(values))}.")
        for item in tuner_views:
            experiment = item.get("experiment") or {}
            if experiment.get("status") in {"fail", "rejected", "incomplete"}:
                reasons.append(f"{item['role']} has {experiment['status']} evidence.")
        shared_profile = self.records.read_round_context(plan.round_id).get("shared_profile")
        if shared_profile and shared_profile.get("action_status") != "PASS":
            reasons.append("The required Parent combined Profile is unavailable or incomplete.")
        if decision.get("status") == "incomplete":
            reasons.append("Assembler did not verify a deliverable Candidate.")
        if not reasons:
            return
        round_id = plan.round_id
        round_records = self.records.read_round_context(round_id)
        prefix = f"rounds/round_{round_id:03d}"
        source_refs = [f"{prefix}/round_plan.json", f"{prefix}/assembler/decision.json"]
        if round_records["shared_profile"] is not None:
            source_refs.append(f"{prefix}/shared_profile.json")
        source_refs.extend(f"{prefix}/tuner_{role.lower()}/experiment.json"
                           for role in round_records["experiments"])
        if (self.records.round_dir(round_id) / "policy_violations.jsonl").is_file():
            source_refs.append(f"{prefix}/policy_violations.jsonl")
        context = {
            "round_id": round_id,
            "trigger_reasons": list(dict.fromkeys(reasons)),
            "round_records": round_records,
            "case_memory": self.records.read_case_memory(),
            "source_refs": source_refs,
        }
        output = self._invoke("Challenger", context)
        status = self._status(output)
        self.records.write_stage_status("Challenger", status, session_ref=output.session_ref)
        review = output.structured_output if isinstance(output.structured_output, dict) else None
        if review is None:
            review = {
                "round_id": round_id, "trigger_reasons": list(dict.fromkeys(reasons)),
                "strongest_counterexample": "Challenger did not return a structured review.",
                "alternative_explanations": [], "missing_evidence": ["A structured Challenger review is missing."],
                "discriminating_check": "Retry the Challenger review before relying on the claim.",
                "source_refs": source_refs, "status": "failed",
            }
        else:
            review = dict(review)
            review.setdefault("round_id", round_id)
            review.setdefault("trigger_reasons", list(dict.fromkeys(reasons)))
            review.setdefault("source_refs", source_refs)
            review.setdefault("status", "completed" if status == "completed" else "failed")
        try:
            self.records.write_challenger_review(review)
        except RecordsError:
            fallback = {
                "round_id": round_id, "trigger_reasons": list(dict.fromkeys(reasons)),
                "strongest_counterexample": "Challenger output was invalid.",
                "alternative_explanations": [], "missing_evidence": ["The review schema was invalid."],
                "discriminating_check": "Review the archived Round evidence manually.",
                "source_refs": source_refs, "status": "incomplete",
            }
            self.records.write_challenger_review(fallback)

    @staticmethod
    def _status(output: RoleOutput) -> str:
        return "completed" if output.status == "completed" else output.status

    def _invoke(self, role: str, context: dict[str, Any], *, workspace=None,
                dossier_path: Path | None = None, tool_scope=None, tool_session=None,
                profile_event=None, correction: str | None = None) -> RoleOutput:
        try:
            profile_reader = None
            wiki_reader = self._wiki_reader(context.get("round_id"))
            if wiki_reader is not None:
                context = {**context, "wiki_tool_available": True}
            if self._profile_event_refs:
                reader = TunerProfileReaderToolAdapter if role in TUNERS and workspace is not None else ProfileReaderToolAdapter
                workspace_id = (WorkspaceRef.from_dict(workspace).workspace_id
                                if role in TUNERS and workspace is not None else None)
                profile_reader = (reader(self.records.session_root, self._profile_event_refs[-8:], workspace_id)
                                  if workspace_id is not None else
                                  reader(self.records.session_root, self._profile_event_refs[-8:]))
                context = {**context, "profile_events": [
                    ref.to_dict() for ref in self._profile_event_refs[-8:]
                ]}
            invoke_kwargs = {
                "workspace": workspace, "dossier_path": dossier_path,
                "tool_scope": tool_scope, "tool_session": tool_session,
                "profile_event": profile_event, "profile_reader": profile_reader,
                "wiki_reader": wiki_reader,
            }
            if correction is not None:
                invoke_kwargs["correction"] = correction
            output = self.roles.invoke(role, context, **invoke_kwargs)
            return output if isinstance(output, RoleOutput) else RoleOutput.from_dict(output)
        except Exception as error:
            return RoleOutput(role, "failed", None, "", type(error).__name__, None)

    def _fork_view(self, runner: Any, parent: WorkspaceRef, role: str, round_id: int):
        outcome = runner.fork(parent, role, round_id)
        if outcome.status != "PASS" or outcome.workspace_ref is None or outcome.event_ref is None:
            raise RecordsError(f"{role} workspace fork did not pass")
        workspace = WorkspaceRef.from_dict(outcome.workspace_ref.to_dict())
        if (workspace.owner != role or workspace.parent_workspace_id != parent.workspace_id
                or workspace.round_id != round_id):
            raise RecordsError(f"{role} workspace fork identity is invalid")
        manifest = runner.candidate_manifest(workspace)
        candidate = CandidateRef(parent.session_id, parent.case_id, workspace.workspace_id,
                                 manifest["content_sha256"])
        view = {
            "parent_workspace_ref": parent.to_dict(), "workspace_ref": workspace.to_dict(),
            "candidate_ref": candidate.to_dict(),
            "fork_event_ref": outcome.event_ref.to_dict() if outcome.event_ref else None,
            "source_manifest": manifest,
        }
        return view, outcome

    @staticmethod
    def _updated_view(runner: Any, view: dict[str, Any]) -> dict[str, Any]:
        workspace = WorkspaceRef.from_dict(view["workspace_ref"])
        manifest = runner.candidate_manifest(workspace)
        candidate = CandidateRef(workspace.session_id, workspace.case_id, workspace.workspace_id,
                                 manifest["content_sha256"])
        return {**view, "candidate_ref": candidate.to_dict(), "source_manifest": manifest}

    def _audit_tuner_actions(self, runner: Any, role: str, view: dict[str, Any],
                             plan: RoundPlan) -> list[dict[str, Any]]:
        ledger = runner.read_event_ledger()
        fork_seq = view["fork_event_ref"]["event_seq"]
        own_workspace = view["workspace_ref"]["workspace_id"]
        violations = []
        for event in ledger:
            if event.get("seq", 0) <= fork_seq or event.get("run_id") not in (None, view["workspace_ref"]["session_id"]):
                continue
            if event.get("action") not in {"profile", "evaluate", "fork"}:
                continue
            if event.get("action") == "evaluate" and event.get("workspace") == own_workspace:
                try:
                    plan.authorize("tuner_evaluate", role=role)
                    continue
                except ContractError:
                    pass
            if event.get("action") == "profile" and event.get("workspace") == own_workspace:
                try:
                    plan.authorize("tuner_profile", role=role)
                    continue
                except ContractError:
                    pass
            violation = {
                "role": role, "action": event.get("action"), "event_seq": event.get("seq"),
                "workspace_id": event.get("workspace"),
                "reason": ("Tuner action used a different Candidate workspace."
                           if event.get("workspace") != own_workspace
                           else "Tuner requested an action outside its RoundPlan authorization."),
                "hardware_action": bool(event.get("hardware_action")), "event": event,
            }
            self.records.write_policy_violation(violation)
            violations.append(violation)
        return violations

    def _write_experiment(self, runner: Any, role: str, view: dict[str, Any], output: RoleOutput,
                          profile: dict[str, Any], plan: RoundPlan,
                          violation: list[dict[str, Any]]) -> dict[str, Any]:
        handoff = output.structured_output if isinstance(output.structured_output, dict) else {}
        event_rows = runner.read_event_ledger()
        event_refs = runner.read_events()
        own = view["workspace_ref"]["workspace_id"]
        fork_seq = view["fork_event_ref"]["event_seq"]
        authorized_profiles = []
        authorized_evaluates = []
        for event in event_refs:
            if event.action == "profile" and event.event_seq > fork_seq and event.workspace_id == own:
                try:
                    plan.authorize("tuner_profile", role=role)
                except ContractError:
                    continue
                authorized_profiles.append(event)
                continue
            if event.action != "evaluate" or event.event_seq <= fork_seq or event.workspace_id != own:
                continue
            try:
                plan.authorize("tuner_evaluate", role=role)
            except ContractError:
                continue
            if event.candidate_sha256 == view["candidate_ref"]["candidate_sha256"]:
                authorized_evaluates.append(event)
        authorized_evaluates.sort(key=lambda event: event.event_seq)
        evaluate_rows = [row for row in event_rows if row.get("action") == "evaluate"
                         and row.get("seq", 0) > fork_seq and row.get("workspace") == own]
        stale_evaluate = any(row.get("content_sha256") != view["candidate_ref"]["candidate_sha256"]
                             for row in evaluate_rows)
        valid_handoff = (
            set(handoff) == {"hypothesis", "changes", "rationale", "observed_evidence", "analyzer_refs", "limitations"}
            and isinstance(handoff.get("hypothesis"), str) and bool(handoff["hypothesis"].strip())
            and isinstance(handoff.get("changes"), list)
            and all(isinstance(item, str) for item in handoff["changes"])
            and isinstance(handoff.get("rationale"), str) and bool(handoff["rationale"].strip())
            and isinstance(handoff.get("observed_evidence"), list)
            and all(isinstance(item, dict) for item in handoff["observed_evidence"])
            and isinstance(handoff.get("analyzer_refs"), list)
            and all(isinstance(item, dict) for item in handoff["analyzer_refs"])
            and isinstance(handoff.get("limitations"), list)
            and all(isinstance(item, str) for item in handoff["limitations"])
        )
        latest_evaluate = authorized_evaluates[-1] if authorized_evaluates else None
        if output.status == "failed":
            status = "fail"
        elif latest_evaluate is not None and latest_evaluate.state == "rejected":
            status = "rejected"
        elif latest_evaluate is not None and not latest_evaluate.passing_evaluate:
            status = "fail"
        elif latest_evaluate is not None and valid_handoff:
            status = "pass"
        elif latest_evaluate is not None:
            status = "incomplete"
        elif any(row.get("state") == "rejected" for row in evaluate_rows):
            status = "rejected"
        else:
            status = "incomplete"
        evidence = ([{"origin": "tuner", "observation": item}
                     for item in handoff["observed_evidence"]] if valid_handoff else [])
        rows_by_seq = {row.get("seq"): row for row in event_rows}
        for event in authorized_profiles:
            row = rows_by_seq.get(event.event_seq, {})
            evidence.append({"origin": "ptobench_profile", "event_ref": event.to_dict(),
                             "integrity_passed": event.integrity_passed,
                             "status": row.get("state"), "error_code": row.get("error_code")})
        for event in authorized_evaluates:
            row = rows_by_seq.get(event.event_seq, {})
            evidence.append({"origin": "ptobench_event", "event_ref": event.to_dict(),
                             "correctness_status": event.correctness_status,
                             "integrity_passed": event.integrity_passed,
                             "latency_us": row.get("latency_us")})
        limitations = (list(handoff["limitations"]) if valid_handoff else
                       ["Tuner handoff did not match the required schema."])
        if stale_evaluate:
            limitations.append("An Evaluate Event used a different Candidate digest than the final workspace.")
        if violation:
            limitations.append("A Tuner CLI action violated the RoundPlan authorization.")
        profile_refs = []
        if profile.get("event_ref"):
            profile_refs.append(EventRef.from_dict(profile["event_ref"]))
        known_profile_ids = {event.event_id for event in profile_refs}
        profile_refs.extend(event for event in authorized_profiles if event.event_id not in known_profile_ids)
        data = {
            "role": role, "round_id": view["workspace_ref"]["round_id"],
            "workspace_ref": view["workspace_ref"], "candidate_ref": view["candidate_ref"],
            "hypothesis": handoff.get("hypothesis", "No structured hypothesis was returned.")
                          if isinstance(handoff.get("hypothesis"), str) else "No structured hypothesis was returned.",
            "changes": handoff["changes"] if valid_handoff else [],
            "rationale": handoff.get("rationale", "No structured rationale was returned.")
                        if isinstance(handoff.get("rationale"), str) else "No structured rationale was returned.",
            "observed_evidence": evidence, "profile_refs": [event.to_dict() for event in profile_refs],
            "analyzer_refs": handoff["analyzer_refs"] if valid_handoff else [],
            "evaluate_refs": [event.to_dict() for event in authorized_evaluates],
            "limitations": limitations, "status": status,
        }
        return self.records.write_experiment(ExperimentResult.from_dict(data))

    def _write_dossier(self, runner: Any, parent: WorkspaceRef, tuner_views: list[dict[str, Any]],
                       round_id: int, shared_profile_ref: dict[str, Any] | None) -> Path:
        root = self.records.round_dir(round_id) / "assembler" / "dossier"
        snapshots = root / "snapshots"
        diffs = root / "diffs"
        parent_snapshot = snapshots / "Parent"
        parent_snapshot_manifest = runner.snapshot_candidate(parent, parent_snapshot)
        parent_manifest = runner.candidate_manifest(parent)
        if parent_snapshot_manifest != parent_manifest:
            raise RecordsError("Parent Candidate changed while its Assembler snapshot was created")
        tuner_entries = {}
        for item in tuner_views:
            role, view = item["role"], item["view"]
            if view is None:
                tuner_entries[role] = {
                    "status": item["status"], "failure": item["failure"],
                    "workspace_ref": None, "candidate_ref": None, "fork_event_ref": None,
                    "source_manifest": None, "snapshot_path": None, "diff_path": None,
                    "handoff": item["handoff"], "session_ref": item["session_ref"],
                }
                continue
            snapshot = snapshots / role
            manifest = runner.snapshot_candidate(WorkspaceRef.from_dict(view["workspace_ref"]), snapshot)
            if manifest != view["source_manifest"]:
                raise RecordsError(f"{role} Candidate changed while its Assembler snapshot was created")
            diff = self._candidate_diff(parent_snapshot, snapshot, parent_manifest, manifest)
            diff_path = diffs / f"{role}.diff"
            diff_path.parent.mkdir(parents=True, exist_ok=True)
            diff_path.write_text(diff, encoding="utf-8")
            tuner_entries[role] = {
                "status": item["status"], "workspace_ref": view["workspace_ref"],
                "candidate_ref": view["candidate_ref"], "fork_event_ref": view["fork_event_ref"],
                "source_manifest": manifest,
                "snapshot_path": f"snapshots/{role}", "diff_path": f"diffs/{role}.diff",
                "handoff": item["handoff"], "experiment": item["experiment"],
                "session_ref": item["session_ref"],
            }
        dossier = {
            "schema_version": 1, "round_id": round_id,
            "parent_workspace_ref": parent.to_dict(),
            "parent_candidate_ref": self.records.read_run_state().current_candidate.to_dict(),
            "parent_source_manifest": parent_manifest,
            "shared_profile_event_ref": shared_profile_ref,
            "tuners": tuner_entries,
        }
        self.records.write_assembler_dossier(dossier)
        self._readonly_tree(root)
        return root

    @staticmethod
    def _candidate_diff(parent: Path, candidate: Path, parent_manifest: dict, candidate_manifest: dict) -> str:
        old = {item["path"]: item["sha256"] for item in parent_manifest["files"]}
        new = {item["path"]: item["sha256"] for item in candidate_manifest["files"]}
        output = []
        for relative in sorted(old.keys() | new.keys()):
            if old.get(relative) == new.get(relative):
                continue
            before, after = parent / relative, candidate / relative
            try:
                old_lines = before.read_text(encoding="utf-8").splitlines(keepends=True) if relative in old else []
                new_lines = after.read_text(encoding="utf-8").splitlines(keepends=True) if relative in new else []
            except (OSError, UnicodeError):
                output.append(f"Binary file {relative} differs\n")
                continue
            output.extend(difflib.unified_diff(old_lines, new_lines,
                                                fromfile=f"Parent/{relative}",
                                                tofile=f"Candidate/{relative}"))
        return "".join(output)

    @staticmethod
    def _readonly_tree(root: Path) -> None:
        for current, directories, files in os.walk(root, topdown=False):
            directory = Path(current)
            for name in files:
                (directory / name).chmod(0o444)
            for name in directories:
                (directory / name).chmod(0o555)
            directory.chmod(0o555)

    @staticmethod
    def _read_json(path):
        return json.loads(path.read_text(encoding="utf-8"))
