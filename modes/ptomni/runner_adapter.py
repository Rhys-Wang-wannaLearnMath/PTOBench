"""PTOmni's small boundary around the public PTOBench Agent CLI.

The adapter owns request validation and response/event correlation.  It never
calls the evaluator API or reads action staging files; all actions go through
``ptobench fork/profile/evaluate`` in the active Session.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence

from modes.ptomni.contracts import (
    CandidateRef,
    ContractError,
    EventRef,
    RoundPlan,
    RunState,
    WorkspaceRef,
)


class RunnerError(ValueError):
    """A request or public CLI observation cannot be used by PTOmni."""

    def __init__(self, message: str, error_code: str = "invalid_request"):
        super().__init__(message)
        self.error_code = error_code


@dataclass(frozen=True)
class RunnerOutcome:
    """One public CLI result plus the matching Session evidence."""

    action: str
    status: str
    error_code: str | None
    exit_code: int
    event_seq: int | None
    workspace_id: str | None
    candidate_sha256: str | None
    source_manifest: dict[str, Any] | None
    remaining_hardware_actions: int | None
    event_ref: EventRef | None
    correctness: str | None
    latency_us: int | float | None
    integrity_passed: bool | None
    message: str | None
    raw: dict[str, Any] | None
    workspace_ref: WorkspaceRef | None = None
    session_id: str | None = None
    case_id: str | None = None
    event_exit_code: int | None = None
    event_error_code: str | None = None

    @property
    def candidate_ref(self) -> CandidateRef | None:
        if self.workspace_id is None or self.candidate_sha256 is None:
            return None
        return CandidateRef(
            self.session_id or (self.event_ref.session_id if self.event_ref else ""),
            self.case_id or (self.event_ref.case_id if self.event_ref else ""),
            self.workspace_id,
            self.candidate_sha256,
        )


# The name is useful to callers that want the interface described in plan.md.
ActionResult = RunnerOutcome


class RunnerAdapter:
    """Validate and execute PTOBench's public fork/profile/evaluate CLI."""

    def __init__(
        self,
        session_root: str | Path,
        run_state: RunState | dict[str, Any],
        round_plan: RoundPlan | dict[str, Any],
        *,
        command: Sequence[str] | None = None,
        environment: dict[str, str] | None = None,
    ):
        self.session_root = self._root(session_root)
        try:
            self.run_state = run_state if isinstance(run_state, RunState) else RunState.from_dict(run_state)
            self.round_plan = (round_plan if isinstance(round_plan, RoundPlan)
                               else RoundPlan.from_dict(round_plan, run_state=self.run_state))
        except ContractError as error:
            raise RunnerError(f"invalid Runner identity: {error}") from error
        if self.round_plan.round_id != self.run_state.round:
            raise RunnerError("RoundPlan does not match the active Round")
        if self.round_plan.run_id != self.run_state.run_id:
            raise RunnerError("RoundPlan does not match the active Run")
        self._environment = dict(environment or {})
        self._command = tuple(command) if command is not None else self._default_command()
        if not self._command or any(not isinstance(part, str) or not part for part in self._command):
            raise RunnerError("PTOBench command must be a nonempty argument list")

    @staticmethod
    def _root(value: str | Path) -> Path:
        try:
            supplied = Path(value)
            if supplied.is_symlink():
                raise RunnerError("Session root cannot be a symlink")
            root = supplied.resolve(strict=True)
            if not root.is_dir():
                raise RunnerError("Session root is not a regular directory")
            return root
        except RunnerError:
            raise
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            raise RunnerError("Session root is unavailable") from error

    def _session(self) -> dict[str, Any]:
        path = self.session_root / "session.json"
        if path.is_symlink() or not path.is_file():
            raise RunnerError("Session metadata is unavailable")
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise RunnerError("Session metadata is invalid") from error
        if not isinstance(value, dict):
            raise RunnerError("Session metadata is invalid")
        if value.get("session_id") != self.run_state.session_id:
            raise RunnerError("Session identity does not match RunState")
        if value.get("case_id") != self.run_state.case_ref.case_id:
            raise RunnerError("Case identity does not match RunState")
        recorded_root = value.get("session_root")
        if recorded_root is not None:
            try:
                if Path(recorded_root).resolve() != self.session_root:
                    raise RunnerError("Session root identity does not match")
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                raise RunnerError("Session root identity is invalid") from error
        return value

    def _default_command(self) -> tuple[str, ...]:
        session = self._session()
        benchmark_root = session.get("benchmark_root")
        if benchmark_root:
            candidate = Path(benchmark_root) / "ptobench"
        else:
            candidate = Path(__file__).resolve().parents[2] / "ptobench"
        return (sys.executable, str(candidate))

    def _modules(self):
        """Load only the public source-manifest helper when available."""
        try:
            return importlib.import_module("workspace")
        except ImportError as error:
            raise RunnerError("PTOBench workspace helpers are unavailable", "infrastructure_error") from error

    def _events(self) -> list[dict[str, Any]]:
        path = self.session_root / "events.jsonl"
        if path.is_symlink() or not path.is_file():
            raise RunnerError("PTOBench Event ledger is unavailable", "infrastructure_error")
        events: list[dict[str, Any]] = []
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError("Event is not an object")
                    events.append(value)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
            raise RunnerError("PTOBench Event ledger is invalid", "infrastructure_error") from error
        sequences = [event.get("seq") for event in events]
        if any(type(seq) is not int or seq < 1 for seq in sequences):
            raise RunnerError("PTOBench Event sequence is invalid", "infrastructure_error")
        if sequences != list(range(1, len(sequences) + 1)):
            raise RunnerError("PTOBench Event sequence is not contiguous", "infrastructure_error")
        if any(event.get("run_id") not in (None, self.run_state.session_id) for event in events):
            raise RunnerError("PTOBench Event belongs to a different Session", "infrastructure_error")
        return events

    def read_events(self) -> list[EventRef]:
        """Return valid PTOBench action references, excluding rejected actions."""
        refs = []
        for event in self._events():
            reference = self._event_ref(event)
            if reference is not None:
                refs.append(reference)
        return refs

    def read_event_ledger(self) -> list[dict[str, Any]]:
        """Return the validated raw Session Event rows for Host-side action auditing."""
        return self._events()

    def _event_ref(self, event: dict[str, Any]) -> EventRef | None:
        action = event.get("action")
        if action not in {"fork", "profile", "evaluate"}:
            return None
        result = event.get("result") if isinstance(event.get("result"), dict) else {}
        correctness = event.get("correctness_status")
        if correctness is None:
            correctness = result.get("correctness_status", result.get("correctness"))
        if isinstance(correctness, str):
            correctness = correctness.lower()
        mode = event.get("mode")
        if action == "evaluate" and mode is None:
            mode = "clean"
        if action == "profile" and mode is None:
            mode = "combined"
        value = {
            "session_id": event.get("run_id", self.run_state.session_id),
            "case_id": self.run_state.case_ref.case_id,
            "event_seq": event.get("seq"),
            "action": action,
            "state": event.get("state", "completed"),
            "integrity_passed": event.get("integrity_passed"),
            "correctness_status": correctness,
            "workspace_id": event.get("workspace"),
            "candidate_sha256": event.get("content_sha256"),
            "mode": mode,
        }
        if action == "profile" and value["correctness_status"] is None:
            value["correctness_status"] = "not_run"
        try:
            return EventRef.from_dict(value)
        except ContractError as error:
            # Rejected actions have no frozen Candidate and therefore cannot
            # be represented as EventRef; their raw event remains evidence.
            if event.get("state") == "rejected":
                return None
            raise RunnerError("PTOBench action Event is invalid", "infrastructure_error") from error

    def _workspace(self, reference: WorkspaceRef | RunnerOutcome | dict[str, Any]) -> tuple[WorkspaceRef, Path]:
        if isinstance(reference, RunnerOutcome):
            reference = reference.workspace_ref
        if isinstance(reference, dict):
            try:
                reference = WorkspaceRef.from_dict(reference)
            except ContractError as error:
                raise RunnerError(f"invalid WorkspaceRef: {error}") from error
        if not isinstance(reference, WorkspaceRef):
            raise RunnerError("a WorkspaceRef is required")
        if (reference.session_id, reference.case_id, reference.round_id) != (
                self.run_state.session_id, self.run_state.case_ref.case_id, self.run_state.round):
            raise RunnerError("WorkspaceRef does not match the active Run")
        session = self._session()
        workspaces = session.get("workspaces")
        if not isinstance(workspaces, dict) or reference.workspace_id not in workspaces:
            raise RunnerError("workspace is not registered", "invalid_workspace")
        info = workspaces[reference.workspace_id]
        if not isinstance(info, dict) or not isinstance(info.get("path"), str):
            raise RunnerError("registered workspace metadata is invalid", "infrastructure_error")
        if info.get("parent") != reference.parent_workspace_id:
            raise RunnerError("WorkspaceRef parent does not match PTOBench registry")
        unresolved = self.session_root / info["path"]
        if unresolved.is_symlink() or (self.session_root / "workspaces").is_symlink():
            raise RunnerError("registered workspace path contains a symlink", "invalid_workspace")
        path = unresolved.resolve()
        try:
            path.relative_to((self.session_root / "workspaces").resolve())
        except ValueError as error:
            raise RunnerError("registered workspace escapes the Session", "infrastructure_error") from error
        if path.is_symlink() or not path.is_dir():
            raise RunnerError("registered workspace is unavailable", "invalid_workspace")
        return reference, path

    def workspace_ref(self, candidate: CandidateRef | dict[str, Any], *, owner: str = "host") -> WorkspaceRef:
        """Resolve a Candidate to its registered workspace after checking its current digest."""
        try:
            ref = candidate if isinstance(candidate, CandidateRef) else CandidateRef.from_dict(candidate)
        except ContractError as error:
            raise RunnerError("Candidate identity is invalid") from error
        if (ref.session_id, ref.case_id) != (self.run_state.session_id, self.run_state.case_ref.case_id):
            raise RunnerError("Candidate does not belong to the active Run")
        session = self._session()
        info = session.get("workspaces", {}).get(ref.workspace_id)
        if not isinstance(info, dict):
            raise RunnerError("Candidate workspace is not registered", "invalid_workspace")
        workspace = WorkspaceRef(
            ref.session_id, ref.case_id, ref.workspace_id, info.get("parent"), owner, self.run_state.round,
        )
        _, path = self._workspace(workspace)
        if self._manifest(path).get("content_sha256") != ref.candidate_sha256:
            raise RunnerError("Candidate digest does not match its registered workspace", "invalid_workspace")
        return workspace

    def workspace_path(self, reference: WorkspaceRef | RunnerOutcome | dict[str, Any]) -> Path:
        """Return a validated Session-local registered workspace path."""
        return self._workspace(reference)[1]

    def candidate_manifest(self, reference: WorkspaceRef | RunnerOutcome | dict[str, Any]) -> dict[str, Any]:
        """Read a Candidate source manifest after validating its registered workspace."""
        _, path = self._workspace(reference)
        return self._manifest(path)

    def snapshot_candidate(self, reference: WorkspaceRef | RunnerOutcome | dict[str, Any],
                           destination: str | Path) -> dict[str, Any]:
        """Create a stable, metadata-free Candidate snapshot using PTOBench's copier."""
        _, path = self._workspace(reference)
        try:
            manifest = self._modules().copy_candidate_tree(path, Path(destination))
        except Exception as error:
            raise RunnerError("Candidate snapshot could not be verified", "invalid_workspace") from error
        if manifest != self._manifest(path):
            raise RunnerError("Candidate changed while its snapshot was created", "invalid_workspace")
        return manifest

    def _manifest(self, path: Path) -> dict[str, Any]:
        try:
            return self._modules().source_manifest(path)
        except Exception as error:
            raise RunnerError("Candidate source manifest is unavailable", "invalid_workspace") from error

    def _authorize(self, workspace: WorkspaceRef, authorization: dict[str, Any], action: str) -> None:
        if not isinstance(authorization, dict):
            raise RunnerError("Runner authorization is required")
        role = authorization.get("role")
        requested = authorization.get("action", action)
        if not isinstance(role, str) or not isinstance(requested, str):
            raise RunnerError("Runner authorization is invalid")
        if action == "fork":
            if requested != "fork" or role != "Host":
                raise RunnerError("fork action is not authorized")
            return
        if action == "profile" and requested == "parent_profile":
            if role != "Host" or workspace.workspace_id != self.round_plan.parent_candidate_ref.workspace_id:
                raise RunnerError("parent Profile is not authorized")
            return
        if action == "profile" and requested not in {"tuner_profile", "assembler_profile"}:
            raise RunnerError("Profile action is not authorized")
        if action == "evaluate" and requested not in {"tuner_evaluate", "assembler_evaluate"}:
            raise RunnerError("Evaluate action is not authorized")
        try:
            self.round_plan.authorize(requested, role=role)
        except ContractError as error:
            raise RunnerError(f"action is not authorized: {error}") from error
        expected_owner = "Assembler" if role == "Assembler" else role
        if workspace.owner != expected_owner:
            raise RunnerError("workspace owner is not authorized for this role")

    def _run(self, action: str, workspace: WorkspaceRef, authorization: dict[str, Any]) -> RunnerOutcome:
        self._authorize(workspace, authorization, action)
        _, path = self._workspace(workspace)
        state = self._session()
        remaining_before = self._remaining_budget(state)
        if remaining_before == 0 or state.get("status") == "exhausted":
            return self._rejected(action, workspace, path, "budget_exceeded", 0,
                                  "Hardware action budget exhausted")
        if state.get("status") != "running" or state.get("exploration_closed") is True:
            return self._rejected(action, workspace, path, "session_closed", remaining_before,
                                  "Session exploration is closed")
        before = self._events()
        before_seq = before[-1]["seq"] if before else 0
        environment = os.environ.copy()
        environment.update(self._environment)
        environment.update({
            "PTOBENCH_SESSION_ROOT": str(self.session_root),
            "PTOBENCH_SESSION_ID": self.run_state.session_id,
            "PTOBENCH_CASE_ID": self.run_state.case_ref.case_id,
        })
        argv = [*self._command, action, str(path)]
        output: dict[str, Any] | None = None
        process_code: int
        stdout = ""
        error_code: str | None = None
        try:
            completed = subprocess.run(
                argv, cwd=str(path), env=environment, shell=False,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, check=False,
            )
            process_code = completed.returncode
            stdout = completed.stdout
            output = self._parse_output(stdout)
            if output is None:
                error_code = "invalid_cli_output"
        except OSError:
            process_code = 5
            error_code = "infrastructure_error"

        after = self._events()
        new_events = [event for event in after if event["seq"] > before_seq]
        event_seq = self._output_seq(output)
        if event_seq is not None and event_seq <= before_seq:
            raise RunnerError("PTOBench CLI returned an Event from before this action",
                              "infrastructure_error")
        if event_seq is not None and not any(item["seq"] == event_seq for item in new_events):
            raise RunnerError("PTOBench CLI Event was not committed by this action",
                              "infrastructure_error")
        if event_seq is None and len(new_events) == 1:
            event_seq = new_events[0]["seq"]
        elif event_seq is None and len(new_events) > 1:
            raise RunnerError("PTOBench action committed multiple Events", "infrastructure_error")
        event = next((item for item in after if item["seq"] == event_seq), None) if event_seq else None
        active = self._session().get("active_action")
        if (event is None and isinstance(active, dict) and active.get("kind") == action
                and type(active.get("event_seq")) is int and active["event_seq"] > before_seq):
            event_seq = active["event_seq"]
            error_code = error_code or "interrupted"
            process_code = 130
        if event is None and output is not None:
            raise RunnerError("PTOBench action returned without a committed Event",
                              "infrastructure_error")
        if event is not None and event.get("action") != action:
            raise RunnerError("PTOBench Event action does not match the request", "infrastructure_error")
        if event is not None and event not in new_events:
            raise RunnerError("PTOBench Event was not committed by this action", "infrastructure_error")
        reference = self._event_ref(event) if event is not None else None
        if reference is not None and action != "fork" and reference.workspace_id != workspace.workspace_id:
            raise RunnerError("PTOBench Event workspace does not match the request",
                              "infrastructure_error")

        source_manifest = self._manifest(path)
        digest = source_manifest.get("content_sha256")
        if reference is not None and reference.action in {"profile", "evaluate"}:
            if reference.candidate_sha256 != digest:
                raise RunnerError("Event Candidate digest does not match the source manifest",
                                   "infrastructure_error")
        elif event is not None and event.get("state") != "rejected" and action in {"profile", "evaluate"}:
            raise RunnerError("PTOBench action Event has no Candidate digest", "infrastructure_error")
        if output is not None and error_code is None:
            status = self._status(output.get("status"))
            response_error = output.get("error_code")
            if response_error is not None and not isinstance(response_error, str):
                raise RunnerError("PTOBench CLI error_code is invalid", "infrastructure_error")
            error_code = response_error
            exit_code = self._integer(output.get("exit_code"), "exit_code", process_code)
            if exit_code != process_code:
                raise RunnerError("PTOBench CLI exit code disagrees with its response",
                                   "infrastructure_error")
            remaining = self._optional_integer(output.get("remaining_hardware_actions"))
            message = output.get("message") if isinstance(output.get("message"), str) else None
            correctness = output.get("correctness")
            latency = output.get("latency_us")
            integrity = output.get("integrity_passed")
        else:
            status = "FAIL" if error_code == "interrupted" else "INCOMPLETE"
            exit_code = process_code
            remaining = self._remaining_budget(self._session())
            message = ("PTOBench action was interrupted" if error_code == "interrupted"
                       else "PTOBench CLI returned invalid output")
            correctness = None
            latency = None
            integrity = None
        if event is None and status not in {"INCOMPLETE", "FAIL"}:
            raise RunnerError("PTOBench CLI returned no committed Event", "infrastructure_error")
        if event is not None and output is not None:
            if (status == "REJECTED") != (event.get("state") == "rejected"):
                raise RunnerError("PTOBench Event state disagrees with CLI response",
                                  "infrastructure_error")
            if status == "PASS" and (exit_code != 0 or not event.get("integrity_passed")):
                raise RunnerError("PTOBench PASS lacks successful integrity evidence",
                                  "infrastructure_error")
            if status == "REJECTED" and event.get("state") != "rejected":
                raise RunnerError("PTOBench rejection lacks a rejected Event", "infrastructure_error")
        workspace_id = (reference.workspace_id if reference is not None else workspace.workspace_id)
        if output is not None and isinstance(output.get("workspace"), str):
            returned_workspace = self._workspace_id_from_path(output["workspace"], workspace_id)
            if action != "fork" and returned_workspace != workspace.workspace_id:
                raise RunnerError("PTOBench CLI workspace does not match the request",
                                  "infrastructure_error")
            if action == "fork" and reference is not None and returned_workspace != reference.workspace_id:
                raise RunnerError("PTOBench fork output does not match its Event",
                                  "infrastructure_error")
            workspace_id = returned_workspace
        return RunnerOutcome(
            action=action, status=status, error_code=error_code, exit_code=exit_code,
            event_seq=event_seq, workspace_id=workspace_id, candidate_sha256=digest,
            source_manifest=source_manifest, remaining_hardware_actions=remaining,
            event_ref=reference, correctness=correctness if isinstance(correctness, str) else None,
            latency_us=latency if isinstance(latency, (int, float)) and not isinstance(latency, bool) else None,
            integrity_passed=integrity if isinstance(integrity, bool) else
                             (reference.integrity_passed if reference else None),
            message=message, raw=output, session_id=self.run_state.session_id,
            case_id=self.run_state.case_ref.case_id,
            workspace_ref=workspace,
            event_exit_code=event.get("exit_code") if event is not None
                            and type(event.get("exit_code")) is int else None,
            event_error_code=event.get("error_code") if event is not None
                             and (event.get("error_code") is None or isinstance(event.get("error_code"), str))
                             else None,
        )

    @staticmethod
    def _parse_output(stdout: str) -> dict[str, Any] | None:
        lines = [line for line in stdout.splitlines() if line.strip()]
        if not lines:
            return None
        try:
            value = json.loads(lines[-1])
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None

    @staticmethod
    def _status(value: Any) -> str:
        if not isinstance(value, str) or value.upper() not in {"PASS", "FAIL", "REJECTED", "INCOMPLETE"}:
            raise RunnerError("PTOBench CLI status is invalid", "infrastructure_error")
        return value.upper()

    @staticmethod
    def _output_seq(value: dict[str, Any] | None) -> int | None:
        if value is None or value.get("event_seq") is None:
            return None
        seq = value["event_seq"]
        if type(seq) is not int or seq < 1:
            raise RunnerError("PTOBench CLI event_seq is invalid", "infrastructure_error")
        return seq

    @staticmethod
    def _integer(value: Any, name: str, default: int) -> int:
        if value is None:
            return default
        if type(value) is not int:
            raise RunnerError(f"PTOBench CLI {name} is invalid", "infrastructure_error")
        return value

    @staticmethod
    def _optional_integer(value: Any) -> int | None:
        if value is None:
            return None
        if type(value) is not int or value < 0:
            raise RunnerError("PTOBench CLI remaining budget is invalid", "infrastructure_error")
        return value

    @staticmethod
    def _remaining_budget(session: dict[str, Any]) -> int | None:
        budget = session.get("budget")
        usage = session.get("usage")
        if not isinstance(budget, dict) or not isinstance(usage, dict):
            raise RunnerError("Session budget view is unavailable", "infrastructure_error")
        maximum = budget.get("max_hardware_actions")
        used = usage.get("hardware_actions")
        if maximum == "unlimited":
            return None
        if type(maximum) is int and type(used) is int and maximum >= used >= 0:
            return maximum - used
        raise RunnerError("Session budget view is invalid", "infrastructure_error")

    def _rejected(self, action: str, workspace: WorkspaceRef, path: Path, error_code: str,
                  remaining: int | None, message: str) -> RunnerOutcome:
        manifest = self._manifest(path)
        return RunnerOutcome(
            action=action, status="REJECTED", error_code=error_code,
            exit_code=3, event_seq=None, workspace_id=workspace.workspace_id,
            candidate_sha256=manifest["content_sha256"], source_manifest=manifest,
            remaining_hardware_actions=remaining, event_ref=None, correctness=None,
            latency_us=None, integrity_passed=None, message=message, raw=None,
            workspace_ref=workspace, session_id=self.run_state.session_id,
            case_id=self.run_state.case_ref.case_id,
        )

    def _workspace_id_from_path(self, value: str, fallback: str) -> str:
        try:
            path = Path(value).resolve()
            workspaces = (self.session_root / "workspaces").resolve()
            path.relative_to(workspaces)
            name = path.name
            session = self._session()
            if name in session.get("workspaces", {}) and path == self.session_root / session["workspaces"][name]["path"]:
                return name
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            raise RunnerError("PTOBench CLI returned an unregistered workspace", "infrastructure_error") from error
        raise RunnerError("PTOBench CLI returned an unregistered workspace", "infrastructure_error")

    def fork(self, parent_workspace: WorkspaceRef | dict[str, Any], owner: str, round_id: int) -> RunnerOutcome:
        if type(round_id) is not int or round_id != self.run_state.round:
            raise RunnerError("fork Round does not match the active Round")
        if owner not in self.round_plan.selected_tuners and owner != "Assembler":
            raise RunnerError("fork owner is not selected for this Round")
        parent, path = self._workspace(parent_workspace)
        if parent.workspace_id != self.round_plan.parent_candidate_ref.workspace_id:
            raise RunnerError("Tuner fork must use the Round Parent workspace")
        parent_manifest = self._manifest(path)
        if parent_manifest["content_sha256"] != self.round_plan.parent_candidate_ref.candidate_sha256:
            raise RunnerError("fork source does not match the Round Parent Candidate",
                              "invalid_workspace")
        outcome = self._run("fork", parent, {"role": "Host", "action": "fork"})
        if outcome.status == "PASS":
            child_id = outcome.workspace_id
            if not child_id or child_id == parent.workspace_id:
                raise RunnerError("fork did not return a new registered workspace", "infrastructure_error")
            session = self._session()
            info = session.get("workspaces", {}).get(child_id)
            if not isinstance(info, dict) or info.get("parent") != parent.workspace_id:
                raise RunnerError("fork Event has an invalid parent workspace", "infrastructure_error")
            child_path = (self.session_root / info["path"]).resolve()
            manifest = self._manifest(child_path)
            if manifest["content_sha256"] != parent_manifest["content_sha256"]:
                raise RunnerError("forked Candidate does not match its Parent source",
                                  "infrastructure_error")
            outcome = RunnerOutcome(
                **{**outcome.__dict__,
                   "workspace_id": child_id,
                   "candidate_sha256": manifest["content_sha256"],
                   "source_manifest": manifest,
                   "workspace_ref": WorkspaceRef(
                       self.run_state.session_id, self.run_state.case_ref.case_id,
                       child_id, parent.workspace_id, owner, self.run_state.round),
                   }
            )
        return outcome

    def profile(self, workspace: WorkspaceRef | dict[str, Any], authorization: dict[str, Any]) -> RunnerOutcome:
        reference, _ = self._workspace(workspace)
        session = self._session()
        if (session.get("profile_strategy") != "combined"
                or "combined" not in session.get("profiling_modes", [])):
            raise RunnerError("the active Session does not expose a combined Profile")
        action = authorization.get("action") if isinstance(authorization, dict) else None
        if action not in {"parent_profile", "tuner_profile", "assembler_profile"}:
            raise RunnerError("Profile action is not authorized")
        if action == "parent_profile":
            _, path = self._workspace(reference)
            if self._manifest(path)["content_sha256"] != self.round_plan.parent_candidate_ref.candidate_sha256:
                raise RunnerError("Profile source does not match the Round Parent Candidate",
                                  "invalid_workspace")
        return self._run("profile", reference, {**authorization, "action": action})

    def evaluate(self, workspace: WorkspaceRef | RunnerOutcome | dict[str, Any], authorization: dict[str, Any]) -> RunnerOutcome:
        reference, _ = self._workspace(workspace)
        action = authorization.get("action") if isinstance(authorization, dict) else None
        if action not in {"tuner_evaluate", "assembler_evaluate"}:
            raise RunnerError("Evaluate action is not authorized")
        return self._run("evaluate", reference, {**authorization, "action": action})
