"""Small, strict JSON contracts for PTOmni's Host and role handoffs."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, ClassVar


SCHEMA_VERSION = 1
TUNERS = ("Compute", "Dataflow", "Schedule")
ROLES = frozenset(("Lead", *TUNERS, "Assembler", "Curator", "Challenger"))
MECHANISMS = frozenset(("compute", "dataflow", "schedule"))
WORKSPACE_OWNERS = frozenset(("host", *TUNERS, "Assembler"))
ACTIONS = frozenset(("tuner_evaluate", "tuner_profile", "assembler_evaluate", "assembler_profile",
                     "assembler_analyzer_roles"))
RESULT_STATUSES = frozenset(("pass", "fail", "incomplete", "rejected"))


class ContractError(ValueError):
    """Invalid or mismatched PTOmni contract data."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _object(value: Any, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ContractError("invalid_type", "expected a JSON object")
    for key in required:
        if key not in value:
            raise ContractError("missing_field", f"missing required field: {key}")
    allowed = set(required) | set(optional)
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ContractError("unknown_field", f"unknown field: {unknown[0]}")
    return value


def _text(value: Any, field: str, *, empty: bool = False) -> str:
    if not isinstance(value, str) or (not empty and not value.strip()):
        raise ContractError("invalid_field", f"{field} must be {'a string' if empty else 'a nonempty string'}")
    return value


def _integer(value: Any, field: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ContractError("invalid_field", f"{field} must be an integer >= {minimum}")
    return value


def _string_list(value: Any, field: str, *, nonempty: bool = False) -> tuple[str, ...]:
    if not isinstance(value, list) or (nonempty and not value):
        requirement = "a nonempty list" if nonempty else "a list"
        raise ContractError("invalid_field", f"{field} must be {requirement} of strings")
    return tuple(_text(item, field) for item in value)


def _json_objects(value: Any, field: str) -> tuple[dict[str, Any], ...]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise ContractError("invalid_field", f"{field} must be a list of JSON objects")
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ContractError("invalid_field", f"{field} must contain JSON-compatible values") from exc
    return tuple(value)


def _digest(value: Any, field: str = "candidate_sha256") -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ContractError("invalid_field", f"{field} must be a lowercase SHA-256 digest")
    return value


def _same_identity(actual_session: str, actual_case: str, expected_session: str, expected_case: str, label: str) -> None:
    if actual_session != expected_session:
        raise ContractError("identity_mismatch", f"{label} Session does not match the active Run")
    if actual_case != expected_case:
        raise ContractError("identity_mismatch", f"{label} Case does not match the active Run")


class JsonContract:
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, value: str, **kwargs: Any):
        try:
            data = json.loads(value)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ContractError("invalid_json", "contract must be valid JSON") from exc
        return cls.from_dict(data, **kwargs)


@dataclass(frozen=True)
class CandidateRef(JsonContract):
    session_id: str
    case_id: str
    workspace_id: str
    candidate_sha256: str

    @classmethod
    def from_dict(cls, value: Any) -> CandidateRef:
        data = _object(value, ("session_id", "case_id", "workspace_id", "candidate_sha256"))
        return cls(
            _text(data["session_id"], "session_id"), _text(data["case_id"], "case_id"),
            _text(data["workspace_id"], "workspace_id"), _digest(data["candidate_sha256"]),
        )

    def to_dict(self) -> dict[str, str]:
        return {"session_id": self.session_id, "case_id": self.case_id, "workspace_id": self.workspace_id,
                "candidate_sha256": self.candidate_sha256}


@dataclass(frozen=True)
class CaseRef(JsonContract):
    session_id: str
    case_id: str

    @classmethod
    def from_dict(cls, value: Any) -> CaseRef:
        data = _object(value, ("session_id", "case_id"))
        return cls(_text(data["session_id"], "session_id"), _text(data["case_id"], "case_id"))

    def to_dict(self) -> dict[str, str]:
        return {"session_id": self.session_id, "case_id": self.case_id}


@dataclass(frozen=True)
class WorkspaceRef(JsonContract):
    session_id: str
    case_id: str
    workspace_id: str
    parent_workspace_id: str | None
    owner: str
    round_id: int

    @classmethod
    def from_dict(cls, value: Any) -> WorkspaceRef:
        data = _object(value, ("session_id", "case_id", "workspace_id", "parent_workspace_id", "owner", "round_id"))
        owner = _text(data["owner"], "owner")
        if owner not in WORKSPACE_OWNERS:
            raise ContractError("invalid_role", f"invalid workspace owner: {owner}")
        parent = data["parent_workspace_id"]
        if parent is not None:
            parent = _text(parent, "parent_workspace_id")
        return cls(_text(data["session_id"], "session_id"), _text(data["case_id"], "case_id"),
                   _text(data["workspace_id"], "workspace_id"), parent, owner,
                   _integer(data["round_id"], "round_id"))

    def to_dict(self) -> dict[str, Any]:
        return {"session_id": self.session_id, "case_id": self.case_id, "workspace_id": self.workspace_id,
                "parent_workspace_id": self.parent_workspace_id, "owner": self.owner, "round_id": self.round_id}

    def require_candidate(self, candidate: CandidateRef) -> None:
        if (candidate.session_id, candidate.case_id, candidate.workspace_id) != (
                self.session_id, self.case_id, self.workspace_id):
            raise ContractError("identity_mismatch", "Candidate does not match Workspace identity")


@dataclass(frozen=True)
class EventRef(JsonContract):
    session_id: str
    case_id: str
    event_seq: int
    action: str
    state: str
    integrity_passed: bool
    correctness_status: str | None
    workspace_id: str
    candidate_sha256: str | None
    mode: str | None

    @classmethod
    def from_dict(cls, value: Any) -> EventRef:
        data = _object(value, ("session_id", "case_id", "event_seq", "action", "state", "integrity_passed",
                               "workspace_id", "candidate_sha256", "mode"), ("correctness_status",))
        action = _text(data["action"], "action")
        if action not in {"evaluate", "profile", "fork"}:
            raise ContractError("invalid_action", f"invalid Event action: {action}")
        digest = data["candidate_sha256"]
        if action in {"evaluate", "profile"}:
            digest = _digest(digest)
        elif digest is not None:
            digest = _digest(digest)
        mode = data["mode"]
        if mode is not None:
            mode = _text(mode, "mode")
        if action == "profile" and mode != "combined":
            raise ContractError("invalid_event", "Profile Event must use combined mode")
        if action == "evaluate" and mode != "clean":
            raise ContractError("invalid_event", "Evaluate Event must use clean mode")
        if type(data["integrity_passed"]) is not bool:
            raise ContractError("invalid_field", "integrity_passed must be a boolean")
        correctness = data.get("correctness_status")
        if correctness is not None and correctness not in {"pass", "fail", "not_run", "unavailable"}:
            raise ContractError("invalid_field", "correctness_status is invalid")
        return cls(_text(data["session_id"], "session_id"), _text(data["case_id"], "case_id"),
                   _integer(data["event_seq"], "event_seq", minimum=1), action, _text(data["state"], "state"),
                   data["integrity_passed"], correctness, _text(data["workspace_id"], "workspace_id"), digest, mode)

    @property
    def event_id(self) -> str:
        return f"{self.session_id}:{self.event_seq}"

    def to_dict(self) -> dict[str, Any]:
        value = {"session_id": self.session_id, "case_id": self.case_id, "event_seq": self.event_seq,
                 "action": self.action, "state": self.state, "integrity_passed": self.integrity_passed,
                 "workspace_id": self.workspace_id, "candidate_sha256": self.candidate_sha256, "mode": self.mode}
        if self.correctness_status is not None:
            value["correctness_status"] = self.correctness_status
        return value

    @property
    def passing_evaluate(self) -> bool:
        return (self.action == "evaluate" and self.state == "completed" and self.integrity_passed
                and self.correctness_status == "pass")

    def require_candidate(self, candidate: CandidateRef | dict[str, Any]) -> None:
        ref = candidate if isinstance(candidate, CandidateRef) else CandidateRef.from_dict(candidate)
        if (self.session_id, self.case_id, self.workspace_id, self.candidate_sha256) != (
                ref.session_id, ref.case_id, ref.workspace_id, ref.candidate_sha256):
            raise ContractError("identity_mismatch", "Event Candidate does not match the referenced Candidate")

    def require_workspace(self, workspace: WorkspaceRef) -> None:
        if (self.session_id, self.case_id, self.workspace_id) != (
                workspace.session_id, workspace.case_id, workspace.workspace_id):
            raise ContractError("identity_mismatch", "Event does not match the referenced Workspace")


@dataclass(frozen=True)
class _TunerTask:
    task: str
    primary_mechanism: str
    secondary_mechanisms: tuple[str, ...]

    @classmethod
    def from_dict(cls, value: Any, role: str) -> _TunerTask:
        data = _object(value, ("task", "primary_mechanism", "secondary_mechanisms"))
        task = _text(data["task"], "task")
        primary = _text(data["primary_mechanism"], "primary_mechanism")
        expected = role.lower()
        if primary not in MECHANISMS:
            raise ContractError("invalid_mechanism", f"invalid primary mechanism for {role}")
        if primary != expected:
            raise ContractError("invalid_mechanism", f"primary mechanism must match Tuner role {role}")
        secondary = _string_list(data["secondary_mechanisms"], "secondary_mechanisms")
        if len(set(secondary)) != len(secondary) or any(item not in MECHANISMS or item == primary for item in secondary):
            raise ContractError("invalid_mechanism", f"invalid secondary mechanisms for {role}")
        return cls(task, primary, secondary)

    def to_dict(self) -> dict[str, Any]:
        return {"task": self.task, "primary_mechanism": self.primary_mechanism,
                "secondary_mechanisms": list(self.secondary_mechanisms)}


@dataclass(frozen=True)
class RoundPlan(JsonContract):
    schema_version: int
    run_id: str
    session_id: str
    case_id: str
    round_id: int
    parent_candidate_ref: CandidateRef
    problem_statement: str
    success_criteria: tuple[str, ...]
    selected_tuners: tuple[str, ...]
    tuner_tasks: dict[str, _TunerTask]
    allowed_actions: tuple[str, ...]
    challenger_trigger: str
    stop_conditions: tuple[str, ...]

    @classmethod
    def from_dict(cls, value: Any, *, run_state: RunState) -> RoundPlan:
        fields = ("schema_version", "run_id", "session_id", "case_id", "round_id", "parent_candidate_ref",
                  "problem_statement", "success_criteria", "selected_tuners", "tuner_tasks", "allowed_actions",
                  "profile_policy", "challenger_trigger", "stop_conditions")
        data = _object(value, fields)
        if data["schema_version"] != SCHEMA_VERSION or type(data["schema_version"]) is not int:
            raise ContractError("invalid_schema", f"schema_version must be {SCHEMA_VERSION}")
        _same_identity(_text(data["session_id"], "session_id"), _text(data["case_id"], "case_id"),
                       run_state.session_id, run_state.case_ref.case_id, "RoundPlan")
        if data["run_id"] != run_state.run_id:
            raise ContractError("identity_mismatch", "RoundPlan Run does not match the active Run")
        round_id = _integer(data["round_id"], "round_id")
        if round_id != run_state.round:
            raise ContractError("identity_mismatch", "RoundPlan Round does not match the active Run")
        parent = CandidateRef.from_dict(data["parent_candidate_ref"])
        _same_identity(parent.session_id, parent.case_id, run_state.session_id, run_state.case_ref.case_id,
                       "Parent Candidate")
        if parent != run_state.current_candidate:
            raise ContractError("identity_mismatch", "RoundPlan Parent Candidate does not match the active Run")

        selected_raw = data["selected_tuners"]
        if not isinstance(selected_raw, list) or not selected_raw:
            raise ContractError("invalid_team", "selected_tuners must be a nonempty list of unique Tuner roles")
        selected = tuple(_text(role, "selected_tuners") for role in selected_raw)
        invalid = next((role for role in selected if role not in TUNERS), None)
        if invalid is not None:
            raise ContractError("invalid_role", f"invalid Tuner role: {invalid}")
        if len(set(selected)) != len(selected):
            raise ContractError("invalid_team", "selected_tuners must be a nonempty list of unique Tuner roles")
        if round_id == 0 and set(selected) != set(TUNERS):
            raise ContractError("invalid_team", "the first optimization Round requires all three Tuner roles")

        task_data = data["tuner_tasks"]
        if not isinstance(task_data, dict) or set(task_data) != set(selected):
            raise ContractError("invalid_team", "tuner_tasks must match selected_tuners")
        tasks = {role: _TunerTask.from_dict(task_data[role], role) for role in selected}
        actions = _string_list(data["allowed_actions"], "allowed_actions")
        if len(set(actions)) != len(actions) or any(action not in ACTIONS for action in actions):
            raise ContractError("invalid_action", "allowed_actions contains a duplicate or unknown action")
        policy = _object(data["profile_policy"], ("required", "mode", "parent"))
        if (type(policy["required"]) is not bool or type(policy["parent"]) is not bool
                or policy["required"] is not True or policy["mode"] != "combined" or policy["parent"] is not True):
            raise ContractError("invalid_profile_policy", "profile_policy must require one combined Parent Profile")
        return cls(SCHEMA_VERSION, run_state.run_id, run_state.session_id, run_state.case_ref.case_id, round_id, parent,
                   _text(data["problem_statement"], "problem_statement"),
                   _string_list(data["success_criteria"], "success_criteria", nonempty=True), selected, tasks,
                   actions, _text(data["challenger_trigger"], "challenger_trigger", empty=True),
                   _string_list(data["stop_conditions"], "stop_conditions", nonempty=True))

    def authorize(self, action: str, *, role: str) -> None:
        if action == "tuner_profile":
            # Tuner Profile is an inherent capability; PTOBench still enforces the Session budget.
            if role not in self.selected_tuners:
                raise ContractError("unauthorized_action", "role cannot use this action")
            return
        if action not in ACTIONS or action not in self.allowed_actions:
            raise ContractError("unauthorized_action", f"action is not authorized: {action}")
        if action == "tuner_evaluate":
            if role not in self.selected_tuners:
                raise ContractError("unauthorized_action", "role cannot use this action")
        elif role != "Assembler":
            raise ContractError("unauthorized_action", "role cannot use this action")

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "run_id": self.run_id, "session_id": self.session_id,
                "case_id": self.case_id, "round_id": self.round_id,
                "parent_candidate_ref": self.parent_candidate_ref.to_dict(),
                "problem_statement": self.problem_statement, "success_criteria": list(self.success_criteria),
                "selected_tuners": list(self.selected_tuners),
                "tuner_tasks": {role: task.to_dict() for role, task in self.tuner_tasks.items()},
                "allowed_actions": list(self.allowed_actions),
                "profile_policy": {"required": True, "mode": "combined", "parent": True},
                "challenger_trigger": self.challenger_trigger, "stop_conditions": list(self.stop_conditions)}


@dataclass(frozen=True)
class ExperimentResult(JsonContract):
    role: str
    round_id: int
    workspace_ref: WorkspaceRef
    candidate_ref: CandidateRef
    hypothesis: str
    changes: tuple[str, ...]
    rationale: str
    observed_evidence: tuple[dict[str, Any], ...]
    profile_refs: tuple[EventRef, ...]
    analyzer_refs: tuple[dict[str, Any], ...]
    evaluate_refs: tuple[EventRef, ...]
    limitations: tuple[str, ...]
    status: str

    @classmethod
    def from_dict(cls, value: Any) -> ExperimentResult:
        keys = ("role", "round_id", "workspace_ref", "candidate_ref", "hypothesis", "changes", "rationale",
                "observed_evidence", "profile_refs", "analyzer_refs", "evaluate_refs", "limitations", "status")
        data = _object(value, keys)
        role = _text(data["role"], "role")
        if role not in {*TUNERS, "Assembler"}:
            raise ContractError("invalid_role", f"invalid ExperimentResult role: {role}")
        workspace = WorkspaceRef.from_dict(data["workspace_ref"])
        candidate = CandidateRef.from_dict(data["candidate_ref"])
        workspace.require_candidate(candidate)
        round_id = _integer(data["round_id"], "round_id")
        if workspace.round_id != round_id or workspace.owner != role:
            raise ContractError("identity_mismatch", "ExperimentResult role or Round does not match Workspace")
        profiles = tuple(EventRef.from_dict(ref) for ref in data["profile_refs"])
        for event in profiles:
            if event.action != "profile":
                raise ContractError("invalid_event", "profile_refs must contain Profile Events")
            _same_identity(event.session_id, event.case_id, candidate.session_id, candidate.case_id, "Profile Event")
        evaluations = tuple(EventRef.from_dict(ref) for ref in data["evaluate_refs"])
        for event in evaluations:
            if event.action != "evaluate":
                raise ContractError("invalid_event", "evaluate_refs must contain Evaluate Events")
            event.require_candidate(candidate)
        status = _text(data["status"], "status")
        if status not in RESULT_STATUSES:
            raise ContractError("invalid_status", f"invalid ExperimentResult status: {status}")
        return cls(role, round_id, workspace, candidate, _text(data["hypothesis"], "hypothesis"),
                   _string_list(data["changes"], "changes"), _text(data["rationale"], "rationale"),
                   _json_objects(data["observed_evidence"], "observed_evidence"), profiles,
                   _json_objects(data["analyzer_refs"], "analyzer_refs"), evaluations,
                   _string_list(data["limitations"], "limitations"), status)

    def to_dict(self) -> dict[str, Any]:
        return {"role": self.role, "round_id": self.round_id, "workspace_ref": self.workspace_ref.to_dict(),
                "candidate_ref": self.candidate_ref.to_dict(), "hypothesis": self.hypothesis,
                "changes": list(self.changes), "rationale": self.rationale,
                "observed_evidence": list(self.observed_evidence),
                "profile_refs": [ref.to_dict() for ref in self.profile_refs],
                "analyzer_refs": list(self.analyzer_refs),
                "evaluate_refs": [ref.to_dict() for ref in self.evaluate_refs],
                "limitations": list(self.limitations), "status": self.status}


@dataclass(frozen=True)
class AssemblerDecision(JsonContract):
    selected_candidate_ref: CandidateRef | None
    selected_workspace_ref: WorkspaceRef | None
    source_candidates: tuple[CandidateRef, ...]
    composition_attempted: bool
    composition_workspace_ref: WorkspaceRef | None
    composition_evaluate_ref: EventRef | None
    decision_reason: str
    evidence_refs: tuple[EventRef, ...]
    next_parent_candidate_ref: CandidateRef | None
    status: str

    @classmethod
    def from_dict(cls, value: Any) -> AssemblerDecision:
        keys = ("selected_candidate_ref", "selected_workspace_ref", "source_candidates", "composition_attempted",
                "composition_workspace_ref", "composition_evaluate_ref", "decision_reason", "evidence_refs",
                "next_parent_candidate_ref", "status")
        data = _object(value, keys)
        if type(data["composition_attempted"]) is not bool:
            raise ContractError("invalid_field", "composition_attempted must be a boolean")
        sources = tuple(CandidateRef.from_dict(ref) for ref in data["source_candidates"])
        if not sources:
            raise ContractError("invalid_field", "source_candidates must be nonempty")
        identity = sources[0]
        for candidate in sources:
            _same_identity(candidate.session_id, candidate.case_id, identity.session_id, identity.case_id,
                           "source Candidate")
        selected = CandidateRef.from_dict(data["selected_candidate_ref"]) if data["selected_candidate_ref"] is not None else None
        selected_workspace = (WorkspaceRef.from_dict(data["selected_workspace_ref"])
                              if data["selected_workspace_ref"] is not None else None)
        if (selected is None) != (selected_workspace is None):
            raise ContractError("identity_mismatch", "selected Candidate and Workspace must be supplied together")
        composition_workspace = (WorkspaceRef.from_dict(data["composition_workspace_ref"])
                                 if data["composition_workspace_ref"] is not None else None)
        composition_event = (EventRef.from_dict(data["composition_evaluate_ref"])
                             if data["composition_evaluate_ref"] is not None else None)
        composition_candidate = None
        if data["composition_attempted"]:
            if composition_workspace is None or composition_event is None:
                raise ContractError("invalid_composition", "composition requires a Workspace and Evaluate Event")
            try:
                composition_event.require_workspace(composition_workspace)
            except ContractError as exc:
                raise ContractError("identity_mismatch", "composition Evaluate does not match composition Workspace") from exc
            if composition_event.action != "evaluate":
                raise ContractError("invalid_composition", "composition reference must be an Evaluate Event")
            composition_candidate = CandidateRef(composition_event.session_id, composition_event.case_id,
                                                 composition_event.workspace_id,
                                                 composition_event.candidate_sha256)
        elif composition_workspace is not None or composition_event is not None:
            raise ContractError("invalid_composition", "composition references require composition_attempted")
        if selected is not None:
            selected_workspace.require_candidate(selected)
            _same_identity(selected.session_id, selected.case_id, identity.session_id, identity.case_id,
                           "selected Candidate")
            is_composition = data["composition_attempted"] and selected == composition_candidate
            if not is_composition and selected not in sources:
                raise ContractError("identity_mismatch", "selected Candidate is not in source_candidates")
            if is_composition and selected_workspace != composition_workspace:
                raise ContractError("identity_mismatch", "selected Candidate does not match composition Workspace")
        evidence = tuple(EventRef.from_dict(ref) for ref in data["evidence_refs"])
        for event in evidence:
            _same_identity(event.session_id, event.case_id, identity.session_id, identity.case_id, "evidence Event")
            if event.action == "evaluate":
                known_candidates = (*sources, *((selected,) if selected else ()),
                                    *((composition_candidate,) if composition_candidate else ()))
                if not any((event.session_id, event.case_id, event.workspace_id, event.candidate_sha256) ==
                           (candidate.session_id, candidate.case_id, candidate.workspace_id,
                            candidate.candidate_sha256) for candidate in known_candidates):
                    raise ContractError("identity_mismatch", "evidence Evaluate Event does not match a known Candidate")
        next_parent = (CandidateRef.from_dict(data["next_parent_candidate_ref"])
                       if data["next_parent_candidate_ref"] is not None else None)
        if next_parent is not None:
            _same_identity(next_parent.session_id, next_parent.case_id, identity.session_id, identity.case_id,
                           "next Parent Candidate")
            if selected != next_parent:
                raise ContractError("identity_mismatch", "next Parent Candidate does not match selected Candidate")
        status = _text(data["status"], "status")
        if status not in RESULT_STATUSES:
            raise ContractError("invalid_status", f"invalid AssemblerDecision status: {status}")
        if status == "pass" and next_parent is None:
            raise ContractError("invalid_decision", "a passing decision requires a next Parent Candidate")
        if status == "pass" and selected is not None:
            if selected == composition_candidate:
                has_passing_evaluate = composition_event.passing_evaluate
            else:
                has_passing_evaluate = any(event.passing_evaluate and
                                           (event.session_id, event.case_id, event.workspace_id, event.candidate_sha256) ==
                                           (selected.session_id, selected.case_id, selected.workspace_id,
                                            selected.candidate_sha256) for event in evidence)
            if not has_passing_evaluate:
                raise ContractError("invalid_decision", "selected Candidate has no passing Evaluate Event")
        return cls(selected, selected_workspace, sources, data["composition_attempted"], composition_workspace,
                   composition_event, _text(data["decision_reason"], "decision_reason"), evidence, next_parent, status)

    def to_dict(self) -> dict[str, Any]:
        return {"selected_candidate_ref": self.selected_candidate_ref.to_dict() if self.selected_candidate_ref else None,
                "selected_workspace_ref": self.selected_workspace_ref.to_dict() if self.selected_workspace_ref else None,
                "source_candidates": [ref.to_dict() for ref in self.source_candidates],
                "composition_attempted": self.composition_attempted,
                "composition_workspace_ref": self.composition_workspace_ref.to_dict() if self.composition_workspace_ref else None,
                "composition_evaluate_ref": self.composition_evaluate_ref.to_dict() if self.composition_evaluate_ref else None,
                "decision_reason": self.decision_reason, "evidence_refs": [ref.to_dict() for ref in self.evidence_refs],
                "next_parent_candidate_ref": self.next_parent_candidate_ref.to_dict() if self.next_parent_candidate_ref else None,
                "status": self.status}


@dataclass(frozen=True)
class RoleOutput(JsonContract):
    role: str
    status: str
    structured_output: dict[str, Any] | None
    stdout: str
    stderr: str
    session_ref: str | None

    @classmethod
    def from_dict(cls, value: Any) -> RoleOutput:
        keys = ("role", "status", "structured_output", "stdout", "stderr", "session_ref")
        data = _object(value, keys)
        role = _text(data["role"], "role")
        if role not in ROLES:
            raise ContractError("invalid_role", f"invalid RoleOutput role: {role}")
        status = _text(data["status"], "status")
        if status not in {"completed", "failed", "incomplete", "cancelled", "interrupted", "timed_out"}:
            raise ContractError("invalid_status", f"invalid RoleOutput status: {status}")
        structured = data["structured_output"]
        if structured is not None:
            if not isinstance(structured, dict):
                raise ContractError("invalid_field", "structured_output must be an object or null")
            _json_objects([structured], "structured_output")
        session_ref = data["session_ref"]
        if session_ref is not None:
            session_ref = _text(session_ref, "session_ref")
        return cls(role, status, structured, _text(data["stdout"], "stdout", empty=True),
                   _text(data["stderr"], "stderr", empty=True), session_ref)

    def to_dict(self) -> dict[str, Any]:
        return {"role": self.role, "status": self.status, "structured_output": self.structured_output,
                "stdout": self.stdout, "stderr": self.stderr, "session_ref": self.session_ref}


@dataclass(frozen=True)
class RunState(JsonContract):
    schema_version: int
    run_id: str
    session_id: str
    case_ref: CaseRef
    current_candidate: CandidateRef | None
    best_candidate: CandidateRef | None
    round: int
    round_status: str
    stop_status: str

    ROUND_STATUSES: ClassVar[frozenset[str]] = frozenset(
        ("idle", "planning", "executing", "assembling", "verifying", "curating", "closed"))
    STOP_STATUSES: ClassVar[frozenset[str]] = frozenset(("continue", "stop", "budget_exhausted", "blocked"))

    @classmethod
    def from_dict(cls, value: Any) -> RunState:
        keys = ("schema_version", "run_id", "session_id", "case_ref", "current_candidate", "best_candidate",
                "round", "round_status", "stop_status")
        data = _object(value, keys)
        if type(data["schema_version"]) is not int or data["schema_version"] != SCHEMA_VERSION:
            raise ContractError("invalid_schema", f"schema_version must be {SCHEMA_VERSION}")
        run_id = _text(data["run_id"], "run_id")
        session_id = _text(data["session_id"], "session_id")
        case = CaseRef.from_dict(data["case_ref"])
        if case.session_id != session_id:
            raise ContractError("identity_mismatch", "RunState CaseRef Session does not match RunState")
        candidates = []
        for field in ("current_candidate", "best_candidate"):
            raw = data[field]
            candidate = CandidateRef.from_dict(raw) if raw is not None else None
            if candidate is not None:
                if (candidate.session_id, candidate.case_id) != (session_id, case.case_id):
                    raise ContractError("identity_mismatch", f"Candidate Case does not match RunState: {field}")
            candidates.append(candidate)
        round_status = _text(data["round_status"], "round_status")
        if round_status not in cls.ROUND_STATUSES:
            raise ContractError("invalid_status", f"invalid RunState round_status: {round_status}")
        stop_status = _text(data["stop_status"], "stop_status")
        if stop_status not in cls.STOP_STATUSES:
            raise ContractError("invalid_status", f"invalid RunState stop_status: {stop_status}")
        return cls(SCHEMA_VERSION, run_id, session_id, case, candidates[0], candidates[1],
                   _integer(data["round"], "round"), round_status, stop_status)

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "run_id": self.run_id, "session_id": self.session_id,
                "case_ref": self.case_ref.to_dict(),
                "current_candidate": self.current_candidate.to_dict() if self.current_candidate else None,
                "best_candidate": self.best_candidate.to_dict() if self.best_candidate else None,
                "round": self.round, "round_status": self.round_status, "stop_status": self.stop_status}
