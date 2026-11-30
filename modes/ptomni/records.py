"""Atomic PTOmni Run and Round records backed by the PTOBench Session ledger."""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile

from modes.ptomni.contracts import (
    AssemblerDecision, CandidateRef, ContractError, EventRef, ExperimentResult,
    RoundPlan, RunState, TUNERS, WorkspaceRef,
)


class RecordsError(ValueError):
    """A PTOmni record is invalid, inconsistent, or unsafe to replace."""


_TRANSITIONS = {
    "planning": "executing",
    "executing": "assembling",
    "assembling": "verifying",
    "verifying": "curating",
    "curating": "closed",
}
_SUMMARY_START = "<!-- current-summary:start -->"
_SUMMARY_END = "<!-- current-summary:end -->"
_ROUND_MARKER = re.compile(r"<!-- round:(\d{3,}):(start|end) -->")
_EVENT_ID = re.compile(r"([A-Za-z0-9_.-]+):([1-9][0-9]*)\Z")


def _assert_safe_path(path: Path, boundary: Path) -> None:
    try:
        relative = path.absolute().relative_to(boundary)
    except ValueError as error:
        raise RecordsError("record path escapes the Session") from error
    current = boundary
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise RecordsError(f"refusing symlink in Run records: {current.name}")


def _atomic_write(path: Path, data: bytes, boundary: Path) -> None:
    relative = path.absolute().relative_to(boundary)
    current = boundary
    for part in relative.parts[:-1]:
        current = current / part
        if current.is_symlink():
            raise RecordsError(f"refusing symlink in Run records: {current.name}")
        current.mkdir(exist_ok=True)
        if not current.is_dir():
            raise RecordsError(f"Run record parent is not a directory: {current.name}")
    if path.is_symlink():
        raise RecordsError(f"refusing to replace symlink: {path.name}")
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _json_bytes(value) -> bytes:
    try:
        return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()
    except (TypeError, ValueError) as error:
        raise RecordsError("record is not finite JSON data") from error


def _read_json(path: Path, boundary: Path):
    try:
        _assert_safe_path(path, boundary)
        return json.loads(path.read_text(encoding="utf-8"))
    except RecordsError:
        raise
    except json.JSONDecodeError as error:
        raise RecordsError(f"invalid JSON in {path.name}") from error
    except (OSError, UnicodeError) as error:
        raise RecordsError(f"cannot read valid JSON from {path.name}") from error


def _as_dict(record):
    return record.to_dict() if hasattr(record, "to_dict") else record


def _memory_text(value) -> str:
    if value is None:
        raise RecordsError("Curator memory fields must be non-null")
    if isinstance(value, str):
        text = value.strip()
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
        except (TypeError, ValueError) as error:
            raise RecordsError("Curator memory fields must be JSON data") from error
    if not text:
        raise RecordsError("Curator memory fields must be nonempty")
    return text


class Records:
    def __init__(self, session_root: str | Path):
        try:
            self.session_root = Path(session_root).resolve(strict=True)
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            raise RecordsError("Session root is unavailable") from error
        self.root = self.session_root / "method" / "ptomni"
        self.state_path = self.root / "run_state.json"
        self.memory_path = self.root / "CASE_MEMORY.md"

    def initialize(self, state: RunState | dict) -> RunState:
        state = RunState.from_dict(_as_dict(state))
        session = _read_json(self.session_root / "session.json", self.session_root)
        if (session.get("session_id"), session.get("case_id")) != (
                state.session_id, state.case_ref.case_id):
            raise RecordsError("RunState does not match the PTOBench Session")
        if state.round_status != "idle":
            raise RecordsError("a new Run must start in idle")
        if self.state_path.exists():
            current = self.read_run_state()
            if (current.run_id, current.session_id, current.case_ref.case_id) != (
                    state.run_id, state.session_id, state.case_ref.case_id):
                raise RecordsError("RunState already exists with a different Run identity")
            if not self.memory_path.exists():
                if current.round_status != "idle":
                    raise RecordsError("active Run is missing its Case Memory archive")
                _atomic_write(self.memory_path, self._empty_memory().encode(), self.session_root)
            return current
        if self.root.exists():
            prepared_files = {
                "prepared.json", "wiki_manifest.json", "config.json", "mode_manifest.json",
                "analyzer_manifest.json", "prompt_templates.json", "initial_run_state.json",
            }
            unexpected = [path for path in self.root.iterdir() if path.name not in prepared_files]
            if unexpected:
                raise RecordsError("method records exist without a RunState")
        _atomic_write(self.state_path, _json_bytes(state.to_dict()), self.session_root)
        if not self.memory_path.exists():
            _atomic_write(self.memory_path, self._empty_memory().encode(), self.session_root)
        return state

    def read_run_state(self) -> RunState:
        try:
            return RunState.from_dict(_read_json(self.state_path, self.session_root))
        except ContractError as error:
            raise RecordsError(f"invalid RunState: {error}") from error

    def start_round(self) -> RunState:
        state = self.read_run_state()
        if state.round_status == "planning":
            self._round_meta(state.round)
            return state
        if state.round_status not in {"idle", "closed"}:
            raise RecordsError(f"cannot start a Round while RunState is {state.round_status}")
        if state.round_status == "closed" and state.stop_status != "continue":
            raise RecordsError("Run has stopped and cannot start another Round")

        round_id = state.round if state.round_status == "idle" else state.round + 1
        directory = self.round_dir(round_id)
        meta_path = directory / "round.json"
        if meta_path.exists():
            meta = self._round_meta(round_id)
            if (meta["run_id"], meta["session_id"], meta["case_id"]) != (
                    state.run_id, state.session_id, state.case_ref.case_id):
                raise RecordsError("existing Round archive belongs to a different Run")
        else:
            if directory.exists() and any(directory.iterdir()):
                raise RecordsError("Round archive exists without its recovery metadata")
            cursor = max((event["seq"] for event in self._session_events()), default=0)
            meta = {"schema_version": 1, "run_id": state.run_id, "session_id": state.session_id,
                    "case_id": state.case_ref.case_id, "round_id": round_id,
                    "event_cursor": cursor}
            _atomic_write(meta_path, _json_bytes(meta), self.session_root)

        started = replace(state, round=round_id, round_status="planning")
        _atomic_write(self.state_path, _json_bytes(started.to_dict()), self.session_root)
        return started

    def advance(self, round_status: str, *, stop_status: str | None = None,
                current_candidate=..., best_candidate=...) -> RunState:
        state = self.read_run_state()
        expected = _TRANSITIONS.get(state.round_status)
        if round_status != expected:
            raise RecordsError(f"Round in {state.round_status} must advance to {expected}, not {round_status}")
        if round_status == "executing" and not (self.round_dir(state.round) / "round_plan.json").is_file():
            raise RecordsError("executing requires a frozen RoundPlan")
        if round_status == "verifying" and not (self.round_dir(state.round) / "assembler" / "decision.json").is_file():
            raise RecordsError("verifying requires an AssemblerDecision")
        if round_status == "verifying":
            try:
                decision = AssemblerDecision.from_dict(self.read_assembler_decision(state.round))
            except ContractError as error:
                raise RecordsError(f"verifying requires a valid AssemblerDecision: {error}") from error
            for ref in decision.evidence_refs:
                self._require_event(ref)
        if round_status == "closed" and not self._memory_has_round(state.round):
            raise RecordsError("closed requires a committed Case Memory entry")
        values = {"round_status": round_status}
        if stop_status is not None:
            values["stop_status"] = stop_status
        for field, candidate in (("current_candidate", current_candidate), ("best_candidate", best_candidate)):
            if candidate is not ...:
                validated = CandidateRef.from_dict(_as_dict(candidate)) if candidate is not None else None
                if validated is not None:
                    self._require_passing_evaluate(validated)
                values[field] = validated
        if round_status == "curating" and "current_candidate" in values:
            decision = AssemblerDecision.from_dict(self.read_assembler_decision(state.round))
            if values["current_candidate"] != decision.next_parent_candidate_ref:
                raise RecordsError("current Candidate does not match the verified Assembler decision")
        if round_status == "closed":
            meta = self._round_meta(state.round)
            if "event_end_cursor" not in meta:
                meta["event_end_cursor"] = max((event["seq"] for event in self._session_events()), default=0)
                _atomic_write(self.round_dir(state.round) / "round.json", _json_bytes(meta), self.session_root)
        updated = replace(state, **values)
        try:
            updated = RunState.from_dict(updated.to_dict())
        except ContractError as error:
            raise RecordsError(f"invalid RunState update: {error}") from error
        _atomic_write(self.state_path, _json_bytes(updated.to_dict()), self.session_root)
        return updated

    def write_round_plan(self, plan: RoundPlan | dict) -> dict:
        state = self.read_run_state()
        value = _as_dict(plan)
        path = self.round_dir(state.round) / "round_plan.json"
        existing = self._idempotent_value(path, value)
        if existing is not None:
            return existing
        if state.round_status != "planning":
            raise RecordsError("RoundPlan can only be frozen while planning")
        try:
            validated = RoundPlan.from_dict(value, run_state=state)
        except ContractError as error:
            raise RecordsError(f"invalid RoundPlan: {error}") from error
        return self._write_unique(path, validated.to_dict())

    def write_lead_plan_submission(self, value: dict) -> dict:
        state = self.read_run_state()
        if state.round_status != "planning" or not isinstance(value, dict):
            raise RecordsError("Lead plan submission can only be recorded while planning")
        if value.get("round_id") != state.round:
            raise RecordsError("Lead plan submission Round does not match the active Round")
        if set(value) != {"round_id", "raw_plan", "validation"}:
            raise RecordsError("Lead plan submission has an invalid schema")
        validation = value["validation"]
        if (not isinstance(validation, dict) or validation.get("status") not in {"valid", "rejected", "incomplete"}
                or not isinstance(validation.get("error_code"), (str, type(None)))
                or not isinstance(validation.get("message"), str)):
            raise RecordsError("Lead plan validation is invalid")
        path = self.round_dir(state.round) / "lead" / "plan_submission.json"
        return self._write_unique(path, value)

    def reject_planning(self, *, stop_status: str = "stop") -> RunState:
        state = self.read_run_state()
        if state.round_status != "planning" or stop_status not in RunState.STOP_STATUSES - {"continue"}:
            raise RecordsError("only an active planning Round can be rejected")
        updated = replace(state, round_status="curating", stop_status=stop_status)
        _atomic_write(self.state_path, _json_bytes(updated.to_dict()), self.session_root)
        return updated

    def write_shared_profile(self, value: dict) -> dict:
        state = self.read_run_state()
        keys = {"action", "action_status", "error_code", "event_ref", "profile_event_id", "event_seq",
                "workspace_ref", "candidate_sha256", "remaining_hardware_actions", "message"}
        if not isinstance(value, dict) or set(value) != keys or value["action"] != "profile":
            raise RecordsError("shared Profile result has an invalid schema")
        if state.round_status != "executing" or state.current_candidate is None:
            raise RecordsError("shared Profile can only be recorded for an executing Round with a Candidate")
        candidate = state.current_candidate
        workspace = WorkspaceRef.from_dict(value["workspace_ref"])
        try:
            workspace.require_candidate(candidate)
        except ContractError as error:
            raise RecordsError("shared Profile workspace does not match the Parent Candidate") from error
        if workspace.owner != "host" or workspace.round_id != state.round:
            raise RecordsError("shared Profile workspace is not the active Host Parent")
        if value["candidate_sha256"] != candidate.candidate_sha256:
            raise RecordsError("shared Profile does not match the current Parent Candidate")
        if (not isinstance(value["action_status"], str)
                or value["action_status"] not in {"PASS", "FAIL", "REJECTED", "INCOMPLETE"}):
            raise RecordsError("shared Profile status is invalid")
        if value["error_code"] is not None and not isinstance(value["error_code"], str):
            raise RecordsError("shared Profile error code is invalid")
        if value["message"] is not None and not isinstance(value["message"], str):
            raise RecordsError("shared Profile message is invalid")
        remaining = value["remaining_hardware_actions"]
        if remaining is not None and (type(remaining) is not int or remaining < 0):
            raise RecordsError("shared Profile budget view is invalid")
        if value["event_seq"] is not None and (type(value["event_seq"]) is not int or value["event_seq"] < 1):
            raise RecordsError("shared Profile Event sequence is invalid")
        if value["profile_event_id"] is not None and not isinstance(value["profile_event_id"], str):
            raise RecordsError("shared Profile Event identity is invalid")
        event = EventRef.from_dict(value["event_ref"]) if value["event_ref"] is not None else None
        if event is not None:
            if event.action != "profile" or event.mode != "combined":
                raise RecordsError("shared Profile reference is not a combined Profile Event")
            try:
                event.require_candidate(candidate)
                event.require_workspace(workspace)
            except ContractError as error:
                raise RecordsError("shared Profile Event does not match the Parent workspace and Candidate") from error
            if (value["profile_event_id"], value["event_seq"]) != (event.event_id, event.event_seq):
                raise RecordsError("shared Profile Event identity fields do not match its EventRef")
            if value["action_status"] == "PASS" and not (event.state == "completed" and event.integrity_passed):
                raise RecordsError("passing shared Profile requires a completed intact Event")
            self.record_event(event)
        elif value["action_status"] == "PASS" or value["profile_event_id"] is not None or value["event_seq"] is not None:
            raise RecordsError("shared Profile Event identity requires its committed EventRef")
        path = self.round_dir(state.round) / "shared_profile.json"
        return self._write_unique(path, value)

    def write_stage_status(self, role: str, status: str, *, session_ref: str | None = None) -> dict:
        state = self.read_run_state()
        directories = {"Lead": "lead", "Compute": "tuner_compute", "Dataflow": "tuner_dataflow",
                       "Schedule": "tuner_schedule", "Assembler": "assembler", "Curator": "curator",
                       "Challenger": "challenger"}
        if role not in directories or status not in {"completed", "failed", "incomplete", "cancelled", "interrupted", "timed_out"}:
            raise RecordsError("role status is invalid")
        if state.round_status in {"idle", "closed"}:
            raise RecordsError("role status can only be recorded for an active Round")
        if session_ref is not None and (not isinstance(session_ref, str) or not session_ref.strip()):
            raise RecordsError("role session reference is invalid")
        path = self.round_dir(state.round) / "role_status.jsonl"
        _assert_safe_path(path, self.session_root)
        previous = path.read_bytes() if path.exists() else b""
        row = {"role": role, "status": status, "session_ref": session_ref}
        encoded = (json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True,
                              separators=(",", ":")) + "\n").encode()
        _atomic_write(path, previous + encoded, self.session_root)
        return row

    def write_workspace_view(self, role: str, view: dict) -> dict:
        state = self.read_run_state()
        if role not in {*TUNERS, "Assembler"} or not isinstance(view, dict):
            raise RecordsError("workspace view is invalid")
        if state.round_status not in {"executing", "assembling", "verifying", "curating"}:
            raise RecordsError("workspace view can only be recorded for an active Round")
        try:
            parent = WorkspaceRef.from_dict(view["parent_workspace_ref"])
            workspace = WorkspaceRef.from_dict(view["workspace_ref"])
            candidate = CandidateRef.from_dict(view["candidate_ref"])
            manifest = view["source_manifest"]
            event = EventRef.from_dict(view["fork_event_ref"])
            parent.require_candidate(state.current_candidate)
            workspace.require_candidate(candidate)
        except (KeyError, TypeError, ContractError) as error:
            raise RecordsError("workspace view identity is invalid") from error
        expected_owner = role
        if (parent.owner != "host" or parent.round_id != state.round
                or workspace.owner != expected_owner or workspace.round_id != state.round
                or workspace.parent_workspace_id != parent.workspace_id
                or not isinstance(manifest, dict)
                or manifest.get("content_sha256") != candidate.candidate_sha256):
            raise RecordsError("workspace view does not match the active Parent and Candidate")
        try:
            event.require_workspace(workspace)
        except ContractError as error:
            raise RecordsError("fork Event does not match its child workspace") from error
        if event.action != "fork" or event.state != "completed" or not event.integrity_passed:
            raise RecordsError("workspace view Event is not a completed intact fork")
        self.record_event(event)
        directory = "assembler" if role == "Assembler" else f"tuner_{role.lower()}"
        return self._write_unique(self.round_dir(state.round) / directory / "workspace.json", view)

    def write_analyzer_binding(self, role: str, value: dict) -> dict:
        state = self.read_run_state()
        if role not in TUNERS or state.round_status != "executing":
            raise RecordsError("Analyzer binding can only be recorded for an active Tuner")
        if not isinstance(value, dict) or set(value) != {"role", "status", "profile_event_ref", "tool_names", "error"}:
            raise RecordsError("Analyzer binding has an invalid schema")
        if value["role"] != role or value["status"] not in {"available", "unavailable"}:
            raise RecordsError("Analyzer binding role or status is invalid")
        event = EventRef.from_dict(value["profile_event_ref"]) if value["profile_event_ref"] is not None else None
        if event is not None:
            try:
                event.require_candidate(state.current_candidate)
            except ContractError as error:
                raise RecordsError("Analyzer binding Profile does not match the Parent Candidate") from error
            if event.action != "profile" or event.mode != "combined":
                raise RecordsError("Analyzer binding requires a combined Profile")
            self.record_event(event)
        if (not isinstance(value["tool_names"], list)
                or any(not isinstance(name, str) or not name for name in value["tool_names"])
                or len(set(value["tool_names"])) != len(value["tool_names"])):
            raise RecordsError("Analyzer binding tool names are invalid")
        if value["status"] == "available" and (event is None or value["error"] is not None or not value["tool_names"]):
            raise RecordsError("available Analyzer binding is incomplete")
        if value["status"] == "unavailable" and not isinstance(value["error"], str):
            raise RecordsError("unavailable Analyzer binding requires an error reason")
        path = self.round_dir(state.round) / f"tuner_{role.lower()}" / "analyzer_binding.json"
        return self._write_unique(path, value)

    def write_policy_violation(self, value: dict) -> dict:
        state = self.read_run_state()
        keys = {"role", "action", "event_seq", "workspace_id", "reason", "hardware_action", "event"}
        if state.round_status != "executing" or not isinstance(value, dict) or set(value) != keys:
            raise RecordsError("policy violation record is invalid")
        if (value["role"] not in TUNERS or not isinstance(value["action"], str)
                or type(value["event_seq"]) is not int or value["event_seq"] < 1
                or not isinstance(value["workspace_id"], str) or not isinstance(value["reason"], str)
                or type(value["hardware_action"]) is not bool or not isinstance(value["event"], dict)):
            raise RecordsError("policy violation fields are invalid")
        path = self.round_dir(state.round) / "policy_violations.jsonl"
        _assert_safe_path(path, self.session_root)
        previous = path.read_bytes() if path.exists() else b""
        encoded = (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                              separators=(",", ":")) + "\n").encode()
        _atomic_write(path, previous + encoded, self.session_root)
        return value

    def write_assembler_dossier(self, dossier: dict) -> dict:
        state = self.read_run_state()
        if state.round_status not in {"assembling", "verifying", "curating"}:
            raise RecordsError("Assembler dossier can only be recorded while assembling")
        if not isinstance(dossier, dict) or dossier.get("round_id") != state.round:
            raise RecordsError("Assembler dossier is invalid")
        try:
            parent = CandidateRef.from_dict(dossier["parent_candidate_ref"])
            manifest = dossier["parent_source_manifest"]
            plan = RoundPlan.from_dict(self.read_round_plan(state.round), run_state=state)
            tuners = dossier["tuners"]
            profile = (EventRef.from_dict(dossier["shared_profile_event_ref"])
                       if dossier["shared_profile_event_ref"] is not None else None)
        except (KeyError, TypeError, ContractError) as error:
            raise RecordsError("Assembler dossier identity is invalid") from error
        if (parent != state.current_candidate or not isinstance(manifest, dict)
                or manifest.get("content_sha256") != parent.candidate_sha256
                or not isinstance(tuners, dict) or set(tuners) != set(plan.selected_tuners)):
            raise RecordsError("Assembler dossier does not match the active Parent and Tuner set")
        if profile is not None:
            if profile.action != "profile" or profile.mode != "combined":
                raise RecordsError("Assembler dossier Profile reference is invalid")
            try:
                profile.require_candidate(parent)
            except ContractError as error:
                raise RecordsError("Assembler dossier Profile does not match its Parent Candidate") from error
            self.record_event(profile)
        path = self.round_dir(state.round) / "assembler" / "dossier" / "dossier.json"
        saved = self._write_unique(path, dossier)
        try:
            os.chmod(path, 0o444)
        except OSError as error:
            raise RecordsError("Assembler dossier could not be made read-only") from error
        return saved

    def write_experiment(self, result: ExperimentResult | dict) -> dict:
        state = self.read_run_state()
        value = _as_dict(result)
        try:
            validated = ExperimentResult.from_dict(value)
        except ContractError as error:
            raise RecordsError(f"invalid ExperimentResult: {error}") from error
        directory = "assembler" if validated.role == "Assembler" else f"tuner_{validated.role.lower()}"
        path = self.round_dir(state.round) / directory / "experiment.json"
        existing = self._idempotent_value(path, validated.to_dict())
        if existing is not None:
            return existing
        if state.round_status not in {"executing", "assembling"}:
            raise RecordsError("ExperimentResult can only be written while executing or assembling")
        if (validated.round_id, validated.candidate_ref.session_id, validated.candidate_ref.case_id) != (
                state.round, state.session_id, state.case_ref.case_id):
            raise RecordsError("ExperimentResult does not belong to the current Round")
        for ref in (*validated.profile_refs, *validated.evaluate_refs):
            self.record_event(ref)
        return self._write_unique(path, validated.to_dict())

    def write_assembler_decision(self, decision: AssemblerDecision | dict) -> dict:
        state = self.read_run_state()
        value = _as_dict(decision)
        path = self.round_dir(state.round) / "assembler" / "decision.json"
        existing = self._idempotent_value(path, value)
        if existing is not None:
            return existing
        if state.round_status != "assembling":
            raise RecordsError("AssemblerDecision can only be written while assembling")
        try:
            validated = AssemblerDecision.from_dict(value)
        except ContractError as error:
            raise RecordsError(f"invalid AssemblerDecision: {error}") from error
        refs = list(validated.evidence_refs)
        if validated.composition_evaluate_ref is not None:
            refs.append(validated.composition_evaluate_ref)
        for ref in refs:
            self.record_event(ref)
        for candidate in (*validated.source_candidates,
                          *((validated.selected_candidate_ref,) if validated.selected_candidate_ref else ())):
            if (candidate.session_id, candidate.case_id) != (state.session_id, state.case_ref.case_id):
                raise RecordsError("AssemblerDecision Candidate does not match the current Run")
        return self._write_unique(path, validated.to_dict())

    def record_event(self, event: EventRef | dict) -> dict:
        ref = EventRef.from_dict(_as_dict(event))
        self._require_event(ref)
        state = self.read_run_state()
        if (ref.session_id, ref.case_id) != (state.session_id, state.case_ref.case_id):
            raise RecordsError("EventRef does not match the current Run")
        if state.round_status in {"idle", "closed"}:
            raise RecordsError("EventRefs can only be recorded for an active Round")
        path = self.round_dir(state.round) / "event_refs.jsonl"
        events = {item["event_seq"]: item for item in self.read_event_refs(state.round)}
        existing = events.get(ref.event_seq)
        if existing is not None:
            if existing != ref.to_dict():
                raise RecordsError("EventRef conflicts with an existing Round reference")
            return existing
        events[ref.event_seq] = ref.to_dict()
        self._write_event_refs(state.round, events)
        return ref.to_dict()

    def read_event_refs(self, round_id: int | None = None) -> list[dict]:
        state = self.read_run_state()
        round_id = state.round if round_id is None else round_id
        path = self.round_dir(round_id) / "event_refs.jsonl"
        if not path.exists():
            return []
        if path.is_symlink():
            raise RecordsError("Round EventRef archive cannot be a symlink")
        refs = []
        try:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        refs.append(EventRef.from_dict(json.loads(line)).to_dict())
        except (OSError, UnicodeError, json.JSONDecodeError, ContractError) as error:
            raise RecordsError("Round EventRef archive is invalid") from error
        if len({ref["event_seq"] for ref in refs}) != len(refs):
            raise RecordsError("Round EventRef archive contains duplicates")
        meta = self._round_meta(round_id)
        end_cursor = meta.get("event_end_cursor")
        for ref in refs:
            if end_cursor is not None and ref["event_seq"] > end_cursor:
                raise RecordsError("Round EventRef is outside its committed Event range")
            self._require_event(EventRef.from_dict(ref))
        return sorted(refs, key=lambda ref: ref["event_seq"])

    def recover(self) -> dict:
        state = self.read_run_state()
        refs = self.read_event_refs(state.round) if state.round_status != "idle" else []
        if state.round_status not in {"idle", "closed"}:
            meta = self._round_meta(state.round)
            cursor = meta["event_cursor"]
            end_cursor = meta.get("event_end_cursor")
            known = {ref["event_seq"] for ref in refs}
            changed = False
            for event in self._session_events():
                if event["seq"] <= cursor or end_cursor is not None and event["seq"] > end_cursor:
                    continue
                ref = self._event_ref(event)
                if ref is not None and ref.event_seq not in known:
                    self._require_event(ref)
                    refs.append(ref.to_dict())
                    known.add(ref.event_seq)
                    changed = True
            if changed:
                self._write_event_refs(state.round, {ref["event_seq"]: ref for ref in refs})
        resume = state.round_status
        if state.round_status == "curating":
            if self._memory_has_round(state.round):
                resume = "close_round"
            elif (self.round_dir(state.round) / "curator" / "update.json").is_file():
                resume = "write_case_memory"
            else:
                resume = "curator"
        return {"run_state": state.to_dict(), "event_refs": sorted(refs, key=lambda ref: ref["event_seq"]),
                "resume": resume, "replay_actions": []}

    def append_case_memory(self, update: dict) -> str:
        state = self.read_run_state()
        if state.round_status != "curating":
            raise RecordsError("Case Memory can only be updated while curating")
        value = self._validate_memory_update(update, state)
        update_path = self.round_dir(state.round) / "curator" / "update.json"
        saved = self._write_unique(update_path, value)
        memory = self.memory_path.read_text(encoding="utf-8") if self.memory_path.exists() else self._empty_memory()
        updated = self._updated_memory(memory, saved)
        _atomic_write(self.memory_path, updated.encode("utf-8"), self.session_root)
        return updated

    def read_case_memory_update(self) -> dict:
        state = self.read_run_state()
        path = self.round_dir(state.round) / "curator" / "update.json"
        return self._validate_memory_update(_read_json(path, self.session_root), state)

    def read_round_plan(self, round_id: int) -> dict:
        return _read_json(self.round_dir(round_id) / "round_plan.json", self.session_root)

    def read_lead_plan_submission(self, round_id: int) -> dict:
        return _read_json(self.round_dir(round_id) / "lead" / "plan_submission.json", self.session_root)

    def read_experiment(self, round_id: int, role: str) -> dict:
        if role not in {*TUNERS, "Assembler"}:
            raise RecordsError("invalid ExperimentResult role")
        directory = "assembler" if role == "Assembler" else f"tuner_{role.lower()}"
        return _read_json(self.round_dir(round_id) / directory / "experiment.json", self.session_root)

    def read_assembler_decision(self, round_id: int) -> dict:
        return _read_json(self.round_dir(round_id) / "assembler" / "decision.json", self.session_root)

    def read_case_memory(self) -> str:
        _assert_safe_path(self.memory_path, self.session_root)
        try:
            return self.memory_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            raise RecordsError("Case Memory cannot be read") from error

    def read_wiki_manifest(self) -> dict | None:
        path = self.root / "wiki_manifest.json"
        _assert_safe_path(path, self.session_root)
        return _read_json(path, self.session_root) if path.is_file() else None

    def read_round_context(self, round_id: int | None = None) -> dict:
        """Return the serializable, read-only evidence view given to Curator."""
        state = self.read_run_state()
        round_id = state.round if round_id is None else round_id
        directory = self.round_dir(round_id)
        plan_path = directory / "round_plan.json"
        if plan_path.is_file():
            plan = _read_json(plan_path, self.session_root)
            selected_tuners = plan.get("selected_tuners", [])
        else:
            plan = None
            selected_tuners = []
        experiments = {}
        analyzer_bindings = {}
        for role in selected_tuners:
            path = directory / f"tuner_{role.lower()}" / "experiment.json"
            if path.is_file():
                experiments[role] = _read_json(path, self.session_root)
            binding_path = directory / f"tuner_{role.lower()}" / "analyzer_binding.json"
            if binding_path.is_file():
                analyzer_bindings[role] = _read_json(binding_path, self.session_root)
        assembler_path = directory / "assembler" / "decision.json"
        decision = _read_json(assembler_path, self.session_root) if assembler_path.is_file() else None
        challenger_path = directory / "challenger" / "review.json"
        challenger = _read_json(challenger_path, self.session_root) if challenger_path.is_file() else None
        profile_path = directory / "shared_profile.json"
        profile = _read_json(profile_path, self.session_root) if profile_path.is_file() else None
        status_path = directory / "role_status.jsonl"
        _assert_safe_path(status_path, self.session_root)
        statuses = []
        if status_path.is_file():
            try:
                statuses = [json.loads(line) for line in status_path.read_text(encoding="utf-8").splitlines()
                            if line.strip()]
            except (OSError, UnicodeError, json.JSONDecodeError) as error:
                raise RecordsError("Round role status archive is invalid") from error
        wiki_reads_path = directory / "wiki_reads.jsonl"
        _assert_safe_path(wiki_reads_path, self.session_root)
        wiki_reads = []
        if wiki_reads_path.is_file():
            try:
                wiki_reads = [json.loads(line) for line in wiki_reads_path.read_text(encoding="utf-8").splitlines()
                              if line.strip()]
            except (OSError, UnicodeError, json.JSONDecodeError) as error:
                raise RecordsError("Round Wiki read archive is invalid") from error
        submission_path = directory / "lead" / "plan_submission.json"
        return {
            "round_plan": plan,
            "lead_plan_submission": (_read_json(submission_path, self.session_root)
                                     if submission_path.is_file() else None),
            "shared_profile": profile,
            "experiments": experiments,
            "analyzer_bindings": analyzer_bindings,
            "assembler_decision": decision,
            "challenger_review": challenger,
            "wiki_reads": wiki_reads,
            "role_statuses": statuses,
            "event_refs": self.read_event_refs(round_id),
        }

    def write_challenger_review(self, review: dict) -> dict:
        state = self.read_run_state()
        if state.round_status not in {"assembling", "verifying", "curating"}:
            raise RecordsError("Challenger review can only be recorded for an active Round")
        keys = {"round_id", "trigger_reasons", "strongest_counterexample", "alternative_explanations",
                "missing_evidence", "discriminating_check", "source_refs", "status"}
        if (not isinstance(review, dict) or set(review) != keys
                or type(review["round_id"]) is not int or review["round_id"] != state.round):
            raise RecordsError("Challenger review has an invalid schema")
        if (not isinstance(review["trigger_reasons"], list)
                or any(not isinstance(item, str) or not item.strip() for item in review["trigger_reasons"])
                or not review["trigger_reasons"]):
            raise RecordsError("Challenger trigger reasons are invalid")
        for key in ("strongest_counterexample", "discriminating_check"):
            if not isinstance(review[key], str) or not review[key].strip():
                raise RecordsError(f"Challenger {key} is invalid")
        for key in ("alternative_explanations", "missing_evidence", "source_refs"):
            if not isinstance(review[key], list) or any(not isinstance(item, str) or not item.strip()
                                                         for item in review[key]):
                raise RecordsError(f"Challenger {key} is invalid")
        if not review["source_refs"]:
            raise RecordsError("Challenger source_refs must be nonempty")
        for ref in review["source_refs"]:
            path = PurePosixPath(ref)
            if (path.is_absolute() or ".." in path.parts or len(path.parts) < 3
                    or path.parts[0] != "rounds"
                    or path.parts[1] != f"round_{state.round:03d}"):
                raise RecordsError("Challenger source reference is unsafe")
            source = self.root.joinpath(*path.parts)
            _assert_safe_path(source, self.session_root)
            if not source.is_file():
                raise RecordsError("Challenger source reference does not exist")
        if not isinstance(review["status"], str) or review["status"] not in {"completed", "failed", "incomplete"}:
            raise RecordsError("Challenger status is invalid")
        return self._write_unique(self.round_dir(state.round) / "challenger" / "review.json", review)

    def read_challenger_review(self, round_id: int | None = None) -> dict | None:
        state = self.read_run_state()
        round_id = state.round if round_id is None else round_id
        path = self.round_dir(round_id) / "challenger" / "review.json"
        return _read_json(path, self.session_root) if path.is_file() else None

    def round_dir(self, round_id: int) -> Path:
        if type(round_id) is not int or round_id < 0:
            raise RecordsError("round_id must be a nonnegative integer")
        path = self.root / "rounds" / f"round_{round_id:03d}"
        _assert_safe_path(path, self.session_root)
        return path

    def _session_events(self) -> list[dict]:
        session = _read_json(self.session_root / "session.json", self.session_root)
        state = self.read_run_state()
        if (session.get("session_id"), session.get("case_id")) != (
                state.session_id, state.case_ref.case_id):
            raise RecordsError("Session identity changed while reading Events")
        path = self.session_root / "events.jsonl"
        _assert_safe_path(path, self.session_root)
        events = []
        try:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        event = json.loads(line)
                        if not isinstance(event, dict):
                            raise ValueError("Event must be a JSON object")
                        events.append(event)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
            raise RecordsError("PTOBench Event ledger is invalid") from error
        sequences = [event.get("seq") for event in events]
        if (any(type(seq) is not int or seq < 1 for seq in sequences)
                or len(set(sequences)) != len(sequences)
                or set(sequences) != set(range(1, len(sequences) + 1))
                or any(event.get("run_id") not in (None, state.session_id) for event in events)):
            raise RecordsError("PTOBench Event sequence is invalid")
        return sorted(events, key=lambda event: event["seq"])

    def _event_ref(self, event: dict) -> EventRef | None:
        action = event.get("action")
        if action not in {"fork", "profile", "evaluate"}:
            return None
        mode = event.get("mode")
        if action == "evaluate" and mode is None:
            mode = "clean"
        elif action == "profile" and mode is None:
            mode = "combined"
        value = {"session_id": event.get("run_id"), "case_id": self.read_run_state().case_ref.case_id,
                 "event_seq": event.get("seq"), "action": action,
                 "state": event.get("state"), "integrity_passed": event.get("integrity_passed"),
                 "correctness_status": event.get("correctness_status"), "workspace_id": event.get("workspace"),
                 "candidate_sha256": event.get("content_sha256"), "mode": mode}
        try:
            return EventRef.from_dict(value)
        except ContractError as error:
            if event.get("hardware_action") is True:
                raise RecordsError("committed PTOBench action has an invalid EventRef") from error
            return None

    def _require_event(self, reference: EventRef) -> None:
        state = self.read_run_state()
        if (reference.session_id, reference.case_id) != (state.session_id, state.case_ref.case_id):
            raise RecordsError("EventRef does not match the current Run")
        event = next((item for item in self._session_events() if item["seq"] == reference.event_seq), None)
        actual = self._event_ref(event) if event is not None else None
        if actual != reference:
            raise RecordsError("EventRef does not match a committed Event")

    def _write_event_refs(self, round_id: int, refs: dict[int, dict]) -> None:
        values = [refs[seq] for seq in sorted(refs)]
        data = "".join(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n"
                       for value in values).encode()
        _atomic_write(self.round_dir(round_id) / "event_refs.jsonl", data, self.session_root)

    def _round_meta(self, round_id: int) -> dict:
        meta = _read_json(self.round_dir(round_id) / "round.json", self.session_root)
        required = {"schema_version", "run_id", "session_id", "case_id", "round_id", "event_cursor"}
        optional = {"event_end_cursor"}
        if (not isinstance(meta, dict) or not required <= set(meta) or set(meta) - required - optional
                or type(meta["schema_version"]) is not int or meta["schema_version"] != 1
                or type(meta["round_id"]) is not int or meta["round_id"] != round_id
                or type(meta["event_cursor"]) is not int or meta["event_cursor"] < 0):
            raise RecordsError("Round recovery metadata is invalid")
        if ("event_end_cursor" in meta
                and (type(meta["event_end_cursor"]) is not int
                     or meta["event_end_cursor"] < meta["event_cursor"])):
            raise RecordsError("Round recovery Event range is invalid")
        return meta

    def _validate_memory_update(self, update: dict, state: RunState) -> dict:
        keys = {"round_id", "updated_summary", "round_entry", "source_refs"}
        if not isinstance(update, dict) or set(update) != keys or type(update["round_id"]) is not int:
            raise RecordsError("Curator update has an invalid schema")
        if update["round_id"] != state.round:
            raise RecordsError("Curator update does not match the active Round")
        for key in ("updated_summary", "round_entry"):
            _memory_text(update[key])
        refs = update["source_refs"]
        if not isinstance(refs, list) or not refs or any(not isinstance(ref, str) for ref in refs):
            raise RecordsError("Curator source_refs must be a nonempty list of strings")
        for ref in refs:
            event_match = _EVENT_ID.fullmatch(ref)
            if event_match:
                if event_match.group(1) != state.session_id:
                    raise RecordsError("Curator Event source belongs to a different Session")
                event = next((event for event in self._session_events()
                              if event["seq"] == int(event_match.group(2))), None)
                if event is None:
                    raise RecordsError("Curator source does not point to a real Event")
                continue
            path = PurePosixPath(ref)
            if path.is_absolute() or ".." in path.parts or not path.parts:
                raise RecordsError("Curator record source must be a safe relative path")
            candidates = (self.root / Path(*path.parts), self.session_root / Path(*path.parts))
            source = next((candidate for candidate in candidates if candidate.is_file()), None)
            if source is None:
                raise RecordsError("Curator source does not point to an in-Run record")
            try:
                _assert_safe_path(source, self.session_root)
                source.resolve(strict=True).relative_to(self.session_root.resolve(strict=True))
            except (OSError, RuntimeError, ValueError) as error:
                raise RecordsError("Curator source does not point to an in-Run record") from error
            if source.is_symlink() or not source.is_file():
                raise RecordsError("Curator source does not point to a regular Run record")
        return {"round_id": state.round, "updated_summary": update["updated_summary"],
                "round_entry": update["round_entry"], "source_refs": list(dict.fromkeys(refs))}

    def _write_unique(self, path: Path, value: dict) -> dict:
        data = _json_bytes(value)
        _assert_safe_path(path, self.session_root)
        if path.exists():
            existing = _read_json(path, self.session_root)
            if existing != value:
                raise RecordsError(f"{path.name} already exists with different contents")
            return existing
        _atomic_write(path, data, self.session_root)
        return value

    def _idempotent_value(self, path: Path, value: dict):
        _assert_safe_path(path, self.session_root)
        if path.exists():
            existing = _read_json(path, self.session_root)
            if existing != value:
                raise RecordsError(f"{path.name} already exists with different contents")
            return existing
        return None

    def _empty_memory(self) -> str:
        return ("# PTOmni Case Memory\n\n" + _SUMMARY_START + "\nNo rounds recorded.\n" + _SUMMARY_END
                + "\n\n## Round history\n")

    def _memory_has_round(self, round_id: int) -> bool:
        if not self.memory_path.exists():
            return False
        _assert_safe_path(self.memory_path, self.session_root)
        text = self.memory_path.read_text(encoding="utf-8")
        update_path = self.round_dir(round_id) / "curator" / "update.json"
        if not update_path.exists():
            return False
        try:
            update = self._validate_memory_update(_read_json(update_path, self.session_root), self.read_run_state())
            return self._updated_memory(text, update) == text
        except (RecordsError, OSError, UnicodeError):
            return False

    def _require_passing_evaluate(self, candidate: CandidateRef) -> None:
        for event in self._session_events():
            reference = self._event_ref(event)
            if reference is not None and reference.passing_evaluate:
                try:
                    reference.require_candidate(candidate)
                except ContractError:
                    continue
                return
        raise RecordsError("Candidate has no passing Evaluate Event")

    def _updated_memory(self, memory: str, update: dict) -> str:
        updates = {}
        for path in sorted(self.root.glob("rounds/round_*/curator/update.json")):
            value = _read_json(path, self.session_root)
            if isinstance(value, dict) and type(value.get("round_id")) is int:
                updates[value["round_id"]] = value
        updates[update["round_id"]] = update

        latest = updates[max(updates)]
        rendered = ["# PTOmni Case Memory", "", _SUMMARY_START,
                    _memory_text(latest["updated_summary"]), _SUMMARY_END,
                    "", "## Round history", ""]
        for round_id in sorted(updates):
            value = updates[round_id]
            marker = f"<!-- round:{round_id:03d}:start -->"
            end_marker = f"<!-- round:{round_id:03d}:end -->"
            rendered.extend([
                marker,
                f"### Round {round_id:03d}",
                _memory_text(value["round_entry"]),
                "",
                "Sources:",
                *[f"- `{ref}`" for ref in value["source_refs"]],
                end_marker,
                "",
            ])
        return "\n".join(rendered)
