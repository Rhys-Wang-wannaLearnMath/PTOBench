"""Host-authorized PTOAnalyzer binding for one explicit Profile Event."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .contracts import EventRef, TUNERS
from .tools import AnalyzerToolAdapter, open_tool_session, static_tool_specs, tool_names_by_role, verify_source_identity
from .pto_analyzer import ProfileRef


class AnalyzerAdapter:
    def __init__(self, session_root: str | Path, role: str | None = None,
                 profile_event: EventRef | dict[str, Any] | None = None,
                 candidate_sha256: str | None = None):
        self.session_root = Path(session_root).resolve(strict=True)
        verify_source_identity()
        self.role = role
        self.profile_event = EventRef.from_dict(profile_event.to_dict() if isinstance(profile_event, EventRef)
                                                else profile_event) if profile_event is not None else None
        self.candidate_sha256 = candidate_sha256
        self._adapter = None
        if role is not None:
            if role not in TUNERS:
                raise ValueError("Analyzer is available only to Tuner roles")
            if self.profile_event is None:
                raise ValueError("Analyzer requires an explicit Profile Event")
            if self.profile_event.action != "profile" or self.profile_event.mode != "combined":
                raise ValueError("Analyzer requires a combined Profile Event")
            if candidate_sha256 is not None and self.profile_event.candidate_sha256 != candidate_sha256:
                raise ValueError("Profile Event Candidate digest does not match the requested Candidate")
            actual = ProfileRef.from_event(self.session_root, self.profile_event.event_seq)
            if actual.candidate_sha256 != self.profile_event.candidate_sha256:
                raise ValueError("Profile Event Candidate digest does not match the committed Event")
            session_meta = json.loads((self.session_root / "session.json").read_text(encoding="utf-8"))
            rows = [json.loads(line) for line in (self.session_root / "events.jsonl").read_text(encoding="utf-8").splitlines()
                    if line.strip()]
            event = next(item for item in rows if item.get("seq") == self.profile_event.event_seq)
            committed = EventRef.from_dict({
                "session_id": event.get("run_id", session_meta["session_id"]),
                "case_id": event.get("case_id", session_meta["case_id"]),
                "event_seq": event.get("seq"), "action": event.get("action"),
                "state": event.get("state"), "integrity_passed": event.get("integrity_passed"),
                "correctness_status": event.get("correctness_status"), "workspace_id": event.get("workspace"),
                "candidate_sha256": event.get("content_sha256"), "mode": event.get("mode"),
            })
            if committed != self.profile_event:
                raise ValueError("Profile Event reference does not match the committed Event")
            tool_session = open_tool_session(self.session_root, self.profile_event.event_seq, role)
            self._adapter = AnalyzerToolAdapter(tool_session)

    @property
    def tool_session(self):
        return self._adapter.tool_session if self._adapter is not None else None

    @classmethod
    def open(cls, session_root: str | Path, role: str,
             profile_event: EventRef | dict[str, Any], *, candidate_sha256: str | None = None):
        return cls(session_root, role, profile_event, candidate_sha256)

    def specifications(self) -> list[dict[str, Any]]:
        if self._adapter is not None:
            return self._adapter.specifications()
        value = json.loads((Path(__file__).with_name("analyzer_manifest.json")).read_text(encoding="utf-8"))
        return copy.deepcopy(value["specifications"])

    def validate_registered(self, names: list[str], active_names: list[str]) -> bool:
        expected = set(spec["name"] for spec in self.specifications())
        if set(names) != expected:
            missing = sorted(expected - set(names))
            raise ValueError(f"registered Analyzer tools are incomplete: missing={missing}")
        if set(active_names) != expected:
            inactive = sorted(expected - set(active_names))
            raise ValueError(f"registered Analyzer tools are inactive: inactive={inactive}")
        return True

    def call(self, name: str, arguments: dict[str, Any] | None = None, *, tool_call_id: str | None = None) -> dict:
        if self._adapter is None:
            raise ValueError("Analyzer is not bound to a Profile Event")
        if name not in {spec["name"] for spec in self.specifications()}:
            raise PermissionError(f"tool is outside this role's scope: {name}")
        if arguments is None:
            arguments = {}
        result = self._adapter.call(name, arguments)
        value = copy.deepcopy(result)
        value.setdefault("profile", self._adapter.tool_session.profile)
        if tool_call_id is not None:
            if not isinstance(tool_call_id, str) or not tool_call_id:
                raise ValueError("tool_call_id must be a nonempty string")
            value["tool_call_id"] = tool_call_id
        return value


def analyzer_manifest() -> dict[str, Any]:
    return json.loads((Path(__file__).with_name("analyzer_manifest.json")).read_text(encoding="utf-8"))
