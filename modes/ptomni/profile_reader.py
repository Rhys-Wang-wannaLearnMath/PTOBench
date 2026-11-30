"""Read-only, Event-bound excerpts from protected Profile artifacts."""
from __future__ import annotations

import base64
import fnmatch
import hashlib
import hmac
import json
import re
import secrets
from pathlib import Path, PurePosixPath
from typing import Any

from .contracts import EventRef
from .pto_analyzer.profile import ProfileArchive, ProfileRef, ProfileRefError


class ProfileReadError(ValueError):
    """A Profile read is invalid, unauthorized, or cannot be bound safely."""


PROFILE_READ_SPEC = {
    "name": "ptomni_profile_read",
    "description": "Read a bounded, read-only excerpt from one Host-authorized Profile Event artifact.",
    "parameters": {
        "type": "object",
        "properties": {
            "event_seq": {"type": "integer", "minimum": 1},
            "selector": {"type": "string"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 4096},
            "cursor": {"type": ["string", "null"]},
        },
        "required": ["event_seq", "selector"],
        "additionalProperties": False,
    },
}


_CURSOR_SECRET = secrets.token_bytes(32)
_SELECTOR = re.compile(r"[A-Za-z0-9_.*?\[\]-]+\Z")


class ProfileReader:
    def __init__(self, session_root: str | Path, *, allowed_events: list[EventRef | dict[str, Any]] | None = None,
                 audit_path: str | Path | None = None):
        try:
            self.session_root = Path(session_root).resolve(strict=True)
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            raise ProfileReadError("Session root is unavailable") from error
        self.allowed_events = None
        if allowed_events is not None:
            refs = [EventRef.from_dict(ref.to_dict() if isinstance(ref, EventRef) else ref)
                    for ref in allowed_events]
            self.allowed_events = {ref.event_seq: ref for ref in refs}
            if len(self.allowed_events) != len(refs):
                raise ProfileReadError("authorized Profile Event set contains duplicates")
        self.audit_path = Path(audit_path) if audit_path is not None else (
            self.session_root / "method/ptomni/profile_reads.jsonl")
        if not self.audit_path.is_absolute():
            self.audit_path = self.session_root / self.audit_path
        try:
            self.audit_path.absolute().relative_to(self.session_root / "method/ptomni")
        except ValueError as error:
            raise ProfileReadError("Profile read audit must stay inside method/ptomni") from error

    def read(self, event: EventRef | dict[str, Any], selector: str, *,
             limit: int = 2400, cursor: str | None = None) -> dict[str, Any]:
        ref = EventRef.from_dict(event.to_dict() if isinstance(event, EventRef) else event)
        self._validate_selector(selector)
        if type(limit) is not int or not 1 <= limit <= 4096:
            raise ProfileReadError("Profile read limit must be between 1 and 4096 characters")
        if self.allowed_events is not None and self.allowed_events.get(ref.event_seq) != ref:
            raise ProfileReadError("Profile Event is not authorized for this reader")
        profile = self._profile_ref(ref)
        archive = ProfileArchive(profile)
        identity = archive.identity
        matches = archive.artifact_paths(selector)
        if not matches:
            result = {"profile": identity, "selector": selector, "status": "no_match",
                      "source_ref": None, "sha256": None, "content": None,
                      "start": 0, "end": 0, "next_cursor": None}
            self._audit(result)
            return result

        index, offset = self._decode_cursor(cursor, identity["event_id"], selector) if cursor else (0, 0)
        if index >= len(matches):
            raise ProfileReadError("Profile cursor is past the selected artifact set")
        path = matches[index]
        artifact = archive.read(path)
        content = None
        start, end = 0, 0
        status = artifact.status
        if artifact.status in {"present", "empty"}:
            try:
                text = artifact.data.decode("utf-8")
            except UnicodeDecodeError:
                status = "binary"
            else:
                if offset > len(text):
                    raise ProfileReadError("Profile cursor offset is outside the selected artifact")
                start = offset
                end = min(len(text), start + limit)
                content = text[start:end]
        next_cursor = None
        if status == "present" and end < len(text):
            next_cursor = self._encode_cursor(identity["event_id"], selector, index, end)
        elif index + 1 < len(matches):
            next_cursor = self._encode_cursor(identity["event_id"], selector, index + 1, 0)
        result = {
            "profile": identity, "selector": selector, "status": status,
            "source_ref": artifact.path, "sha256": artifact.sha256,
            "content": content, "start": start, "end": end,
            "next_cursor": next_cursor,
        }
        self._audit(result)
        return result

    def _profile_ref(self, ref: EventRef) -> ProfileRef:
        if ref.action != "profile" or ref.mode != "combined" or ref.state != "completed" or not ref.integrity_passed:
            raise ProfileReadError("Profile read requires a completed intact combined Profile Event")
        try:
            session = json.loads((self.session_root / "session.json").read_text(encoding="utf-8"))
            if (session.get("session_id"), session.get("case_id")) != (ref.session_id, ref.case_id):
                raise ProfileReadError("Profile Event does not match the current Session and Case")
            event = None
            with (self.session_root / "events.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        row = json.loads(line)
                        if row.get("seq") == ref.event_seq:
                            if event is not None:
                                raise ProfileReadError("Profile Event identity is ambiguous")
                            event = row
            if event is None:
                raise ProfileReadError("Profile Event is not committed")
            actual = EventRef.from_dict({
                "session_id": event.get("run_id", session["session_id"]),
                "case_id": event.get("case_id", session["case_id"]),
                "event_seq": event.get("seq"), "action": event.get("action"),
                "state": event.get("state"), "integrity_passed": event.get("integrity_passed"),
                "correctness_status": event.get("correctness_status"), "workspace_id": event.get("workspace"),
                "candidate_sha256": event.get("content_sha256"), "mode": event.get("mode"),
            })
            if actual != ref:
                raise ProfileReadError("Profile Event reference does not match the committed Event")
            profile = ProfileRef.from_event(self.session_root, ref.event_seq)
            if profile.candidate_sha256 != ref.candidate_sha256:
                raise ProfileReadError("Profile Event Candidate digest does not match the archive")
            return profile
        except ProfileReadError:
            raise
        except (OSError, UnicodeError, json.JSONDecodeError, KeyError, StopIteration,
                ProfileRefError, ValueError) as error:
            raise ProfileReadError("Profile Event could not be validated") from error

    @staticmethod
    def _validate_selector(selector: str) -> None:
        if (not isinstance(selector, str) or not selector or not _SELECTOR.fullmatch(selector)
                or selector in {".", ".."} or ".." in selector):
            raise ProfileReadError("Profile artifact selector is unsafe")
        path = PurePosixPath(selector)
        if path.is_absolute() or len(path.parts) != 1:
            raise ProfileReadError("Profile artifact selector must be a basename or basename pattern")

    @staticmethod
    def _encode_cursor(event_id: str, selector: str, index: int, offset: int) -> str:
        payload = json.dumps({"version": 1, "event_id": event_id, "selector": selector,
                              "index": index, "offset": offset}, sort_keys=True,
                             separators=(",", ":")).encode()
        body = base64.urlsafe_b64encode(payload).decode().rstrip("=")
        signature = hmac.new(_CURSOR_SECRET, body.encode(), hashlib.sha256).digest()
        return body + "." + base64.urlsafe_b64encode(signature).decode().rstrip("=")

    @staticmethod
    def _decode_cursor(cursor: str, event_id: str, selector: str) -> tuple[int, int]:
        if not isinstance(cursor, str) or len(cursor) > 2048 or cursor.count(".") != 1:
            raise ProfileReadError("Profile cursor is invalid")
        body, signature = cursor.split(".")
        try:
            raw = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))
            supplied = base64.urlsafe_b64decode(signature + "=" * (-len(signature) % 4))
            expected = hmac.new(_CURSOR_SECRET, body.encode(), hashlib.sha256).digest()
            if not hmac.compare_digest(supplied, expected):
                raise ValueError("signature mismatch")
            value = json.loads(raw)
        except (ValueError, UnicodeError, json.JSONDecodeError) as error:
            raise ProfileReadError("Profile cursor is invalid") from error
        if (not isinstance(value, dict) or set(value) != {"version", "event_id", "selector", "index", "offset"}
                or value["version"] != 1 or value["event_id"] != event_id or value["selector"] != selector
                or type(value["index"]) is not int or value["index"] < 0
                or type(value["offset"]) is not int or value["offset"] < 0):
            raise ProfileReadError("Profile cursor does not match this Event and selector")
        return value["index"], value["offset"]

    def _audit(self, result: dict) -> None:
        if self.audit_path.is_symlink():
            raise ProfileReadError("Profile read audit cannot be a symbolic link")
        for parent in self.audit_path.parents:
            if parent.exists() and parent.is_symlink():
                raise ProfileReadError("Profile read audit path cannot contain a symbolic link")
        row = {
            "event_id": result["profile"]["event_id"],
            "candidate_sha256": result["profile"]["candidate_sha256"],
            "selector": result["selector"], "source_ref": result["source_ref"],
            "sha256": result["sha256"], "status": result["status"],
            "start": result["start"], "end": result["end"],
        }
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")


class ProfileReaderToolAdapter:
    """Expose ProfileReader through the same bounded tool transport as Analyzer."""

    def __init__(self, session_root: str | Path,
                 allowed_events: list[EventRef | dict[str, Any]], *,
                 audit_path: str | Path | None = None):
        self.reader = ProfileReader(session_root, allowed_events=allowed_events, audit_path=audit_path)
        self._allowed = {
            EventRef.from_dict(event.to_dict() if isinstance(event, EventRef) else event).event_seq
            for event in allowed_events
        }

    def specifications(self) -> list[dict[str, Any]]:
        return [json.loads(json.dumps(PROFILE_READ_SPEC, ensure_ascii=False))]

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        if name != PROFILE_READ_SPEC["name"]:
            raise PermissionError(f"tool is outside this role's scope: {name}")
        if not isinstance(arguments, dict):
            raise ProfileReadError("Profile read arguments must be an object")
        allowed = {"event_seq", "selector", "limit", "cursor"}
        if set(arguments) - allowed or "event_seq" not in arguments or "selector" not in arguments:
            raise ProfileReadError("Profile read arguments are invalid")
        event_seq = arguments["event_seq"]
        if type(event_seq) is not int or event_seq not in self._allowed:
            raise PermissionError("Profile Event is not authorized for this reader")
        return self.reader.read(
            self.reader.allowed_events[event_seq],
            arguments["selector"], limit=arguments.get("limit", 2400),
            cursor=arguments.get("cursor"),
        )


class TunerProfileReaderToolAdapter(ProfileReaderToolAdapter):
    """Also expose completed Profiles later created in this Tuner's own workspace."""

    def __init__(self, session_root: str | Path, allowed_events: list[EventRef | dict[str, Any]],
                 workspace_id: str):
        super().__init__(session_root, allowed_events)
        self.workspace_id = workspace_id
        session = json.loads((self.reader.session_root / "session.json").read_text(encoding="utf-8"))
        self.session_id = session["session_id"]
        self.case_id = session["case_id"]

    def _refresh(self) -> None:
        path = self.reader.session_root / "events.jsonl"
        if path.is_symlink() or not path.is_file():
            return
        try:
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ProfileReadError("Profile Event ledger is unavailable") from error
        for row in rows:
            if (not isinstance(row, dict) or row.get("action") != "profile"
                    or row.get("mode") != "combined" or row.get("state") != "completed"
                    or row.get("integrity_passed") is not True
                    or row.get("workspace") != self.workspace_id
                    or type(row.get("seq")) is not int or row["seq"] in self._allowed):
                continue
            try:
                ref = EventRef.from_dict({
                    "session_id": row.get("run_id", self.session_id),
                    "case_id": row.get("case_id", self.case_id),
                    "event_seq": row["seq"], "action": "profile", "state": row["state"],
                    "integrity_passed": row["integrity_passed"],
                    "correctness_status": row.get("correctness_status", "not_run"),
                    "workspace_id": row["workspace"], "candidate_sha256": row.get("content_sha256"),
                    "mode": row["mode"],
                })
            except (KeyError, TypeError, ValueError):
                continue
            self._allowed.add(ref.event_seq)
            self.reader.allowed_events[ref.event_seq] = ref

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        self._refresh()
        return super().call(name, arguments)
