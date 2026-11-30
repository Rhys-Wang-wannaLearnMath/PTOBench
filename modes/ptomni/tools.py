"""PTOmni's thin adapter to the existing Analyzer and Basic transport."""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any

from .pto_analyzer import ProfileRef, open_toolset
from .wiki_reader import WikiReader


MANIFEST = Path(__file__).with_name("analyzer_manifest.json")

WIKI_SEARCH_SPEC = {
    "name": "wiki_search",
    "description": "Search the frozen, read-only PTO Wiki and return bounded excerpts with source provenance.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "context": {"type": ["object", "null"]},
            "limit": {"type": "integer", "minimum": 1, "maximum": 10},
            "max_chars": {"type": "integer", "minimum": 1, "maximum": 12000},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}


class WikiToolAdapter:
    """Expose the Host-authorized frozen Wiki through the Pi tool transport."""

    def __init__(self, reader: WikiReader):
        if not isinstance(reader, WikiReader):
            raise TypeError("Wiki tool requires a WikiReader")
        self.reader = reader

    def specifications(self) -> list[dict[str, Any]]:
        return [json.loads(json.dumps(WIKI_SEARCH_SPEC, ensure_ascii=False))]

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name != WIKI_SEARCH_SPEC["name"]:
            raise PermissionError(f"tool is outside this role's scope: {name}")
        if not isinstance(arguments, dict):
            raise ValueError("wiki_search arguments must be an object")
        return self.reader.search(
            arguments.get("query"), arguments.get("context"),
            limit=arguments.get("limit", 3), max_chars=arguments.get("max_chars", 2400),
        )


def tool_names_by_role() -> dict[str, tuple[str, ...]]:
    value = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {role: tuple(names) for role, names in value["roles"].items()}


def verify_source_identity() -> None:
    value = json.loads(MANIFEST.read_text(encoding="utf-8"))
    source_root = Path(__file__).with_name("pto_analyzer")
    for relative, identity in value["files"].items():
        rel = PurePosixPath(relative)
        path = source_root / Path(*rel.parts)
        if (rel.is_absolute() or not rel.parts or any(part in ("", ".", "..") for part in rel.parts)
                or path.is_symlink() or not path.is_file()
                or not path.resolve(strict=True).is_relative_to(source_root.resolve(strict=True))):
            raise ValueError("PTOAnalyzer source identity is unavailable")
        if hashlib.sha256(path.read_bytes()).hexdigest() != identity.get("source_sha256"):
            raise ValueError(f"PTOAnalyzer source identity changed: {relative}")


def static_tool_specs(role: str) -> list[dict[str, Any]]:
    """Return Profile-independent Pi specs for one statically declared role."""
    roles = tool_names_by_role()
    if role not in roles:
        raise ValueError(f"unsupported Analyzer role: {role}")
    value = json.loads(MANIFEST.read_text(encoding="utf-8"))
    by_name = {spec["name"]: spec for spec in value["specifications"]}
    specs = []
    for name in roles[role]:
        spec = json.loads(json.dumps(by_name[name], ensure_ascii=False))
        spec["parameters"]["properties"].pop("profile", None)
        specs.append(spec)
    return specs


def open_tool_session(session_root: str | Path, event_seq: int, tuner: str):
    """Open the Analyzer against one explicit Profile Event."""
    if type(event_seq) is not int or event_seq < 1:
        raise ValueError("Analyzer Profile Event sequence must be a positive integer")
    ref = ProfileRef.from_event(session_root, event_seq)
    return open_toolset(tuner, ref)


class AnalyzerToolAdapter:
    """Expose one bound Analyzer ToolSession through the Pi-compatible shape."""

    def __init__(self, tool_session: Any):
        self.tool_session = tool_session
        expected = set(tool_names_by_role().get(tool_session.tuner, ()))
        actual = {spec["name"] for spec in tool_session.tool_specs}
        if not expected or actual != expected:
            raise ValueError("Analyzer ToolSession does not match its declared role scope")
        self._specifications = static_tool_specs(tool_session.tuner)
        runtime = {spec["name"]: spec for spec in tool_session.tool_specs}
        for spec in self._specifications:
            source = runtime[spec["name"]]
            if (source["description"] != spec["description"]
                    or source["input_schema"] != spec["parameters"]):
                raise ValueError("Analyzer ToolSession does not match the frozen tool specs")

    def specifications(self) -> list[dict[str, Any]]:
        return json.loads(json.dumps(self._specifications, ensure_ascii=False))

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self.tool_session.call(name, arguments)


class RefreshingAnalyzerToolAdapter(AnalyzerToolAdapter):
    """Refresh a Tuner's Analyzer when its own workspace produces a Profile."""

    def __init__(self, tool_session: Any, session_root: str | Path, workspace_id: str):
        super().__init__(tool_session)
        self._session_root = Path(session_root).resolve(strict=True)
        self._workspace_id = workspace_id
        self._event_seq = int(tool_session.profile["event_seq"])

    def _refresh(self) -> None:
        events_path = self._session_root / "events.jsonl"
        if events_path.is_symlink() or not events_path.is_file():
            return
        rows = []
        try:
            for line in events_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError("PTOBench Profile Event ledger is unavailable") from error
        candidates = [row for row in rows
                      if isinstance(row, dict) and row.get("action") == "profile"
                      and row.get("mode") == "combined" and row.get("state") == "completed"
                      and row.get("integrity_passed") is True
                      and row.get("workspace") == self._workspace_id
                      and type(row.get("seq")) is int and row["seq"] > self._event_seq]
        if not candidates:
            return
        row = max(candidates, key=lambda item: item["seq"])
        try:
            ref = ProfileRef.from_event(self._session_root, row["seq"])
            self.tool_session = open_toolset(self.tool_session.tuner, ref)
        except Exception as error:
            raise ValueError("Tuner Profile Event could not refresh its Analyzer") from error
        self._event_seq = row["seq"]

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self._refresh()
        return self.tool_session.call(name, arguments)


def tool_server_type():
    """Reuse Basic's already-tested Unix socket protocol implementation."""
    return importlib.import_module("modes.basic_wiki-tool.tools").ToolServer


class CombinedAnalyzerToolAdapter:
    """Combine explicit, same-Profile Analyzer scopes for an Assembler."""

    def __init__(self, tool_sessions: list[Any] | tuple[Any, ...]):
        if not tool_sessions:
            raise ValueError("Assembler Analyzer scope cannot be empty")
        self.adapters = [AnalyzerToolAdapter(session) for session in tool_sessions]
        profiles = [adapter.tool_session.profile for adapter in self.adapters]
        if any(profile != profiles[0] for profile in profiles[1:]):
            raise ValueError("Assembler Analyzer ToolSessions must use the same Profile identity")
        self._routes = {}
        for adapter in self.adapters:
            for spec in adapter.specifications():
                name = spec["name"]
                if name in self._routes:
                    raise ValueError("Assembler Analyzer tool scope contains a duplicate")
                self._routes[name] = adapter

    def specifications(self):
        return [spec for adapter in self.adapters for spec in adapter.specifications()]

    def call(self, name, arguments):
        if name not in self._routes:
            raise PermissionError(f"tool is outside this role's scope: {name}")
        return self._routes[name].call(name, arguments)


def interrupt_unfinished(log_root: str | Path) -> None:
    importlib.import_module("modes.basic_wiki-tool.tools").interrupt_unfinished(log_root)
