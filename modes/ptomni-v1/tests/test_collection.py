import importlib
import hashlib
import json
from pathlib import Path

import pytest


def _request(tmp_path):
    root = tmp_path / "session"
    workspace = root / "workspaces/worker_000"
    (workspace / "candidate").mkdir(parents=True)
    (workspace / "candidate/kernel.py").write_text("pass\n")
    (workspace / ".benchmark_context").mkdir()
    (workspace / ".benchmark_context/README.md").write_text("fixture\n")
    (root / "session.json").write_text(json.dumps({
        "session_id": "collection-session", "case_id": "collection.case",
        "session_root": str(root),
    }))
    (root / "events.jsonl").write_text("")
    return {
        "experiment": {"mode": "ptomni", "case": "collection.case",
                       "optimizer": {"id": "fake-agent", "backend": "pi", "profile": "default"}},
        "context": {"session_root": str(root), "session_id": "collection-session",
                     "workspace": str(workspace),
                     "case": {"case_id": "collection.case", "module": "kernel.py", "entry": "entry"},
                     "budget": {"max_hardware_actions": 4, "finish_actions": 1}},
        "started": "2026-11-24T00:00:00Z", "close_reason": "optimizer_exit",
    }


def _freeze_wiki(source, session_root, workspace):
    import hashlib

    snapshot = Path(session_root) / "method/resources/pypto_wiki"
    visible = Path(workspace) / ".mode_resources/pypto_wiki"
    for target in (snapshot, visible):
        target.mkdir(parents=True)
        (target / "INDEX.md").write_text("# Fixture Wiki\n")
    digest = hashlib.sha256(b"# Fixture Wiki\n").hexdigest()
    return {
        "schema_version": 1, "content_sha256": "w" * 64,
        "snapshot_path": str(snapshot), "visible_path": str(visible),
        "directories": [""],
        "files": [{"path": "INDEX.md", "source_sha256": digest,
                   "snapshot_sha256": digest, "visible_sha256": digest,
                   "source_path": "pto_wiki/pypto_wiki/INDEX.md",
                   "snapshot_path": "method/resources/pypto_wiki/INDEX.md",
                   "visible_path": ".mode_resources/pypto_wiki/INDEX.md"}],
    }


def _persist_records(root, records):
    for relative, value in records.items():
        path = Path(root) / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")


def test_prepare_declares_recoverable_run_and_analyzer_records(tmp_path, monkeypatch):
    runner = importlib.import_module("modes.ptomni-v1.runner")

    request = _request(tmp_path)
    root = Path(request["context"]["session_root"])
    monkeypatch.setattr(runner, "freeze_wiki", _freeze_wiki)
    result = runner.prepare({**request, "preflight": {"profile": {"backend": "pi", "sha256": "p" * 64},
                                                         "backend": {}}})
    _persist_records(root, result["records"])

    assert "method/ptomni/initial_run_state.json" in result["records"]
    assert "method/ptomni/config.json" in result["records"]
    assert "method/ptomni/analyzer_manifest.json" in result["records"]
    state = result["records"]["method/ptomni/initial_run_state.json"]
    assert state["round_status"] == "idle"
    assert state["current_candidate"]["workspace_id"] == "worker_000"


def test_run_initializes_host_and_collect_archives_round_records(tmp_path, monkeypatch):
    runner = importlib.import_module("modes.ptomni-v1.runner")

    request = _request(tmp_path)
    root = Path(request["context"]["session_root"])
    monkeypatch.setattr(runner, "freeze_wiki", _freeze_wiki)
    prepared = runner.prepare({**request, "preflight": {"profile": {"backend": "pi", "sha256": "p" * 64},
                                                         "backend": {}}})
    _persist_records(root, prepared["records"])
    monkeypatch.setattr(runner, "RoleSession", lambda *args, **kwargs: object())
    calls = []

    class FakeHost:
        def __init__(self, records, roles):
            self.records = records

        def run_round(self):
            calls.append("round")
            state = self.records.read_run_state()
            self.records.start_round()
            return {"status": "closed", "stop_status": "stop", "round": state.round}

    monkeypatch.setattr(runner, "Host", FakeHost)
    result = runner.run({**request, "preflight": {"profile": {"backend": "pi", "sha256": "p" * 64},
                                                     "backend": {}}})
    assert calls == ["round"]
    assert result["status"] == "closed"

    (root / "method/ptomni/rounds/round_000/marker.json").write_text("{}\n")
    collected = runner.collect(request)
    assert collected["recording"]["status"] == "recorded"
    assert "method/ptomni/rounds/round_000/marker.json" not in collected["records"]
    assert collected["archives"]["ptomni_rounds"] == "method/ptomni/rounds"
    assert not (root / "method/ptomni/rounds/round_000").stat().st_mode & 0o222


def test_repeated_collect_recomputes_verification_and_preserves_source_change(tmp_path, monkeypatch):
    runner = importlib.import_module("modes.ptomni-v1.runner")

    request = _request(tmp_path)
    root = Path(request["context"]["session_root"])
    monkeypatch.setattr(runner, "freeze_wiki", _freeze_wiki)
    prepared = runner.prepare({**request, "preflight": {"profile": {"backend": "pi", "sha256": "p" * 64},
                                                         "backend": {}}})
    _persist_records(root, prepared["records"])

    first = runner.collect(request)
    _persist_records(root, first["records"])
    snapshot_index = root / "method/resources/pypto_wiki/INDEX.md"
    snapshot_index.chmod(0o640)
    snapshot_index.write_text("# Modified after prepare\n", encoding="utf-8")
    assert snapshot_index.read_text(encoding="utf-8") == "# Modified after prepare\n"
    assert runner.verify_wiki(json.loads((root / "method/ptomni/wiki_manifest.json").read_text()))["unchanged"] is False
    monkeypatch.setattr(runner, "_mode_source_changes", lambda _: ["host.py"])

    second = runner.collect(request)

    collection = second["records"]["method/ptomni/collection.json"]
    assert collection["wiki_verification"]["unchanged"] is False
    assert collection["mode_source_changes"] == ["host.py"]
    assert second["records"]["method/ptomni/wiki_verification.json"]["unchanged"] is False


def test_run_stops_before_host_when_prepared_mode_source_changes(tmp_path, monkeypatch):
    runner = importlib.import_module("modes.ptomni-v1.runner")

    request = _request(tmp_path)
    root = Path(request["context"]["session_root"])
    monkeypatch.setattr(runner, "freeze_wiki", _freeze_wiki)
    prepared = runner.prepare({**request, "preflight": {"profile": {"backend": "pi", "sha256": "p" * 64},
                                                         "backend": {}}})
    _persist_records(root, prepared["records"])
    monkeypatch.setattr(runner, "_mode_source_changes", lambda _: ["host.py"])

    result = runner.run({**request, "preflight": {"profile": {"backend": "pi", "sha256": "p" * 64}},
                         "context": {**request["context"], "budget": {"max_hardware_actions": 4}}},
                        role_session_factory=lambda *_: pytest.fail("changed Mode must not start Host"))

    assert result == {"schema_version": 1, "status": "incomplete", "reason": "mode_source_changed",
                      "changed_sources": ["host.py"]}


def test_collect_fails_closed_on_symlinked_archive_without_touching_target(tmp_path, monkeypatch):
    runner = importlib.import_module("modes.ptomni-v1.runner")
    _m_55432 = importlib.import_module("modes.ptomni-v1.wiki_reader")
    WikiError = _m_55432.WikiError

    request = _request(tmp_path)
    root = Path(request["context"]["session_root"])
    monkeypatch.setattr(runner, "freeze_wiki", _freeze_wiki)
    prepared = runner.prepare({**request, "preflight": {"profile": {"backend": "pi", "sha256": "p" * 64},
                                                         "backend": {}}})
    _persist_records(root, prepared["records"])
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "sentinel.txt"
    sentinel.write_text("preserve\n", encoding="utf-8")
    before = hashlib.sha256(sentinel.read_bytes()).hexdigest()
    (root / "agent").mkdir()
    (root / "agent/native").symlink_to(outside, target_is_directory=True)
    protected = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in (root / "session.json", root / "events.jsonl")}

    with pytest.raises(WikiError):
        runner.collect(request)

    assert hashlib.sha256(sentinel.read_bytes()).hexdigest() == before
    assert {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected} == protected


@pytest.mark.parametrize(("close_reason", "round_status", "expected"), [
    ("user_interrupt", "idle", "interrupted"),
    ("budget_exhausted", "closed", "recorded"),
    ("launcher_infrastructure_failure", "executing", "recorded"),
    ("optimizer_exit", "curating", "incomplete_curator"),
])
def test_collect_preserves_stop_and_recovery_status(tmp_path, monkeypatch, close_reason, round_status, expected):
    runner = importlib.import_module("modes.ptomni-v1.runner")

    request = _request(tmp_path)
    request["close_reason"] = close_reason
    root = Path(request["context"]["session_root"])
    monkeypatch.setattr(runner, "freeze_wiki", _freeze_wiki)
    prepared = runner.prepare({**request, "preflight": {"profile": {"backend": "pi", "sha256": "p" * 64},
                                                         "backend": {}}})
    _persist_records(root, prepared["records"])
    (root / "method/ptomni/run_state.json").write_text(json.dumps({"round_status": round_status}),
                                                       encoding="utf-8")

    collected = runner.collect(request)

    assert collected["records"]["method/ptomni/collection.json"]["status"] == expected
    assert collected["recording"]["run_status"] == round_status
    assert collected["recording"]["close_reason"] == close_reason


def test_readonly_archive_replaces_agent_owned_files_atomically(tmp_path, monkeypatch):
    import stat
    runner = importlib.import_module("modes.ptomni-v1.runner")

    native_dir = tmp_path / "native"
    native_dir.mkdir()
    agent_file = native_dir / "session.jsonl"
    agent_file.write_text('{"type":"session"}\n', encoding="utf-8")
    before_ino = agent_file.stat().st_ino
    real_chmod = Path.chmod

    def deny_agent_chmod(self, mode, *args, **kwargs):
        if self == agent_file:
            raise PermissionError(1, "Operation not permitted", str(self))
        return real_chmod(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "chmod", deny_agent_chmod)
    runner._readonly_archive(native_dir)

    assert agent_file.read_text(encoding="utf-8") == '{"type":"session"}\n'
    assert agent_file.stat().st_ino != before_ino
    assert stat.S_IMODE(agent_file.stat().st_mode) == 0o440
