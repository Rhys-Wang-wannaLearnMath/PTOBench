import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[3]
MODE = ROOT / "modes/ptomni-v1"


def runner_module():
    assert (MODE / "runner.py").is_file(), "PTOmni method entrypoint is missing"
    return importlib.import_module("modes.ptomni-v1.runner")


@pytest.fixture
def method_request(tmp_path):
    root = tmp_path / "session"
    workspace = root / "workspaces/worker_000"
    (workspace / "candidate").mkdir(parents=True)
    (workspace / ".benchmark_context").mkdir()
    (workspace / "candidate/candidate.py").write_text("pass\n")
    (workspace / ".benchmark_context/README.md").write_text("fixture context\n")
    (root / "session.json").write_text(json.dumps({
        "session_id": "fixture-session", "case_id": "fixture.case", "session_root": str(root),
    }))
    (root / "events.jsonl").write_text("")
    return {
        "experiment": {
            "mode": "ptomni",
            "case": "fixture.case",
            "optimizer": {"id": "fixture-agent", "backend": "pi", "profile": "default"},
        },
        "context": {
            "session_root": str(root),
            "session_id": "fixture-session",
            "workspace": str(workspace),
            "case": {"case_id": "fixture.case", "module": "candidate.py", "entry": "entry"},
            "budget": {"max_hardware_actions": 8, "finish_actions": 1},
        },
        "started": "2026-11-23T00:00:00Z",
        "close_reason": "agent_exited",
    }


def install_fake_preflight(monkeypatch, runner):
    profile = {
        "backend": "pi", "name": "fixture", "sha256": "a" * 64,
        "argv": ["pi", "--print", "{prompt}"], "env": {},
    }
    monkeypatch.setattr(runner, "load_profile", lambda backend, name: {**profile, "name": name})
    monkeypatch.setattr(runner.provider, "configure", lambda value, directory: value)
    monkeypatch.setattr(runner.recording, "prepare_profile", lambda value: value)
    monkeypatch.setattr(runner, "get_adapter", lambda backend: SimpleNamespace(
        preflight=lambda value: SimpleNamespace(version="fixture-pi", to_dict=lambda: {"backend": backend})
    ))


def test_mode_definition_loads_through_generic_launcher(method_request, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "evaluator"))
    from launcher import methods

    method = methods.load_method("ptomni-v1")
    mode = yaml.safe_load((MODE / "mode.yaml").read_text())

    assert mode["id"] == "ptomni-v1"
    assert mode["implemented"] is True
    assert mode["profile_strategy"] == "combined"
    assert method["path"] == str(MODE / "runner.py")


def test_preflight_validates_pi_and_returns_non_secret_profile_metadata(method_request, monkeypatch):
    runner = runner_module()
    install_fake_preflight(monkeypatch, runner)

    ready = runner.preflight(method_request)

    assert ready["schema_version"] == 1
    assert ready["profile"]["backend"] == "pi"
    assert ready["profile"]["sha256"] == "a" * 64
    assert ready["backend"] == {"backend": "pi"}
    assert "api_key" not in json.dumps(ready).lower()


def test_preflight_rejects_non_pi_without_starting_a_backend(method_request, monkeypatch):
    runner = runner_module()
    monkeypatch.setattr(runner, "get_adapter", lambda _: pytest.fail("backend must not start"))
    method_request["experiment"]["optimizer"]["backend"] = "codex"

    with pytest.raises(runner.ConfigError, match="supports only Pi"):
        runner.preflight(method_request)


def test_prepare_collect_and_empty_run_preserve_bench_files(method_request, monkeypatch):
    runner = runner_module()
    install_fake_preflight(monkeypatch, runner)
    method_request["preflight"] = runner.preflight(method_request)
    root = Path(method_request["context"]["session_root"])
    protected = (root / "session.json", root / "events.jsonl")
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected}

    prepared = runner.prepare(method_request)
    for relative, value in prepared["records"].items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")
    class FakeHost:
        def __init__(self, records, _roles):
            self.records = records

        def run_round(self):
            self.records.start_round()
            return {"status": "curating"}

    monkeypatch.setattr(runner, "RoleSession", lambda *args, **kwargs: object())
    monkeypatch.setattr(runner, "Host", FakeHost)
    run_status = runner.run(method_request)
    collected = runner.collect(method_request)

    assert prepared["records"]["method/ptomni/prepared.json"]["session_id"] == "fixture-session"
    assert prepared["archives"] == {"wiki_resources": "method/resources"}
    assert prepared["records"]["method/ptomni/wiki_manifest.json"]["content_sha256"]
    assert run_status["status"] == "curating"
    assert run_status["rounds_completed"] == 1
    assert collected["records"]["method/ptomni/collection.json"]["status"] == "recorded", collected["records"]["method/ptomni/collection.json"]
    assert collected["recording"]["status"] == "recorded"
    assert collected["recording"]["run_status"] == "planning"
    assert collected["archives"]["wiki_resources"] == "method/resources"
    assert collected["archives"]["ptomni_rounds"] == "method/ptomni/rounds"
    assert {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected} == before


@pytest.mark.parametrize("operation", ["preflight", "prepare", "collect"])
def test_metadata_operations_emit_only_protocol_json(method_request, monkeypatch, capsys, operation):
    runner = runner_module()
    install_fake_preflight(monkeypatch, runner)
    method_request["preflight"] = runner.preflight(method_request)
    if operation == "prepare":
        method_request["preflight"] = runner.preflight(method_request)
    request_path = Path(method_request["context"]["session_root"]) / "request.json"
    request_path.write_text(json.dumps(method_request))
    monkeypatch.setattr(sys, "argv", [str(MODE / "runner.py"), operation, str(request_path)])

    assert runner.main() == 0
    output = capsys.readouterr()
    response = json.loads(output.out)
    assert response["schema_version"] == 1
    assert output.err == ""


def test_run_exits_cleanly_without_stdout_or_hardware_actions(method_request, monkeypatch, capsys):
    runner = runner_module()
    install_fake_preflight(monkeypatch, runner)
    method_request["preflight"] = runner.preflight(method_request)
    prepared = runner.prepare(method_request)
    root = Path(method_request["context"]["session_root"])
    for relative, value in prepared["records"].items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")
    class FakeHost:
        def __init__(self, records, _roles):
            self.records = records

        def run_round(self):
            return {"status": "curating"}

    monkeypatch.setattr(runner, "RoleSession", lambda *args, **kwargs: object())
    monkeypatch.setattr(runner, "Host", FakeHost)
    request_path = Path(method_request["context"]["session_root"]) / "request.json"
    request_path.write_text(json.dumps(method_request))
    monkeypatch.setattr(sys, "argv", [str(MODE / "runner.py"), "run", str(request_path)])

    assert runner.main() == 0
    output = capsys.readouterr()
    assert output.out == output.err == ""


def test_invalid_request_error_does_not_echo_credentials(method_request, monkeypatch, capsys):
    runner = runner_module()
    request_path = Path(method_request["context"]["session_root"]) / "request.json"
    request_path.write_text(json.dumps({"experiment": {"optimizer": {
        "backend": "not-supported", "profile": "fixture-secret-value",
    }}}))
    monkeypatch.setattr(sys, "argv", [str(MODE / "runner.py"), "preflight", str(request_path)])

    assert runner.main() != 0
    output = capsys.readouterr()
    response = json.loads(output.out)
    assert response["error_code"] == "invalid_request"
    assert "fixture-secret-value" not in output.out
    assert output.err == ""
