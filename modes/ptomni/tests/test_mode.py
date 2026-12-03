"""Tests for self-contained modes/ptomni core protocol, Wiki freezing, and isolation boundaries."""
from __future__ import annotations

import ast
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
MODE = ROOT / "modes/ptomni"
FORBIDDEN_PREFIXES = ("modes.basic", "modes.cannbot", "modes.ptomni-v1")


def _make_writable(root: Path) -> None:
    if not root.exists():
        return
    for parent, dirs, files in os.walk(root):
        Path(parent).chmod(0o750)
        for name in dirs:
            p = Path(parent) / name
            if not p.is_symlink():
                p.chmod(0o750)
        for name in files:
            p = Path(parent) / name
            if not p.is_symlink():
                p.chmod(0o640)


def test_mode_yaml_loads_through_launcher():
    from launcher.methods import load_method

    method = load_method("ptomni")
    meta = yaml.safe_load((MODE / "mode.yaml").read_text(encoding="utf-8"))
    assert meta["schema_version"] == 2
    assert meta["id"] == "ptomni"
    assert meta["implemented"] is True
    assert meta["entrypoint"] == "runner.py"
    assert meta["profile_strategy"] == "combined"
    assert method["id"] == "ptomni"
    assert method["path"] == str(MODE / "runner.py")


def test_zero_cross_mode_imports_in_ptomni():
    py_files = [
        p for p in MODE.rglob("*.py")
        if "__pycache__" not in p.parts and "tests" not in p.parts
    ]
    assert py_files, "Expected implementation Python files in modes/ptomni"
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(FORBIDDEN_PREFIXES), (
                        f"Forbidden cross-mode import {alias.name} in {path}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(FORBIDDEN_PREFIXES), (
                    f"Forbidden cross-mode import {node.module} in {path}"
                )
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                for prefix in FORBIDDEN_PREFIXES:
                    assert not node.value.startswith(prefix), (
                        f"Forbidden cross-mode dynamic import {node.value} in {path}"
                    )


def test_preflight_accepts_pi_and_rejects_non_pi(monkeypatch):
    runner = importlib.import_module("modes.ptomni.runner")

    monkeypatch.setattr(runner, "get_adapter", lambda _: pytest.fail("must not invoke adapter"))
    with pytest.raises(runner.ConfigError, match="Pi") as exc_info:
        runner.preflight({
            "experiment": {
                "mode": "ptomni",
                "case": "fixture.case",
                "optimizer": {"id": "opt", "backend": "codex", "profile": "default"},
            }
        })
    assert exc_info.value.error_code == "invalid_request"

    fake_profile = {
        "backend": "pi",
        "name": "default",
        "sha256": "a" * 64,
        "argv": ["pi", "--print", "{prompt}"],
        "env": {},
    }
    monkeypatch.setattr(runner, "load_profile", lambda b, n: dict(fake_profile))
    monkeypatch.setattr(runner.provider, "configure", lambda p, d: p)
    monkeypatch.setattr(runner.recording, "prepare_profile", lambda p: p)
    monkeypatch.setattr(
        runner,
        "get_adapter",
        lambda b: SimpleNamespace(
            preflight=lambda p: SimpleNamespace(version="pi-1.0", to_dict=lambda: {"backend": b})
        ),
    )
    ready = runner.preflight({
        "experiment": {
            "mode": "ptomni",
            "case": "fixture.case",
            "optimizer": {"id": "opt", "backend": "pi", "profile": "default"},
        }
    })
    assert ready["schema_version"] == 1
    assert ready["profile"]["backend"] == "pi"
    assert ready["optimizer_metadata"]["tool_version"] == "pi-1.0"
    assert "api_key" not in json.dumps(ready).lower()


def test_resources_freeze_verify_and_foreign_uid_readonly_archive(tmp_path, monkeypatch):
    resources = importlib.import_module("modes.ptomni.resources")
    monkeypatch.setattr(resources.grp, "getgrnam", lambda _: SimpleNamespace(gr_gid=os.getgid()))
    monkeypatch.setattr(resources.os, "chown", lambda *a: None)

    wiki_src = tmp_path / "src_wiki"
    (wiki_src / "topics/simpler").mkdir(parents=True)
    (wiki_src / "INDEX.md").write_text("# Index\n", encoding="utf-8")
    (wiki_src / "topics/simpler/04_simpler--profiling.md").write_text("Simpler guide\n", encoding="utf-8")

    session_root = tmp_path / "session"
    ws = session_root / "workspaces/worker_000"
    ws.mkdir(parents=True)
    try:
        manifest = resources.freeze_wiki(wiki_src, session_root, ws)
        assert manifest["content_sha256"]
        assert (ws / ".mode_resources/pypto_wiki/topics/simpler/04_simpler--profiling.md").is_file()
        assert resources.verify_wiki(manifest)["unchanged"] is True

        # Tampering with visible copy is detected.
        visible_index = ws / ".mode_resources/pypto_wiki/INDEX.md"
        visible_index.chmod(0o640)
        visible_index.write_text("# Tampered\n", encoding="utf-8")
        check = resources.verify_wiki(manifest)
        assert check["unchanged"] is False
        assert "visible_path" in check["mismatches"]

        # Simulate foreign-UID file (ptobench-agent owned) in agent/native during readonly_archive.
        native = session_root / "agent/native"
        native.mkdir(parents=True)
        foreign = native / "session.jsonl"
        foreign.write_text('{"type":"session"}\n', encoding="utf-8")

        real_lstat = Path.lstat
        orig_chmod = Path.chmod

        def fake_lstat(self):
            st = real_lstat(self)
            if self == foreign:
                return SimpleNamespace(st_mode=st.st_mode, st_uid=os.getuid() + 9999)
            return st

        def guarded_chmod(self, mode):
            if self == foreign:
                raise PermissionError("EPERM on agent-owned file")
            return orig_chmod(self, mode)

        monkeypatch.setattr(Path, "lstat", fake_lstat)
        monkeypatch.setattr(Path, "chmod", guarded_chmod)
        resources.readonly_archive(native)
        assert foreign.read_text(encoding="utf-8") == '{"type":"session"}\n'
    finally:
        monkeypatch.undo()
        _make_writable(tmp_path)


def test_prepare_and_collect_lifecycle_and_opt_tokens(tmp_path, monkeypatch):
    runner = importlib.import_module("modes.ptomni.runner")
    resources = importlib.import_module("modes.ptomni.resources")

    wiki_repo = tmp_path / "fake_repo"
    wiki_src = wiki_repo / "pto_wiki/pypto_wiki"
    (wiki_src / "topics/simpler").mkdir(parents=True)
    (wiki_src / "INDEX.md").write_text("# PyPTO Wiki\n", encoding="utf-8")
    (wiki_src / "topics/simpler/04_simpler--overview.md").write_text("Simpler overview\n", encoding="utf-8")

    run_root = tmp_path / "session"
    ws = run_root / "workspaces/worker_000"
    (ws / "candidate").mkdir(parents=True)
    (ws / ".benchmark_context").mkdir()

    profile = {
        "backend": "pi",
        "name": "default",
        "sha256": "b" * 64,
        "argv": ["pi", "--print", "{prompt}"],
        "env": {},
    }
    request = {
        "experiment": {
            "mode": "ptomni",
            "case": "fixture.case",
            "optimizer": {"id": "opt", "backend": "pi", "profile": "default"},
        },
        "context": {
            "session_root": str(run_root),
            "session_id": "sess-1",
            "workspace": str(ws),
            "case": {"case_id": "fixture.case", "module": "kernel.py", "entry": "run"},
            "budget": {"max_hardware_actions": 12},
        },
        "preflight": {"profile": profile, "backend": {"backend": "pi"}},
        "started": "2026-12-03T00:00:00Z",
        "close_reason": "agent_exited",
    }

    monkeypatch.setattr(runner, "ROOT", wiki_repo)
    monkeypatch.setattr(runner.provider, "prepare", lambda p, *a, **k: p)
    monkeypatch.setattr(runner.isolation, "enabled", lambda: False)
    monkeypatch.setattr(runner.provenance, "freeze_agent", lambda *a, **k: {"schema_version": 1, "files": []})
    monkeypatch.setattr(runner, "render", lambda p, w, r, prompt: (["pi", prompt], {}))
    monkeypatch.setattr(resources.grp, "getgrnam", lambda _: SimpleNamespace(gr_gid=os.getgid()))
    monkeypatch.setattr(resources.os, "chown", lambda *a: None)

    try:
        prepared = runner.prepare(request)
        records = prepared["records"]
        prompt_text = records["prompt.txt"]
        for tok in (
            "../../pto_stack_src/",
            "$PTOBENCH_STACK_SRC_ROOT",
            ".benchmark_context/TOOLCHAIN_GUIDE.md",
            "ptobench-toolchain",
        ):
            assert tok in prompt_text
        assert "/ptobench/" not in prompt_text
        assert ".mode_resources/pypto_wiki/INDEX.md" in prompt_text

        # Compatibility record for untouched evaluator/tests/test_all_modes_opt_alignment.py.
        templates = records["method/ptomni/prompt_templates.json"]
        for role in ("Compute", "Dataflow", "Schedule", "Assembler"):
            assert templates[role] == prompt_text

        assert "wiki_resources" in prepared["archives"]
        assert "agent_configuration" in prepared["archives"]

        for rel, val in records.items():
            p = run_root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(val if isinstance(val, str) else json.dumps(val), encoding="utf-8")
        (run_root / "agent/native").mkdir(parents=True, exist_ok=True)
        (run_root / "agent/native/s.jsonl").write_text("{}\n", encoding="utf-8")
        (run_root / "agent/events.jsonl").write_text("{}\n", encoding="utf-8")

        monkeypatch.setattr(runner.recording, "collect", lambda *a, **k: {"status": "recorded"})
        collected = runner.collect(request)
        assert collected["recording"]["status"] == "recorded"
        assert collected["records"]["method/wiki_verification.json"]["unchanged"] is True
        assert not (set(prepared["archives"]) & set(collected["archives"]))
    finally:
        _make_writable(tmp_path)


def test_cli_error_does_not_leak_secrets(tmp_path, monkeypatch, capsys):
    runner = importlib.import_module("modes.ptomni.runner")
    req_file = tmp_path / "req.json"
    req_file.write_text(
        json.dumps({"experiment": {"optimizer": {"backend": "codex", "profile": "sk-secret1234567890"}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", [str(MODE / "runner.py"), "preflight", str(req_file)])
    rc = runner.main()
    assert rc != 0
    out = capsys.readouterr()
    payload = json.loads(out.out)
    assert payload["error_code"] == "invalid_request"
    assert "sk-secret1234567890" not in out.out
    assert out.err == ""
