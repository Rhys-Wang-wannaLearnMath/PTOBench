"""Unit and live Node/Pi-bridge tests for modes/ptomni guard_service.py and bridge/ptomni_guard.ts."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import socket
import subprocess
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
MODE = ROOT / "modes/ptomni"


def _exchange(sock_path: Path, payload: dict) -> dict:
    with socket.socket(socket.AF_UNIX) as client:
        client.connect(str(sock_path))
        client.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        return json.loads(client.makefile("rb").readline().decode("utf-8"))


def _make_session(tmp_path: Path, max_actions: int = 8) -> tuple[Path, Path]:
    root = tmp_path / "session"
    ws = root / "workspaces/worker_000"
    (ws / "candidate").mkdir(parents=True)
    (ws / ".benchmark_context").mkdir()
    (ws / "candidate/kernel.py").write_text("def run(): return 1\n", encoding="utf-8")
    (ws / "candidate/tuning.json").write_text("{}\n", encoding="utf-8")
    (root / "session.json").write_text(
        json.dumps({
            "session_id": "guard-sess",
            "case_id": "fixture.case",
            "session_root": str(root),
            "budget": {"max_hardware_actions": max_actions},
        }),
        encoding="utf-8",
    )
    (root / "events.jsonl").write_text("", encoding="utf-8")
    return root, ws


def _append_event(root: Path, event: dict) -> None:
    with (root / "events.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\n")


def _write_fake_shell(path: Path, log_file: Path, fail_on: str = "") -> Path:
    path.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$@" >> "{log_file}"\n'
        f'if [ -n "{fail_on}" ] && echo "$@" | grep -q "{fail_on}"; then\n'
        '  echo "SYNTAX_OR_BUILD_ERROR: broken candidate" >&2\n'
        "  exit 1\n"
        "fi\n"
        'echo "OK: $@"\n'
        "exit 0\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def _run_node_bridge(tmp_path: Path, socket_path: Path, fake_shell: Path, cwd: Path, body: str) -> dict:
    bridge = MODE / "bridge/ptomni_guard.ts"
    driver = tmp_path / "bridge_driver.mjs"
    driver.write_text(
        f"""
import extension from {json.dumps(bridge.as_uri())};
const tools = [], handlers = {{}};
const pi = {{
  registerTool: (t) => tools.push(t),
  on: (name, cb) => {{ handlers[name] = cb; }},
  getAllTools: () => tools,
  getActiveTools: () => tools.map((t) => t.name),
}};
process.env.PTOBENCH_PI_TOOL_SOCKET = {json.dumps(str(socket_path))};
process.env.PTOBENCH_GUARD_SHELL = {json.dumps(str(fake_shell))};
extension(pi);
const ctx = {{ cwd: {json.dumps(str(cwd))} }};
{body}
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["node", "--experimental-strip-types", str(driver)],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, f"Node bridge failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout)


def test_guard_server_scoreboard_champion_stagnation_and_restore(tmp_path, monkeypatch):
    guard_mod = importlib.import_module("modes.ptomni.guard_service")
    monkeypatch.setattr(guard_mod.grp, "getgrnam", lambda _: SimpleNamespace(gr_gid=os.getgid()))
    monkeypatch.setattr(guard_mod.os, "chown", lambda *a: None)

    root, ws = _make_session(tmp_path, max_actions=5)
    sock = root / "agent/ptomni-guard.sock"
    server = guard_mod.GuardServer(root, ws, sock, root / "method/ptomni")
    try:
        # 1. First passing eval -> sets Champion at 100.0us.
        _append_event(root, {
            "seq": 1, "action": "evaluate", "workspace": "worker_000", "exit_code": 0, "error_code": None,
            "correctness_status": "pass", "latency_us": 100.0, "hardware_actions_used": 1, "content_sha256": "1" * 64,
        })
        r1 = _exchange(sock, {"action": "post_evaluate", "workspace": "worker_000"})
        assert r1["ok"] is True
        assert "[PTOmni Scoreboard]" in r1["text"]
        assert "100.0" in r1["text"]
        assert (root / "method/ptomni/champion.json").is_file()
        assert (root / "method/ptomni/champion_candidate/kernel.py").read_text(encoding="utf-8") == "def run(): return 1\n"

        # 2. Second passing eval improves to 99.5us (<2% gain, Python-only).
        (ws / "candidate/kernel.py").write_text("def run(): return 2\n", encoding="utf-8")
        _append_event(root, {
            "seq": 2, "action": "evaluate", "workspace": "worker_000", "exit_code": 0, "error_code": None,
            "correctness_status": "pass", "latency_us": 99.5, "hardware_actions_used": 2, "content_sha256": "2" * 64,
        })
        r2 = _exchange(sock, {"action": "post_evaluate", "workspace": "worker_000"})
        assert "[Stagnation Nudge]" not in r2["text"]
        assert json.loads((root / "method/ptomni/champion.json").read_text())["latency_us"] == 99.5

        # 3. Third passing eval is flat at 99.2us (<2% gain).
        (ws / "candidate/kernel.py").write_text("def run(): return 3\n", encoding="utf-8")
        _append_event(root, {
            "seq": 3, "action": "evaluate", "workspace": "worker_000", "exit_code": 0, "error_code": None,
            "correctness_status": "pass", "latency_us": 99.2, "hardware_actions_used": 3, "content_sha256": "3" * 64,
        })
        r3 = _exchange(sock, {"action": "post_evaluate", "workspace": "worker_000"})
        assert "[Stagnation Nudge]" not in r3["text"]

        # 4. Fourth eval regresses to 120.0us with 1 budget remaining -> Stagnation Nudge + FINAL BUDGET = 1 WARNING!
        (ws / "candidate/kernel.py").write_text("def run(): return 999\n", encoding="utf-8")
        (ws / "candidate/extra_broken.py").write_text("oops\n", encoding="utf-8")
        _append_event(root, {
            "seq": 4, "action": "evaluate", "workspace": "worker_000", "exit_code": 0, "error_code": None,
            "correctness_status": "pass", "latency_us": 120.0, "hardware_actions_used": 4, "content_sha256": "4" * 64,
        })
        r4 = _exchange(sock, {"action": "post_evaluate", "workspace": "worker_000"})
        assert "[Stagnation Nudge]" in r4["text"]
        assert "[FINAL BUDGET = 1 WARNING]" in r4["text"]
        assert json.loads((root / "method/ptomni/champion.json").read_text())["latency_us"] == 99.2

        # 5. restore_champion restores exact 99.2us candidate and removes stale extra_broken.py.
        restored = _exchange(sock, {"action": "restore_champion", "tool_call_id": "tc-1", "arguments": {}})
        assert restored["isError"] is False
        assert (ws / "candidate/kernel.py").read_text(encoding="utf-8") == "def run(): return 3\n"
        assert not (ws / "candidate/extra_broken.py").exists()

        # 6. Path traversal workspace rejected safely.
        bad = _exchange(sock, {"action": "restore_champion", "tool_call_id": "tc-2", "arguments": {"workspace": "../escape"}})
        assert bad["isError"] is True
    finally:
        server.close()
    assert not sock.exists()


def test_bridge_compile_gate_caching_profile_digest_and_restore(tmp_path, monkeypatch):
    guard_mod = importlib.import_module("modes.ptomni.guard_service")
    monkeypatch.setattr(guard_mod.grp, "getgrnam", lambda _: SimpleNamespace(gr_gid=os.getgid()))
    monkeypatch.setattr(guard_mod.os, "chown", lambda *a: None)

    root, ws = _make_session(tmp_path, max_actions=6)
    # Seed a passing evaluate event AND a combined profile event.
    art = root / "staging/action_000002/artifacts/.benchmark_outputs"
    art.mkdir(parents=True)
    (art / "chip_swimlane_records.json").write_text(
        json.dumps({
            "metadata": {"clock_freq_hz": 50_000_000},
            "aicore_tasks": [[0, 101, 1, 1000, 11000, 10]],
            "aicpu_tasks": [[0, 1, 900, 11100]],
        }),
        encoding="utf-8",
    )
    (root / "staging/action_000002/artifacts/index.json").write_text(
        json.dumps({"schema_version": 2, "event_seq": 2, "files": [{"path": ".benchmark_outputs/chip_swimlane_records.json", "kind": "file"}]}),
        encoding="utf-8",
    )
    _append_event(root, {
        "seq": 1, "action": "evaluate", "workspace": "worker_000", "exit_code": 0, "error_code": None,
        "correctness_status": "pass", "latency_us": 50.0, "hardware_actions_used": 1, "content_sha256": "a" * 64,
    })
    _append_event(root, {
        "seq": 2, "action": "profile", "mode": "combined", "workspace": "worker_000", "exit_code": 0, "error_code": None,
        "artifact_index": "staging/action_000002/artifacts/index.json",
        "profile_artifacts_path": "staging/action_000002/artifacts",
        "hardware_actions_used": 2,
    })

    sock = root / "agent/ptomni-guard.sock"
    server = guard_mod.GuardServer(root, ws, sock, root / "method/ptomni")
    try:
        # Part A: Failing compile blocks ptobench evaluate . at 0 budget.
        log_fail = tmp_path / "shell_fail.log"
        fake_fail = _write_fake_shell(tmp_path / "fake_fail.sh", log_fail, fail_on="compile")
        res_fail = _run_node_bridge(
            tmp_path, sock, fake_fail, ws,
            """
await handlers.session_start();
const blocked = await handlers.tool_call({ toolName: "bash", input: { command: "ptobench evaluate ." } }, ctx);
console.log(JSON.stringify({ blocked, tools: tools.map(t => t.name) }));
""",
        )
        assert res_fail["tools"] == ["restore_champion"]
        assert res_fail["blocked"]["block"] is True
        assert "compile failed" in res_fail["blocked"]["reason"].lower()
        assert (root / "method/ptomni/guard_registration.json").is_file()

        # Part B: Passing compile allows, caches hash on repeat, triggers simpler build on overlay change,
        # appends Scoreboard on evaluate, appends Profile Digest on profile, and runs restore_champion.
        log_ok = tmp_path / "shell_ok.log"
        fake_ok = _write_fake_shell(tmp_path / "fake_ok.sh", log_ok)
        (ws / "candidate/toolchain/simpler").mkdir(parents=True)
        (ws / "candidate/toolchain/simpler/sched.cpp").write_text("// overlay\n", encoding="utf-8")

        res_ok = _run_node_bridge(
            tmp_path, sock, fake_ok, ws,
            """
const c1 = await handlers.tool_call({ toolName: "bash", input: { command: "ptobench evaluate ." } }, ctx);
const c2 = await handlers.tool_call({ toolName: "bash", input: { command: "ptobench evaluate ." } }, ctx);
const evalRes = await handlers.tool_result({
  toolName: "bash",
  input: { command: "ptobench evaluate ." },
  content: [{ type: "text", text: "raw eval output" }],
  isError: false,
}, ctx);
const profRes = await handlers.tool_result({
  toolName: "bash",
  input: { command: "ptobench profile ." },
  content: [{ type: "text", text: "raw profile output" }],
  isError: false,
}, ctx);
const restoreTool = tools.find(t => t.name === "restore_champion");
const restoreRes = await restoreTool.execute("tc-restore", {});
console.log(JSON.stringify({ c1, c2, evalRes, profRes, restoreRes }));
""",
        )
        assert res_ok.get("c1") is None
        assert res_ok.get("c2") is None
        shell_calls = log_ok.read_text(encoding="utf-8").splitlines()
        # Exactly 1 build simpler + 1 compile (cached on 2nd evaluate call!).
        assert len(shell_calls) == 2, f"Expected cached compile (2 shell calls total), got: {shell_calls}"
        assert "ptobench-toolchain build simpler" in shell_calls[0]
        assert "ptobench-toolchain compile" in shell_calls[1]

        eval_texts = "\n".join(b["text"] for b in res_ok["evalRes"]["content"])
        assert "[PTOmni Scoreboard]" in eval_texts
        prof_texts = "\n".join(b["text"] for b in res_ok["profRes"]["content"])
        assert "[PTOmni Profile Digest]" in prof_texts
        assert res_ok["restoreRes"]["isError"] is False
    finally:
        server.close()


def test_runner_wires_guard_extension_and_archives_without_overlap(tmp_path, monkeypatch):
    runner = importlib.import_module("modes.ptomni.runner")
    resources = importlib.import_module("modes.ptomni.resources")

    wiki_repo = tmp_path / "repo"
    wiki_src = wiki_repo / "pto_wiki/pypto_wiki"
    wiki_src.mkdir(parents=True)
    (wiki_src / "INDEX.md").write_text("# Index\n", encoding="utf-8")

    root, ws = _make_session(tmp_path)
    profile = {"backend": "pi", "name": "default", "sha256": "c" * 64, "argv": ["pi", "--print", "{prompt}"], "env": {}}
    req = {
        "experiment": {"mode": "ptomni", "case": "fixture.case", "optimizer": {"id": "opt", "backend": "pi", "profile": "default"}},
        "context": {
            "session_root": str(root), "session_id": "guard-sess", "workspace": str(ws),
            "case": {"case_id": "fixture.case", "module": "kernel.py", "entry": "run"},
            "budget": {"max_hardware_actions": 6},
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
    monkeypatch.setattr(runner.grp, "getgrnam", lambda _: SimpleNamespace(gr_gid=os.getgid()))
    monkeypatch.setattr(runner.os, "chown", lambda *a: None)

    prepared = runner.prepare(req)
    assert "guard_extension" in prepared["archives"]
    assert (root / "agent/pi-tools/ptomni_guard.ts").is_file()

    for rel, val in prepared["records"].items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(val if isinstance(val, str) else json.dumps(val), encoding="utf-8")
    (root / "agent/native").mkdir(parents=True, exist_ok=True)
    (root / "agent/native/s.jsonl").write_text("{}\n", encoding="utf-8")
    (root / "agent/events.jsonl").write_text("{}\n", encoding="utf-8")
    (root / "method/ptomni/champion.json").write_text('{"seq":1}\n', encoding="utf-8")
    (root / "method/ptomni/guard_calls.jsonl").write_text('{}\n', encoding="utf-8")

    monkeypatch.setattr(runner.recording, "collect", lambda *a, **k: {"status": "recorded"})
    collected = runner.collect(req)
    assert not (set(prepared["archives"]) & set(collected["archives"]))
    assert not (set(prepared["records"]) & set(collected["archives"].values()))
    assert "ptomni_champion" in collected["archives"]
    assert "ptomni_guard_calls" in collected["archives"]


def test_jiti_and_sandbox_agent_command_mount_guard_extension(tmp_path):
    """Verify ptomni_guard.ts loads cleanly under Pi's jiti and mounts cleanly via isolation.agent_command."""
    import grp as grp_mod
    import shutil
    from unittest.mock import patch
    import agent_launch
    import common
    import isolation
    import sandbox_supervisor
    import workspace as workspace_mod

    guard_mod = importlib.import_module("modes.ptomni.guard_service")

    # 1. Live jiti load test using Pi's bundled jiti (if installed on host).
    pi_bin = shutil.which("pi")
    if pi_bin:
        pi_pkg = Path(os.path.realpath(pi_bin)).parents[2]
        jiti_entry = pi_pkg / "node_modules/jiti/lib/jiti.mjs"
        if jiti_entry.is_file():
            root_j, ws_j = _make_session(tmp_path / "jiti")
            sock_j = root_j / "agent/ptomni-guard.sock"
            srv = guard_mod.GuardServer(root_j, ws_j, sock_j, root_j / "method/ptomni")
            try:
                probe = tmp_path / "jiti_probe.mjs"
                probe.write_text(
                    f"""
import {{ createJiti }} from {json.dumps(jiti_entry.as_uri())};
const jiti = createJiti(import.meta.url);
const mod = await jiti.import({json.dumps(str(MODE / "bridge/ptomni_guard.ts"))});
const ext = mod.default || mod;
const tools = [], hooks = [];
const pi = {{
  registerTool: (t) => tools.push(t.name),
  on: (name) => hooks.push(name),
  getAllTools: () => tools.map((name) => ({{ name }})),
  getActiveTools: () => tools,
}};
ext(pi);
console.log(JSON.stringify({{ tools, hooks }}));
""",
                    encoding="utf-8",
                )
                proc = subprocess.run(["node", str(probe)], capture_output=True, text=True, timeout=20)
                assert proc.returncode == 0, f"jiti load failed: {proc.stderr}"
                loaded = json.loads(proc.stdout)
                assert loaded["tools"] == ["restore_champion"]
                assert {"session_start", "tool_call", "tool_result"} <= set(loaded["hooks"])
            finally:
                srv.close()

    # 2. Verify isolation.agent_command wires pi_tool_extension + pi_tool_socket in real sandbox manifest.
    base = tmp_path / "sbx"
    base.mkdir()
    share_gid = grp_mod.getgrnam("ptobench-share").gr_gid
    for d, m in ((base, 0o2710), (base / "session", 0o2710), (base / "session/workspaces", 0o2750)):
        d.mkdir(exist_ok=True)
        os.chown(d, os.getuid(), share_gid)
        d.chmod(m)
    root = base / "session"
    ws = root / "workspaces/worker_000"
    case_dir, sealed, case = common.resolve_case("deepseek_v4.moe_combine_pro")
    workspace_mod.init_workspace(case_dir, sealed, case, ws, publish=True)
    ext_dir = root / "agent/pi-tools"
    ext_dir.mkdir(parents=True, exist_ok=True)
    os.chown(ext_dir, os.getuid(), share_gid)
    ext_dir.chmod(0o750)
    ext_file = ext_dir / "ptomni_guard.ts"
    shutil.copyfile(MODE / "bridge/ptomni_guard.ts", ext_file)
    os.chown(ext_file, os.getuid(), share_gid)
    ext_file.chmod(0o440)

    endpoints = root / "broker-endpoints"
    endpoints.mkdir()
    rpc, gateway = endpoints / "rpc.sock", endpoints / "api.sock"
    s_rpc, s_api = socket.socket(socket.AF_UNIX), socket.socket(socket.AF_UNIX)
    s_rpc.bind(str(rpc)); s_rpc.listen(1)
    s_api.bind(str(gateway)); s_api.listen(1)
    transport_dir, transport = sandbox_supervisor._copy_cli_transport(root)
    server = guard_mod.GuardServer(root, ws, root / "agent/ptomni-guard.sock", root / "method/ptomni")
    try:
        env = {
            "PATH": os.environ.get("PATH", os.defpath),
            "PTOBENCH_RPC_SOCKET": str(rpc),
            "PTOBENCH_API_PROXY_SOCKET": str(gateway),
            "PTOBENCH_CLIENT_PATH": str(transport),
        }
        with patch.object(agent_launch, "prepare", side_effect=lambda cmd, cwd, req: (cmd, {"PATH": os.defpath})):
            argv, _ = isolation.agent_command(
                ["pi", "--session-dir", str(root / "agent/native"), "{prompt}"],
                cwd=ws, environment=env, workspace=ws, session_root=root, backend="pi",
                pi_tool_extension=ext_file, pi_tool_socket=server.path,
            )
        joined = " ".join(argv)
        assert "/run/ptobench/internal/pi-tools/ptomni_guard.ts" in joined
        assert "/run/ptobench/pi-tool.sock" in joined
    finally:
        server.close()
        s_rpc.close()
        s_api.close()
        shutil.rmtree(transport_dir, ignore_errors=True)


def test_guard_server_binds_long_unix_socket_path_over_108_bytes(tmp_path, monkeypatch):
    guard_mod = importlib.import_module("modes.ptomni.guard_service")
    monkeypatch.setattr(guard_mod.grp, "getgrnam", lambda _: SimpleNamespace(gr_gid=os.getgid()))
    monkeypatch.setattr(guard_mod.os, "chown", lambda *a: None)

    deep = tmp_path / ("very_long_segment_" * 6)
    root, ws = _make_session(deep)
    sock = root / "agent/ptomni-guard.sock"
    assert len(str(sock).encode("utf-8")) > 108
    server = guard_mod.GuardServer(root, ws, sock, root / "method/ptomni")
    try:
        assert sock.is_socket()
        # Connect via /proc/self/fd too since client path > 108 bytes.
        fd = os.open(sock.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            reply = _exchange(Path(f"/proc/self/fd/{fd}/{sock.name}"), {"action": "registered", "names": ["restore_champion"], "active_names": ["restore_champion"]})
        finally:
            os.close(fd)
        assert reply["ok"] is True
    finally:
        server.close()


def test_guard_handles_unlimited_budget_rejected_events_and_source_snapshot(tmp_path, monkeypatch):
    guard_mod = importlib.import_module("modes.ptomni.guard_service")
    monkeypatch.setattr(guard_mod.grp, "getgrnam", lambda _: SimpleNamespace(gr_gid=os.getgid()))
    monkeypatch.setattr(guard_mod.os, "chown", lambda *a: None)

    root, ws = _make_session(tmp_path, max_actions=5)
    # Set max_hardware_actions = "unlimited" as allowed by evaluator/session.py.
    sess = json.loads((root / "session.json").read_text())
    sess["budget"]["max_hardware_actions"] = "unlimited"
    (root / "session.json").write_text(json.dumps(sess), encoding="utf-8")

    # Prepare an authoritative source_snapshot whose candidate differs from post-eval mutated ws/candidate.
    snap_cand = root / "staging/action_000001/workspace/candidate"
    snap_cand.mkdir(parents=True)
    (snap_cand / "kernel.py").write_text("def run(): return 'evaluated_clean'\n", encoding="utf-8")
    (ws / "candidate/kernel.py").write_text("def run(): return 'mutated_after_eval'\n", encoding="utf-8")

    _append_event(root, {
        "seq": 1, "action": "evaluate", "workspace": "worker_000", "exit_code": 0, "error_code": None,
        "hardware_action": True, "correctness_status": "pass", "latency_us": 80.0,
        "hardware_actions_used": 1, "source_snapshot": "staging/action_000001/workspace",
    })
    # Rejected evaluate event (hardware_action=False) must NOT increment stagnation or override seq=1.
    for seq in (2, 3, 4):
        _append_event(root, {
            "seq": seq, "action": "evaluate", "workspace": "worker_000", "exit_code": 2,
            "error_code": "invalid_request", "hardware_action": False, "state": "rejected",
            "hardware_actions_used": 1,
        })

    sock = root / "agent/ptomni-guard.sock"
    server = guard_mod.GuardServer(root, ws, sock, root / "method/ptomni")
    try:
        r = _exchange(sock, {"action": "post_evaluate", "workspace": "worker_000"})
        assert r["ok"] is True
        assert "[PTOmni Scoreboard]" in r["text"]
        assert "seq=1" in r["text"]
        assert "Remaining Budget: unlimited" in r["text"]
        assert "[Stagnation Nudge]" not in r["text"]
        # Champion snapshot must come from authoritative source_snapshot, not post-eval mutated ws!
        assert (root / "method/ptomni/champion_candidate/kernel.py").read_text(encoding="utf-8") == "def run(): return 'evaluated_clean'\n"

        # Restore preserves 0o2770 setgid bit on subdirectories and removes read-only subdirs safely.
        ro_dir = ws / "candidate/ro_sub"
        ro_dir.mkdir()
        (ro_dir / "x.py").write_text("x\n", encoding="utf-8")
        ro_dir.chmod(0o550)
        restored = _exchange(sock, {"action": "restore_champion", "tool_call_id": "tc-setgid", "arguments": {}})
        assert restored["isError"] is False
        assert not ro_dir.exists()
        assert ((ws / "candidate").lstat().st_mode & 0o2770) == 0o2770
    finally:
        server.close()


def test_post_profile_emits_final_budget_warning_when_trailing_champion(tmp_path, monkeypatch):
    guard_mod = importlib.import_module("modes.ptomni.guard_service")
    monkeypatch.setattr(guard_mod.grp, "getgrnam", lambda _: SimpleNamespace(gr_gid=os.getgid()))
    monkeypatch.setattr(guard_mod.os, "chown", lambda *a: None)

    root, ws = _make_session(tmp_path, max_actions=4)
    _append_event(root, {
        "seq": 1, "action": "evaluate", "workspace": "worker_000", "exit_code": 0, "error_code": None,
        "hardware_action": True, "correctness_status": "pass", "latency_us": 50.0, "hardware_actions_used": 1,
    })
    _append_event(root, {
        "seq": 2, "action": "evaluate", "workspace": "worker_000", "exit_code": 0, "error_code": None,
        "hardware_action": True, "correctness_status": "pass", "latency_us": 90.0, "hardware_actions_used": 2,
    })
    _append_event(root, {
        "seq": 3, "action": "profile", "mode": "combined", "workspace": "worker_000", "exit_code": 0,
        "error_code": None, "hardware_action": True, "hardware_actions_used": 3,
    })

    sock = root / "agent/ptomni-guard.sock"
    server = guard_mod.GuardServer(root, ws, sock, root / "method/ptomni")
    try:
        # Establish champion via seq=1, then seq=2 regresses, then seq=3 profile leaves budget=1.
        # Write champion.json for seq=1 (50.0us) while latest eval is seq=2 (90.0us).
        (root / "method/ptomni/champion.json").write_text(json.dumps({"seq": 1, "workspace": "worker_000", "latency_us": 50.0}), encoding="utf-8")
        r = _exchange(sock, {"action": "post_profile", "workspace": "worker_000"})
        assert r["ok"] is True
        assert "[FINAL BUDGET = 1 WARNING]" in r["text"]
    finally:
        server.close()


def test_bridge_parses_redirections_semicolon_cd_and_ignores_help(tmp_path, monkeypatch):
    guard_mod = importlib.import_module("modes.ptomni.guard_service")
    monkeypatch.setattr(guard_mod.grp, "getgrnam", lambda _: SimpleNamespace(gr_gid=os.getgid()))
    monkeypatch.setattr(guard_mod.os, "chown", lambda *a: None)

    root, ws = _make_session(tmp_path)
    sock = root / "agent/ptomni-guard.sock"
    server = guard_mod.GuardServer(root, ws, sock, root / "method/ptomni")
    try:
        log_f = tmp_path / "redir.log"
        fake_fail = _write_fake_shell(tmp_path / "fail_redir.sh", log_f, fail_on="compile")
        res = _run_node_bridge(
            tmp_path, sock, fake_fail, ws,
            """
const redir = await handlers.tool_call({ toolName: "bash", input: { command: "ptobench evaluate 2>&1 | tail -20" } }, ctx);
const semi = await handlers.tool_call({ toolName: "bash", input: { command: "cd .; ptobench evaluate" } }, ctx);
const help = await handlers.tool_call({ toolName: "bash", input: { command: "ptobench evaluate --help" } }, ctx);
console.log(JSON.stringify({ redir, semi, help }));
""",
        )
        assert res["redir"]["block"] is True
        assert res["semi"]["block"] is True
        assert res.get("help") is None
    finally:
        server.close()


def test_bridge_pto_isa_rebuild_platform_flag_and_sandbox_fail_closed(tmp_path, monkeypatch):
    guard_mod = importlib.import_module("modes.ptomni.guard_service")
    monkeypatch.setattr(guard_mod.grp, "getgrnam", lambda _: SimpleNamespace(gr_gid=os.getgid()))
    monkeypatch.setattr(guard_mod.os, "chown", lambda *a: None)

    root, ws = _make_session(tmp_path)
    (ws / ".benchmark_context/environment.json").write_text(json.dumps({"platform": "a2a3"}), encoding="utf-8")
    (ws / "candidate/toolchain/simpler").mkdir(parents=True)
    (ws / "candidate/toolchain/simpler/s.cpp").write_text("// v1\n", encoding="utf-8")
    (ws / "candidate/toolchain/pto_isa").mkdir(parents=True)
    (ws / "candidate/toolchain/pto_isa/h.hpp").write_text("// isa v1\n", encoding="utf-8")

    sock = root / "agent/ptomni-guard.sock"
    server = guard_mod.GuardServer(root, ws, sock, root / "method/ptomni")
    try:
        # 1. pto_isa edit triggers simpler rebuild with --platform a2a3.
        log_f = tmp_path / "isa.log"
        fake_ok = _write_fake_shell(tmp_path / "ok_isa.sh", log_f)
        _run_node_bridge(
            tmp_path, sock, fake_ok, ws,
            f"""
import {{ writeFileSync }} from "node:fs";
await handlers.tool_call({{ toolName: "bash", input: {{ command: "ptobench evaluate ." }} }}, ctx);
writeFileSync({json.dumps(str(ws / "candidate/toolchain/pto_isa/h.hpp"))}, "// isa v2\\n");
await handlers.tool_call({{ toolName: "bash", input: {{ command: "ptobench evaluate ." }} }}, ctx);
console.log(JSON.stringify({{ ok: true }}));
""",
        )
        calls = log_f.read_text(encoding="utf-8").splitlines()
        build_calls = [c for c in calls if "ptobench-toolchain build simpler" in c]
        assert len(build_calls) == 2, f"Expected 2 simpler rebuilds when pto_isa changed, got: {calls}"
        assert "--platform a2a3" in build_calls[0]

        # 2. Missing ptobench-shell inside sandbox fails CLOSED.
        missing_sh = tmp_path / "nonexistent_shell"
        res_closed = _run_node_bridge(
            tmp_path, sock, missing_sh, ws,
            """
process.env.PTOBENCH_SANDBOX = "1";
const blocked = await handlers.tool_call({ toolName: "bash", input: { command: "ptobench evaluate ." } }, ctx);
console.log(JSON.stringify({ blocked }));
""",
        )
        assert res_closed["blocked"]["block"] is True
        assert "ptobench-shell" in res_closed["blocked"]["reason"]
    finally:
        server.close()


def test_guard_server_recovers_from_stalled_client_timeout(tmp_path, monkeypatch):
    guard_mod = importlib.import_module("modes.ptomni.guard_service")
    monkeypatch.setattr(guard_mod.grp, "getgrnam", lambda _: SimpleNamespace(gr_gid=os.getgid()))
    monkeypatch.setattr(guard_mod.os, "chown", lambda *a: None)
    monkeypatch.setattr(guard_mod, "_CLIENT_TIMEOUT", 0.2)

    root, ws = _make_session(tmp_path)
    sock = root / "agent/ptomni-guard.sock"
    server = guard_mod.GuardServer(root, ws, sock, root / "method/ptomni")
    stalled = socket.socket(socket.AF_UNIX)
    try:
        stalled.connect(str(sock))  # never sends a newline
        # Subsequent client must still get a reply after the short client timeout expires.
        reply = _exchange(sock, {"action": "registered", "names": ["restore_champion"], "active_names": ["restore_champion"]})
        assert reply["ok"] is True
    finally:
        stalled.close()
        server.close()




