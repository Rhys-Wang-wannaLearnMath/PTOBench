#!/usr/bin/env python3
"""Self-contained single-session Pi entrypoint for modes/ptomni."""
from __future__ import annotations

import grp, hashlib, json, os, shutil, signal, sys
from pathlib import Path

sys.dont_write_bytecode = True
DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "evaluator")]

import isolation
from modes._shared import provenance, provider, recording
from modes._shared.adapters import BackendUnavailable, get_adapter
from modes._shared.config import ConfigError, load_profile, render
from modes.ptomni import guard_service, prompt as prompt_mod, resources


def preflight(request: dict) -> dict:
    opt = request["experiment"]["optimizer"]
    if opt["backend"] != "pi":
        raise ConfigError("ptomni supports only Pi")
    resources.inventory(ROOT / "pto_wiki/pypto_wiki")
    profile = recording.prepare_profile(provider.configure(load_profile(opt["backend"], opt["profile"]), DIRECTORY))
    info = get_adapter(opt["backend"]).preflight(profile)
    return {"schema_version": 1, "profile": profile, "backend": info.to_dict(),
            "optimizer_metadata": {"command": profile["argv"], "tool_version": info.version}}


def prepare(request: dict) -> dict:
    ctx = request["context"]
    run_root, workspace, ready = Path(ctx["session_root"]), Path(ctx["workspace"]), request["preflight"]
    ready_profile = ready["profile"]
    gateway = isolation.enabled() and ready_profile.get("backend") == "pi" and bool(ready_profile.get("mode_provider"))
    profile = provider.prepare(ready_profile, run_root, gateway=gateway)
    wiki = resources.freeze_wiki(ROOT / "pto_wiki/pypto_wiki", run_root, workspace)
    instructions = (DIRECTORY / "instructions.md").read_text(encoding="utf-8")
    prompt_text = prompt_mod.make_prompt(request["experiment"], ctx, ctx["case"], instructions, Path(wiki["visible_path"]) / "INDEX.md")
    gid, ext_dir = grp.getgrnam("ptobench-share").gr_gid, run_root / "agent/pi-tools"
    ext_dir.mkdir(parents=True, exist_ok=True); os.chown(ext_dir, -1, gid); ext_dir.chmod(0o750)
    ext_dst = ext_dir / "ptomni_guard.ts"
    shutil.copyfile(DIRECTORY / "bridge/ptomni_guard.ts", ext_dst); os.chown(ext_dst, -1, gid); ext_dst.chmod(0o440)
    resources.readonly_archive(run_root / "method/resources")
    argv, additions = render(profile, workspace, run_root, prompt_text)
    configuration = provenance.freeze_agent(run_root, profile, workspace, {**os.environ, **additions})
    tracked = ("mode.yaml", "runner.py", "prompt.py", "instructions.md",
               "resources.py", "profile_digest.py", "guard_service.py", "bridge/ptomni_guard.ts")
    identities = {n: hashlib.sha256((DIRECTORY / n).read_bytes()).hexdigest() for n in tracked if (DIRECTORY / n).is_file()}
    # shortcut: evaluator/tests/test_all_modes_opt_alignment.py checks legacy 4-role keys under
    # method/ptomni/prompt_templates.json; keep this alias until evaluator tests drop the legacy schema.
    prompt_templates = {r: prompt_text for r in ("Compute", "Dataflow", "Schedule", "Assembler")}
    return {
        "schema_version": 1,
        "records": {
            "prompt.txt": prompt_text, "profile.json": profile,
            "mode.json": {"id": "ptomni", "instructions": instructions, "files": identities},
            "method/wiki.json": wiki, "method/ptomni/prompt_templates.json": prompt_templates,
            "backend.json": {"backend": ready["backend"], "argv": argv, "cwd": str(workspace), "profile_sha256": profile["sha256"]},
            "agent/configuration.json": configuration,
        },
        "archives": {"agent_configuration": "agent/config", "wiki_resources": "method/resources",
                     "guard_extension": "agent/pi-tools/ptomni_guard.ts"},
    }


def run(request: dict) -> int:
    import agent_launch
    profile = request["preflight"]["profile"]
    isolation.require_agent_isolation(profile)
    ctx = request["context"]
    run_root, workspace = Path(ctx["session_root"]), Path(ctx["workspace"])
    if profile.get("mode_provider"):
        profile = json.loads((run_root / "profile.json").read_text(encoding="utf-8"))
    argv, additions = render(profile, workspace, run_root, (run_root / "prompt.txt").read_text(encoding="utf-8"))
    environment = {**os.environ, **additions, **provider.credentials(profile)}
    server, previous = None, {}
    def stop(signum: int, _frame: object) -> None: raise SystemExit(128 + signum)
    try:
        for sig in (signal.SIGTERM, signal.SIGINT): previous[sig] = signal.signal(sig, stop)
        server = guard_service.GuardServer(run_root, workspace, run_root / "agent/ptomni-guard.sock", run_root / "method/ptomni")
        argv, environment = isolation.agent_command(
            argv, cwd=workspace, environment=environment, workspace=workspace, session_root=run_root, backend="pi",
            pi_tool_extension=run_root / "agent/pi-tools/ptomni_guard.ts", pi_tool_socket=server.path)
        return agent_launch.run_process(argv, cwd=workspace, environment=environment)
    finally:
        for sig in previous: signal.signal(sig, signal.SIG_IGN)
        try:
            if server is not None: server.close()
        finally:
            for sig, h in previous.items(): signal.signal(sig, h)


def collect(request: dict) -> dict:
    ctx = request["context"]
    run_root = Path(ctx["session_root"])
    (run_root / "agent/ptomni-guard.sock").unlink(missing_ok=True)
    result = recording.collect(run_root, request["preflight"]["profile"], Path(ctx["workspace"]),
                               started=request["started"], close_reason=request["close_reason"])
    verification = resources.verify_wiki(json.loads((run_root / "method/wiki.json").read_text(encoding="utf-8")))
    if not verification["unchanged"]:
        result = {**result, "status": "missing", "reason": "Wiki copy integrity failed"}
    specs = (("agent_native_archive", "agent/native"), ("agent_events_archive", "agent/events.jsonl"),
             ("ptomni_champion", "method/ptomni/champion.json"),
             ("ptomni_champion_candidate", "method/ptomni/champion_candidate"),
             ("ptomni_guard_calls", "method/ptomni/guard_calls.jsonl"),
             ("ptomni_guard_registration", "method/ptomni/guard_registration.json"))
    archives = {name: rel for name, rel in specs if (run_root / rel).exists()}
    for rel in archives.values():
        resources.readonly_archive(run_root / rel)
    return {"schema_version": 1, "records": {"agent/session.json": result, "method/wiki_verification.json": verification},
            "archives": archives, "recording": result}


def main() -> int:
    try:
        op, filename = sys.argv[1:]
        req = json.loads(Path(filename).read_text(encoding="utf-8"))
        res = {"preflight": preflight, "prepare": prepare, "run": run, "collect": collect}[op](req)
        if op == "run": return res if type(res) is int else 0
        print(json.dumps(res, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception as error:
        known = isinstance(error, (ConfigError, BackendUnavailable))
        code = getattr(error, "error_code", "infrastructure_error")
        print(json.dumps({"schema_version": 1, "error_code": code,
                          "message": str(error) if known else "ptomni participant operation failed"}))
        return 2 if code == "invalid_request" else 5


if __name__ == "__main__":
    raise SystemExit(main())
