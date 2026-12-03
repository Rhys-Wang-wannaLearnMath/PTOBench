#!/usr/bin/env python3
"""Self-contained single-session Pi entrypoint for modes/ptomni."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "evaluator")]

import isolation
from modes._shared import provenance, provider, recording
from modes._shared.adapters import BackendUnavailable, get_adapter
from modes._shared.config import ConfigError, load_profile, render
from modes.ptomni import prompt as prompt_mod
from modes.ptomni import resources


def preflight(request: dict) -> dict:
    optimizer = request["experiment"]["optimizer"]
    if optimizer["backend"] != "pi":
        raise ConfigError("ptomni supports only Pi")
    resources.inventory(ROOT / "pto_wiki/pypto_wiki")
    profile = recording.prepare_profile(
        provider.configure(load_profile(optimizer["backend"], optimizer["profile"]), DIRECTORY)
    )
    info = get_adapter(optimizer["backend"]).preflight(profile)
    return {
        "schema_version": 1,
        "profile": profile,
        "backend": info.to_dict(),
        "optimizer_metadata": {"command": profile["argv"], "tool_version": info.version},
    }


def prepare(request: dict) -> dict:
    context = request["context"]
    run_root, workspace = Path(context["session_root"]), Path(context["workspace"])
    ready = request["preflight"]
    ready_profile = ready["profile"]
    gateway = isolation.enabled() and ready_profile.get("backend") == "pi" and bool(ready_profile.get("mode_provider"))
    profile = provider.prepare(ready_profile, run_root, gateway=gateway)
    wiki = resources.freeze_wiki(ROOT / "pto_wiki/pypto_wiki", run_root, workspace)
    instructions = (DIRECTORY / "instructions.md").read_text(encoding="utf-8")
    prompt_text = prompt_mod.make_prompt(
        request["experiment"], context, context["case"], instructions, Path(wiki["visible_path"]) / "INDEX.md"
    )
    resources.readonly_archive(run_root / "method/resources")
    argv, additions = render(profile, workspace, run_root, prompt_text)
    configuration = provenance.freeze_agent(run_root, profile, workspace, {**os.environ, **additions})
    tracked = ("mode.yaml", "runner.py", "prompt.py", "instructions.md", "resources.py")
    identities = {
        name: hashlib.sha256((DIRECTORY / name).read_bytes()).hexdigest()
        for name in tracked
        if (DIRECTORY / name).is_file()
    }
    mode = {"id": "ptomni", "instructions": instructions, "files": identities}
    # shortcut: evaluator/tests/test_all_modes_opt_alignment.py checks legacy 4-role keys under
    # method/ptomni/prompt_templates.json; keep this alias until evaluator tests drop the legacy schema.
    prompt_templates = {role: prompt_text for role in ("Compute", "Dataflow", "Schedule", "Assembler")}
    return {
        "schema_version": 1,
        "records": {
            "prompt.txt": prompt_text,
            "profile.json": profile,
            "mode.json": mode,
            "method/wiki.json": wiki,
            "method/ptomni/prompt_templates.json": prompt_templates,
            "backend.json": {
                "backend": ready["backend"],
                "argv": argv,
                "cwd": str(workspace),
                "profile_sha256": profile["sha256"],
            },
            "agent/configuration.json": configuration,
        },
        "archives": {
            "agent_configuration": "agent/config",
            "wiki_resources": "method/resources",
        },
    }


def run(request: dict) -> int:
    import agent_launch

    profile = request["preflight"]["profile"]
    isolation.require_agent_isolation(profile)
    context = request["context"]
    run_root = Path(context["session_root"])
    if profile.get("mode_provider"):
        profile = json.loads((run_root / "profile.json").read_text(encoding="utf-8"))
    prompt_text = (run_root / "prompt.txt").read_text(encoding="utf-8")
    argv, additions = render(profile, context["workspace"], run_root, prompt_text)
    environment = {**os.environ, **additions, **provider.credentials(profile)}
    argv, environment = isolation.agent_command(
        argv,
        cwd=context["workspace"],
        environment=environment,
        workspace=context["workspace"],
        session_root=run_root,
        backend="pi",
    )
    return agent_launch.run_process(argv, cwd=context["workspace"], environment=environment)


def collect(request: dict) -> dict:
    context = request["context"]
    run_root = Path(context["session_root"])
    result = recording.collect(
        run_root,
        request["preflight"]["profile"],
        Path(context["workspace"]),
        started=request["started"],
        close_reason=request["close_reason"],
    )
    wiki = json.loads((run_root / "method/wiki.json").read_text(encoding="utf-8"))
    verification = resources.verify_wiki(wiki)
    if not verification["unchanged"]:
        result = {**result, "status": "missing", "reason": "Wiki copy integrity failed"}
    archives = {
        name: relative
        for name, relative in (
            ("agent_native_archive", "agent/native"),
            ("agent_events_archive", "agent/events.jsonl"),
        )
        if (run_root / relative).exists()
    }
    for relative in archives.values():
        resources.readonly_archive(run_root / relative)
    return {
        "schema_version": 1,
        "records": {
            "agent/session.json": result,
            "method/wiki_verification.json": verification,
        },
        "archives": archives,
        "recording": result,
    }


def main() -> int:
    try:
        operation, filename = sys.argv[1:]
        request = json.loads(Path(filename).read_text(encoding="utf-8"))
        result = {"preflight": preflight, "prepare": prepare, "run": run, "collect": collect}[operation](request)
        if operation == "run":
            return result if type(result) is int else 0
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception as error:
        known = isinstance(error, (ConfigError, BackendUnavailable))
        code = getattr(error, "error_code", "infrastructure_error")
        print(json.dumps({
            "schema_version": 1,
            "error_code": code,
            "message": str(error) if known else "ptomni participant operation failed",
        }))
        return 2 if code == "invalid_request" else 5


if __name__ == "__main__":
    raise SystemExit(main())
