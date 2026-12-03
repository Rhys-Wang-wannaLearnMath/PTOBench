#!/usr/bin/env python3
"""PTOmni method protocol entrypoint; the Host loop is added in later tasks."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "evaluator")]
import isolation

from modes._shared.adapters import BackendUnavailable, get_adapter
from modes._shared.config import ConfigError, load_profile
from modes._shared import provider, recording
_contracts = importlib.import_module("modes.ptomni-v1.contracts")
CandidateRef, CaseRef, RunState = _contracts.CandidateRef, _contracts.CaseRef, _contracts.RunState
Host = importlib.import_module("modes.ptomni-v1.host").Host
_records = importlib.import_module("modes.ptomni-v1.records")
Records, RecordsError = _records.Records, _records.RecordsError
RoleSession = importlib.import_module("modes.ptomni-v1.role_session").RoleSession
role_prompt = importlib.import_module("modes.ptomni-v1.prompts").role_prompt
_wiki_reader = importlib.import_module("modes.ptomni-v1.wiki_reader")
WikiError, freeze_wiki, inventory, readonly, verify_wiki = (
    _wiki_reader.WikiError, _wiki_reader.freeze_wiki, _wiki_reader.inventory,
    _wiki_reader.readonly, _wiki_reader.verify_wiki,
)


class MethodError(ValueError):
    def __init__(self, message, error_code="invalid_request"):
        super().__init__(message)
        self.error_code = error_code


def _mapping(value, label, required=()):
    if not isinstance(value, dict) or not set(required) <= value.keys():
        raise MethodError(f"{label} is missing required fields")
    return value


def _context(request):
    context = _mapping(request.get("context"), "context", ("session_root", "session_id", "workspace", "case"))
    try:
        root = Path(context["session_root"]).resolve(strict=True)
        workspace = Path(context["workspace"]).resolve(strict=True)
        workspace.relative_to((root / "workspaces").resolve(strict=True))
        session = json.loads((root / "session.json").read_text(encoding="utf-8"))
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise MethodError("Session context is unavailable or invalid") from error
    case = _mapping(context["case"], "Case", ("case_id",))
    if (session.get("session_id") != context["session_id"]
            or session.get("case_id") != case["case_id"]
            or session.get("session_root") and Path(session["session_root"]).resolve() != root):
        raise MethodError("Session, Case, and workspace identities do not match")
    experiment = request.get("experiment")
    if isinstance(experiment, dict) and experiment.get("case") not in (None, case["case_id"]):
        raise MethodError("experiment Case does not match Session context")
    return context, root, workspace, case["case_id"]


def _mode_manifest():
    paths = [
        "mode.yaml", "runner.py", "contracts.py", "records.py", "runner_adapter.py",
        "role_session.py", "host.py", "prompts.py", "tools.py", "wiki_reader.py",
        "analyzer_adapter.py", "analyzer_manifest.json", "profile_reader.py",
        "bridge/pi_analyzer.ts",
    ]
    paths.extend(path.relative_to(DIRECTORY).as_posix()
                 for path in (DIRECTORY / "pto_analyzer").rglob("*.py"))
    files = {}
    for relative in sorted(set(paths)):
        path = DIRECTORY / relative
        if path.is_symlink() or not path.is_file():
            raise MethodError("PTOmni runtime source is unavailable", "infrastructure_error")
        files[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"schema_version": 1, "files": files,
            "content_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def _initial_run_state(context, session_root, workspace, case_id):
    try:
        session = json.loads((session_root / "session.json").read_text(encoding="utf-8"))
        import workspace as bench_workspace
        manifest = bench_workspace.source_manifest(workspace)
    except Exception as error:
        raise MethodError("initial Candidate identity is unavailable", "infrastructure_error") from error
    session_id = context["session_id"]
    workspace_id = workspace.name
    candidate = CandidateRef(session_id, case_id, workspace_id, manifest["content_sha256"])
    return RunState.from_dict({
        "schema_version": 1, "run_id": f"ptomni-{session_id}", "session_id": session_id,
        "case_ref": CaseRef(session_id, case_id).to_dict(), "current_candidate": candidate.to_dict(),
        "best_candidate": None, "round": 0, "round_status": "idle", "stop_status": "continue",
    })


def _mode_source_changes(root):
    path = root / "method/ptomni/mode_manifest.json"
    if not path.is_file():
        return []
    try:
        frozen = json.loads(path.read_text(encoding="utf-8"))
        current = _mode_manifest()
    except (OSError, UnicodeError, json.JSONDecodeError, MethodError):
        return ["mode_manifest_unavailable"]
    before = frozen.get("files", {}) if isinstance(frozen, dict) else {}
    after = current["files"]
    return sorted(key for key in set(before) | set(after) if before.get(key) != after.get(key))


def _readonly_archive(path):
    import file_tree
    files, directories = inventory(path)
    for relative in files:
        target = Path(path) / relative
        if target.lstat().st_uid != os.getuid():
            # Agent-owned Pi native session files: replace atomically so Broker owns the read-only copy.
            with file_tree.open_file(target) as fd, os.fdopen(os.dup(fd), "rb") as stream:
                data = stream.read()
            file_tree.atomic_bytes(target, data, mode=0o440)
            continue
        try:
            target.chmod(0o440)
        except PermissionError:
            with file_tree.open_file(target) as fd, os.fdopen(os.dup(fd), "rb") as stream:
                data = stream.read()
            file_tree.atomic_bytes(target, data, mode=0o440)
    for relative in reversed(directories):
        target = Path(path) / relative
        if target.lstat().st_uid == os.getuid():
            target.chmod(0o550)


def _record_value(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return default


def _dynamic_method_records(root: Path) -> dict[str, object]:
    static = {
        "prepared.json", "wiki_manifest.json", "config.json", "mode_manifest.json",
        "analyzer_manifest.json", "prompt_templates.json", "initial_run_state.json",
        "collection.json", "wiki_verification.json",
    }
    records = {}
    method_root = root / "method/ptomni"
    if not method_root.is_dir():
        return records
    for path in sorted(method_root.rglob("*")):
        if (not path.is_file() or path.name in static
                or path.relative_to(method_root).parts[0] == "rounds"):
            continue
        relative = path.relative_to(root).as_posix()
        if path.suffix == ".json":
            try:
                records[relative] = json.loads(path.read_text(encoding="utf-8"))
                continue
            except (OSError, UnicodeError, json.JSONDecodeError):
                pass
        try:
            records[relative] = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
    return records


def preflight(request):
    request = _mapping(request, "request", ("experiment",))
    experiment = _mapping(request["experiment"], "experiment", ("optimizer",))
    optimizer = _mapping(experiment["optimizer"], "optimizer", ("backend",))
    if optimizer["backend"] != "pi":
        raise ConfigError("ptomni supports only Pi")
    profile_name = optimizer.get("profile", "default")
    profile = recording.prepare_profile(provider.configure(
        load_profile("pi", profile_name), DIRECTORY))
    backend = get_adapter("pi").preflight(profile)
    for path in (DIRECTORY / "contracts.py", DIRECTORY / "role_session.py", DIRECTORY / "tools.py",
                 DIRECTORY / "prompts.py", DIRECTORY / "wiki_reader.py", DIRECTORY / "analyzer_adapter.py",
                 DIRECTORY / "analyzer_manifest.json",
                 DIRECTORY / "bridge/pi_analyzer.ts", DIRECTORY / "pto_analyzer/profile.py",
                 DIRECTORY / "pto_analyzer/toolset.py"):
        if not path.is_file():
            raise BackendUnavailable("PTOmni runtime resource is missing")
    try:
        inventory(ROOT / "pto_wiki/pypto_wiki")
    except (OSError, ValueError) as error:
        raise BackendUnavailable("PTOmni Wiki source is unavailable") from error
    return {"schema_version": 1, "profile": profile, "backend": backend.to_dict(),
            "optimizer_metadata": {"command": profile["argv"], "tool_version": backend.version}}


def prepare(request):
    context, session_root, workspace, case_id = _context(request)
    preflight_result = _mapping(request.get("preflight"), "preflight", ("profile", "backend"))
    profile = _mapping(preflight_result["profile"], "Pi profile", ("backend", "sha256"))
    if profile["backend"] != "pi":
        raise MethodError("preflight did not select Pi")
    try:
        provider.prepare(profile, session_root,
                        gateway=isolation.enabled() and bool(profile.get("mode_provider")))
        wiki = freeze_wiki(ROOT / "pto_wiki/pypto_wiki", session_root, workspace)
        resources_root = session_root / "method/resources"
        if resources_root.exists():
            readonly(resources_root)
    except WikiError as error:
        raise MethodError("PTOmni Wiki snapshot could not be prepared", "infrastructure_error") from error
    state = _initial_run_state(context, session_root, workspace, case_id)
    mode_manifest = _mode_manifest()
    analyzer_manifest = json.loads((DIRECTORY / "analyzer_manifest.json").read_text(encoding="utf-8"))
    role_names = ("Lead", "Compute", "Dataflow", "Schedule", "Assembler", "Curator", "Challenger")
    prompt_templates = {role: role_prompt(role, {}) for role in role_names}
    config = {
        "schema_version": 1, "run_id": state.run_id, "session_id": state.session_id,
        "case_id": case_id, "profile_sha256": profile["sha256"], "backend": preflight_result["backend"],
        "initial_workspace_id": workspace.name,
    }
    method_records = {
        "method/ptomni/prepared.json": {
            "schema_version": 1, "session_id": context["session_id"], "case_id": case_id,
            "profile_sha256": profile["sha256"], "status": "prepared",
        },
        "method/ptomni/wiki_manifest.json": wiki,
        "method/ptomni/config.json": config,
        "method/ptomni/mode_manifest.json": mode_manifest,
        "method/ptomni/analyzer_manifest.json": analyzer_manifest,
        "method/ptomni/prompt_templates.json": prompt_templates,
        "method/ptomni/initial_run_state.json": state.to_dict(),
    }
    return {"schema_version": 1, "records": method_records,
            "archives": {"wiki_resources": "method/resources"}}


def run(request, *, role_session_factory=None, runner_factory=None):
    context, session_root, _, case_id = _context(request)
    preflight_result = _mapping(request.get("preflight"), "preflight", ("profile",))
    profile = _mapping(preflight_result["profile"], "Pi profile", ("backend",))
    if profile["backend"] != "pi":
        raise MethodError("preflight did not select Pi")
    frozen = _record_value(session_root / "method/ptomni/config.json")
    if (not isinstance(frozen, dict) or frozen.get("session_id") != context["session_id"]
            or frozen.get("case_id") != case_id or frozen.get("profile_sha256") != profile.get("sha256")):
        raise MethodError("PTOmni prepared configuration does not match this Session", "infrastructure_error")
    changes = _mode_source_changes(session_root)
    if changes:
        return {"schema_version": 1, "status": "incomplete", "reason": "mode_source_changed",
                "changed_sources": changes}
    initial = (_record_value(session_root / "method/ptomni/initial_run_state.json")
               or _record_value(session_root / "method/ptomni/run_state.json"))
    if initial is None:
        raise MethodError("PTOmni initial RunState is unavailable", "infrastructure_error")
    records = Records(session_root)
    state = records.initialize(initial)
    if state.round_status == "closed" and state.stop_status != "continue":
        return {"schema_version": 1, "status": "closed", "stop_status": state.stop_status}
    try:
        roles = (role_session_factory or RoleSession)(profile, session_root, records.root)
        host = Host(records, roles) if runner_factory is None else Host(records, roles, runner_factory=runner_factory)
        max_rounds = request["context"].get("budget", {}).get("max_hardware_actions", 1) + 1
        completed = []
        for _ in range(max_rounds):
            result = host.run_round()
            completed.append(result)
            current = records.read_run_state()
            if (result.get("status") != "closed" or result.get("stop_status") not in (None, "continue")
                    or current.stop_status != "continue"):
                break
        else:
            return {"schema_version": 1, "status": "incomplete", "reason": "round_guard_exhausted",
                    "rounds_completed": len(completed)}
        current = records.read_run_state()
        return {"schema_version": 1, "status": completed[-1].get("status", "incomplete"),
                "stop_status": current.stop_status, "rounds_completed": len(completed)}
    except (RecordsError, OSError) as error:
        raise MethodError("PTOmni Host could not complete the Run", "infrastructure_error") from error


def collect(request):
    context, session_root, _, case_id = _context(request)
    state = _record_value(session_root / "method/ptomni/run_state.json")
    memory_path = session_root / "method/ptomni/CASE_MEMORY.md"
    memory = memory_path.read_text(encoding="utf-8") if memory_path.is_file() else ""
    reads_path = session_root / "method/ptomni/profile_reads.jsonl"
    reads = reads_path.read_text(encoding="utf-8") if reads_path.is_file() else ""
    wiki = _record_value(session_root / "method/ptomni/wiki_manifest.json")
    wiki_verification = verify_wiki(wiki) if isinstance(wiki, dict) else {
        "unchanged": False, "mismatches": ["manifest_unavailable"], "content_sha256": None,
    }
    source_changes = _mode_source_changes(session_root)
    run_status = "not_started" if state is None else state.get("round_status", "invalid")
    if run_status == "curating":
        archive_status = "incomplete_curator"
    elif request.get("close_reason") in {"user_interrupt", "optimizer_nonzero_exit"}:
        archive_status = "interrupted"
    else:
        archive_status = "recorded"
    if not wiki_verification["unchanged"]:
        archive_status = "incomplete_wiki"
    records = {
        "method/ptomni/collection.json": {
            "schema_version": 1, "session_id": context["session_id"], "case_id": case_id,
            "status": archive_status, "run_status": run_status,
            "close_reason": request.get("close_reason"), "mode_source_changes": source_changes,
            "wiki_verification": wiki_verification,
        },
        "method/ptomni/wiki_verification.json": wiki_verification,
    }
    records.update(_dynamic_method_records(session_root))
    archives = {name: relative for name, relative in (
        ("ptomni_rounds", "method/ptomni/rounds"),
        ("ptomni_native_sessions", "agent/native"),
        ("ptomni_agent_configuration", "agent/pi-config"),
        ("wiki_resources", "method/resources"),
    ) if (session_root / relative).exists()}
    for relative in archives.values():
        _readonly_archive(session_root / relative)
    recording_status = "recorded" if archive_status in {"recorded", "interrupted", "incomplete_curator"} else "missing"
    return {"schema_version": 1, "records": records, "archives": archives,
            "recording": {"status": recording_status, "run_status": run_status,
                          "close_reason": request.get("close_reason")}}


def _emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False))


def main():
    try:
        if len(sys.argv) != 3:
            raise MethodError("expected operation and request path")
        operation, filename = sys.argv[1:]
        if operation not in {"preflight", "prepare", "run", "collect"}:
            raise MethodError("unknown method operation")
        try:
            request = json.loads(Path(filename).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise MethodError("request file is unavailable or invalid") from error
        if operation == "run":
            result = run(request)
            return result if type(result) is int else 0
        result = {"preflight": preflight, "prepare": prepare, "collect": collect}[operation](request)
        _emit(result)
        return 0
    except (MethodError, ConfigError, BackendUnavailable) as error:
        _emit({"schema_version": 1, "error_code": error.error_code,
               "message": str(error)})
        return 2 if error.error_code == "invalid_request" else 5
    except Exception:
        _emit({"schema_version": 1, "error_code": "infrastructure_error",
               "message": "PTOmni participant operation failed"})
        return 5


if __name__ == "__main__":
    raise SystemExit(main())
