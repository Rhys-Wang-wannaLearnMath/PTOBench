"""Candidate workspace creation and workspace metadata helpers."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import uuid
from pathlib import Path
import grp

import common
import file_tree
import inspect_environment
import profile_modes
import tuning


def _case_files(case_dir: Path, case: dict) -> dict[str, Path]:
    return {
        "case.json": case_dir / "case.json",
        "config.py": case_dir / case["config"],
        "comparator.json": case_dir / case["comparator"],
    }


def _readonly(path: Path) -> None:
    share_gid = grp.getgrnam("ptobench-share").gr_gid
    entries = file_tree.scan_tree(path, reject_special=True)
    for relative, entry in entries.items():
        if entry["kind"] == "file":
            with file_tree.open_file(path / relative) as descriptor:
                os.fchown(descriptor, -1, share_gid)
                os.fchmod(descriptor, 0o640)
        elif entry["kind"] == "directory":
            with file_tree.open_directory(path / relative) as descriptor:
                os.fchown(descriptor, -1, share_gid)
                os.fchmod(descriptor, 0o750)


def _reference_summary(sealed: Path) -> dict:
    certification = common.read_json(sealed / "certification.json")
    result = {"schema_version": 1, "status": certification.get("status", "pending")}
    performance = sealed / "ref_performance.json"
    if performance.exists():
        data = common.read_json(performance)
        result["reference_performance"] = {
            name: values.get("median_effective_us")
            for name, values in data.get("fixtures", {}).items()
            if "median_effective_us" in values
        }
        result["compiler_tuning"] = data.get("compiler_tuning", common.TUNING_DEFAULTS)
    return result


def _environment_summary(case: dict) -> dict:
    profile = common.read_json(
        common.BENCHMARK_ROOT / "environments" / f"{case['environment']}.json"
    )
    return {"profile": profile["name"], "platform": profile["platform"],
            "device": profile.get("device", 0), "runtime": profile.get("runtime", {}),
            "hardware": inspect_environment.collect_hardware(profile)}


def _readme(case: dict, enabled_profiles: dict[str, dict[str, str]], *,
            profile_strategy=None, capabilities=None) -> str:
    profile_commands = ""
    diagnostics = ""
    output_description = (
        "`.benchmark_outputs/` contains read-only result and diagnostic copies produced by the CLI. "
        "The CLI refreshes these files after each action."
    )
    # The guide needs policy permissions, not a second environment lookup.
    capabilities = capabilities or tuning.agent_capabilities(case, {}, {})
    controls = capabilities['options']
    tuning_rows = '\n'.join(
        f"| `{name}` | {'compile optimization' if spec['stage'] == 'compile' else 'runtime scheduling'} | {spec['type']}; {spec['unit']} | `{json.dumps(spec['default'])}` | `{json.dumps(spec['values'])}` | {spec['description']} {spec['restrictions']} |"
        for name, spec in controls.items() if spec['editable'])
    verification = capabilities['default_configuration_validation']['status']
    if enabled_profiles:
        profile_commands = "\n".join(
            f"| `ptobench profile{'' if name == 'combined' else ' ' + name} .` | {values['description']} | 1 per accepted action | "
            f"`.benchmark_outputs/{(profile_modes.COMBINED_PUBLIC_TO_INTERNAL if name == 'combined' else profile_modes.PUBLIC_TO_INTERNAL)[name]}/` |"
            for name, values in enabled_profiles.items()
        ) + "\n"
        diagnostics = " Profile does not check output correctness. Use `ptobench evaluate` to check correctness and clean latency."
        output_description = (
            "`.benchmark_outputs/` contains read-only result and diagnostic copies produced by the CLI. "
            "`evaluate` writes clean measurement results; `profile` writes diagnostic outputs. "
            "The CLI refreshes these files after each action."
        )
    return f"""# Benchmark workspace

Optimize Case `{case['case_id']}`: minimize latency while preserving correctness.
Candidate entry: `candidate/{case['module']}::{case['entry']}`. Preserve the inputs, outputs,
shapes, dtypes and comparison rules in the public contract below.
Edit the Candidate Python files and local helpers under `candidate/`, plus the
supported options in `candidate/tuning.json`. You may also create, edit, rename
or delete notes, reports and other ordinary files under `candidate/`; these files
are copied with the Candidate, except for excluded caches and metadata.
The task contract is in
`.benchmark_context/`. Use the PTOBench CLI from this registered workspace to
evaluate changes and collect diagnostics.

## Files

The following files are read-only and relative to `.benchmark_context/`:

| File | Purpose |
| --- | --- |
| `case.json`, `config.py`, `comparator.json` | Case description, fixed inputs/outputs/configuration and correctness rules. |
| `reference.json` | Certified baseline latency in microseconds; no initial evaluation is required. |
| `environment.json` | Case environment and a structured host hardware snapshot (CPU, memory and assigned accelerator specifications). NPU specifications are queried when this workspace is created; live utilization is not included. |
| `tuning_capabilities.json` | Per-Case tuning permissions and inherited defaults. |
| `TOOLCHAIN_GUIDE.md` | Concise recipes for 4-layer `tuning.json` v2 switches, `.pto`/`.cpp` IR overrides, sparse `candidate/toolchain/` overlays, and 0-budget `ptobench-toolchain` CPU commands. |
| `workspace.json` | Current workspace path, entry and parent workspace. |
| `starting_point/` | Source copy from when this workspace was created. |

`candidate/tuning.json` is editable workspace configuration:

| Parameter | Stage | Type; unit | Default | Allowed values | Effect and applicability |
| --- | --- | --- | --- | --- | --- |
{tuning_rows}

The listed options are the values available in `tuning.json`; the set and defaults
vary by Case. Reference and baseline measurements use the registered defaults.
Default Candidate correctness and clean baseline
verification: **{verification}**. After changing Candidate source or tuning,
run `ptobench evaluate .` to verify correctness and measure clean latency.
`enable_dep_gen` is a separate diagnostic option. If `tuning.json` is absent,
the defaults apply.

{output_description}

## Commands

| Command | Purpose | Hardware-action budget cost | Output |
| --- | --- | ---: | --- |
| `ptobench evaluate .` | Check correctness and measure clean latency/speedup against the baseline. | 1 per accepted action | `.benchmark_outputs/clean/` & `latest_ir/` |
{profile_commands}| `ptobench fork .` | Copy implementation into a new registered workspace; returns its absolute path. | 0; recorded as a Session operation | New workspace |
| `ptobench-toolchain compile .` | 0-budget offline CPU compile check (`ir.compile` + `ptoas` + `ccec`) and IR preview. | 0 | `.toolchain_build/ir_preview/` |

Replace `.` with another registered workspace path, or omit it to use the current
directory. Use a workspace root, not a subdirectory. After fork, edit and evaluate the returned workspace;
its changes are independent of the parent. `ptobench --help` shows available commands.
Hardware-action budget: 1 per accepted `ptobench evaluate` or `ptobench profile`. A failed or interrupted accepted action still consumes one; rejected requests consume none. When it reaches zero, further Evaluate, Profile and Fork requests are rejected. Fork costs 0 and is recorded as a Session operation.

## Read feedback

Each command ends with JSON: `status` is PASS, FAIL or REJECTED; `error_code` and
`message` explain failures. `latency_us` is Candidate median latency in microseconds
(lower is better); `remaining_hardware_actions` reports the remaining hardware-action budget.
Fork returns `workspace`, the new registered root.{diagnostics}
In the output directory, `latest_result.json` contains correctness, raw samples,
speedup (higher is better) and available artifact/build paths.
`latest_session_result.json` contains the command status, latency and budget feedback.
Use the returned artifact/build paths to locate detailed compiler and diagnostic files.
"""


def _toolchain_guide(case: dict) -> str:
    """Concise full-stack interface & workflow reference (<= 160 lines)."""
    return f"""# Full-Stack Toolchain Guide (`{case['case_id']}`)

All 4 layers of the Ascend NPU software stack are open to optimization inside this workspace while preserving exact public I/O shapes, dtypes, and numerical correctness. Clean read-only upstream sources are mounted at `../../pto_stack_src/` (also exported as `$PTOBENCH_STACK_SRC_ROOT`: `pypto_python`, `pypto_cpp`, `pto_isa`, `simpler`), and CPU compilers (`ptoas`, `ccec`, `g++`, `cmake`, `aarch64-target-linux-gnu-g++`) are on `PATH` for 0-budget offline checks (`ptoas --help`, `ccec --help`).

## 1. Optimization Decision Matrix (Bottleneck Signal -> Stack Layer)

| Level | Edit Location | Best Used For | Bottleneck Signal -> When to Dive Here | Rebuild Cost |
| :--- | :--- | :--- | :--- | :--- |
| **L1: Algorithm / Schedule** | `candidate/{case['module']}` | Tiling, fusion, data layout, UB/L0 double-buffering, parallel loops, collective overlap | High total compute/memory traffic, low Cube/Vec occupancy, suboptimal tile sizes or loop fusion | ~5s (`ir.compile` + `ccec`) |
| **L2: 4-Layer Flags & Runtime** | `candidate/tuning.json` | PyPTO planner/passes/strategy/runtime, `ptoas` v0.60 sync/reuse flags, `ccec`/`-mllvm` flags, Simpler ring/AICPU sizing | Sync/barrier stalls (`ptoas_flags`), suboptimal kernel codegen (`ccec_*_flags`), AICPU/ring dispatch gaps (`simpler`) | 0–5s |
| **L3: Generated IR Override** | `candidate/ir_override/artifact/` | Hand-tuning `.pto` MLIR, `.cpp` AICore/AIV CCE kernels, or `orchestration/*.cpp` | Inspecting `.benchmark_outputs/latest_ir/` shows redundant syncs, loads, or codegen limits the Python DSL cannot express | 2–5s |
| **L4: Toolchain Source Overlay** | `candidate/toolchain/<layer>/` | Editing PyPTO Python/C++ passes (`pypto_python`, `pypto_cpp`), PTO-ISA headers (`pto_isa`), or Simpler runtime (`simpler`) | Systemic compiler pass, instruction macro, or AICPU/device scheduler overhead persisting after L1/L2 tuning | `pypto_python`: 0s; `pto_isa`: ~2s; `simpler`: ~15s cold / ~2s incr; `pypto_cpp`: ~22s |

## 2. `candidate/tuning.json` (Schema v2)

Legacy flat keys (`memory_planner`, `analyze_auto_scopes_for_deps`, `ring_task_window`, `ring_heap`, `ring_dep_pool`, `aicpu_thread_num`) remain supported. You may group options across all 4 layers:

```json
{{
  "pypto": {{
    "memory_planner": "PYPTO",
    "analyze_auto_scopes_for_deps": false,
    "enable_pypto_l0c_double_buffer": true,
    "strategy": "Default",
    "runtime": "tensormap_and_ringbuffer",
    "verification_level": "BASIC",
    "disabled_passes": [],
    "pass_options": {{}}
  }},
  "ptoas_flags": ["--enable-insert-sync", "--plan-memory-impl=modern"],
  "ccec_flags": ["-O3"],
  "ccec_aic_flags": [],
  "ccec_aiv_flags": [],
  "orch_cxx_flags": ["-O3"],
  "simpler": {{
    "ring_task_window": 16384,
    "ring_heap": 1073741824,
    "ring_dep_pool": 65536,
    "aicpu_thread_num": 4,
    "num_sub_workers": 1,
    "reset_persistent_windows": true,
    "runtime_env": {{"PTO2_RING_SMP": "1"}}
  }},
  "ir_override": {{
    "enabled": false,
    "mode": "artifact",
    "force_ptoas": false
  }}
}}
```

Notes:
- `pypto`: `memory_planner` accepts `PYPTO` | `DSA_RP` | `PTOAS`; `runtime` accepts `tensormap_and_ringbuffer` | `host_build_graph`; `strategy` accepts `"Default"` or a custom `OptimizationStrategy` defined in `candidate/toolchain/pypto_python/`.
- `ptoas_flags`: passing an alternative sync flag (e.g. `--enable-graph-sync-solver`, `--enable-bufid_sync`) automatically strips the default `--enable-insert-sync`. Run `ptoas --help` to inspect all supported flags.
- `ccec_*_flags` / `orch_cxx_flags`: safe optimization and `-mllvm` flags are allowed; file-output/include/plugin injection flags (`-o`, `-I`, `-L`, `-fplugin`) are rejected.
- `simpler`: `aicpu_thread_num` (`0` or `2..16`), `num_sub_workers` (`0..16`), `ring_task_window`/`ring_heap`/`ring_dep_pool` (int or 4-tuple), and `runtime_env` (`PTO2_RING_SMP`) apply to both single-card (L2) and multi-card (L3) cases.

## 3. Inspecting & Hand-Editing `.pto` / `.cpp` IR (`ir_override`)

After any `ptobench evaluate .`, readable IR (`ptoas/*.pto`, `kernels/{{aic,aiv}}/*.cpp`, `orchestration/*.cpp`, `kernel_config.py`) is mirrored read-only to `.benchmark_outputs/latest_ir/`. Generate or inspect IR at **0 hardware budget** with `ptobench-toolchain compile .` (written to `.toolchain_build/ir_preview/`).

Workflow:
```bash
# 1. Lock readable IR into candidate/ir_override/artifact/ + SHA-256 ir_manifest.json (sets ir_override.enabled=true)
ptobench-toolchain lock-ir .

# 2. Edit either:
#    - candidate/ir_override/artifact/ptoas/*.pto  -> automatically re-runs ptoas and splices into kernels/*.cpp
#    - candidate/ir_override/artifact/kernels/*/*.cpp or orchestration/*.cpp -> compiles directly with ccec/g++
#    (SHA-256 tracking distinguishes edited .pto vs edited .cpp reliably across snapshots.)

# 3. Verify compilation on CPU at 0 hardware budget before spending an NPU evaluation
ptobench-toolchain compile .
ptobench evaluate .
```

**IMPORTANT**: While `"ir_override": {{"enabled": true}}`, edits to `candidate/*.py` are **ignored** during compilation; edit files inside `candidate/ir_override/artifact/` directly, or set `"enabled": false` in `candidate/tuning.json` to return to normal `candidate/*.py` compilation.

## 4. Sparse Toolchain Source Overlays (`candidate/toolchain/`)

Keep `candidate/toolchain/` sparse (only files you modify; unmodified files are inherited automatically and `0` files means `0.00s` overhead).

```bash
# Inspect clean upstream sources (read-only)
ls ../../pto_stack_src/   # or: ls "$PTOBENCH_STACK_SRC_ROOT"

# Copy a file into candidate/toolchain/<layer>/ for editing
# Layers: pypto_python | pypto_cpp (pypto-core) | pto_isa (pto-isa) | simpler
ptobench-toolchain checkout pto-isa include/pto/npu/a2a3/TAdd.hpp .
ptobench-toolchain checkout simpler src/a2a3/runtime/tensormap_and_ringbuffer/runtime/scheduler/scheduler_dispatch.cpp .

# Check diffs and status at any time
ptobench-toolchain diff .
ptobench-toolchain status .

# Local incremental C++ build check at 0 hardware budget (stored in .toolchain_build/, excluded from snapshots)
ptobench-toolchain build simpler .
ptobench-toolchain build pypto-core .

# Full CPU compile check (ir.compile + ptoas + ccec) at 0 hardware budget
ptobench-toolchain compile .
```

## 5. Measurement Contract Reminder

Official `evaluate` timing is measured externally by a trusted CANN runtime referee on real NPU hardware with pre-staged HBM buffers, pre-round output buffer poisoning, and secret-round + final-round numerical validation. Latency only improves when genuine on-device execution becomes faster while producing bit-accurate / tolerance-compliant outputs every round.
"""


def _assert_destination(destination: Path) -> None:
    if destination.exists() and any(destination.iterdir()):
        raise SystemExit(f"workspace is not empty: {destination}")


def _ensure_tuning(destination: Path, case: dict | None = None) -> None:
    """Create the editable tuning file for newly initialized workspaces."""
    path = destination / "candidate" / "tuning.json"
    if path.exists():
        if not path.is_file() or path.is_symlink():
            raise InvalidWorkspaceError(f"tuning.json is not a regular file: {path}")
        return
    data = (json.dumps(common.tuning_defaults(case) if case else common.TUNING_DEFAULTS,
                       indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    file_tree.atomic_bytes(path, data, mode=0o660)


CANDIDATE_EXCLUDES = frozenset({
    ".benchmark_context", ".benchmark_outputs", ".git", ".gitkeep", ".pytest_cache", ".toolchain_build", "__pycache__",
})


class InvalidWorkspaceError(ValueError):
    error_code = "invalid_workspace"


def _source_entries(source: Path, *, excluded_paths=frozenset(),
                    best_effort: bool = False,
                    skipped_paths: list[str] | None = None,
                    skipped_versions: dict[str, tuple[int, ...]] | None = None) -> dict[str, dict]:
    entries = file_tree.scan_tree(source, excluded_names=CANDIDATE_EXCLUDES,
                                  reject_special=True, excluded_paths=excluded_paths,
                                  skip_unreadable=best_effort, skipped_paths=skipped_paths,
                                  skipped_versions=skipped_versions)
    if entries[""]["kind"] != "directory":
        raise InvalidWorkspaceError(f"Candidate source is not a directory: {source}")
    return entries


def candidate_root(source: Path) -> Path:
    """Return the Candidate payload root for a workspace or legacy seed."""
    source = file_tree.absolute_path(source)
    candidate = source / "candidate"
    if candidate.is_dir() and not candidate.is_symlink():
        return candidate
    return source


def _candidate_entries(source: Path, *, excluded_paths=frozenset(),
                       best_effort: bool = False,
                       skipped_paths: list[str] | None = None,
                       skipped_versions: dict[str, tuple[int, ...]] | None = None) -> dict[str, dict]:
    return _source_entries(candidate_root(source), excluded_paths=excluded_paths,
                            best_effort=best_effort, skipped_paths=skipped_paths,
                            skipped_versions=skipped_versions)


def _source_manifest(entries: dict[str, dict]) -> dict:
    files = [
        {"path": path, "sha256": entry["sha256"]}
        for path, entry in sorted(entries.items()) if entry["kind"] == "file"
    ]
    serialized = json.dumps(files, ensure_ascii=False, sort_keys=True,
                            separators=(",", ":")).encode("utf-8")
    return {"schema_version": 1, "files": files,
            "directories": sorted(path for path, entry in entries.items()
                                  if entry["kind"] == "directory"),
            "content_sha256": hashlib.sha256(serialized).hexdigest()}


def source_manifest(source: Path, *, best_effort: bool = False,
                    skipped_paths: list[str] | None = None,
                    skipped_versions: dict[str, tuple[int, ...]] | None = None) -> dict:
    """Canonical source inventory/hash shared by staging and Snapshots."""
    try:
        skipped = []
        versions = {}
        entries = _candidate_entries(file_tree.absolute_path(source), best_effort=best_effort,
                                     skipped_paths=skipped,
                                     skipped_versions=versions)
        if best_effort:
            rescanned_skipped = []
            rescanned_versions = {}
            rescanned = _candidate_entries(file_tree.absolute_path(source), best_effort=True,
                                           skipped_paths=rescanned_skipped,
                                           skipped_versions=rescanned_versions)
            if (entries != rescanned or skipped != rescanned_skipped
                    or versions != rescanned_versions):
                raise file_tree.TreeChangedError('Candidate source changed during verification')
            if skipped_versions is not None:
                skipped_versions.clear()
                skipped_versions.update(rescanned_versions)
        elif skipped_versions is not None:
            skipped_versions.clear()
            skipped_versions.update(versions)
        if skipped_paths is not None:
            skipped_paths.extend(skipped)
        return _source_manifest(entries)
    except (OSError, UnicodeError, file_tree.UnsafeTreeError, file_tree.TreeChangedError) as error:
        raise InvalidWorkspaceError(str(error)) from error


def _copy_source_file(source: Path, target: Path, entry: dict) -> None:
    with file_tree.open_file(source) as source_fd, \
            file_tree.open_parent(target) as (parent, name):
        before = os.fstat(source_fd)
        target_fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                            mode=0o600, dir_fd=parent)
        try:
            file_tree.copy_descriptor(source_fd, target_fd)
            if (file_tree.file_version(before) != file_tree.file_version(os.fstat(source_fd))
                    or file_tree.descriptor_sha256(target_fd) != entry["sha256"]):
                raise file_tree.TreeChangedError(f"Candidate changed during copy: {source}")
            os.fchmod(target_fd, entry["mode"])
        finally:
            os.close(target_fd)


def _copy_source_tree(source: Path, staging: Path, entries: dict[str, dict]) -> None:
    directories = [path for path, entry in entries.items() if entry["kind"] == "directory"]
    for relative in sorted(directories, key=lambda path: (path.count("/"), path)):
        with file_tree.open_directory(staging / relative, create=True):
            pass
    for relative, entry in sorted(entries.items()):
        if entry["kind"] == "file":
            _copy_source_file(source / relative, staging / relative, entry)
    for relative in sorted(directories, key=lambda path: path.count("/"), reverse=True):
        with file_tree.open_directory(staging / relative) as descriptor:
            os.fchmod(descriptor, entries[relative]["mode"])


def _copy_tree(source: Path, destination: Path, *, max_retries: int, candidate: bool,
               best_effort: bool = False,
               skipped_paths: list[str] | None = None,
               skipped_versions: dict[str, tuple[int, ...]] | None = None) -> dict:
    """Copy a stable tree without publishing partial data."""
    source, destination = map(file_tree.absolute_path, (source, destination))
    if type(max_retries) is not int or not 0 <= max_retries <= 3:
        raise InvalidWorkspaceError("max_retries must be an integer from 0 to 3")
    if destination == source or source.is_relative_to(destination):
        raise InvalidWorkspaceError("Candidate source and destination overlap")
    if destination.is_relative_to(source):
        first = destination.relative_to(source).parts[0]
        if first not in CANDIDATE_EXCLUDES:
            raise InvalidWorkspaceError("destination is inside the Candidate source")
    scan_source = candidate_root(source) if candidate else source
    scan = _candidate_entries if candidate else _source_entries
    try:
        with file_tree.open_directory(destination.parent, create=True) as parent:
            for attempt in range(max_retries + 1):
                staging_name = f".{destination.name}.copy_{uuid.uuid4().hex}"
                os.mkdir(staging_name, mode=0o700, dir_fd=parent)
                staging = destination.parent / staging_name
                try:
                    skipped = []
                    skipped_version = {}
                    entries = scan(scan_source, best_effort=best_effort,
                                   skipped_paths=skipped,
                                   skipped_versions=skipped_version)
                    _copy_source_tree(scan_source, staging, entries)
                    rescanned_skipped = []
                    rescanned_versions = {}
                    rescanned = scan(scan_source, best_effort=best_effort,
                                     skipped_paths=rescanned_skipped,
                                     skipped_versions=rescanned_versions)
                    if (entries != rescanned or skipped != rescanned_skipped
                            or skipped_version != rescanned_versions
                            or entries != scan(staging)):
                        raise file_tree.TreeChangedError("Candidate source changed during copy")
                    try:
                        target = os.stat(destination.name, dir_fd=parent, follow_symlinks=False)
                    except FileNotFoundError:
                        pass
                    else:
                        if not stat.S_ISDIR(target.st_mode):
                            raise InvalidWorkspaceError(f"target is not a real directory: {destination}")
                        with file_tree.open_directory(destination) as descriptor:
                            if os.listdir(descriptor):
                                raise InvalidWorkspaceError(f"workspace is not empty: {destination}")
                    manifest = _source_manifest(entries)
                    os.rename(staging_name, destination.name, src_dir_fd=parent, dst_dir_fd=parent)
                    if skipped_paths is not None:
                        skipped_paths.extend(skipped)
                    if skipped_versions is not None:
                        skipped_versions.clear()
                        skipped_versions.update(skipped_version)
                    return manifest
                except (file_tree.TreeChangedError, FileNotFoundError, PermissionError) as error:
                    if attempt == max_retries:
                        raise InvalidWorkspaceError(f"Candidate could not be copied stably: {error}") from error
                finally:
                    file_tree.remove_at(parent, staging_name)
    except (OSError, UnicodeError, file_tree.UnsafeTreeError) as error:
        raise InvalidWorkspaceError(str(error)) from error


def copy_candidate_tree(source: Path, destination: Path, *, max_retries: int = 3,
                        best_effort: bool = False,
                        skipped_paths: list[str] | None = None,
                        skipped_versions: dict[str, tuple[int, ...]] | None = None) -> dict:
    """Copy Candidate files, excluding task/results, metadata and caches."""
    return _copy_tree(source, destination, max_retries=max_retries, candidate=True,
                      best_effort=best_effort, skipped_paths=skipped_paths,
                      skipped_versions=skipped_versions)


def copy_tree(source: Path, destination: Path, *, max_retries: int = 3) -> dict:
    """Copy a general artifact tree using the same stable publication checks."""
    return _copy_tree(source, destination, max_retries=max_retries, candidate=False)


def write_context(case_dir: Path, sealed: Path, case: dict, destination: Path,
                  parent_workspace: Path | None = None,
                  workspace_path: Path | None = None, *, enabled_profiles=None,
                  profile_strategy=None) -> None:
    metadata = destination / ".benchmark_context"
    with file_tree.open_directory(metadata, create=True):
        pass
    copy_candidate_tree(destination, metadata / "starting_point" / "candidate")
    available = profile_modes.public_enabled_modes(profile_strategy)
    enabled_profiles = (available if enabled_profiles is None else
                        {name: available[name] for name in enabled_profiles if name in available})
    for name, source in _case_files(case_dir, case).items():
        with file_tree.open_file(source) as descriptor:
            with os.fdopen(os.dup(descriptor), "rb") as reader:
                file_tree.atomic_bytes(metadata / name, reader.read())
    binding = {
        "schema_version": 1, "case_id": case["case_id"],
        "candidate_module": case["module"], "entry": case["entry"],
        "workspace": str((workspace_path or destination).resolve()),
        "parent_workspace": str(parent_workspace.resolve()) if parent_workspace else None,
    }
    def write_json(name, value):
        data = (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        file_tree.atomic_bytes(metadata / name, data)

    write_json("workspace.json", binding)
    environment_summary = _environment_summary(case)
    performance_path = sealed / 'ref_performance.json'
    performance = common.read_json(performance_path) if performance_path.is_file() else {}
    current_identity = None
    if performance.get('tuning_identity'):
        from verify_tuning import identity
        current_identity = identity(case_dir, case)
    capabilities = tuning.agent_capabilities(case, environment_summary, performance, current_identity)
    reference = _reference_summary(sealed)
    reference['default_configuration_validation'] = capabilities['default_configuration_validation']
    write_json("reference.json", reference)
    write_json("environment.json", environment_summary)
    write_json("tuning_capabilities.json", capabilities)
    file_tree.atomic_bytes(metadata / "README.md", _readme(
        case, enabled_profiles, profile_strategy=profile_strategy,
        capabilities=capabilities).encode("utf-8"))
    file_tree.atomic_bytes(metadata / "TOOLCHAIN_GUIDE.md", _toolchain_guide(case).encode("utf-8"))
    _readonly(metadata)


def _normalize_candidate(path: Path) -> None:
    share_gid = grp.getgrnam("ptobench-share").gr_gid
    entries = file_tree.scan_tree(path, reject_special=True)
    for relative, entry in entries.items():
        candidate = path / relative
        if entry["kind"] == "file":
            with file_tree.open_file(candidate) as descriptor:
                os.fchown(descriptor, -1, share_gid)
                os.fchmod(descriptor, 0o660)
        elif entry["kind"] == "directory":
            with file_tree.open_directory(candidate) as descriptor:
                os.fchown(descriptor, -1, share_gid)
                os.fchmod(descriptor, 0o2770)


def publish_workspace_root(destination: Path) -> None:
    """Expose a Workspace root for private Agent temporaries with sticky entries."""
    share_gid = grp.getgrnam("ptobench-share").gr_gid
    with file_tree.open_directory(destination) as descriptor:
        os.fchown(descriptor, -1, share_gid)
        os.fchmod(descriptor, 0o3770)


def _normalize_workspace(destination: Path, *, publish: bool = True) -> None:
    share_gid = grp.getgrnam("ptobench-share").gr_gid
    _normalize_candidate(destination / "candidate")
    _readonly(destination / ".benchmark_context")
    outputs = destination / ".benchmark_outputs"
    with file_tree.open_directory(outputs, create=True):
        pass
    _readonly(outputs)
    with file_tree.open_directory(destination) as descriptor:
        os.fchown(descriptor, -1, share_gid)
        os.fchmod(descriptor, 0o3770 if publish else 0o700)


def validate_workspace(destination: Path, *, root_mode: int,
                       workspace_path: Path | None = None,
                       parent_workspace: Path | None = None,
                       case_id: str | None = None,
                       verify_candidate: bool = True,
                       compare_starting: bool = True) -> dict | None:
    """Validate a complete, unpublished real Workspace and its DAC contract."""
    destination = file_tree.absolute_path(destination)
    try:
        share_gid = grp.getgrnam('ptobench-share').gr_gid
    except KeyError as error:
        raise InvalidWorkspaceError('ptobench-share is unavailable') from error
    try:
        root_metadata = destination.lstat()
    except FileNotFoundError:
        return None
    required = ('candidate', '.benchmark_context', '.benchmark_outputs')
    for name in required:
        try:
            (destination / name).lstat()
        except FileNotFoundError:
            return None
    if (not stat.S_ISDIR(root_metadata.st_mode) or root_metadata.st_uid != os.getuid()
            or root_metadata.st_gid != share_gid or stat.S_IMODE(root_metadata.st_mode) != root_mode):
        raise InvalidWorkspaceError(f'Workspace root permissions are invalid: {destination}')
    for name in required:
        path = destination / name
        try:
            metadata = path.lstat()
        except FileNotFoundError:
            return None
        expected = 0o2770 if name == 'candidate' else 0o750
        if (not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.getuid()
                or metadata.st_gid != share_gid or stat.S_IMODE(metadata.st_mode) != expected):
            raise InvalidWorkspaceError(f'Workspace entry permissions are invalid: {name}')
    try:
        candidate_entries = (file_tree.scan_tree(destination / 'candidate', reject_special=True)
                             if verify_candidate else {})
        context_entries = file_tree.scan_tree(destination / '.benchmark_context', reject_special=True)
        output_entries = file_tree.scan_tree(destination / '.benchmark_outputs', reject_special=True)
    except PermissionError as error:
        raise InvalidWorkspaceError(f'Workspace contains an unreadable entry: {error.filename or destination}') from error
    for root, entries, directory_mode, file_mode in (
            (destination / 'candidate', candidate_entries, 0o2770, 0o660),
            (destination / '.benchmark_context', context_entries, 0o750, 0o640),
            (destination / '.benchmark_outputs', output_entries, 0o750, 0o640)):
        for relative, entry in entries.items():
            path = root / relative
            metadata = path.lstat()
            expected = directory_mode if entry['kind'] == 'directory' else file_mode
            if (metadata.st_uid != os.getuid() or metadata.st_gid != share_gid
                    or stat.S_IMODE(metadata.st_mode) != expected):
                raise InvalidWorkspaceError(f'Workspace subtree permissions are invalid: {path.relative_to(destination)}')
    try:
        binding = common.read_json(destination / '.benchmark_context/workspace.json')
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        raise InvalidWorkspaceError(f'Workspace Context is unreadable or malformed: {error}') from error
    if (not isinstance(binding, dict) or binding.get('workspace') != str(workspace_path or destination)
            or binding.get('parent_workspace') != (str(parent_workspace) if parent_workspace else None)
            or case_id is not None and binding.get('case_id') != case_id):
        raise InvalidWorkspaceError(f'Workspace Context binding does not match its registry: {destination}')
    candidate_hash = None
    if verify_candidate:
        candidate_hash = _source_manifest(_candidate_entries(destination / 'candidate'))
        if compare_starting:
            starting_hash = _source_manifest(_candidate_entries(destination / '.benchmark_context/starting_point'))
            if candidate_hash['content_sha256'] != starting_hash['content_sha256']:
                raise InvalidWorkspaceError(f'Workspace starting Candidate does not match its fork: {destination}')
    return {'candidate': candidate_hash, 'context': context_entries, 'outputs': output_entries}


def init_workspace(case_dir: Path, sealed: Path, case: dict, destination: Path, *,
                   publish: bool = True, **context_options) -> None:
    destination = file_tree.absolute_path(destination)
    if destination.is_symlink():
        raise InvalidWorkspaceError(f"workspace cannot be a symlink: {destination}")
    _assert_destination(destination)
    copy_candidate_tree(case_dir / case["workspace"], destination / "candidate")
    _ensure_tuning(destination, case)
    write_context(case_dir, sealed, case, destination, **context_options)
    _normalize_workspace(destination, publish=publish)


def fork_workspace(parent: Path, destination: Path) -> dict[str, str | None]:
    parent = file_tree.absolute_path(parent)
    destination_input = Path(destination)
    if destination_input.is_symlink():
        raise SystemExit(f"child workspace cannot be a symlink: {destination_input}")
    destination = file_tree.absolute_path(destination_input)
    if not parent.is_dir():
        raise SystemExit(f"not a benchmark workspace: {parent}")
    if not (parent / ".benchmark_context" / "workspace.json").is_file():
        raise SystemExit(f"not a benchmark workspace: {parent}")
    if destination == parent or destination.is_relative_to(parent):
        raise SystemExit("child workspace must not be the parent or inside the parent")
    _assert_destination(destination)
    try:
        with file_tree.open_file(parent / ".benchmark_context" / "workspace.json") as descriptor:
            with os.fdopen(os.dup(descriptor), "rb") as reader:
                binding = json.load(reader)
    except (OSError, file_tree.UnsafeTreeError) as error:
        raise InvalidWorkspaceError(str(error)) from error
    case_dir, sealed, case = common.resolve_case(binding["case_id"])

    with file_tree.open_directory(destination.parent, create=True) as descriptor:
        temporary_name = f".{destination.name}.fork_{uuid.uuid4().hex}"
        os.mkdir(temporary_name, mode=0o700, dir_fd=descriptor)
    temporary = destination.parent / temporary_name
    try:
        copy_candidate_tree(parent, temporary / "candidate")
        _ensure_tuning(temporary, case)
        write_context(case_dir, sealed, case, temporary, parent_workspace=parent,
                       workspace_path=destination)
        _normalize_workspace(temporary, publish=False)
        with file_tree.open_directory(destination.parent) as descriptor:
            os.rename(temporary_name, destination.name, src_dir_fd=descriptor, dst_dir_fd=descriptor)
        publish_workspace_root(destination)
    except BaseException:
        with file_tree.open_directory(destination.parent) as descriptor:
            file_tree.remove_at(descriptor, temporary_name)
        raise
    return {
        "case_id": case["case_id"],
        "parent_workspace": str(parent),
        "workspace": str(destination),
    }


def resolve_workspace(value: str | Path) -> tuple[Path, str]:
    workspace = Path(value).resolve()
    binding = common.read_json(workspace / ".benchmark_context" / "workspace.json")
    return workspace, binding["case_id"]


def artifact_dir(value: str | Path, profile_mode: str) -> Path:
    """Return the evaluator-owned artifact directory for one Workspace mode."""
    return Path(value).resolve() / ".benchmark_outputs" / profile_mode
