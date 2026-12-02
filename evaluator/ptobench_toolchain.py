#!/data1/home/ziruiwang/pypto-lib/.venv-official/bin/python
"""0-budget offline full-stack toolchain CLI for PTOBench Agent workspaces.

Subcommands:
  status   [workspace]                      Show overlays, ir_override, and tuning summary
  checkout <layer> <rel_path> [workspace]   Copy clean upstream source into candidate/toolchain/<layer>/
  diff     [layer] [workspace]              Show unified diff of candidate/toolchain/ vs clean source
  compile  [workspace] [--no-ccec]          0-budget CPU compile (ir.compile + ptoas + optional ccec)
  lock-ir  [workspace] [--from <dir>]       Lock readable IR into candidate/ir_override/artifact/
  build    <simpler|pypto-core> [workspace] Local incremental C++ build into .toolchain_build/
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

# Bootstrap helper import path when running mounted at /usr/local/bin/ptobench-toolchain or from evaluator/.
for _helper_dir in ('/usr/local/lib/ptobench/toolchain_eval', '/usr/local/lib/ptobench', str(Path(__file__).resolve().parent)):
    if Path(_helper_dir).is_dir() and _helper_dir not in sys.path:
        sys.path.insert(0, _helper_dir)

import fullstack_hooks
import ir_override
import toolchain_builder
import tuning as tuning_mod


LAYER_ALIASES = {
    'pypto_python': 'pypto_python',
    'pypto-python': 'pypto_python',
    'pypto': 'pypto_python',
    'pypto_cpp': 'pypto_cpp',
    'pypto-cpp': 'pypto_cpp',
    'pypto_core': 'pypto_cpp',
    'pypto-core': 'pypto_cpp',
    'pto_isa': 'pto_isa',
    'pto-isa': 'pto_isa',
    'simpler': 'simpler',
}


def _canonical_layer(name: str) -> str:
    key = name.strip().lower()
    if key not in LAYER_ALIASES:
        valid = ', '.join(sorted({'pypto_python', 'pypto_cpp', 'pto_isa', 'simpler'}))
        raise ValueError(f'unknown layer {name!r}; expected one of: {valid}')
    return LAYER_ALIASES[key]


def _resolve_workspace(raw: str | Path = '.') -> Path:
    ws = Path(raw).resolve()
    if (ws / 'candidate').is_dir() and (ws / '.benchmark_context').is_dir():
        return ws
    if ws.name == 'candidate' and (ws.parent / '.benchmark_context').is_dir():
        return ws.parent
    # Allow bare directory in unit tests that have candidate/
    if (ws / 'candidate').is_dir():
        return ws
    raise FileNotFoundError(f'not a PTOBench workspace (missing candidate/): {ws}')


def _ensure_group_accessible(root: Path) -> None:
    """Ensure Agent-created build outputs (e.g. from tempfile.mkdtemp 0o700) stay Broker-readable."""
    for dirpath, dirnames, filenames in os.walk(root):
        try:
            os.chmod(dirpath, os.stat(dirpath).st_mode | 0o070)
        except OSError:
            pass
        for fname in filenames:
            fpath = os.path.join(dirpath, fname)
            if not os.path.islink(fpath):
                try:
                    os.chmod(fpath, os.stat(fpath).st_mode | 0o060)
                except OSError:
                    pass


def _toolchain_build_dir(ws: Path) -> Path:
    preferred = ws / '.toolchain_build'
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        probe = preferred / '.writable_probe'
        probe.write_text('ok', encoding='utf-8')
        probe.unlink()
        return preferred
    except OSError:
        fallback = ws / 'candidate' / '.toolchain_build'
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _sandbox_stack_src_root(ws: Path | None = None) -> Path | None:
    env_root = os.environ.get('PTOBENCH_STACK_SRC_ROOT')
    if env_root:
        candidate = Path(env_root)
        if candidate.is_dir():
            return candidate
    if ws is not None:
        sibling = ws.parent.parent / 'pto_stack_src'
        if sibling.is_dir():
            return sibling
    return None


def _source_root_for_layer(layer: str, ws: Path | None = None) -> Path:
    stack_root = _sandbox_stack_src_root(ws)
    if stack_root is not None:
        sandbox_dir = stack_root / layer
        if sandbox_dir.is_dir():
            return sandbox_dir
    if layer == 'pypto_python':
        import pypto
        return Path(pypto.__file__).resolve().parent
    if layer == 'pypto_cpp':
        src_root, _ = toolchain_builder.default_pypto_roots()
        return src_root
    if layer == 'pto_isa':
        return toolchain_builder.default_pto_isa_root()
    if layer == 'simpler':
        return toolchain_builder.default_simpler_assets_root()
    raise ValueError(f'unsupported layer: {layer}')


def _validate_safe_rel_path(rel_str: str) -> Path:
    if not rel_str or rel_str.startswith('/') or rel_str.startswith('~'):
        raise ValueError(f'relative path required (absolute paths forbidden): {rel_str!r}')
    p = Path(rel_str)
    if p.is_absolute() or '..' in p.parts or any(part in ('', '.') for part in p.parts):
        raise ValueError(f'unsafe relative path: {rel_str!r}')
    return p


def _resolve_source_entry(layer: str, rel: Path, ws: Path | None = None) -> tuple[Path, Path]:
    """Resolve (base_root, source_path) safely within the clean layer root."""
    base = _source_root_for_layer(layer, ws=ws)
    # On host (outside sandbox), simpler python packages live outside _assets.
    if layer == 'simpler' and not (base / rel).exists():
        if rel.parts[0] == 'simpler_setup':
            alt_base = toolchain_builder.default_simpler_python_root().parent
            cand = alt_base / rel
            if cand.exists():
                base = alt_base
        elif rel.parts[0] == 'simpler':
            import simpler
            alt_base = Path(simpler.__file__).resolve().parent.parent
            cand = alt_base / rel
            if cand.exists():
                base = alt_base
    # Restrict forbidden upstream directories even when running outside sandbox.
    if layer == 'pypto_cpp' and rel.parts[0] in ('examples', 'tests', 'benchmarks', 'docs', 'scripts', '.git'):
        raise ValueError(f'forbidden upstream subtree for {layer}: {rel}')
    if layer == 'pto_isa' and rel.parts[0] not in ('include', 'pkg_inc'):
        raise ValueError(f'pto_isa checkout is restricted to include/ and pkg_inc/: {rel}')
    if layer == 'simpler' and (
        rel.parts[0] not in ('src', 'cmake', 'pto_isa.pin', 'simpler_setup', 'simpler')
        or (len(rel.parts) >= 2 and rel.parts[0] == 'simpler_setup' and rel.parts[1] in ('goldens', '_assets'))
    ):
        raise ValueError(f'forbidden subtree for simpler: {rel}')

    src = base / rel
    if src.is_symlink():
        raise ValueError(f'refusing to checkout symlink: {rel}')
    if not src.exists():
        raise FileNotFoundError(f'not found in {layer} source tree: {rel}')
    resolved_base = base.resolve()
    resolved_src = src.resolve()
    try:
        resolved_src.relative_to(resolved_base)
    except ValueError as err:
        raise ValueError(f'path escapes {layer} source root: {rel}') from err
    return resolved_base, resolved_src


def cmd_status(args: argparse.Namespace) -> int:
    ws = _resolve_workspace(args.workspace)
    stack_root = _sandbox_stack_src_root(ws)
    if stack_root is not None:
        os.environ.setdefault('PTOBENCH_STACK_SRC_ROOT', str(stack_root))
    overlays = fullstack_hooks.inspect_toolchain_overlays(ws)
    ir_root = ws / 'candidate' / 'ir_override'
    ir_manifest_path = ir_root / 'ir_manifest.json'
    tuning_path = ws / 'candidate' / 'tuning.json'
    tuning_data = json.loads(tuning_path.read_text(encoding='utf-8')) if tuning_path.is_file() else {}

    ir_info: dict[str, Any] = {'present': ir_root.is_dir(), 'manifest': ir_manifest_path.is_file()}
    if ir_manifest_path.is_file():
        manifest = json.loads(ir_manifest_path.read_text(encoding='utf-8'))
        ir_files = manifest.get('files', {})
        artifact_dir = ir_root / 'artifact'
        edited = []
        for rel, orig_sha in sorted(ir_files.items()):
            p = artifact_dir / rel
            if not p.is_file():
                edited.append(f'{rel} (deleted)')
            elif hashlib.sha256(p.read_bytes()).hexdigest() != orig_sha:
                edited.append(f'{rel} (modified)')
        ir_info['tracked_files'] = len(ir_files)
        ir_info['edited_files'] = edited
    ir_cfg = tuning_data.get('ir_override') if isinstance(tuning_data.get('ir_override'), dict) else {}
    ir_info['enabled_in_tuning'] = bool(ir_cfg.get('enabled', False))

    latest_ir = ws / '.benchmark_outputs' / 'latest_ir'
    preview_ir = _toolchain_build_dir(ws) / 'ir_preview'
    summary = {
        'workspace': str(ws),
        'toolchain_overlays': {
            layer: {'file_count': info['file_count'], 'files': info['files'], 'sha256': info['sha256'][:12]}
            for layer, info in overlays.items()
        },
        'ir_override': ir_info,
        'latest_ir_available': latest_ir.is_dir() and any(latest_ir.rglob('*.pto')),
        'ir_preview_available': preview_ir.is_dir() and any(preview_ir.rglob('*.pto')),
        'tuning': tuning_data,
    }
    print(json.dumps(summary, indent=2))
    return 0


def cmd_checkout(args: argparse.Namespace) -> int:
    layer = _canonical_layer(args.layer)
    rel = _validate_safe_rel_path(args.rel_path)
    ws = _resolve_workspace(args.workspace)
    _, src = _resolve_source_entry(layer, rel, ws=ws)

    dst_root = ws / 'candidate' / 'toolchain' / layer
    dst = dst_root / rel
    if dst.is_symlink():
        raise ValueError(f'refusing to overwrite symlink in candidate: {dst}')

    copied: list[str] = []
    if src.is_file():
        if dst.exists() and not args.force:
            raise FileExistsError(f'destination already exists (pass --force to overwrite): {dst}')
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        copied.append(str(rel))
    elif src.is_dir():
        for f in sorted(src.rglob('*')):
            if f.is_symlink() or not f.is_file():
                continue
            if '__pycache__' in f.parts or f.suffix in ('.pyc', '.pyo'):
                continue
            sub_rel = rel / f.relative_to(src)
            sub_dst = dst_root / sub_rel
            if sub_dst.exists() and not args.force:
                continue
            sub_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, sub_dst)
            copied.append(str(sub_rel))
    else:
        raise ValueError(f'unsupported source entry type: {src}')

    _ensure_group_accessible(dst_root)
    print(f'Checked out {len(copied)} file(s) into candidate/toolchain/{layer}/:')
    for item in copied[:20]:
        print(f'  candidate/toolchain/{layer}/{item}')
    if len(copied) > 20:
        print(f'  ... ({len(copied) - 20} more)')
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    ws = _resolve_workspace(args.workspace)
    stack_root = _sandbox_stack_src_root(ws)
    if stack_root is not None:
        os.environ.setdefault('PTOBENCH_STACK_SRC_ROOT', str(stack_root))
    overlays = fullstack_hooks.inspect_toolchain_overlays(ws)
    layers = [_canonical_layer(args.layer)] if args.layer else list(overlays.keys())
    if not layers:
        print('No active files under candidate/toolchain/.')
        return 0

    any_diff = False
    for layer in layers:
        info = overlays.get(layer)
        if not info:
            continue
        layer_dir = Path(info['source_dir'])
        for rel_str in info['files']:
            rel = Path(rel_str)
            cur_file = layer_dir / rel
            cur_lines = cur_file.read_text(encoding='utf-8', errors='replace').splitlines(keepends=True)
            try:
                _, orig_file = _resolve_source_entry(layer, rel, ws=ws)
                orig_lines = orig_file.read_text(encoding='utf-8', errors='replace').splitlines(keepends=True)
                orig_label = f'pto_stack_src/{layer}/{rel_str}'
            except (FileNotFoundError, ValueError):
                orig_lines = []
                orig_label = '/dev/null'
            diff_lines = list(difflib.unified_diff(
                orig_lines, cur_lines,
                fromfile=orig_label,
                tofile=f'candidate/toolchain/{layer}/{rel_str}',
            ))
            if diff_lines:
                any_diff = True
                sys.stdout.writelines(diff_lines)
    if not any_diff:
        print('No differences against upstream toolchain sources.')
    return 0


def _build_local_run_config(case: dict[str, Any], env_summary: dict[str, Any], tuning_data: dict[str, Any]):
    from pypto.ir.distributed_compiled_program import DistributedConfig
    from pypto.ir.pass_manager import OptimizationStrategy
    from pypto.pypto_core.passes import MemoryPlanner
    from pypto.runtime import RunConfig

    platform = env_summary.get('platform', 'a2a3')
    case_rt = dict(case.get('runtime') or {})
    env_rt = dict(env_summary.get('runtime') or {})
    merged_rt = {**env_rt, **case_rt}
    effective = tuning_mod.validate(tuning_data, case)
    fullstack = tuning_mod.extract_fullstack(effective)

    rc_kwargs: dict[str, Any] = {
        'platform': platform,
        'device_id': int(env_summary.get('device', 0)),
        'memory_planner': MemoryPlanner[effective['memory_planner']],
        'analyze_auto_scopes_for_deps': bool(effective['analyze_auto_scopes_for_deps']),
        'dump_passes': False,
        'dump_ptoas_passes': False,
        'compile_profiling': False,
    }
    if effective.get('strategy') and effective['strategy'] != 'Default':
        rc_kwargs['strategy'] = getattr(OptimizationStrategy, effective['strategy'])
    for k in ('ring_task_window', 'ring_heap', 'ring_dep_pool', 'aicpu_thread_num'):
        if effective.get(k) is not None:
            rc_kwargs[k] = effective[k]
        elif merged_rt.get(k) is not None:
            rc_kwargs[k] = merged_rt[k]
    if merged_rt.get('device_ids'):
        dc_kwargs: dict[str, Any] = {'device_ids': list(merged_rt['device_ids'])}
        if effective.get('aicpu_thread_num') is not None:
            dc_kwargs['aicpu_thread_num'] = effective['aicpu_thread_num']
        if effective.get('num_sub_workers') is not None:
            dc_kwargs['num_sub_workers'] = effective['num_sub_workers']
        if effective.get('runtime') is not None:
            dc_kwargs['runtime'] = effective['runtime']
        rc_kwargs['distributed_config'] = DistributedConfig(**dc_kwargs)
        rc_kwargs['device_id'] = merged_rt['device_ids'][0]
    return RunConfig(**rc_kwargs), {'effective': effective, 'fullstack': fullstack}


def _load_module_from_path(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f'failed to load module spec from {file_path}')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _invoke_program_builder(entry_obj: Any, config_mod: Any):
    if not callable(entry_obj):
        return entry_obj
    sig = inspect.signature(entry_obj)
    required = [
        p for p in sig.parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if not required:
        return entry_obj()
    case_cfg = getattr(config_mod, 'CASE_CONFIG', None)
    if case_cfg is not None and hasattr(case_cfg, 'builder_args'):
        bargs = tuple(case_cfg.builder_args)
        if len(bargs) >= len(required):
            return entry_obj(*bargs[:len(sig.parameters)])
    # Fallback: match parameter names to config module attributes (exact or UPPER).
    kwargs: dict[str, Any] = {}
    for p in required:
        if hasattr(config_mod, p.name):
            kwargs[p.name] = getattr(config_mod, p.name)
        elif hasattr(config_mod, p.name.upper()):
            kwargs[p.name] = getattr(config_mod, p.name.upper())
        elif case_cfg is not None and hasattr(case_cfg, p.name):
            kwargs[p.name] = getattr(case_cfg, p.name)
        else:
            raise RuntimeError(
                f'cannot auto-bind required builder parameter {p.name!r} for {entry_obj.__name__}'
            )
    return entry_obj(**kwargs)


def _install_local_pto_isa_resolver(ws: Path, build_root: Path, overlays: dict[str, Any]) -> Path:
    """Resolve PTO-ISA headers read-only without touching site-packages .pto-isa.lock."""
    base_isa = toolchain_builder.default_pto_isa_root()
    if 'pto_isa' in overlays:
        dst_isa = build_root / 'pto_isa_merged'
        fullstack_hooks.materialize_pto_isa_overlay(base_isa, Path(overlays['pto_isa']['source_dir']), dst_isa)
        eff_isa = dst_isa
        isa_stamp = overlays['pto_isa']['sha256']
    else:
        eff_isa = base_isa
        isa_stamp = 'ptobench-sandbox-pinned-isa'

    import pypto.runtime.pto_isa as pisa
    import simpler_setup.pto_isa as spisa
    import pypto.runtime.device_runner as dr

    pisa._resolve_pinned_pto_isa_root = lambda: str(eff_isa)
    spisa.ensure_pto_isa_root = lambda **kwargs: str(eff_isa)
    orig_clean = dr._clean_git_revision
    dr._clean_git_revision = lambda cand: (True, isa_stamp) if Path(cand) == eff_isa else orig_clean(cand)
    return eff_isa


def _maybe_reexec_with_pypto_overlay(ws: Path, build_root: Path, overlays: dict[str, Any]) -> None:
    """If pypto_python or built pypto_core.so exists, re-exec once with overlay prepended to PYTHONPATH."""
    if os.environ.get('_PTOBENCH_TC_OVERLAY_ACTIVE') == '1':
        return
    pypto_py_dir = Path(overlays['pypto_python']['source_dir']) if 'pypto_python' in overlays else None
    custom_so = None
    if 'pypto_cpp' in overlays:
        built_dir = build_root / 'pypto_core'
        so_matches = sorted(built_dir.glob('pypto_core*.so')) if built_dir.is_dir() else []
        if so_matches:
            custom_so = so_matches[0]
    if pypto_py_dir is None and custom_so is None:
        return
    pkg_root = build_root / '_pypto_overlay_pkg'
    fullstack_hooks.materialize_pypto_python_overlay(pypto_py_dir, pkg_root, custom_pypto_core_so=custom_so)
    env = dict(os.environ)
    env['_PTOBENCH_TC_OVERLAY_ACTIVE'] = '1'
    existing_pp = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = f'{pkg_root}:{existing_pp}' if existing_pp else str(pkg_root)
    os.execve(sys.executable, [sys.executable, *sys.argv], env)


def cmd_compile(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    ws = _resolve_workspace(args.workspace)
    stack_root = _sandbox_stack_src_root(ws)
    if stack_root is not None:
        os.environ.setdefault('PTOBENCH_STACK_SRC_ROOT', str(stack_root))
    ctx_dir = ws / '.benchmark_context'
    case_path = ctx_dir / 'case.json'
    config_path = ctx_dir / 'config.py'
    env_path = ctx_dir / 'environment.json'
    if not case_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(f'workspace missing .benchmark_context/{{case.json,config.py}}: {ws}')

    build_root = _toolchain_build_dir(ws)
    overlays = fullstack_hooks.inspect_toolchain_overlays(ws)
    _maybe_reexec_with_pypto_overlay(ws, build_root, overlays)

    case = json.loads(case_path.read_text(encoding='utf-8'))
    env_summary = json.loads(env_path.read_text(encoding='utf-8')) if env_path.is_file() else {'platform': 'a2a3', 'device': 0}
    tuning_path = ws / 'candidate' / 'tuning.json'
    tuning_data = json.loads(tuning_path.read_text(encoding='utf-8')) if tuning_path.is_file() else {}

    run_config, projected = _build_local_run_config(case, env_summary, tuning_data)
    fullstack_hooks.install_fullstack_hooks(projected.get('fullstack'))
    _install_local_pto_isa_resolver(ws, build_root, overlays)
    if 'simpler' in overlays:
        simpler_src_merged = toolchain_builder.materialize_simpler_src_overlay(
            Path(overlays['simpler']['source_dir']), build_root / 'simpler_src_merged'
        )
        if simpler_src_merged is not None:
            fullstack_hooks.install_simpler_runtime_override(
                None,
                simpler_src_root=simpler_src_merged,
                simpler_sha256=overlays['simpler']['sha256'],
            )

    # Ensure workspace candidate dir and .benchmark_context (for config.py) are importable.
    cand_dir = ws / 'candidate'
    for p in (str(cand_dir), str(ctx_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    config_mod = _load_module_from_path('config', config_path)
    cand_mod = _load_module_from_path('ptobench_candidate_compile_check', cand_dir / case['module'])
    entry = getattr(cand_mod, case['entry'])

    work_dir = build_root / 'compile_work'
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    os.environ['PYPTO_BUILD_DIR'] = str(work_dir)

    import pypto.language as pl
    import pypto.jit as pjit
    ir_compile_mod = importlib.import_module('pypto.ir.compile')
    from pypto.ir.pass_manager import OptimizationStrategy

    strat_val = getattr(run_config, 'strategy', 'Default')
    strategy = strat_val if isinstance(strat_val, OptimizationStrategy) else OptimizationStrategy[str(strat_val)]
    from pypto.pypto_core.passes import MemoryPlanner
    mp_val = getattr(run_config, 'memory_planner', 'PYPTO')
    mem_planner = mp_val if isinstance(mp_val, MemoryPlanner) else MemoryPlanner[str(mp_val).upper()]

    fullstack = projected.get('fullstack') or {}
    ir_cfg = fullstack.get('ir_override') or {}
    prev_cwd = os.getcwd()
    os.chdir(work_dir)
    try:
        if ir_cfg.get('enabled') and ir_cfg.get('mode', 'artifact') == 'artifact':
            replay_dir = work_dir / 'ir_replay'
            ir_override.prepare_artifact_replay(
                ws,
                replay_dir,
                ptoas_flags=fullstack.get('ptoas_flags') or (),
                force_ptoas=bool(ir_cfg.get('force_ptoas', False)),
            )
            out_dir = replay_dir.resolve()
        else:
            if isinstance(entry, pjit.JITFunction):
                # Bind any unspecialized scalar parameters to pl.RUNTIME in signature mode.
                sig = inspect.signature(getattr(entry, '__wrapped__', getattr(entry, 'func', entry)))
                compile_kwargs: dict[str, Any] = {'config': run_config}
                for pname, param in sig.parameters.items():
                    ann = param.annotation
                    ann_str = str(ann)
                    if 'Scalar' in ann_str and param.default is inspect.Parameter.empty:
                        compile_kwargs[pname] = pl.RUNTIME
                compiled = entry.compile(**compile_kwargs)
            else:
                program_obj = _invoke_program_builder(entry, config_mod)
                if hasattr(program_obj, 'ir_program'):
                    program_ir = program_obj.ir_program
                elif callable(program_obj) and hasattr(program_obj, '__pypto_program__'):
                    program_ir = program_obj
                else:
                    program_ir = program_obj
                compiled = ir_compile_mod.compile(
                    program_ir,
                    output_dir=str(work_dir / 'program'),
                    strategy=strategy,
                    dump_passes=False,
                    memory_planner=mem_planner,
                    platform=run_config.platform,
                    distributed_config=getattr(run_config, 'distributed_config', None),
                    analyze_auto_scopes_for_deps=bool(getattr(run_config, 'analyze_auto_scopes_for_deps', False)),
                )
            out_dir = Path(getattr(compiled, 'output_dir', '') or work_dir).resolve()
            if ir_cfg.get('enabled') and ir_cfg.get('mode') == 'patch':
                ir_override.apply_surgical_patches(
                    ws, out_dir, ptoas_flags=fullstack.get('ptoas_flags') or ()
                )

        preview_dir = build_root / 'ir_preview'
        mirrored = ir_override.mirror_readable_ir(out_dir, preview_dir)

        ccec_checked: list[str] = []
        if not args.no_ccec:
            import pypto.runtime.device_runner as dr
            platform = run_config.platform or 'a2a3'
            if (out_dir / 'kernel_config.py').is_file():
                dr._compile_and_assemble(out_dir, platform)
                ccec_checked.append(str(out_dir))
            else:
                for kc in sorted(out_dir.rglob('kernel_config.py')):
                    dr._compile_and_assemble(kc.parent, platform)
                    ccec_checked.append(str(kc.parent))
    finally:
        os.chdir(prev_cwd)
        _ensure_group_accessible(build_root)

    elapsed_s = round(time.monotonic() - t0, 3)
    report = {
        'status': 'ok',
        'case_id': case['case_id'],
        'hardware_budget_used': 0,
        'output_dir': str(out_dir),
        'ir_preview_dir': str(preview_dir),
        'mirrored_files': len(mirrored),
        'pto_files': [f for f in mirrored if f.endswith('.pto')],
        'cpp_files': [f for f in mirrored if f.endswith(('.cpp', '.cce'))],
        'ccec_checked_dirs': len(ccec_checked),
        'elapsed_s': elapsed_s,
    }
    print(json.dumps(report, indent=2))
    return 0


def cmd_lock_ir(args: argparse.Namespace) -> int:
    ws = _resolve_workspace(args.workspace)
    build_root = _toolchain_build_dir(ws)
    if args.source_dir:
        src_dir = Path(args.source_dir).resolve()
    else:
        latest = ws / '.benchmark_outputs' / 'latest_ir'
        preview = build_root / 'ir_preview'
        if latest.is_dir() and any(latest.rglob('*.pto')):
            src_dir = latest
        elif preview.is_dir() and any(preview.rglob('*.pto')):
            src_dir = preview
        else:
            # Automatically run 0-budget CPU compile (skipping ccec for fast IR capture).
            compile_args = argparse.Namespace(workspace=str(ws), no_ccec=True)
            cmd_compile(compile_args)
            src_dir = preview

    lock_res = ir_override.lock_ir(src_dir, ws, update_tuning=not args.no_enable)
    _ensure_group_accessible(ws / 'candidate' / 'ir_override')
    print(json.dumps({
        'status': 'ok',
        'source_dir': str(src_dir),
        'artifact_dir': lock_res['artifact_dir'],
        'manifest_path': str(ws / 'candidate' / 'ir_override' / 'ir_manifest.json'),
        'tracked_files': lock_res['file_count'],
        'enabled_in_tuning': not args.no_enable,
    }, indent=2))
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    layer = _canonical_layer(args.layer)
    if layer not in ('simpler', 'pypto_cpp'):
        raise ValueError(f'build only supports simpler or pypto-core (pypto_cpp); got {args.layer!r}')
    ws = _resolve_workspace(args.workspace)
    stack_root = _sandbox_stack_src_root(ws)
    if stack_root is not None:
        os.environ.setdefault('PTOBENCH_STACK_SRC_ROOT', str(stack_root))
    overlays = fullstack_hooks.inspect_toolchain_overlays(ws)
    if layer not in overlays:
        raise FileNotFoundError(
            f'no files under candidate/toolchain/{layer}/; run `ptobench-toolchain checkout {layer} <rel_path>` first'
        )
    build_root = _toolchain_build_dir(ws)
    if layer == 'simpler':
        isa_root = None
        isa_stamp = 'pinned'
        if 'pto_isa' in overlays:
            isa_root = build_root / 'pto_isa_merged'
            fullstack_hooks.materialize_pto_isa_overlay(
                toolchain_builder.default_pto_isa_root(),
                Path(overlays['pto_isa']['source_dir']),
                isa_root,
            )
            isa_stamp = overlays['pto_isa']['sha256'][:12]
        report = toolchain_builder.build_simpler_runtime(
            Path(overlays['simpler']['source_dir']),
            build_root / 'simpler',
            platform=args.platform,
            pto_isa_root=isa_root,
            pto_isa_stamp=isa_stamp,
        )
    else:
        report = toolchain_builder.build_pypto_core(
            Path(overlays['pypto_cpp']['source_dir']),
            build_root / 'pypto_core',
        )
    _ensure_group_accessible(build_root)
    print(json.dumps({'status': 'ok', 'hardware_budget_used': 0, **report}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='ptobench-toolchain',
        description='0-budget offline full-stack toolchain helper for PTOBench workspaces.',
    )
    sub = parser.add_subparsers(dest='command', required=True)

    p_status = sub.add_parser('status', help='Show active overlays, IR override state, and tuning summary.')
    p_status.add_argument('workspace', nargs='?', default='.', help='Workspace path (default: .)')
    p_status.set_defaults(func=cmd_status)

    p_co = sub.add_parser('checkout', help='Copy clean upstream file/dir into candidate/toolchain/<layer>/.')
    p_co.add_argument('layer', help='Layer: pypto_python | pypto_cpp (pypto-core) | pto_isa (pto-isa) | simpler')
    p_co.add_argument('rel_path', help='Relative path within the layer source tree')
    p_co.add_argument('workspace', nargs='?', default='.', help='Workspace path (default: .)')
    p_co.add_argument('--force', action='store_true', help='Overwrite existing checked-out file')
    p_co.set_defaults(func=cmd_checkout)

    p_diff = sub.add_parser('diff', help='Show unified diff of candidate/toolchain/ vs clean upstream.')
    p_diff.add_argument('layer', nargs='?', default=None, help='Optional layer filter')
    p_diff.add_argument('workspace', nargs='?', default='.', help='Workspace path (default: .)')
    p_diff.set_defaults(func=cmd_diff)

    p_comp = sub.add_parser('compile', help='0-budget CPU compile (ir.compile + ptoas + ccec check) into .toolchain_build/ir_preview/.')
    p_comp.add_argument('workspace', nargs='?', default='.', help='Workspace path (default: .)')
    p_comp.add_argument('--no-ccec', action='store_true', help='Skip ccec/g++ binary compilation check')
    p_comp.set_defaults(func=cmd_compile)

    p_lock = sub.add_parser('lock-ir', help='Lock readable IR into candidate/ir_override/artifact/ + ir_manifest.json.')
    p_lock.add_argument('workspace', nargs='?', default='.', help='Workspace path (default: .)')
    p_lock.add_argument('--from', dest='source_dir', default=None, help='Explicit IR source directory')
    p_lock.add_argument('--no-enable', action='store_true', help='Do not auto-enable ir_override in tuning.json')
    p_lock.set_defaults(func=cmd_lock_ir)

    p_build = sub.add_parser('build', help='Run local incremental C++ build (simpler or pypto-core) at 0 budget.')
    p_build.add_argument('layer', help='Layer to build: simpler | pypto-core')
    p_build.add_argument('workspace', nargs='?', default='.', help='Workspace path (default: .)')
    p_build.add_argument('--platform', default='a2a3', help='Target platform for simpler build (default: a2a3)')
    p_build.set_defaults(func=cmd_build)

    return parser


def main(argv: list[str] | None = None) -> int:
    # Ensure files/dirs created by ptobench-agent remain group-accessible to Broker (ptobench-share).
    os.umask(0o007)
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f'ptobench-toolchain error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
