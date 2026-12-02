"""Readable IR mirroring and SHA-256-authoritative .pto/.cce override replay.

Avoids filesystem mtime drift across candidate staging/snapshot copies by recording
SHA-256 content digests in `candidate/ir_override/ir_manifest.json`.
"""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import uuid
from typing import Any

import common
import tuning as tuning_mod


READABLE_EXTENSIONS = frozenset({
    '.pto', '.cpp', '.cc', '.cxx', '.c', '.h', '.hpp', '.py', '.json', '.txt', '.log', '.md',
})
SKIP_DIR_NAMES = frozenset({
    '__pycache__', 'dfx_outputs', 'passes_dump', 'ptoas_passes', '.git', '.toolchain_build',
})
ALLOWED_TOP_DIRS = frozenset({'ptoas', 'kernels', 'orchestration', 'report', 'next_levels'})
ALLOWED_TOP_FILES = frozenset({'kernel_config.py', 'compiled_meta.json', 'distributed_meta.json'})


def _is_readable_ir_file(rel: Path) -> bool:
    parts = rel.parts
    if not parts:
        return False
    if any(p in SKIP_DIR_NAMES for p in parts):
        return False
    if parts[0] == 'next_levels':
        if len(parts) < 3:
            return False
        sub = Path(*parts[2:])
        return _is_readable_ir_file(sub)
    if len(parts) == 1:
        return parts[0] in ALLOWED_TOP_FILES
    if parts[0] not in ALLOWED_TOP_DIRS:
        return False
    return rel.suffix.lower() in READABLE_EXTENSIONS


def mirror_readable_ir(build_dir: str | Path, dest_dir: str | Path) -> list[str]:
    """Copy readable IR & codegen text files (no .o/.so/.elf/.pt) into dest_dir."""
    src = Path(build_dir)
    dst = Path(dest_dir)
    if not src.is_dir():
        return []
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f'.{dst.name}.tmp_{uuid.uuid4().hex}'
    tmp.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    try:
        for path in sorted(src.rglob('*')):
            if not path.is_file() or path.is_symlink():
                continue
            rel = path.relative_to(src)
            if not _is_readable_ir_file(rel):
                continue
            target = tmp / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            copied.append(str(rel))
        if dst.exists() or dst.is_symlink():
            if dst.is_symlink() or dst.is_file():
                dst.unlink()
            else:
                shutil.rmtree(dst)
        tmp.replace(dst)
        return copied
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)


def build_manifest(artifact_dir: Path) -> dict[str, Any]:
    files: dict[str, str] = {}
    for path in sorted(artifact_dir.rglob('*')):
        if not path.is_file() or path.is_symlink():
            continue
        rel = str(path.relative_to(artifact_dir))
        files[rel] = common.sha256_file(path)
    return {'schema_version': 1, 'files': files}


def lock_ir(
    source_ir_dir: str | Path,
    candidate_workspace: str | Path,
    *,
    mode: str = 'artifact',
    update_tuning: bool = True,
) -> dict[str, Any]:
    """Copy readable IR into candidate/ir_override/artifact/ with SHA-256 ir_manifest.json."""
    src = Path(source_ir_dir)
    ws = Path(candidate_workspace)
    cand_dir = ws / 'candidate' if (ws / 'candidate').is_dir() else ws
    override_root = cand_dir / 'ir_override'
    artifact_dir = override_root / 'artifact'

    copied = mirror_readable_ir(src, artifact_dir)
    if not copied:
        raise ValueError(f'no readable IR files found in {src}')
    manifest = build_manifest(artifact_dir)
    manifest_path = override_root / 'ir_manifest.json'
    common.write_json(manifest_path, manifest)
    try:
        os.chmod(manifest_path, 0o660)
    except OSError:
        pass

    if update_tuning:
        tuning_path = cand_dir / 'tuning.json'
        current = common.read_json(tuning_path) if tuning_path.is_file() else {}
        current['ir_override'] = {'enabled': True, 'mode': mode, 'force_ptoas': False}
        common.write_json(tuning_path, current)
        try:
            os.chmod(tuning_path, 0o660)
        except OSError:
            pass
    return {'artifact_dir': str(artifact_dir), 'file_count': len(copied), 'manifest': manifest}


def _scan_stage_dirs(work_dir: Path) -> list[Path]:
    dirs = [work_dir]
    next_levels = work_dir / 'next_levels'
    if next_levels.is_dir():
        dirs.extend(d for d in sorted(next_levels.iterdir()) if d.is_dir())
    return [d for d in dirs if (d / 'ptoas').is_dir()]


def _run_ptoas_and_splice(
    scan_dir: Path,
    rel_root: Path,
    pto_path: Path,
    ptoas_bin: str,
    extra_ptoas_flags: list[str],
) -> list[str]:
    from pypto.backend._ptoas_preprocess import preprocess_ptoas_output
    from pypto.runtime.debug import pto_rebuild

    pto_content = pto_path.read_text(encoding='utf-8')
    base_flags = pto_rebuild._ptoas_flags(pto_content)
    flags = tuning_mod.resolve_ptoas_flags(base_flags, list(extra_ptoas_flags))
    out_cpp = pto_path.with_suffix('.cpp')

    cmd = [ptoas_bin, str(pto_path), '-o', str(out_cpp), *flags]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f'ptoas rebuild failed for {pto_path.relative_to(rel_root)}: {proc.stderr.strip()}')

    raw_cpp = out_cpp.read_text(encoding='utf-8')
    new_body = preprocess_ptoas_output(raw_cpp)
    spliced: list[str] = []
    for func_name in pto_rebuild._extract_func_names(raw_cpp):
        target = pto_rebuild._find_kernel_cpp(scan_dir, func_name)
        if target is None:
            continue
        pto_rebuild._splice_body(target, new_body)
        spliced.append(str(target.relative_to(rel_root)))
    return spliced


def _invalidate_binaries(work_dir: Path) -> None:
    try:
        from pypto.runtime.debug.replay import invalidate_binary_cache
        invalidate_binary_cache(work_dir)
    except ImportError:
        for ext in ('*.o', '*.so', '*.elf'):
            for bin_path in work_dir.rglob(ext):
                bin_path.unlink(missing_ok=True)


def prepare_artifact_replay(
    candidate_workspace: str | Path,
    work_dir: str | Path,
    *,
    ptoas_flags: list[str] | tuple[str, ...] = (),
    force_ptoas: bool = False,
) -> dict[str, Any]:
    """Materialize candidate/ir_override/artifact/ into work_dir using SHA-256 diffing.

    - Modified `.pto` (SHA-256 differs from `ir_manifest.json`) or `force_ptoas=True`:
      re-runs `ptoas` with `ptoas_flags` and splices into `kernels/{aic,aiv}/*.cpp`.
    - Unmodified `.pto` (e.g. hand-edited `.cpp` kernel or orchestration):
      skips `ptoas`, preserving hand-edited `.cpp` files verbatim regardless of mtime.
    """
    ws = Path(candidate_workspace)
    cand_dir = ws / 'candidate' if (ws / 'candidate').is_dir() else ws
    override_root = cand_dir / 'ir_override'
    artifact_src = override_root / 'artifact'
    if not artifact_src.is_dir():
        raise FileNotFoundError(f'ir_override enabled (mode=artifact) but directory missing: {artifact_src}')

    manifest_path = override_root / 'ir_manifest.json'
    manifest_files: dict[str, str] = {}
    if manifest_path.is_file():
        manifest_files = common.read_json(manifest_path).get('files', {})

    dst = Path(work_dir)
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(artifact_src, dst, symlinks=False)

    regenerated_pto: list[str] = []
    spliced_cpps: list[str] = []
    preserved_cpps: list[str] = []

    ptoas_bin: str | None = None
    for scan_dir in _scan_stage_dirs(dst):
        for pto_path in sorted((scan_dir / 'ptoas').glob('*.pto')):
            rel = str(pto_path.relative_to(dst))
            out_cpp = pto_path.with_suffix('.cpp')
            current_sha = common.sha256_file(pto_path)
            recorded_sha = manifest_files.get(rel)

            needs_ptoas = (
                bool(force_ptoas)
                or not out_cpp.is_file()
                or (recorded_sha is not None and current_sha != recorded_sha)
            )
            if needs_ptoas:
                if ptoas_bin is None:
                    from pypto.backend._ptoas_locate import find_ptoas_binary
                    ptoas_bin = find_ptoas_binary()
                    if ptoas_bin is None:
                        raise RuntimeError('ptoas binary not found for .pto IR override rebuild')
                spliced = _run_ptoas_and_splice(scan_dir, dst, pto_path, ptoas_bin, list(ptoas_flags))
                regenerated_pto.append(rel)
                spliced_cpps.extend(spliced)
            else:
                preserved_cpps.append(rel)

    _invalidate_binaries(dst)
    return {
        'work_dir': str(dst),
        'regenerated_pto': regenerated_pto,
        'spliced_cpps': spliced_cpps,
        'preserved_pto': preserved_cpps,
    }


def apply_surgical_patches(
    candidate_workspace: str | Path,
    compiled_dir: str | Path,
    *,
    ptoas_flags: list[str] | tuple[str, ...] = (),
) -> list[str]:
    """Overlay files from candidate/ir_override/files/ onto a freshly compiled output_dir."""
    ws = Path(candidate_workspace)
    cand_dir = ws / 'candidate' if (ws / 'candidate').is_dir() else ws
    patch_root = cand_dir / 'ir_override' / 'files'
    if not patch_root.is_dir():
        return []
    dst = Path(compiled_dir)
    patched: list[str] = []
    pto_patches: list[Path] = []
    non_pto_patches: list[tuple[Path, Path]] = []

    for src_file in sorted(patch_root.rglob('*')):
        if not src_file.is_file() or src_file.is_symlink():
            continue
        rel = src_file.relative_to(patch_root)
        if '..' in rel.parts or rel.is_absolute():
            raise ValueError(f'unsafe ir_override patch path: {rel}')
        target = dst / rel
        if rel.suffix == '.pto' and 'ptoas' in rel.parts:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_file, target)
            pto_patches.append(target)
            patched.append(str(rel))
        else:
            non_pto_patches.append((src_file, target))

    if pto_patches:
        from pypto.backend._ptoas_locate import find_ptoas_binary
        ptoas_bin = find_ptoas_binary()
        if ptoas_bin is None:
            raise RuntimeError('ptoas binary not found for surgical .pto patch')
        for pto_path in pto_patches:
            scan_dir = pto_path.parent.parent
            _run_ptoas_and_splice(scan_dir, dst, pto_path, ptoas_bin, list(ptoas_flags))

    # Apply direct .cpp / orchestration patches AFTER ptoas splice so explicit C++ patches win.
    for src_file, target in non_pto_patches:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_file, target)
        patched.append(str(target.relative_to(dst)))

    if patched:
        _invalidate_binaries(dst)
    return patched


@contextlib.contextmanager
def override_scope(
    candidate_workspace: str | Path,
    fixture_id: str,
    fullstack_tuning: dict[str, Any] | None,
    run_arguments: dict[str, Any],
):
    """Apply `candidate/ir_override/` in either `artifact` or `patch` mode for a run."""
    cfg = (fullstack_tuning or {}).get('ir_override') or {}
    if not cfg.get('enabled'):
        yield None
        return

    mode = cfg.get('mode', 'artifact')
    ptoas_flags = list((fullstack_tuning or {}).get('ptoas_flags', ()))

    if mode == 'artifact':
        base = Path(os.environ.get('PYPTO_BENCH_ARTIFACT_DIR') or (Path(candidate_workspace) / '.benchmark_outputs'))
        replay_dir = base / f'ir_replay_{fixture_id}'
        report = prepare_artifact_replay(
            candidate_workspace,
            replay_dir,
            ptoas_flags=ptoas_flags,
            force_ptoas=bool(cfg.get('force_ptoas', False)),
        )
        run_arguments['runtime_dir'] = str(replay_dir)
        prev = os.environ.get('PYPTO_REBUILD_FROM_PTO')
        os.environ['PYPTO_REBUILD_FROM_PTO'] = '0'
        try:
            yield report
        finally:
            if prev is None:
                os.environ.pop('PYPTO_REBUILD_FROM_PTO', None)
            else:
                os.environ['PYPTO_REBUILD_FROM_PTO'] = prev
        return

    # Surgical patch mode: let normal compile run, then overlay candidate/ir_override/files/.
    import importlib
    ir_compile = importlib.import_module('pypto.ir.compile')
    pypto_ir = importlib.import_module('pypto.ir')
    orig_compile = ir_compile.compile
    orig_ir_attr = getattr(pypto_ir, 'compile', None)
    applied: list[str] = []

    def patched_compile(*args, **kwargs):
        compiled = orig_compile(*args, **kwargs)
        applied.extend(apply_surgical_patches(candidate_workspace, compiled.output_dir, ptoas_flags=ptoas_flags))
        return compiled

    ir_compile.compile = patched_compile
    if orig_ir_attr is orig_compile:
        pypto_ir.compile = patched_compile
    try:
        yield {'mode': 'patch', 'patched_files': applied}
    finally:
        ir_compile.compile = orig_compile
        if orig_ir_attr is orig_compile:
            pypto_ir.compile = orig_ir_attr
