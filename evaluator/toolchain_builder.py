"""Incremental C++ toolchain builders (simpler runtime & pypto_core delta .o) + Host SHA-256 cache.

Zero overhead when candidate/toolchain/{simpler,pypto_cpp} are absent.
Never modifies host .venv-official or /data1/home/ziruiwang/pypto-official-747e1e4b.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from typing import Any

import common
import file_tree
import fullstack_hooks


PYPTO_SRC_HOST_DEFAULT = Path('/data1/home/ziruiwang/pypto-official-747e1e4b')

_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)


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
    build_fallback = Path('/ptobench/pto_stack_src')
    if build_fallback.is_dir():
        return build_fallback
    return None


def default_pypto_roots() -> tuple[Path, Path]:
    """Resolve clean read-only pypto C++ source and prebuilt object roots."""
    stack_root = _sandbox_stack_src_root()
    if stack_root is not None and (stack_root / 'pypto_cpp').is_dir() and (stack_root / 'pypto_build').is_dir():
        return stack_root / 'pypto_cpp', stack_root / 'pypto_build'
    src_root = Path(os.environ.get('PTOBENCH_PYPTO_SRC_ROOT', str(PYPTO_SRC_HOST_DEFAULT)))
    build_root = Path(os.environ.get('PTOBENCH_PYPTO_BUILD_ROOT', str(src_root / 'build')))
    return src_root, build_root


def default_simpler_assets_root() -> Path:
    """Resolve clean read-only simpler _assets root (containing src/, cmake/, pto_isa.pin)."""
    stack_root = _sandbox_stack_src_root()
    if stack_root is not None and (stack_root / 'simpler' / 'src').is_dir():
        return stack_root / 'simpler'
    import simpler_setup
    pkg_assets = (Path(simpler_setup.__file__).resolve().parent / '_assets').resolve()
    if (pkg_assets / 'src').is_dir():
        return pkg_assets
    import simpler_setup.environment as senv
    return Path(senv.PROJECT_ROOT).resolve()


def default_simpler_python_root() -> Path:
    stack_root = _sandbox_stack_src_root()
    if stack_root is not None and (stack_root / 'simpler' / 'simpler_setup').is_dir():
        return stack_root / 'simpler' / 'simpler_setup'
    import simpler_setup
    return Path(simpler_setup.__file__).resolve().parent


def default_pto_isa_root() -> Path:
    stack_root = _sandbox_stack_src_root()
    if stack_root is not None and (stack_root / 'pto_isa' / 'include').is_dir():
        return stack_root / 'pto_isa'
    from pypto.runtime.pto_isa import ensure_pto_isa_root
    return Path(ensure_pto_isa_root()).resolve()


def _lock_file_sha256() -> str:
    lock_path = common.BENCHMARK_ROOT / 'environments' / 'LOCK.json'
    return common.sha256_file(lock_path) if lock_path.is_file() else 'nolock'


def resolve_trusted_cache_root(candidate_workspace: str | Path) -> Path:
    """Locate Host-managed .trusted_toolchain_cache under the active session root."""
    env_override = os.environ.get('PTOBENCH_TOOLCHAIN_CACHE')
    if env_override:
        return Path(env_override)
    cur = Path(candidate_workspace).resolve()
    for ancestor in (cur, *cur.parents):
        if (ancestor / 'session.json').is_file() or (ancestor / 'protection' / 'manifest.json').is_file():
            return ancestor / '.trusted_toolchain_cache'
    return cur.parent / '.trusted_toolchain_cache'


def _sync_incremental_tree(
    base_dir: Path,
    overlay_dir: Path | None,
    dest_dir: Path,
    *,
    allowed_roots: tuple[str, ...],
) -> tuple[bool, dict[str, str]]:
    """Sync base_dir (symlinks) + overlay_dir (copies) into dest_dir while preserving mtimes.

    Returns (overlay_removals_occurred, overlay_hashes).
    Preserving mtime on unchanged overlay files lets CMake/Make perform sub-second
    incremental rebuilds when only 1 C++ file changes.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    state_path = dest_dir / '.ptobench_overlay_state.json'
    prev_hashes: dict[str, str] = {}
    if state_path.is_file():
        try:
            prev_hashes = json.loads(state_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            prev_hashes = {}

    overlay_map: dict[Path, Path] = {}
    new_hashes: dict[str, str] = {}
    if overlay_dir is not None and overlay_dir.is_dir():
        for src in sorted(overlay_dir.rglob('*')):
            if not src.is_file() or src.is_symlink():
                continue
            rel = src.relative_to(overlay_dir)
            if not rel.parts or rel.parts[0] not in allowed_roots:
                continue
            overlay_map[rel] = src
            new_hashes[str(rel)] = common.sha256_file(src)

    removed_overlay_files = set(prev_hashes) - set(new_hashes)
    removals_occurred = bool(removed_overlay_files)

    # First ensure base files are symlinked (unless overridden by overlay_map).
    for root_name in allowed_roots:
        base_sub = base_dir / root_name
        if not base_sub.exists():
            continue
        if base_sub.is_file():
            rel = Path(root_name)
            dst = dest_dir / rel
            if rel in overlay_map:
                if dst.is_symlink() or not dst.is_file() or prev_hashes.get(str(rel)) != new_hashes[str(rel)]:
                    dst.unlink(missing_ok=True)
                    shutil.copyfile(overlay_map[rel], dst)
            else:
                target = base_sub.resolve()
                if not dst.is_symlink() or dst.resolve() != target:
                    if dst.exists() or dst.is_symlink():
                        dst.unlink()
                    os.symlink(target, dst)
            continue
        for src in sorted(base_sub.rglob('*')):
            if '__pycache__' in src.parts or src.suffix in ('.pyc', '.pyo') or src.name == 'compile_commands.json':
                continue
            rel = src.relative_to(base_dir)
            dst = dest_dir / rel
            if src.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
            elif src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                if rel in overlay_map:
                    if dst.is_symlink() or not dst.is_file() or prev_hashes.get(str(rel)) != new_hashes[str(rel)]:
                        dst.unlink(missing_ok=True)
                        shutil.copyfile(overlay_map[rel], dst)
                else:
                    target = src.resolve()
                    if not dst.is_symlink() or os.readlink(dst) != str(target):
                        if dst.exists() or dst.is_symlink():
                            dst.unlink()
                        os.symlink(target, dst)

    # Remove brand-new overlay files that were deleted since last sync.
    for rel_str in removed_overlay_files:
        dst = dest_dir / rel_str
        base_src = base_dir / rel_str
        if base_src.is_file():
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(base_src.resolve(), dst)
        elif dst.exists() or dst.is_symlink():
            dst.unlink()

    # Copy brand-new files added by overlay_map that did not exist in base_dir.
    for rel, src in overlay_map.items():
        dst = dest_dir / rel
        if dst.is_symlink() or not dst.is_file() or prev_hashes.get(str(rel)) != new_hashes[str(rel)]:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.unlink(missing_ok=True)
            shutil.copyfile(src, dst)

    state_path.write_text(json.dumps(new_hashes, sort_keys=True) + '\n', encoding='utf-8')
    return removals_occurred, new_hashes


def _simpler_has_cpp_overlay(overlay_dir: Path) -> bool:
    for p in overlay_dir.rglob('*'):
        if p.is_file() and not p.is_symlink():
            rel = p.relative_to(overlay_dir)
            if rel.parts and rel.parts[0] in ('src', 'cmake'):
                return True
    return False


def _simpler_has_python_overlay(overlay_dir: Path) -> bool:
    for pkg_name in ('simpler_setup', 'simpler'):
        py_sub = overlay_dir / pkg_name
        if py_sub.is_dir() and any(p.is_file() and not p.is_symlink() for p in py_sub.rglob('*')):
            return True
    return False


def materialize_simpler_src_overlay(
    overlay_dir: Path,
    dest_root: Path,
    *,
    base_assets_root: Path | None = None,
) -> Path | None:
    """Materialize sparse candidate/toolchain/simpler/{src,cmake,pto_isa.pin} overlay for KernelCompiler."""
    if not _simpler_has_cpp_overlay(overlay_dir):
        return None
    base_assets = (base_assets_root or default_simpler_assets_root()).resolve()
    _sync_incremental_tree(
        base_assets,
        overlay_dir,
        dest_root,
        allowed_roots=('src', 'cmake', 'pto_isa.pin'),
    )
    return dest_root


def materialize_simpler_python_overlay(
    overlay_dir: Path,
    dest_pkg_root: Path,
    *,
    base_simpler_setup_dir: Path | None = None,
    base_simpler_dir: Path | None = None,
) -> Path | None:
    """Materialize sparse candidate/toolchain/simpler/{simpler_setup,simpler}/*.py overlay if present."""
    if not _simpler_has_python_overlay(overlay_dir):
        return None
    created = False
    ss_ov = overlay_dir / 'simpler_setup'
    if ss_ov.is_dir() and any(p.is_file() and not p.is_symlink() for p in ss_ov.rglob('*')):
        base = base_simpler_setup_dir or default_simpler_python_root()
        fullstack_hooks._symlink_tree_with_overlay(base, ss_ov, dest_pkg_root / 'simpler_setup')
        created = True
    s_ov = overlay_dir / 'simpler'
    if s_ov.is_dir() and any(p.is_file() and not p.is_symlink() for p in s_ov.rglob('*')):
        if base_simpler_dir is None:
            if (SIMPLER_SRC_SANDBOX / 'simpler').is_dir():
                base_s = SIMPLER_SRC_SANDBOX / 'simpler'
            else:
                import simpler
                base_s = Path(simpler.__file__).resolve().parent
        else:
            base_s = base_simpler_dir
        fullstack_hooks._symlink_tree_with_overlay(base_s, s_ov, dest_pkg_root / 'simpler')
        created = True
    return dest_pkg_root if created else None


def _discover_simpler_runtimes(
    overlay_dir: Path,
    default_runtimes: tuple[str, ...],
    platform: str,
) -> tuple[str, ...]:
    arch = platform[:-3] if platform.endswith('sim') else platform
    runtimes = list(default_runtimes)
    rt_root = overlay_dir / 'src' / arch / 'runtime'
    if rt_root.is_dir():
        for child in sorted(rt_root.iterdir()):
            if child.is_dir() and child.name not in runtimes:
                runtimes.append(child.name)
    return tuple(runtimes)


def build_simpler_runtime(
    overlay_dir: Path,
    work_dir: Path,
    *,
    platform: str = 'a2a3',
    runtime_names: tuple[str, ...] = ('tensormap_and_ringbuffer',),
    pto_isa_root: Path | None = None,
    pto_isa_stamp: str | None = None,
    base_assets_root: Path | None = None,
) -> dict[str, Any]:
    """Build custom simpler C++ runtime binaries incrementally into work_dir/{cache,lib}.

    Never writes to host .venv-official/simpler_setup/_assets.
    """
    t0 = time.monotonic()
    base_assets = (base_assets_root or default_simpler_assets_root()).resolve()
    eff_pto_isa = (pto_isa_root or default_pto_isa_root()).resolve()
    work_dir = Path(work_dir).resolve()
    merged_src = work_dir / 'merged_src'
    cache_dir = work_dir / 'cache'
    lib_dir = work_dir / 'lib'
    cache_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)
    effective_runtimes = _discover_simpler_runtimes(overlay_dir, runtime_names, platform)

    removals, overlay_hashes = _sync_incremental_tree(
        base_assets,
        overlay_dir,
        merged_src,
        allowed_roots=('src', 'cmake', 'pto_isa.pin'),
    )
    if removals and cache_dir.exists():
        # Reverting an overlaid file back to older base symlink mtime could miss make rebuilds.
        shutil.rmtree(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

    # Run RuntimeBuilder inside a fresh isolated helper call with redirected roots so host state is never mutated.
    import simpler_setup.compile_paths as scp
    import simpler_setup.environment as senv
    import simpler_setup.pto_isa as spisa
    import simpler_setup.runtime_builder as rb
    import simpler_setup.runtime_compiler as rc

    orig_cp_root = scp.PROJECT_ROOT
    orig_env_root = senv.PROJECT_ROOT
    orig_rb_root = rb.PROJECT_ROOT
    orig_rc_root = rc.PROJECT_ROOT
    orig_isa_root = spisa.PROJECT_ROOT
    orig_cache_dir = rb.RuntimeBuilder._CACHE_DIR
    orig_lib_dir = rb.RuntimeBuilder._LIB_DIR
    orig_git_head = rb._get_git_head
    orig_ensure_isa = spisa.ensure_pto_isa_root
    orig_get_isa_head = spisa.get_pto_isa_head
    orig_instances = dict(getattr(rc.RuntimeCompiler, '_instances', {}))

    pin_commit = spisa.read_pto_isa_pin(merged_src / 'pto_isa.pin')
    isa_stamp = (pto_isa_stamp or hashlib.sha256(str(eff_pto_isa).encode()).hexdigest()[:12])[:12]
    stable_stamp = f'ptobench-opt-simpler-v1:{isa_stamp}'

    built_runtimes: dict[str, dict[str, str | None]] = {}
    try:
        scp.PROJECT_ROOT = merged_src
        senv.PROJECT_ROOT = merged_src
        rb.PROJECT_ROOT = merged_src
        rc.PROJECT_ROOT = merged_src
        spisa.PROJECT_ROOT = merged_src
        rb.RuntimeBuilder._CACHE_DIR = cache_dir
        rb.RuntimeBuilder._LIB_DIR = lib_dir
        rb._get_git_head = lambda _repo_root: stable_stamp
        spisa.ensure_pto_isa_root = lambda **kwargs: str(eff_pto_isa)
        spisa.get_pto_isa_head = lambda _root: pin_commit
        if hasattr(rc.RuntimeCompiler, '_instances'):
            rc.RuntimeCompiler._instances.clear()

        builder = rb.RuntimeBuilder(platform=platform)
        # Never write compile_commands.json back into source directories (protects host .venv-official).
        builder._place_compile_commands = lambda _name: None
        for rname in effective_runtimes:
            if rname not in builder.list_runtimes():
                continue
            bins = builder.get_binaries(rname, build=True)
            built_runtimes[rname] = {
                'host_path': str(bins.host_path),
                'aicpu_path': str(bins.aicpu_path),
                'aicore_path': str(bins.aicore_path),
                'dispatcher_path': str(bins.dispatcher_path) if bins.dispatcher_path else None,
            }
    finally:
        scp.PROJECT_ROOT = orig_cp_root
        senv.PROJECT_ROOT = orig_env_root
        rb.PROJECT_ROOT = orig_rb_root
        rc.PROJECT_ROOT = orig_rc_root
        spisa.PROJECT_ROOT = orig_isa_root
        rb.RuntimeBuilder._CACHE_DIR = orig_cache_dir
        rb.RuntimeBuilder._LIB_DIR = orig_lib_dir
        rb._get_git_head = orig_git_head
        spisa.ensure_pto_isa_root = orig_ensure_isa
        spisa.get_pto_isa_head = orig_get_isa_head
        if hasattr(rc.RuntimeCompiler, '_instances'):
            rc.RuntimeCompiler._instances.clear()
            rc.RuntimeCompiler._instances.update(orig_instances)

    elapsed_s = round(time.monotonic() - t0, 3)
    return {
        'layer': 'simpler',
        'platform': platform,
        'runtime_names': list(built_runtimes),
        'lib_dir': str(lib_dir),
        'cache_dir': str(cache_dir),
        'built_runtimes': built_runtimes,
        'overlay_files': sorted(overlay_hashes),
        'elapsed_s': elapsed_s,
    }


def _parse_pypto_core_ninja(ninja_path: Path) -> tuple[str, list[str], list[str]]:
    """Extract target .so filename, object list, and static libs for pypto_core from build.ninja."""
    lines = ninja_path.read_text(encoding='utf-8').splitlines()
    target_line = None
    link_libs: list[str] = []
    for idx, line in enumerate(lines):
        if line.startswith('build python/bindings/pypto_core.cpython-') and ': CXX_MODULE_LIBRARY_LINKER__pypto_core' in line:
            target_line = line
            for sub in lines[idx + 1 : idx + 20]:
                if not sub.startswith('  '):
                    break
                if sub.strip().startswith('LINK_LIBRARIES ='):
                    link_libs = shlex.split(sub.split('=', 1)[1].strip())
            break
    if target_line is None:
        raise RuntimeError(f'pypto_core link rule not found in {ninja_path}')
    lhs, rhs = target_line.split(':', 1)
    so_rel = lhs.replace('build ', '', 1).strip()
    so_name = Path(so_rel).name
    # Strip rule name and order-only / implicit deps after '|'
    deps_part = rhs.split('|', 1)[0].strip()
    tokens = shlex.split(deps_part)
    objs = tokens[1:]  # tokens[0] is rule name
    return so_name, objs, link_libs


def _collect_direct_includes(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding='utf-8', errors='ignore')
    except OSError:
        return []
    return _INCLUDE_RE.findall(text)


def _find_affected_sources(
    merged_src: Path,
    overlay_rel_paths: set[str],
    all_cpp_rels: list[str],
) -> set[str]:
    """Determine which .cpp translation units must be recompiled for the given overlay files."""
    changed_cpps = {r for r in overlay_rel_paths if Path(r).suffix in ('.cpp', '.cc', '.cxx', '.c')}
    changed_headers = {r for r in overlay_rel_paths if r not in changed_cpps}
    if not changed_headers:
        return changed_cpps

    include_roots = [
        merged_src / 'include',
        merged_src,
        merged_src / 'python' / 'bindings',
        merged_src / 'runtime' / 'src' / 'common',
        merged_src / '3rdparty' / 'msgpack-c' / 'include',
    ]
    changed_abs = {(merged_src / h).resolve() for h in changed_headers}
    changed_names = {Path(h).name for h in changed_headers}

    header_cache: dict[Path, bool] = {}

    def _resolve_inc(inc: str, current_dir: Path) -> Path | None:
        cand = current_dir / inc
        if cand.is_file():
            return cand.resolve()
        for root in include_roots:
            cand = root / inc
            if cand.is_file():
                return cand.resolve()
        return None

    def _depends_on_changed(file_path: Path, visiting: set[Path]) -> bool:
        resolved = file_path.resolve()
        if resolved in changed_abs:
            return True
        if resolved in header_cache:
            return header_cache[resolved]
        if resolved in visiting:
            return False
        visiting.add(resolved)
        hit = False
        for inc in _collect_direct_includes(file_path):
            inc_path = _resolve_inc(inc, file_path.parent)
            if inc_path is None:
                if Path(inc).name in changed_names and any(inc.endswith(h) or h.endswith(inc) for h in changed_headers):
                    hit = True
                    break
                continue
            if _depends_on_changed(inc_path, visiting):
                hit = True
                break
        visiting.remove(resolved)
        header_cache[resolved] = hit
        return hit

    affected = set(changed_cpps)
    for rel in all_cpp_rels:
        if rel in affected:
            continue
        if _depends_on_changed(merged_src / rel, set()):
            affected.add(rel)
    return affected


def _rewrite_compile_cmd(
    orig_cmd: str,
    orig_src_root: str,
    orig_build_root: str,
    merged_src: Path,
    base_build_root: Path,
    src_path: Path,
    out_obj: Path,
) -> list[str]:
    tokens = shlex.split(orig_cmd)
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == '-o' and i + 1 < len(tokens):
            out.extend(['-o', str(out_obj)])
            i += 2
            continue
        if tok == '-c' and i + 1 < len(tokens):
            out.extend(['-c', str(src_path)])
            i += 2
            continue
        if tok in ('-g', '-g1', '-g2', '-g3', '-ggdb'):
            out.append('-g0')
            i += 1
            continue
        if tok == '-isystem' and i + 1 < len(tokens):
            nxt = tokens[i + 1]
            if nxt.startswith(orig_build_root):
                nxt = str(base_build_root) + nxt[len(orig_build_root):]
            elif nxt.startswith(orig_src_root):
                nxt = str(merged_src) + nxt[len(orig_src_root):]
            out.extend(['-isystem', nxt])
            i += 2
            continue
        if tok.startswith('-I'):
            path_part = tok[2:]
            if path_part.startswith(orig_build_root):
                path_part = str(base_build_root) + path_part[len(orig_build_root):]
            elif path_part.startswith(orig_src_root):
                path_part = str(merged_src) + path_part[len(orig_src_root):]
            out.append('-I' + path_part)
            i += 1
            continue
        if tok.startswith('-fdebug-prefix-map='):
            i += 1
            continue
        out.append(tok)
        i += 1
    if '-g0' not in out:
        out.insert(1, '-g0')
    return out


def build_pypto_core(
    overlay_dir: Path,
    work_dir: Path,
    *,
    base_src_root: Path | None = None,
    base_build_root: Path | None = None,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Delta-compile only modified/affected C++ TUs with -O2 -g0 and stripped-link pypto_core.so.

    Links against read-only unmodified .o files in base_build_root without mutating upstream checkout.
    """
    t0 = time.monotonic()
    default_src, default_build = default_pypto_roots()
    src_root = (base_src_root or default_src).resolve()
    build_root = (base_build_root or default_build).resolve()
    cc_path = build_root / 'compile_commands.json'
    ninja_path = build_root / 'build.ninja'
    if not cc_path.is_file() or not ninja_path.is_file():
        raise FileNotFoundError(f'pypto_core prebuilt metadata missing under {build_root}')

    work_dir = Path(work_dir).resolve()
    merged_src = work_dir / 'merged_src'
    objs_dir = work_dir / 'objs'
    objs_dir.mkdir(parents=True, exist_ok=True)

    _, overlay_hashes = _sync_incremental_tree(
        src_root,
        overlay_dir,
        merged_src,
        allowed_roots=('include', 'src', 'python', '3rdparty', 'runtime'),
    )
    if not overlay_hashes:
        raise ValueError(f'no C++ overlay files found under {overlay_dir}')

    so_name, ninja_objs, link_libs = _parse_pypto_core_ninja(ninja_path)
    cc_entries = json.loads(cc_path.read_text(encoding='utf-8'))
    if not cc_entries:
        raise RuntimeError('empty compile_commands.json')

    orig_build_root = str(Path(cc_entries[0]['directory']))
    orig_src_root = str(Path(cc_entries[0]['directory']).parent)

    obj_to_entry: dict[str, dict[str, Any]] = {}
    rel_cpp_to_obj: dict[str, str] = {}
    for entry in cc_entries:
        out_abs = entry.get('output', '')
        if not out_abs.startswith(orig_build_root + '/'):
            continue
        rel_obj = out_abs[len(orig_build_root) + 1 :]
        obj_to_entry[rel_obj] = entry
        file_abs = entry.get('file', '')
        if file_abs.startswith(orig_src_root + '/'):
            rel_cpp_to_obj[file_abs[len(orig_src_root) + 1 :]] = rel_obj

    known_objs = [o for o in ninja_objs if o in obj_to_entry]
    all_cpp_rels = [
        obj_to_entry[o]['file'][len(orig_src_root) + 1 :]
        for o in known_objs
        if obj_to_entry[o]['file'].startswith(orig_src_root + '/')
    ]

    affected_cpps = _find_affected_sources(merged_src, set(overlay_hashes), all_cpp_rels)
    # Also support brand-new .cpp files added by the overlay under src/ or python/bindings/.
    extra_new_cpps = sorted(
        r for r in overlay_hashes
        if Path(r).suffix in ('.cpp', '.cc', '.cxx') and r not in rel_cpp_to_obj
    )

    overlay_digest = hashlib.sha256(
        json.dumps(overlay_hashes, sort_keys=True, separators=(',', ':')).encode()
    ).hexdigest()
    obj_cache_meta_path = objs_dir / '.obj_cache_meta.json'
    obj_cache_meta: dict[str, str] = {}
    if obj_cache_meta_path.is_file():
        try:
            obj_cache_meta = json.loads(obj_cache_meta_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            obj_cache_meta = {}

    compile_jobs: list[tuple[str, list[str], Path]] = []
    delta_obj_map: dict[str, Path] = {}
    template_entry = next(
        (
            e for e in cc_entries
            if e.get('file', '').startswith(orig_src_root + '/src/')
            and Path(e['file']).suffix in ('.cpp', '.cc', '.cxx')
        ),
        cc_entries[0],
    )
    template_cmd = template_entry['command']

    for rel_cpp in sorted(affected_cpps):
        rel_obj = rel_cpp_to_obj.get(rel_cpp)
        if rel_obj is None:
            continue
        entry = obj_to_entry[rel_obj]
        delta_obj = objs_dir / rel_obj
        delta_obj.parent.mkdir(parents=True, exist_ok=True)
        delta_obj_map[rel_obj] = delta_obj
        cache_key = f'{overlay_digest}:{rel_cpp}'
        if delta_obj.is_file() and obj_cache_meta.get(rel_obj) == cache_key:
            continue
        cmd = _rewrite_compile_cmd(
            entry['command'], orig_src_root, orig_build_root, merged_src, build_root,
            merged_src / rel_cpp, delta_obj,
        )
        compile_jobs.append((rel_obj, cmd, delta_obj))

    extra_objs: list[Path] = []
    for rel_cpp in extra_new_cpps:
        rel_obj = f'_extra/{rel_cpp}.o'
        delta_obj = objs_dir / rel_obj
        delta_obj.parent.mkdir(parents=True, exist_ok=True)
        extra_objs.append(delta_obj)
        cache_key = f'{overlay_digest}:{rel_cpp}'
        if delta_obj.is_file() and obj_cache_meta.get(rel_obj) == cache_key:
            continue
        cmd = _rewrite_compile_cmd(
            template_cmd, orig_src_root, orig_build_root, merged_src, build_root,
            merged_src / rel_cpp, delta_obj,
        )
        compile_jobs.append((rel_obj, cmd, delta_obj))

    t_compile_start = time.monotonic()
    if compile_jobs:
        workers = max_workers or min(len(compile_jobs), max(1, (os.cpu_count() or 4) // 2), 16)

        def _run_one(job: tuple[str, list[str], Path]) -> str:
            rel_obj, cmd, _ = job
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f'pypto_core delta compile failed for {rel_obj}:\n{proc.stderr[-3000:]}')
            return rel_obj

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for rel_obj in pool.map(_run_one, compile_jobs):
                src_match = next((c for c, o in rel_cpp_to_obj.items() if o == rel_obj), rel_obj)
                obj_cache_meta[rel_obj] = f'{overlay_digest}:{src_match}'
        obj_cache_meta_path.write_text(json.dumps(obj_cache_meta, sort_keys=True) + '\n', encoding='utf-8')
    compile_s = round(time.monotonic() - t_compile_start, 3)

    t_link_start = time.monotonic()
    out_so = work_dir / so_name
    tmp_so = work_dir / f'.{so_name}.tmp_{uuid.uuid4().hex}'
    final_objs: list[str] = []
    for rel_obj in ninja_objs:
        if rel_obj in delta_obj_map:
            final_objs.append(str(delta_obj_map[rel_obj]))
        else:
            prebuilt = build_root / rel_obj
            if not prebuilt.is_file():
                raise FileNotFoundError(f'missing prebuilt pypto_core object: {prebuilt}')
            final_objs.append(str(prebuilt))
    final_objs.extend(str(p) for p in extra_objs)

    resolved_libs = [
        lib if (lib.startswith('-') or Path(lib).is_absolute()) else str(build_root / lib)
        for lib in link_libs
    ]
    link_cmd = [
        '/usr/bin/c++', '-fPIC', '-O2', '-g0', '-DNDEBUG',
        '-shared', '-Wl,--gc-sections', '-Wl,--strip-debug',
        '-o', str(tmp_so),
        *final_objs,
        *resolved_libs,
    ]
    proc = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        tmp_so.unlink(missing_ok=True)
        raise RuntimeError(f'pypto_core delta link failed:\n{proc.stderr[-3000:]}')
    tmp_so.replace(out_so)
    link_s = round(time.monotonic() - t_link_start, 3)
    elapsed_s = round(time.monotonic() - t0, 3)
    return {
        'layer': 'pypto_cpp',
        'so_path': str(out_so),
        'so_name': so_name,
        'so_size_bytes': out_so.stat().st_size,
        'recompiled_count': len(compile_jobs),
        'affected_count': len(affected_cpps) + len(extra_new_cpps),
        'compile_s': compile_s,
        'link_s': link_s,
        'elapsed_s': elapsed_s,
    }


def _cache_key(layer: str, payload: dict[str, Any]) -> str:
    body = {'lock_sha256': _lock_file_sha256(), 'layer': layer, **payload}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _should_use_build_sandbox() -> bool:
    """Return True when building untrusted candidate C++ code from the Trusted Host."""
    if os.environ.get('PTOBENCH_BUILD_SANDBOX') == '1':
        return False
    if _sandbox_stack_src_root() is not None:
        # Already inside an isolated Bubblewrap sandbox (e.g. Agent ptobench-toolchain).
        return False
    import isolation
    return isolation.enabled()


def _copy_regular_file_safe(src: Path, dst: Path) -> None:
    """Copy a single regular file without following symlinks planted by untrusted builds."""
    with file_tree.open_file(src) as fd:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(os.dup(fd), 'rb') as reader, open(dst, 'wb') as writer:
            shutil.copyfileobj(reader, writer, length=1024 * 1024)


def _copy_regular_tree_safe(src_dir: Path, dst_dir: Path) -> None:
    """Recursively copy ONLY real regular files and directories, rejecting symlinks."""
    entries = file_tree.scan_tree(src_dir, excluded_names=frozenset(), reject_special=True)
    for rel, info in sorted(entries.items()):
        if info['kind'] == 'symlink':
            raise RuntimeError(f'untrusted toolchain build emitted forbidden symlink: {rel}')
        if info['kind'] == 'directory':
            (dst_dir / rel).mkdir(parents=True, exist_ok=True)
    for rel, info in sorted(entries.items()):
        if info['kind'] == 'file':
            _copy_regular_file_safe(src_dir / rel, dst_dir / rel)


def _run_sandboxed_build(
    *,
    overlay_dir: Path,
    work_dir: Path,
    cli_args: list[str],
    pto_isa_overlay_dir: Path | None = None,
    timeout_s: int = 300,
) -> dict[str, Any]:
    """Execute untrusted C++/CMake/build_config.py toolchain compilation inside Bubblewrap.

    Mounts ONLY clean RO toolchain sources, CPU compilers, RO overlay, and RW work_dir.
    Zero NPU devices, zero sealed_assets, zero modes/.env*, zero .git, zero network.
    """
    import isolation

    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    report_name = f'.build_report_{uuid.uuid4().hex}.json'
    host_report = work_dir / report_name
    sandbox_report = f'/ptobench/build_work/{report_name}'

    eval_dir = Path(__file__).resolve().parent
    helper_files = (
        'common.py', 'tuning.py', 'tuning_policies.json',
        'fullstack_hooks.py', 'toolchain_builder.py', 'file_tree.py',
    )
    with tempfile.TemporaryDirectory(prefix='ptobench-build-eval-') as eval_stage:
        eval_stage_dir = Path(eval_stage)
        for fname in helper_files:
            src = eval_dir / fname
            if src.is_file():
                shutil.copyfile(src, eval_stage_dir / fname)

        view = isolation.View(isolate_network=True).system()
        tc_env = view.agent_toolchain()
        view.add(eval_stage_dir, '/ptobench/build_eval')
        view.add(overlay_dir.resolve(), '/ptobench/build_overlay')
        view.add(work_dir, '/ptobench/build_work', write=True)
        extra_args = list(cli_args)
        if pto_isa_overlay_dir is not None and pto_isa_overlay_dir.is_dir():
            view.add(pto_isa_overlay_dir.resolve(), '/ptobench/build_pto_isa_overlay')
            extra_args.extend(['--pto-isa-overlay', '/ptobench/build_pto_isa_overlay'])

        env = isolation.clean_environment(os.environ, agent=True)
        for k, v in tc_env.get('env', {}).items():
            env[k] = v
        path_entries = list(tc_env.get('path_entries', ()))
        for p in ('/usr/bin', '/bin'):
            if p not in path_entries:
                path_entries.append(p)
        env['PATH'] = os.pathsep.join(path_entries)
        if tc_env.get('ld_library_paths'):
            env['LD_LIBRARY_PATH'] = os.pathsep.join(tc_env['ld_library_paths'])
        env['PYTHONPATH'] = '/ptobench/build_eval'
        env['PTOBENCH_BUILD_SANDBOX'] = '1'

        cmd = [
            sys.executable,
            '/ptobench/build_eval/toolchain_builder.py',
            *extra_args,
            '--overlay-dir', '/ptobench/build_overlay',
            '--work-dir', '/ptobench/build_work',
            '--report-json', sandbox_report,
        ]
        try:
            proc = subprocess.run(
                view.argv(cmd, cwd='/ptobench/build_work', environment=env),
                env=isolation.sandbox_launcher_environment(env),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode != 0 or not host_report.is_file() or host_report.is_symlink():
                detail = (proc.stderr or proc.stdout or '').strip()[-3000:]
                raise RuntimeError(f'sandboxed toolchain build failed (rc={proc.returncode}):\n{detail}')
            with file_tree.open_file(host_report) as fd:
                with os.fdopen(os.dup(fd), 'rb') as stream:
                    return json.load(stream)
        finally:
            host_report.unlink(missing_ok=True)


def ensure_cached_simpler_build(
    candidate_workspace: str | Path,
    overlays: dict[str, dict[str, Any]],
    *,
    platform: str = 'a2a3',
    runtime_name: str = 'tensormap_and_ringbuffer',
    pto_isa_root: Path | None = None,
) -> dict[str, Any] | None:
    """Build or reuse Host SHA-256 cached custom simpler runtime binaries (sandboxed on Host)."""
    simpler_info = overlays.get('simpler')
    if not simpler_info:
        return None
    overlay_dir = Path(simpler_info['source_dir'])
    if not _simpler_has_cpp_overlay(overlay_dir):
        return None

    isa_info = overlays.get('pto_isa') or {}
    isa_sha = isa_info.get('sha256', 'pinned')
    key = _cache_key('simpler', {
        'simpler_sha256': simpler_info['sha256'],
        'pto_isa_sha256': isa_sha,
        'platform': platform,
        'runtime_name': runtime_name,
    })
    cache_root = resolve_trusted_cache_root(candidate_workspace)
    cache_root.mkdir(parents=True, exist_ok=True)
    entry_dir = cache_root / f'simpler_{key[:24]}'
    ready_file = entry_dir / '.ready.json'
    lock_file = cache_root / f'.simpler_{key[:24]}.lock'

    with open(lock_file, 'w', encoding='utf-8') as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        if ready_file.is_file() and (entry_dir / 'lib').is_dir():
            meta = json.loads(ready_file.read_text(encoding='utf-8'))
            return {**meta, 'cache_hit': True, 'cache_key': key, 'lib_dir': str(entry_dir / 'lib')}

        # Reuse a persistent scratch CMake cache under cache_root/_simpler_work for fast incremental rebuilds!
        work_dir = cache_root / f'_simpler_work_{platform}'
        if _should_use_build_sandbox():
            isa_ov_dir = Path(isa_info['source_dir']) if isa_info.get('source_dir') else None
            report = _run_sandboxed_build(
                overlay_dir=overlay_dir,
                work_dir=work_dir,
                pto_isa_overlay_dir=isa_ov_dir,
                cli_args=[
                    '--build-simpler',
                    '--platform', platform,
                    '--runtime-name', runtime_name,
                    '--pto-isa-stamp', isa_sha[:12],
                ],
            )
            built_lib_dir = work_dir / 'lib'
        else:
            report = build_simpler_runtime(
                overlay_dir,
                work_dir,
                platform=platform,
                runtime_names=(runtime_name,),
                pto_isa_root=pto_isa_root,
                pto_isa_stamp=isa_sha[:12],
            )
            built_lib_dir = Path(report['lib_dir'])
        tmp_entry = cache_root / f'.tmp_simpler_{key[:24]}_{uuid.uuid4().hex}'
        try:
            tmp_entry.mkdir(parents=True, exist_ok=True)
            _copy_regular_tree_safe(built_lib_dir, tmp_entry / 'lib')
            meta = {
                'cache_key': key,
                'simpler_sha256': simpler_info['sha256'],
                'pto_isa_sha256': isa_sha,
                'platform': platform,
                'runtime_name': runtime_name,
                'elapsed_s': report['elapsed_s'],
            }
            (tmp_entry / '.ready.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
            if entry_dir.exists():
                shutil.rmtree(entry_dir)
            tmp_entry.replace(entry_dir)
        finally:
            if tmp_entry.exists():
                shutil.rmtree(tmp_entry, ignore_errors=True)
        return {**meta, 'cache_hit': False, 'lib_dir': str(entry_dir / 'lib')}


def ensure_cached_pypto_core_build(
    candidate_workspace: str | Path,
    overlays: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    """Build or reuse Host SHA-256 cached custom pypto_core C++ extension .so (sandboxed on Host)."""
    cpp_info = overlays.get('pypto_cpp')
    if not cpp_info:
        return None
    overlay_dir = Path(cpp_info['source_dir'])
    key = _cache_key('pypto_core', {'pypto_cpp_sha256': cpp_info['sha256']})
    cache_root = resolve_trusted_cache_root(candidate_workspace)
    cache_root.mkdir(parents=True, exist_ok=True)
    entry_dir = cache_root / f'pypto_core_{key[:24]}'
    ready_file = entry_dir / '.ready.json'
    lock_file = cache_root / f'.pypto_core_{key[:24]}.lock'

    with open(lock_file, 'w', encoding='utf-8') as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        if ready_file.is_file():
            meta = json.loads(ready_file.read_text(encoding='utf-8'))
            so_path = entry_dir / meta['so_name']
            if so_path.is_file():
                return {**meta, 'cache_hit': True, 'so_path': str(so_path)}

        work_dir = cache_root / '_pypto_core_work'
        if _should_use_build_sandbox():
            report = _run_sandboxed_build(
                overlay_dir=overlay_dir,
                work_dir=work_dir,
                cli_args=['--build-pypto-core'],
            )
            so_name = Path(report['so_name']).name
            built_so = work_dir / so_name
        else:
            report = build_pypto_core(overlay_dir, work_dir)
            so_name = Path(report['so_name']).name
            built_so = Path(report['so_path'])
        tmp_entry = cache_root / f'.tmp_pypto_core_{key[:24]}_{uuid.uuid4().hex}'
        try:
            tmp_entry.mkdir(parents=True, exist_ok=True)
            _copy_regular_file_safe(built_so, tmp_entry / so_name)
            meta = {
                'cache_key': key,
                'pypto_cpp_sha256': cpp_info['sha256'],
                'so_name': so_name,
                'so_size_bytes': (tmp_entry / so_name).stat().st_size,
                'recompiled_count': report['recompiled_count'],
                'compile_s': report['compile_s'],
                'link_s': report['link_s'],
                'elapsed_s': report['elapsed_s'],
            }
            (tmp_entry / '.ready.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
            if entry_dir.exists():
                shutil.rmtree(entry_dir)
            tmp_entry.replace(entry_dir)
        finally:
            if tmp_entry.exists():
                shutil.rmtree(tmp_entry, ignore_errors=True)
        return {**meta, 'cache_hit': False, 'so_path': str(entry_dir / so_name)}


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Internal sandboxed toolchain build worker.')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--build-simpler', action='store_true')
    mode.add_argument('--build-pypto-core', action='store_true')
    parser.add_argument('--overlay-dir', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--report-json', type=Path, required=True)
    parser.add_argument('--platform', default='a2a3')
    parser.add_argument('--runtime-name', default='tensormap_and_ringbuffer')
    parser.add_argument('--pto-isa-overlay', type=Path, default=None)
    parser.add_argument('--pto-isa-stamp', default='pinned')
    args = parser.parse_args(argv)

    if args.build_simpler:
        eff_isa = None
        if args.pto_isa_overlay is not None and args.pto_isa_overlay.is_dir():
            eff_isa = args.work_dir / 'pto_isa_merged'
            fullstack_hooks.materialize_pto_isa_overlay(
                default_pto_isa_root(), args.pto_isa_overlay, eff_isa
            )
        report = build_simpler_runtime(
            args.overlay_dir,
            args.work_dir,
            platform=args.platform,
            runtime_names=(args.runtime_name,),
            pto_isa_root=eff_isa,
            pto_isa_stamp=args.pto_isa_stamp,
        )
    else:
        report = build_pypto_core(args.overlay_dir, args.work_dir)
    common.write_json(args.report_json, report)
    return 0


if __name__ == '__main__':
    raise SystemExit(_cli_main())
