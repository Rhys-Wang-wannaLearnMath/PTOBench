"""Full-stack compiler/runtime flag plumbing and sparse toolchain overlay helpers.

Zero overhead when candidate/toolchain/ is absent and no v2 flags are set.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
from typing import Any

import common
import tuning as tuning_mod


TOOLCHAIN_LAYERS = ('pypto_python', 'pypto_cpp', 'pto_isa', 'simpler')
_HOOKS_INSTALLED_KEY = None
_ACTIVE_STATE: dict[str, Any] = {
    'ptoas_flags': [],
    'ccec_flags': [],
    'ccec_aic_flags': [],
    'ccec_aiv_flags': [],
    'orch_cxx_flags': [],
    'pypto': {},
    'custom_simpler_sha256': None,
}


def get_pass_options() -> dict[str, Any]:
    """Return active tuning.json pypto.pass_options for custom Python passes."""
    return dict((_ACTIVE_STATE.get('pypto') or {}).get('pass_options') or {})


def _candidate_root(workspace: str | Path) -> Path:
    ws = Path(workspace)
    cand = ws / 'candidate'
    return cand if cand.is_dir() else ws


def inspect_toolchain_overlays(candidate_workspace: str | Path) -> dict[str, dict[str, Any]]:
    """Detect sparse files under candidate/toolchain/<layer> and compute SHA-256 provenance.

    Returns {} in <0.1ms when candidate/toolchain/ is absent (default untouched case).
    Rejects symlinks and path traversal.
    """
    tc_root = _candidate_root(candidate_workspace) / 'toolchain'
    if not tc_root.is_dir():
        return {}

    overlays: dict[str, dict[str, Any]] = {}
    for layer in TOOLCHAIN_LAYERS:
        layer_dir = tc_root / layer
        if not layer_dir.exists():
            continue
        if layer_dir.is_symlink() or not layer_dir.is_dir():
            raise ValueError(f'toolchain layer must be a real directory: {layer}')
        files: list[tuple[str, str]] = []
        for path in sorted(layer_dir.rglob('*')):
            if path.is_symlink():
                raise ValueError(f'symlinks are forbidden in candidate/toolchain/{layer}: {path.name}')
            if not path.is_file():
                continue
            rel = path.relative_to(layer_dir)
            if '..' in rel.parts or rel.is_absolute():
                raise ValueError(f'unsafe relative path in candidate/toolchain/{layer}: {rel}')
            if any(p == '__pycache__' or p.endswith('.pyc') for p in rel.parts):
                continue
            files.append((str(rel), common.sha256_file(path)))
        if files:
            digest = hashlib.sha256(
                json.dumps({'layer': layer, 'files': files}, separators=(',', ':')).encode()
            ).hexdigest()
            overlays[layer] = {
                'layer': layer,
                'source_dir': str(layer_dir.resolve()),
                'file_count': len(files),
                'files': [f for f, _ in files],
                'sha256': digest,
            }
    return overlays


def _symlink_tree_with_overlay(base_dir: Path, overlay_dir: Path | None, dest_dir: Path, *,
                               strip_prefix: str | None = None,
                               allowed_roots: tuple[str, ...] | None = None) -> None:
    """Create dest_dir mirroring base_dir via symlinks, overridden by copies from overlay_dir."""
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    overlay_map: dict[Path, Path] = {}
    if overlay_dir is not None and overlay_dir.is_dir():
        for src in sorted(overlay_dir.rglob('*')):
            if not src.is_file() or src.is_symlink():
                continue
            rel = src.relative_to(overlay_dir)
            if strip_prefix and rel.parts and rel.parts[0] == strip_prefix:
                rel = Path(*rel.parts[1:])
            if not rel.parts:
                continue
            if allowed_roots is not None and rel.parts[0] not in allowed_roots:
                raise ValueError(
                    f'overlay file {rel} must reside under one of {list(allowed_roots)}'
                )
            overlay_map[rel] = src

    for src in sorted(base_dir.rglob('*')):
        if '__pycache__' in src.parts or src.suffix in ('.pyc', '.pyo'):
            continue
        rel = src.relative_to(base_dir)
        if allowed_roots is not None and (not rel.parts or rel.parts[0] not in allowed_roots):
            continue
        dst = dest_dir / rel
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        elif src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            if rel in overlay_map:
                shutil.copyfile(overlay_map[rel], dst)
            else:
                os.symlink(src.resolve(), dst)

    # Also copy brand-new files added by the overlay that do not exist in base_dir.
    for rel, src in overlay_map.items():
        dst = dest_dir / rel
        if not dst.exists() and not dst.is_symlink():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)


def materialize_pypto_python_overlay(
    overlay_dir: Path | None,
    dest_pkg_root: Path,
    *,
    base_pypto_dir: Path | None = None,
    custom_pypto_core_so: Path | None = None,
) -> Path:
    """Merge installed pypto package + sparse candidate/toolchain/pypto_python/ overlay.

    If custom_pypto_core_so is provided, replaces pypto_core*.so in the merged package.
    Returns dest_pkg_root (to be prepended to PYTHONPATH).
    """
    if base_pypto_dir is None:
        import pypto
        base_pypto_dir = Path(pypto.__file__).resolve().parent
    pkg_dst = dest_pkg_root / 'pypto'
    _symlink_tree_with_overlay(base_pypto_dir, overlay_dir, pkg_dst, strip_prefix='pypto')
    if custom_pypto_core_so is not None:
        so_path = Path(custom_pypto_core_so).resolve()
        if not so_path.is_file():
            raise FileNotFoundError(f'custom pypto_core extension missing: {so_path}')
        for existing in pkg_dst.glob('pypto_core*.so'):
            existing.unlink()
        target_so = pkg_dst / so_path.name
        try:
            os.link(so_path, target_so)
        except OSError:
            shutil.copyfile(so_path, target_so)
    return dest_pkg_root


def materialize_pto_isa_overlay(
    base_pto_isa_root: Path,
    overlay_dir: Path,
    dest_root: Path,
) -> Path:
    """Merge pinned pto-isa {include,pkg_inc} headers + candidate/toolchain/pto_isa/ overlay."""
    _symlink_tree_with_overlay(
        base_pto_isa_root,
        overlay_dir,
        dest_root,
        allowed_roots=('include', 'pkg_inc'),
    )
    return dest_root


def _install_ptoas_hook() -> None:
    if not _ACTIVE_STATE['ptoas_flags']:
        return
    import pypto.backend.pto_backend as pb
    import pypto.runtime.debug.pto_rebuild as pr

    if not getattr(pb._get_ptoas_flags, '_ptobench_wrapped', False):
        orig_get = pb._get_ptoas_flags

        def wrapped_get(*args, **kwargs):
            extra = _ACTIVE_STATE['ptoas_flags']
            return tuning_mod.resolve_ptoas_flags(orig_get(*args, **kwargs), extra) if extra else orig_get(*args, **kwargs)

        wrapped_get._ptobench_wrapped = True
        wrapped_get._ptobench_orig = orig_get
        pb._get_ptoas_flags = wrapped_get

    if not getattr(pr._ptoas_flags, '_ptobench_wrapped', False):
        orig_rebuild = pr._ptoas_flags

        def wrapped_rebuild(pto_content: str) -> list[str]:
            extra = _ACTIVE_STATE['ptoas_flags']
            return tuning_mod.resolve_ptoas_flags(orig_rebuild(pto_content), extra) if extra else orig_rebuild(pto_content)

        wrapped_rebuild._ptobench_wrapped = True
        wrapped_rebuild._ptobench_orig = orig_rebuild
        pr._ptoas_flags = wrapped_rebuild


def _install_binary_revision_hook() -> None:
    """Mix active ccec/orch compile flags and custom simpler overlay digest into BinaryCacheContext."""
    if not (
        _ACTIVE_STATE['ccec_flags']
        or _ACTIVE_STATE['ccec_aic_flags']
        or _ACTIVE_STATE['ccec_aiv_flags']
        or _ACTIVE_STATE['orch_cxx_flags']
        or _ACTIVE_STATE['custom_simpler_sha256']
    ):
        return
    import pypto.runtime.device_runner as dr

    if getattr(dr._runtime_revision, '_ptobench_wrapped', False):
        return
    orig_rev = dr._runtime_revision

    def wrapped_rev(compiler):
        base = orig_rev(compiler)
        if base is None:
            return None
        payload = {
            'base': base,
            'simpler_sha': _ACTIVE_STATE['custom_simpler_sha256'],
            'ccec': _ACTIVE_STATE['ccec_flags'],
            'ccec_aic': _ACTIVE_STATE['ccec_aic_flags'],
            'ccec_aiv': _ACTIVE_STATE['ccec_aiv_flags'],
            'orch_cxx': _ACTIVE_STATE['orch_cxx_flags'],
        }
        if not any(payload[k] for k in ('simpler_sha', 'ccec', 'ccec_aic', 'ccec_aiv', 'orch_cxx')):
            return base
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    wrapped_rev._ptobench_wrapped = True
    wrapped_rev._ptobench_orig = orig_rev
    dr._runtime_revision = wrapped_rev


def _install_ccec_and_orch_hooks() -> None:
    if not (
        _ACTIVE_STATE['ccec_flags']
        or _ACTIVE_STATE['ccec_aic_flags']
        or _ACTIVE_STATE['ccec_aiv_flags']
        or _ACTIVE_STATE['orch_cxx_flags']
    ):
        return
    import simpler_setup.toolchain as st
    import simpler_setup.kernel_compiler as skc

    if (
        _ACTIVE_STATE['ccec_flags']
        or _ACTIVE_STATE['ccec_aic_flags']
        or _ACTIVE_STATE['ccec_aiv_flags']
    ) and not getattr(st.CCECToolchain.get_compile_flags, '_ptobench_wrapped', False):
        orig_ccec = st.CCECToolchain.get_compile_flags

        def wrapped_ccec(self, core_type: str = 'aiv', **kwargs) -> list[str]:
            flags = list(orig_ccec(self, core_type=core_type, **kwargs))
            if _ACTIVE_STATE['ccec_flags']:
                flags.extend(_ACTIVE_STATE['ccec_flags'])
            if core_type == 'aic' and _ACTIVE_STATE['ccec_aic_flags']:
                flags.extend(_ACTIVE_STATE['ccec_aic_flags'])
            elif core_type == 'aiv' and _ACTIVE_STATE['ccec_aiv_flags']:
                flags.extend(_ACTIVE_STATE['ccec_aiv_flags'])
            return flags

        wrapped_ccec._ptobench_wrapped = True
        wrapped_ccec._ptobench_orig = orig_ccec
        st.CCECToolchain.get_compile_flags = wrapped_ccec

    if _ACTIVE_STATE['orch_cxx_flags'] and not getattr(
        skc.KernelCompiler._orchestration_compile_flags, '_ptobench_wrapped', False
    ):
        orig_orch = skc.KernelCompiler._orchestration_compile_flags

        def wrapped_orch(self, toolchain) -> list[str]:
            extra = _ACTIVE_STATE['orch_cxx_flags']
            base = orig_orch(self, toolchain)
            return [*base, *extra] if extra else base

        wrapped_orch._ptobench_wrapped = True
        wrapped_orch._ptobench_orig = orig_orch
        skc.KernelCompiler._orchestration_compile_flags = wrapped_orch

    _install_binary_revision_hook()


def _install_pypto_pass_hooks() -> None:
    pypto_cfg = _ACTIVE_STATE['pypto'] or {}
    l0c_db = pypto_cfg.get('enable_pypto_l0c_double_buffer')
    rt_name = pypto_cfg.get('runtime')
    vlevel_name = pypto_cfg.get('verification_level')
    emit_loc = pypto_cfg.get('emit_source_loc')
    disabled_passes = list(pypto_cfg.get('disabled_passes') or ())

    if (
        l0c_db is not None
        or rt_name is not None
        or vlevel_name is not None
        or emit_loc is not None
    ):
        ir_compile = importlib.import_module('pypto.ir.compile')
        pypto_ir = importlib.import_module('pypto.ir')
        from pypto.pypto_core.passes import RuntimeKind, VerificationLevel

        if not getattr(ir_compile._run_pass_pipeline, '_ptobench_wrapped', False):
            orig_pipeline = ir_compile._run_pass_pipeline

            def wrapped_pipeline(program, **kwargs):
                cfg = _ACTIVE_STATE['pypto'] or {}
                cur_l0c = cfg.get('enable_pypto_l0c_double_buffer')
                cur_rt = cfg.get('runtime')
                cur_vl = cfg.get('verification_level')
                if cur_l0c is not None and kwargs.get('enable_pypto_l0c_double_buffer') is None:
                    kwargs['enable_pypto_l0c_double_buffer'] = bool(cur_l0c)
                if cur_rt is not None and kwargs.get('runtime') is None:
                    kwargs['runtime'] = RuntimeKind[cur_rt.upper()]
                if cur_vl is not None and kwargs.get('verification_level') is None:
                    kwargs['verification_level'] = VerificationLevel[cur_vl.upper()]
                return orig_pipeline(program, **kwargs)

            wrapped_pipeline._ptobench_wrapped = True
            wrapped_pipeline._ptobench_orig = orig_pipeline
            ir_compile._run_pass_pipeline = wrapped_pipeline

        if emit_loc is not None and not getattr(ir_compile.compile, '_ptobench_wrapped', False):
            orig_compile = ir_compile.compile

            def wrapped_compile(program, **kwargs):
                cur_emit = (_ACTIVE_STATE['pypto'] or {}).get('emit_source_loc')
                if cur_emit is not None and kwargs.get('emit_source_loc') is None:
                    kwargs['emit_source_loc'] = bool(cur_emit)
                return orig_compile(program, **kwargs)

            wrapped_compile._ptobench_wrapped = True
            wrapped_compile._ptobench_orig = orig_compile
            ir_compile.compile = wrapped_compile
            if getattr(pypto_ir, 'compile', None) is orig_compile:
                pypto_ir.compile = wrapped_compile

    if disabled_passes:
        from pypto.ir.pass_manager import PassManager

        if not getattr(PassManager._get_pass_factories, '_ptobench_wrapped', False):
            orig_factories = PassManager._get_pass_factories

            def wrapped_factories(strategy, *, analyze_auto_scopes_for_deps):
                factories = orig_factories(
                    strategy, analyze_auto_scopes_for_deps=analyze_auto_scopes_for_deps
                )
                disabled_set = set((_ACTIVE_STATE['pypto'] or {}).get('disabled_passes') or ())
                if not disabled_set:
                    return factories
                kept = []
                for factory in factories:
                    fname = getattr(factory, '__name__', '')
                    if fname in disabled_set:
                        continue
                    if fname == '<lambda>':
                        try:
                            inst = factory()
                            inst_name = getattr(inst, 'name', '')
                            if inst_name in disabled_set:
                                continue
                        except Exception:
                            pass
                    kept.append(factory)
                return tuple(kept)

            wrapped_factories._ptobench_wrapped = True
            wrapped_factories._ptobench_orig = orig_factories
            PassManager._get_pass_factories = staticmethod(wrapped_factories)


def install_fullstack_hooks(fullstack: dict[str, Any] | None) -> None:
    """Install or update all active full-stack compiler/pass hooks for the current process."""
    global _HOOKS_INSTALLED_KEY
    cfg = fullstack or {}
    key = json.dumps(cfg, sort_keys=True, separators=(',', ':'))
    _ACTIVE_STATE['ptoas_flags'] = list(cfg.get('ptoas_flags') or ())
    _ACTIVE_STATE['ccec_flags'] = list(cfg.get('ccec_flags') or ())
    _ACTIVE_STATE['ccec_aic_flags'] = list(cfg.get('ccec_aic_flags') or ())
    _ACTIVE_STATE['ccec_aiv_flags'] = list(cfg.get('ccec_aiv_flags') or ())
    _ACTIVE_STATE['orch_cxx_flags'] = list(cfg.get('orch_cxx_flags') or ())
    _ACTIVE_STATE['pypto'] = dict(cfg.get('pypto') or {})
    if not cfg:
        _HOOKS_INSTALLED_KEY = None
        return
    if _HOOKS_INSTALLED_KEY == key:
        return
    _HOOKS_INSTALLED_KEY = key

    _install_ptoas_hook()
    _install_ccec_and_orch_hooks()
    _install_pypto_pass_hooks()


def install_simpler_runtime_override(
    simpler_lib_dir: str | Path | None,
    *,
    simpler_src_root: str | Path | None = None,
    simpler_sha256: str | None = None,
) -> None:
    """Redirect simpler RuntimeBuilder._LIB_DIR and KernelCompiler PROJECT_ROOT to custom overlays."""
    if simpler_lib_dir:
        lib_path = Path(simpler_lib_dir).resolve()
        if not lib_path.is_dir():
            raise FileNotFoundError(f'custom simpler lib directory missing: {lib_path}')
        import simpler_setup.runtime_builder as rb

        rb.RuntimeBuilder._LIB_DIR = lib_path
        if hasattr(rb, '_LIB_DIR'):
            rb._LIB_DIR = lib_path

    if simpler_src_root:
        src_path = Path(simpler_src_root).resolve()
        if not src_path.is_dir():
            raise FileNotFoundError(f'custom simpler src directory missing: {src_path}')
        import simpler_setup.compile_paths as scp
        import simpler_setup.environment as senv
        import simpler_setup.kernel_compiler as skc
        import simpler_setup.runtime_builder as rb
        import simpler_setup.runtime_compiler as rc

        scp.PROJECT_ROOT = src_path
        senv.PROJECT_ROOT = src_path
        skc.PROJECT_ROOT = src_path
        rb.PROJECT_ROOT = src_path
        rc.PROJECT_ROOT = src_path

    if simpler_sha256:
        _ACTIVE_STATE['custom_simpler_sha256'] = str(simpler_sha256)
        _install_binary_revision_hook()
