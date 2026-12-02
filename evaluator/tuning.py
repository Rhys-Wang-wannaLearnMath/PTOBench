"""Full-stack tuning contract (Schema v2) across PyPTO, PTOAS, CCEC, and Simpler.

Accepts both legacy v1 flat keys and v2 grouped sections while strictly rejecting
unsafe compiler flags, file I/O injection, out-of-bounds resource sizes, and
diagnostic profiling toggles. Pure metadata/config validation never launches NPU work.
"""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any


DEFAULTS = {'memory_planner': 'PYPTO', 'analyze_auto_scopes_for_deps': False}
MANAGED_DEFAULTS = {'strategy': 'Default', 'ring_task_window': None, 'ring_heap': None,
                    'ring_dep_pool': None, 'aicpu_thread_num': None}
REASONS = {
    'strategy': 'Supports Default or a custom OptimizationStrategy from candidate/toolchain/pypto_python/.',
    'pass_options': 'Optional dict of safe scalar pass options.',
    'ring_task_window': 'In-flight task slots per runtime ring (256..4,194,304 or 4-tuple).',
    'ring_heap': 'Runtime heap size in bytes (64 KiB..16 GiB or 4-tuple).',
    'ring_dep_pool': 'Runtime dependency pool capacity (256..8,388,608 or 4-tuple).',
    'aicpu_thread_num': 'AICPU scheduler thread count (0 or 2..16), wired to L2 RunConfig and L3 DistributedConfig.',
}
DIAGNOSTICS = ('dump_passes', 'dump_ptoas_passes', 'compile_profiling', 'enable_pmu',
               'enable_chip_swimlane', 'enable_dep_gen', 'enable_scope_stats', 'enable_dump_args',
               'diagnostic_phase', 'disabled_diagnostics')

POLICY_PATH = Path(__file__).with_name('tuning_policies.json')

# Bounds for full-stack v2 knobs.
RING_TASK_WINDOW_BOUNDS = (256, 4_194_304)
RING_HEAP_BOUNDS = (65_536, 17_179_869_184)  # 64 KiB .. 16 GiB
RING_DEP_POOL_BOUNDS = (256, 8_388_608)
AICPU_THREAD_RANGE = (2, 16)
NUM_SUB_WORKERS_BOUNDS = (0, 16)
VALID_RUNTIMES = frozenset(('tensormap_and_ringbuffer', 'host_build_graph'))
VALID_VERIFICATION_LEVELS = frozenset(('BASIC', 'NONE', 'ROUNDTRIP'))
VALID_MEMORY_PLANNERS = frozenset(('PYPTO', 'DSA_RP', 'PTOAS'))

_IDENT_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]{0,127}$')
_FLAG_TOKEN_RE = re.compile(r'^-[A-Za-z0-9_.,=+-]{1,127}$')
_MAX_FLAGS_PER_LIST = 64

_DENIED_EXACT_FLAGS = frozenset((
    '-o', '-c', '-E', '-S', '-x', '-I', '-isystem', '-iquote', '-include', '-imacros',
    '-L', '-l', '-B', '-specs', '-Xclang', '-Xpreprocessor', '-Xassembler', '-Xlinker',
    '-MD', '-MMD', '-MF', '-MT', '-MQ', '-MP', '-MG', '-save-temps', '-dumpbase', '-dumpdir',
))
_DENIED_FLAG_PREFIXES = (
    '-I', '-isystem', '-iquote', '-include', '-imacros', '-L', '-l', '-Wl,',
    '-B', '-specs', '-fplugin', '-Xclang', '-Xpreprocessor', '-Xassembler', '-Xlinker',
    '--sysroot', '--crash-diagnostics-dir', '--pto-seam-ir-file', '--dot-',
    '--mlir-print-ir', '--mlir-elide', '-fprofile-', '-fcoverage-', '-MF', '-MT', '-MQ',
)
_DENIED_MLLVM_PREFIXES = (
    '-stats-file', '-print-after', '-print-before', '-debug', '-dot-', '-filter-print-funcs',
)

ALT_SYNC_PTOAS_FLAGS = frozenset((
    '--enable-graph-sync-solver',
    '--enable-bufid_sync',
    '--enable-inject-barrier-all-sync',
    '--no-enable-insert-sync',
))

_PYPTO_KEYS = frozenset((
    'memory_planner', 'analyze_auto_scopes_for_deps', 'enable_pypto_l0c_double_buffer',
    'strategy', 'runtime', 'verification_level', 'emit_source_loc', 'disabled_passes',
    'pass_options',
))
_SIMPLER_KEYS = frozenset((
    'ring_task_window', 'ring_heap', 'ring_dep_pool', 'aicpu_thread_num',
    'num_sub_workers', 'reset_persistent_windows', 'runtime_env',
))
_FLAG_LIST_KEYS = frozenset((
    'ptoas_flags', 'ccec_flags', 'ccec_aic_flags', 'ccec_aiv_flags', 'orch_cxx_flags',
))
_GROUP_KEYS = frozenset(('pypto', 'simpler', 'ir_override', 'schema_version'))
_ALL_V2_TOP_KEYS = _PYPTO_KEYS | _SIMPLER_KEYS | _FLAG_LIST_KEYS | _GROUP_KEYS

_RUNTIME_ENV_BOUNDS = {
    'PTO2_RING_SMP': (0, 1),
    'SIMPLER_OP_EXECUTE_TIMEOUT_US': (1_000_000, 120_000_000),
    'SIMPLER_STREAM_SYNC_TIMEOUT_MS': (1_000, 120_000),
}


@lru_cache(maxsize=4)
def _policies(path, modified, size):
    del modified, size
    return json.loads(Path(path).read_text())['cases']


def policy(case=None):
    if case is not None and POLICY_PATH.is_file():
        stat = POLICY_PATH.stat()
        cases = _policies(str(POLICY_PATH), stat.st_mtime_ns, stat.st_size)
        if case['case_id'] in cases:
            return cases[case['case_id']]
    return {'case_id': case.get('case_id') if case else None,
            'defaults': dict(DEFAULTS), 'options': {
                'memory_planner': {'editable': True, 'default': 'PYPTO', 'stage': 'compile',
                                   'values': ['PYPTO', 'DSA_RP', 'PTOAS']},
                'analyze_auto_scopes_for_deps': {'editable': True, 'default': False,
                                                 'stage': 'compile', 'values': [False, True]}}}


def defaults(case=None):
    return dict(policy(case)['defaults'])


def _validate_int_or_tuple(name: str, val: Any, bounds: tuple[int, int]) -> int | list[int]:
    lo, hi = bounds
    if type(val) is int:
        if not (lo <= val <= hi):
            raise ValueError(f'{name} must be in [{lo}, {hi}], got {val}')
        return val
    if isinstance(val, list) and 1 <= len(val) <= 4 and all(type(x) is int for x in val):
        for x in val:
            if not (lo <= x <= hi):
                raise ValueError(f'{name} element must be in [{lo}, {hi}], got {x}')
        return list(val)
    raise ValueError(f'{name} must be an int or list of 1..4 ints in [{lo}, {hi}]')


def _validate_flag_list(name: str, val: Any, *, allow_mllvm: bool) -> list[str]:
    if not isinstance(val, list):
        raise ValueError(f'{name} must be a list of compiler flag strings')
    if len(val) > _MAX_FLAGS_PER_LIST:
        raise ValueError(f'{name} exceeds maximum of {_MAX_FLAGS_PER_LIST} flags')
    result: list[str] = []
    idx = 0
    while idx < len(val):
        tok = val[idx]
        if type(tok) is not str or not _FLAG_TOKEN_RE.fullmatch(tok):
            raise ValueError(f'{name} contains invalid flag token: {tok!r}')
        if tok in _DENIED_EXACT_FLAGS or (tok.startswith('-o') and not tok.startswith('--')):
            raise ValueError(f'{name} forbids unsafe compiler flag: {tok!r}')
        if any(tok.startswith(prefix) for prefix in _DENIED_FLAG_PREFIXES):
            raise ValueError(f'{name} forbids unsafe compiler flag: {tok!r}')
        if tok == '-mllvm':
            if not allow_mllvm:
                raise ValueError(f'{name} does not permit -mllvm')
            if idx + 1 >= len(val):
                raise ValueError(f'{name}: -mllvm requires a following flag operand')
            nxt = val[idx + 1]
            if type(nxt) is not str or not _FLAG_TOKEN_RE.fullmatch(nxt) or nxt == '-mllvm':
                raise ValueError(f'{name} contains invalid -mllvm operand: {nxt!r}')
            if any(nxt.startswith(p) for p in _DENIED_MLLVM_PREFIXES):
                raise ValueError(f'{name} forbids unsafe -mllvm operand: {nxt!r}')
            result.extend([tok, nxt])
            idx += 2
            continue
        result.append(tok)
        idx += 1
    return result


def _validate_runtime_env(val: Any) -> dict[str, str]:
    if not isinstance(val, dict):
        raise ValueError('runtime_env must be an object')
    out: dict[str, str] = {}
    for k, v in val.items():
        if k not in _RUNTIME_ENV_BOUNDS:
            raise ValueError(f'runtime_env key is not allowlisted: {k!r}')
        lo, hi = _RUNTIME_ENV_BOUNDS[k]
        if type(v) is int:
            num = v
        elif type(v) is str and v.isdigit():
            num = int(v)
        else:
            raise ValueError(f'runtime_env[{k!r}] must be an integer in [{lo}, {hi}]')
        if not (lo <= num <= hi):
            raise ValueError(f'runtime_env[{k!r}] out of bounds [{lo}, {hi}]: {num}')
        out[k] = str(num)
    return out


def _validate_ir_override(val: Any) -> dict[str, Any]:
    if not isinstance(val, dict):
        raise ValueError('ir_override must be an object')
    unknown = set(val) - {'enabled', 'mode', 'force_ptoas'}
    if unknown:
        raise ValueError(f"unknown ir_override key(s): {', '.join(sorted(unknown))}")
    enabled = val.get('enabled', False)
    if type(enabled) is not bool:
        raise ValueError('ir_override.enabled must be true or false')
    mode = val.get('mode', 'artifact')
    if mode not in ('artifact', 'patch'):
        raise ValueError("ir_override.mode must be 'artifact' or 'patch'")
    force_ptoas = val.get('force_ptoas', False)
    if type(force_ptoas) is not bool:
        raise ValueError('ir_override.force_ptoas must be true or false')
    return {'enabled': enabled, 'mode': mode, 'force_ptoas': force_ptoas}


def resolve_ptoas_flags(base_flags: list[str], extra_flags: list[str]) -> list[str]:
    """Merge default PyPTO ptoas flags with user tuning.ptoas_flags safely.

    Automatically strips default `--enable-insert-sync` when an alternative sync
    pass (e.g. `--enable-graph-sync-solver`) or `--no-enable-insert-sync` appears,
    and overrides `--pto-level=...` without duplicating it.
    """
    if not extra_flags:
        return list(base_flags)
    drop_insert_sync = any(
        f in ALT_SYNC_PTOAS_FLAGS or any(f.startswith(alt + '=') for alt in ALT_SYNC_PTOAS_FLAGS)
        for f in extra_flags
    )
    override_level = any(f.startswith('--pto-level=') for f in extra_flags)
    merged: list[str] = []
    for f in base_flags:
        if drop_insert_sync and f == '--enable-insert-sync':
            continue
        if override_level and f.startswith('--pto-level='):
            continue
        merged.append(f)
    for f in extra_flags:
        if f == '--no-enable-insert-sync':
            continue
        merged.append(f)
    return merged


def _flatten_v2(value: dict[str, Any]) -> dict[str, Any]:
    """Flatten grouped v2 sections (`pypto`, `simpler`) while rejecting duplicates."""
    flat: dict[str, Any] = {}
    for k, v in value.items():
        if k in DIAGNOSTICS:
            raise ValueError(f'{k} is controlled by profile, not tuning.json')
        if k == 'schema_version':
            if v not in (1, 2):
                raise ValueError(f'unsupported tuning schema_version: {v!r}')
            continue
        if k == 'pypto':
            if not isinstance(v, dict):
                raise ValueError('pypto tuning section must be an object')
            for sub_k, sub_v in v.items():
                if sub_k in DIAGNOSTICS:
                    raise ValueError(f'{sub_k} is controlled by profile, not tuning.json')
                if sub_k not in _PYPTO_KEYS:
                    raise ValueError(f'unknown pypto tuning option: {sub_k}')
                if sub_k in flat or sub_k in value:
                    raise ValueError(f'duplicate tuning option in top-level and pypto: {sub_k}')
                flat[sub_k] = sub_v
        elif k == 'simpler':
            if not isinstance(v, dict):
                raise ValueError('simpler tuning section must be an object')
            for sub_k, sub_v in v.items():
                if sub_k in DIAGNOSTICS:
                    raise ValueError(f'{sub_k} is controlled by profile, not tuning.json')
                if sub_k not in _SIMPLER_KEYS:
                    raise ValueError(f'unknown simpler tuning option: {sub_k}')
                if sub_k in flat or sub_k in value:
                    raise ValueError(f'duplicate tuning option in top-level and simpler: {sub_k}')
                flat[sub_k] = sub_v
        else:
            if k not in _ALL_V2_TOP_KEYS:
                raise ValueError(f'unknown tuning option(s): {k}')
            flat[k] = v
    return flat


def validate(value, case=None):
    if not isinstance(value, dict):
        raise ValueError('tuning.json must contain an object')
    selected = policy(case)
    flat = _flatten_v2(value)

    result: dict[str, Any] = dict(selected['defaults'])
    for k, v in flat.items():
        if k == 'memory_planner':
            if type(v) is not str or v not in VALID_MEMORY_PLANNERS:
                raise ValueError('memory_planner must be one of: DSA_RP, PYPTO, PTOAS')
            result[k] = v
        elif k == 'analyze_auto_scopes_for_deps':
            if type(v) is not bool:
                raise ValueError('analyze_auto_scopes_for_deps must be true or false')
            result[k] = v
        elif k == 'enable_pypto_l0c_double_buffer':
            if type(v) is not bool:
                raise ValueError('enable_pypto_l0c_double_buffer must be true or false')
            result[k] = v
        elif k == 'strategy':
            if type(v) is not str or not _IDENT_RE.fullmatch(v):
                raise ValueError('strategy must be a valid identifier string')
            result[k] = v
        elif k == 'runtime':
            if type(v) is not str or v not in VALID_RUNTIMES:
                raise ValueError(f'runtime must be one of: {sorted(VALID_RUNTIMES)}')
            result[k] = v
        elif k == 'verification_level':
            if type(v) is not str or v not in VALID_VERIFICATION_LEVELS:
                raise ValueError(f'verification_level must be one of: {sorted(VALID_VERIFICATION_LEVELS)}')
            result[k] = v
        elif k == 'emit_source_loc':
            if type(v) is not bool:
                raise ValueError('emit_source_loc must be true or false')
            result[k] = v
        elif k == 'disabled_passes':
            if not isinstance(v, list) or len(v) > 64 or any(type(p) is not str or not _IDENT_RE.fullmatch(p) for p in v):
                raise ValueError('disabled_passes must be a list of pass identifier strings')
            result[k] = list(v)
        elif k == 'pass_options':
            if not isinstance(v, dict) or len(v) > 32:
                raise ValueError('pass_options must be a dict with at most 32 entries')
            clean_po = {}
            for pk, pv in v.items():
                if type(pk) is not str or not _IDENT_RE.fullmatch(pk):
                    raise ValueError(f'invalid pass_options key: {pk!r}')
                if not isinstance(pv, (bool, int, float, str)):
                    raise ValueError(f'invalid pass_options value for {pk!r}')
                if isinstance(pv, float) and not math.isfinite(pv):
                    raise ValueError(f'non-finite pass_options value for {pk!r}')
                clean_po[pk] = pv
            result[k] = clean_po
        elif k == 'ring_task_window':
            result[k] = _validate_int_or_tuple(k, v, RING_TASK_WINDOW_BOUNDS)
        elif k == 'ring_heap':
            result[k] = _validate_int_or_tuple(k, v, RING_HEAP_BOUNDS)
        elif k == 'ring_dep_pool':
            result[k] = _validate_int_or_tuple(k, v, RING_DEP_POOL_BOUNDS)
        elif k == 'aicpu_thread_num':
            if type(v) is not int or not (v == 0 or AICPU_THREAD_RANGE[0] <= v <= AICPU_THREAD_RANGE[1]):
                raise ValueError('aicpu_thread_num must be 0 or an int in [2, 16]')
            result[k] = v
        elif k == 'num_sub_workers':
            if type(v) is not int or not (NUM_SUB_WORKERS_BOUNDS[0] <= v <= NUM_SUB_WORKERS_BOUNDS[1]):
                raise ValueError(f'num_sub_workers must be an int in {list(NUM_SUB_WORKERS_BOUNDS)}')
            result[k] = v
        elif k == 'reset_persistent_windows':
            if type(v) is not bool:
                raise ValueError('reset_persistent_windows must be true or false')
            result[k] = v
        elif k == 'runtime_env':
            result[k] = _validate_runtime_env(v)
        elif k == 'ptoas_flags':
            result[k] = _validate_flag_list(k, v, allow_mllvm=False)
        elif k in ('ccec_flags', 'ccec_aic_flags', 'ccec_aiv_flags'):
            result[k] = _validate_flag_list(k, v, allow_mllvm=True)
        elif k == 'orch_cxx_flags':
            result[k] = _validate_flag_list(k, v, allow_mllvm=False)
        elif k == 'ir_override':
            result[k] = _validate_ir_override(v)
        else:
            raise ValueError(f'unknown tuning option(s): {k}')
    return result


def extract_fullstack(effective: dict[str, Any]) -> dict[str, Any]:
    """Project validated tuning dict into the 4 full-stack layers + ir_override."""
    return {
        'pypto': {
            k: effective[k]
            for k in (
                'memory_planner', 'analyze_auto_scopes_for_deps',
                'enable_pypto_l0c_double_buffer', 'strategy', 'runtime',
                'verification_level', 'emit_source_loc', 'disabled_passes', 'pass_options',
            )
            if k in effective
        },
        'ptoas_flags': list(effective.get('ptoas_flags', ())),
        'ccec_flags': list(effective.get('ccec_flags', ())),
        'ccec_aic_flags': list(effective.get('ccec_aic_flags', ())),
        'ccec_aiv_flags': list(effective.get('ccec_aiv_flags', ())),
        'orch_cxx_flags': list(effective.get('orch_cxx_flags', ())),
        'simpler': {
            k: effective[k]
            for k in (
                'ring_task_window', 'ring_heap', 'ring_dep_pool', 'aicpu_thread_num',
                'num_sub_workers', 'reset_persistent_windows', 'runtime_env',
            )
            if k in effective
        },
        'ir_override': dict(effective['ir_override']) if 'ir_override' in effective else {'enabled': False, 'mode': 'artifact', 'force_ptoas': False},
    }


def read(workspace, case=None):
    import os
    import file_tree
    workspace = Path(workspace)
    path = workspace / 'candidate' / 'tuning.json'
    if not path.exists() and (workspace / 'tuning.json').exists():
        path = workspace / 'tuning.json'
    try:
        with file_tree.open_file(path) as descriptor:
            if os.fstat(descriptor).st_size > 65536:
                raise ValueError('tuning.json exceeds 64 KiB')
            with os.fdopen(os.dup(descriptor), 'r', encoding='utf-8') as stream:
                def unique(pairs):
                    result = {}
                    for key, value in pairs:
                        if key in result:
                            raise ValueError(f'duplicate tuning option: {key}')
                        result[key] = value
                    return result
                value = json.load(stream, object_pairs_hook=unique)
    except FileNotFoundError:
        value = {}
    except (OSError, UnicodeError, json.JSONDecodeError, file_tree.UnsafeTreeError) as error:
        raise ValueError(f'invalid tuning.json: {error}') from error
    return validate(value, case)


def capabilities(case, profile):
    inherited = {**profile.get('runtime', {}), **case.get('runtime', {})}
    options = {name: dict(spec) for name, spec in policy(case)['options'].items()}
    managed_values = {
        'strategy': ['Default'],
        'ring_task_window': f'int|list[int] in {list(RING_TASK_WINDOW_BOUNDS)}',
        'ring_heap': f'int|list[int] in {list(RING_HEAP_BOUNDS)}',
        'ring_dep_pool': f'int|list[int] in {list(RING_DEP_POOL_BOUNDS)}',
        'aicpu_thread_num': '0 or 2..16',
    }
    for name, default in MANAGED_DEFAULTS.items():
        if name in options:
            continue
        options[name] = {
            'editable': True,
            'default': default,
            'values': managed_values[name],
            'reason': REASONS[name],
            'stage': 'compile' if name == 'strategy' else 'dispatch',
        }
        if name != 'strategy':
            options[name]['inherited_value'] = inherited.get(name)
            options[name]['inheritance'] = 'Case runtime > environment runtime > compiled/runtime default'
    return {
        'schema_version': 3,
        'case_id': case['case_id'],
        'options': options,
        'baseline': defaults(case),
        'hardware_tested_in_this_change': False,
        'fullstack_v2': {
            'pypto': ['memory_planner', 'analyze_auto_scopes_for_deps', 'enable_pypto_l0c_double_buffer',
                      'strategy', 'runtime', 'verification_level', 'emit_source_loc', 'disabled_passes'],
            'ptoas_flags': 'Safe PTOAS v0.60 CLI flags (auto-strips --enable-insert-sync when alternative sync flag is set).',
            'ccec_flags': 'Safe CANN ccec / -mllvm AICore flags (plus ccec_aic_flags, ccec_aiv_flags, orch_cxx_flags).',
            'simpler': {
                'ring_task_window': list(RING_TASK_WINDOW_BOUNDS),
                'ring_heap': list(RING_HEAP_BOUNDS),
                'ring_dep_pool': list(RING_DEP_POOL_BOUNDS),
                'aicpu_thread_num': '0 or 2..16 (L2 RunConfig + L3 DistributedConfig)',
                'num_sub_workers': list(NUM_SUB_WORKERS_BOUNDS),
                'reset_persistent_windows': [False, True],
                'runtime_env': sorted(_RUNTIME_ENV_BOUNDS),
            },
            'ir_override': ['enabled', 'mode (artifact|patch)', 'force_ptoas'],
        },
        'diagnostics': {
            'editable_in_tuning': False,
            'interface': 'profile runtime/pmu/compiler',
            'inherited_case_settings': {k: v for k, v in inherited.items() if k in DIAGNOSTICS},
        },
        'note': (
            'Schema v2 full-stack tuning is enabled on opt. All four layers (PyPTO, PTOAS v0.60, CCEC, Simpler) '
            'plus candidate/ir_override/ and candidate/toolchain/ overlays are supported. Baseline certification '
            'uses the Case default configuration; modified settings require passing ptobench evaluate.'
        ),
    }


def agent_capabilities(case, profile, baseline, current_identity=None):
    """Add Agent guidance and measured default status to the static permissions."""
    result = capabilities(case, profile)
    guidance = {
        'memory_planner': (
            'Choose local tile-buffer allocation and lifetime reuse.',
            'Applies to compiled local buffers; a different planner must pass evaluate.'),
        'analyze_auto_scopes_for_deps': (
            'Analyze dependencies in automatically generated orchestration scopes.',
            'Applies to reachable AUTO scopes; manual regions are skipped.'),
        'ring_task_window': (
            'Set the number of in-flight task slots per runtime ring.',
            'Int or 4-tuple in [256, 4194304].'),
        'ring_heap': (
            'Set runtime heap size in bytes.',
            'Int or 4-tuple in [65536, 17179869184].'),
        'ring_dep_pool': (
            'Set runtime dependency pool capacity.',
            'Int or 4-tuple in [256, 8388608].'),
        'aicpu_thread_num': (
            'Set the AICPU thread count used by orchestration and scheduling.',
            '0 or 2..16; applied to both L2 RunConfig and L3 DistributedConfig.'),
        'strategy': (
            'Select PyPTO OptimizationStrategy.',
            'Default or custom strategy defined via candidate/toolchain/pypto_python/.'),
    }
    for name, option in result['options'].items():
        if option.get('editable'):
            if 'type' not in option:
                default = option.get('default')
                option['type'] = {str: 'string', bool: 'boolean', int: 'integer'}.get(type(default), 'integer|list')
            option.setdefault('unit', 'not applicable')
            if name in guidance:
                option['description'], option['restrictions'] = guidance[name]
    configuration = defaults(case)
    fixtures = baseline.get('fixtures', {})
    rounds = baseline.get('iterations')
    verified = bool(
        baseline.get('status') == 'ready'
        and baseline.get('compiler_tuning') == configuration
        and (current_identity is None or baseline.get('tuning_identity') in (None, current_identity))
        and type(rounds) is int and rounds >= 3
        and fixtures and set(fixtures) == set(case.get('fixture_ids', []))
        and all(len(run.get('samples_effective_us', [])) == rounds
                and all(type(v) in (int, float) and math.isfinite(v) and v > 0
                        for v in run['samples_effective_us']) for run in fixtures.values()))
    result['hardware_tested_in_this_change'] = verified
    result['default_configuration_validation'] = {
        'status': 'passed' if verified else 'unverified',
        'scope': 'Registered starting implementation with the complete baseline default configuration.',
        'configuration': configuration,
        'correctness': 'passed' if verified else 'unverified',
        'clean_performance_baseline': 'passed' if verified else 'unverified',
        'other_values_verified': False,
        'note': 'Other allowed values and modified implementations require ptobench evaluate .; permissions do not certify all combinations or guarantee speedup.',
    }
    return result


def check_projection(runtime, requested, case=None):
    """Reject an unsupported/misrouted compiler setting before Candidate import."""
    value = validate(requested, case)
    if not callable(getattr(runtime, 'compile_kwargs', None)):
        raise ValueError('installed RunConfig lacks the required compile_kwargs adapter')
    projected = runtime.compile_kwargs()
    for name in DEFAULTS:
        expected = value[name]
        actual = projected.get(name)
        actual = getattr(actual, 'name', actual)
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f'{name} is not supported by the installed compiler adapter')
    dist = getattr(runtime, 'distributed_config', None)
    for name in ('ring_task_window', 'ring_heap', 'ring_dep_pool'):
        if name not in value or value[name] is None:
            continue
        actual = getattr(runtime, name, None)
        if actual != value[name]:
            raise ValueError(f'{name} is not supported by the installed dispatch adapter')
    if 'aicpu_thread_num' in value and value['aicpu_thread_num'] is not None:
        expected_thr = value['aicpu_thread_num']
        if dist is not None:
            if getattr(dist, 'aicpu_thread_num', None) != expected_thr:
                raise ValueError('aicpu_thread_num was not projected onto DistributedConfig')
        else:
            if getattr(runtime, 'aicpu_thread_num', None) != expected_thr:
                raise ValueError('aicpu_thread_num was not projected onto RunConfig')
    if 'num_sub_workers' in value and dist is not None:
        if getattr(dist, 'num_sub_workers', None) != value['num_sub_workers']:
            raise ValueError('num_sub_workers was not projected onto DistributedConfig')
    return record(runtime, value)


def record(runtime, requested):
    effective = {name: getattr(getattr(runtime, name, None), 'name', getattr(runtime, name, None))
                 for name in {**DEFAULTS, **MANAGED_DEFAULTS}}
    dist = getattr(runtime, 'distributed_config', None)
    if dist is not None:
        effective['distributed_aicpu_thread_num'] = getattr(dist, 'aicpu_thread_num', 0)
        effective['distributed_num_sub_workers'] = getattr(dist, 'num_sub_workers', 0)
        effective['distributed_runtime'] = getattr(dist, 'runtime', 'tensormap_and_ringbuffer')
    return {
        'requested': requested,
        'resolved_run_config': effective,
        'fullstack': extract_fullstack(requested),
        'unresolved_runtime_defaults': [n for n in MANAGED_DEFAULTS if n != 'strategy' and effective[n] is None],
        'diagnostics': {n: getattr(runtime, n, None) for n in DIAGNOSTICS
                        if isinstance(getattr(runtime, n, None), (bool, int, str))},
    }
