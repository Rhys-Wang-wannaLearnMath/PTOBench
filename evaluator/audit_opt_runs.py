#!/data1/home/ziruiwang/pypto-lib/.venv-official/bin/python
"""Compare E1_opt_basic__deepseek-flash against E1_basic__deepseek-flash and audit full-stack capability usage.

Reads:
- Old summary JSON (`ptobench_40/summary/E1_basic__deepseek-flash_paused_16cases.json`)
- New ledger JSONL (`ptobench_40/logs/E1_opt_basic__deepseek-flash.jsonl`)
- Each new session's `baseline.json`, `final_result.json`, `staging/action_*/workspace/candidate/`,
  `final/workspace/candidate/`, and `agent/native/*.jsonl` tool calls.

Outputs:
- Structured comparison + capability audit JSON (`--out-json`)
- Human-readable Markdown report (`--out-md`)

Never reads `modes/*/.env*` or prints any API key / secret.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
BENCHMARK_ROOT = EVAL_DIR.parent
for _p in (str(BENCHMARK_ROOT), str(EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


TARGET_CASE_ORDER = (
    'deepseek_v4.moe_combine_pro',
    'deepseek_v3_2.deepseek_v3_2_decode_front_scope4_full',
    'deepseek_v4.lm_head_tp2_pro',
    'deepseek_v4.decode_o_proj_grouped',
)

CASE_ROLES = {
    'deepseek_v4.moe_combine_pro': 'Best #1 (L2 MoE combine)',
    'deepseek_v3_2.deepseek_v3_2_decode_front_scope4_full': 'Best #2 (L2 @pl.program Scope4)',
    'deepseek_v4.lm_head_tp2_pro': 'Worst #1 (L3 TP2 multi-card)',
    'deepseek_v4.decode_o_proj_grouped': 'Worst #2 (L2 @pl.program GEMM)',
}

TOOLCHAIN_LAYERS = ('pypto_python', 'pypto_cpp', 'pto_isa', 'simpler')

_SECRET_PATTERNS = (
    re.compile(r'\bsk-[A-Za-z0-9_-]{16,}\b'),
    re.compile(r'Bearer\s+[A-Za-z0-9_.-]{16,}'),
    re.compile(r'(?i)(?:api_key|api_token|secret_key)\s*[:=]\s*["\']?[A-Za-z0-9_.-]{12,}'),
)


def _geomean(values: list[float]) -> float | None:
    valid = [float(v) for v in values if v is not None and math.isfinite(v) and v > 0]
    if not valid:
        return None
    return math.exp(sum(math.log(v) for v in valid) / len(valid))


def _load_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _load_old_summary(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding='utf-8'))
    by_case: dict[str, dict[str, Any]] = {}
    for row in data.get('completed_cases') or []:
        cid = row.get('case_id')
        if cid:
            by_case[cid] = row
    return by_case


def _load_new_ledger(path: Path) -> dict[str, dict[str, Any]]:
    """Load latest completed (or latest overall) ledger row per case_id."""
    latest: dict[str, dict[str, Any]] = {}
    completed: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            row = json.loads(s)
        except ValueError:
            continue
        cid = row.get('case_id')
        if not cid:
            continue
        latest[cid] = row
        if row.get('final_status') == 'completed' and row.get('exit_code') == 0:
            completed[cid] = row
    merged = dict(latest)
    merged.update(completed)
    return merged


def _inspect_candidate_dir(cand_dir: Path, default_tuning: dict[str, Any]) -> dict[str, Any]:
    """Extract tuning v2 switches, ir_override edits, and toolchain/ overlays from a candidate dir."""
    info: dict[str, Any] = {
        'tuning_raw': {},
        'tuning_non_default': {},
        'v2_layers_used': [],
        'ir_override_enabled': False,
        'ir_override_mode': None,
        'ir_edited_pto': [],
        'ir_edited_cpp': [],
        'ir_edited_other': [],
        'toolchain_layers': {},
    }
    if not cand_dir.is_dir():
        return info

    # 1. Tuning analysis
    raw_tuning = _load_json_safe(cand_dir / 'tuning.json')
    info['tuning_raw'] = raw_tuning
    flat_non_default: dict[str, Any] = {}
    v2_layers: set[str] = set()
    for k, v in raw_tuning.items():
        if k == 'pypto' and isinstance(v, dict):
            non_def = {sk: sv for sk, sv in v.items() if default_tuning.get(sk) != sv}
            if non_def:
                flat_non_default['pypto'] = non_def
                v2_layers.add('pypto')
        elif k == 'simpler' and isinstance(v, dict):
            non_def = {sk: sv for sk, sv in v.items() if default_tuning.get(sk) != sv}
            if non_def:
                flat_non_default['simpler'] = non_def
                v2_layers.add('simpler')
        elif k in ('ptoas_flags', 'ccec_flags', 'ccec_aic_flags', 'ccec_aiv_flags', 'orch_cxx_flags'):
            if v:
                flat_non_default[k] = v
                v2_layers.add('ptoas' if k == 'ptoas_flags' else 'ccec')
        elif k == 'ir_override' and isinstance(v, dict):
            if v.get('enabled'):
                flat_non_default['ir_override'] = v
                info['ir_override_enabled'] = True
                info['ir_override_mode'] = v.get('mode', 'artifact')
                v2_layers.add('ir_override')
        else:
            if default_tuning.get(k) != v:
                flat_non_default[k] = v
                if k in ('memory_planner', 'analyze_auto_scopes_for_deps', 'enable_pypto_l0c_double_buffer',
                         'strategy', 'runtime', 'verification_level', 'emit_source_loc', 'disabled_passes', 'pass_options'):
                    v2_layers.add('pypto')
                elif k in ('ring_task_window', 'ring_heap', 'ring_dep_pool', 'aicpu_thread_num',
                           'num_sub_workers', 'reset_persistent_windows', 'runtime_env'):
                    v2_layers.add('simpler')
    info['tuning_non_default'] = flat_non_default
    info['v2_layers_used'] = sorted(v2_layers)

    # 2. IR override inspection
    ir_root = cand_dir / 'ir_override'
    manifest = _load_json_safe(ir_root / 'ir_manifest.json')
    tracked = manifest.get('files') if isinstance(manifest.get('files'), dict) else {}
    art_dir = ir_root / 'artifact'
    if tracked and art_dir.is_dir():
        for rel, orig_sha in sorted(tracked.items()):
            p = art_dir / rel
            if not p.is_file():
                continue
            cur_sha = hashlib.sha256(p.read_bytes()).hexdigest()
            if cur_sha != orig_sha:
                if rel.endswith('.pto'):
                    info['ir_edited_pto'].append(rel)
                elif rel.endswith(('.cpp', '.cce', '.h', '.hpp')):
                    info['ir_edited_cpp'].append(rel)
                else:
                    info['ir_edited_other'].append(rel)
    patch_dir = ir_root / 'files'
    if patch_dir.is_dir():
        for p in sorted(patch_dir.rglob('*')):
            if not p.is_file() or p.is_symlink():
                continue
            rel = str(p.relative_to(patch_dir))
            if rel.endswith('.pto'):
                info['ir_edited_pto'].append(rel)
            elif rel.endswith(('.cpp', '.cce', '.h', '.hpp')):
                info['ir_edited_cpp'].append(rel)
            else:
                info['ir_edited_other'].append(rel)

    # 3. Toolchain source overlay inspection
    tc_root = cand_dir / 'toolchain'
    if tc_root.is_dir():
        for layer in TOOLCHAIN_LAYERS:
            ldir = tc_root / layer
            if not ldir.is_dir():
                continue
            files = sorted(
                str(p.relative_to(ldir))
                for p in ldir.rglob('*')
                if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts
            )
            if files:
                info['toolchain_layers'][layer] = files

    return info


def _scan_native_transcripts(session_root: Path) -> dict[str, Any]:
    """Count 0-budget CLI calls and inspection reads from Pi native session JSONL logs."""
    stats: dict[str, Any] = {
        'ptobench_toolchain_total': 0,
        'ptobench_toolchain_subcommands': {},
        'direct_ptoas_calls': 0,
        'direct_ccec_calls': 0,
        'read_toolchain_guide': False,
        'read_toolchain_src_layers': [],
        'read_latest_ir': False,
        'total_tool_calls': 0,
    }
    nat_dir = session_root / 'agent' / 'native'
    if not nat_dir.is_dir():
        return stats

    subcmd_counts: dict[str, int] = {}
    src_layers: set[str] = set()
    tc_cmd_re = re.compile(r'\bptobench-toolchain\s+(compile|lock-ir|checkout|build|diff|status)\b')

    for jf in sorted(nat_dir.glob('*.jsonl')):
        for line in jf.read_text(encoding='utf-8', errors='ignore').splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            msg = rec.get('message')
            if not isinstance(msg, dict) or msg.get('role') != 'assistant':
                continue
            content = msg.get('content')
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get('type') not in ('toolCall', 'tool_use'):
                    continue
                stats['total_tool_calls'] += 1
                tool_name = str(block.get('name') or '').lower()
                args = block.get('arguments') or block.get('input') or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {'raw': args}
                if not isinstance(args, dict):
                    continue

                if tool_name == 'bash':
                    cmd = str(args.get('command') or '')
                    for m in tc_cmd_re.finditer(cmd):
                        sub = m.group(1)
                        subcmd_counts[sub] = subcmd_counts.get(sub, 0) + 1
                        stats['ptobench_toolchain_total'] += 1
                    if re.search(r'\bptoas\b', cmd) and 'ptobench-toolchain' not in cmd:
                        stats['direct_ptoas_calls'] += 1
                    if re.search(r'\bccec\b', cmd) and 'ptobench-toolchain' not in cmd:
                        stats['direct_ccec_calls'] += 1
                    if 'TOOLCHAIN_GUIDE.md' in cmd:
                        stats['read_toolchain_guide'] = True
                    if 'latest_ir' in cmd or 'ir_preview' in cmd:
                        stats['read_latest_ir'] = True
                    for layer in TOOLCHAIN_LAYERS:
                        if f'pto_stack_src/{layer}' in cmd or f'/ptobench/toolchain_src/{layer}' in cmd:
                            src_layers.add(layer)
                elif tool_name in ('read', 'grep', 'find', 'ls'):
                    blob = json.dumps(args)
                    if 'TOOLCHAIN_GUIDE.md' in blob:
                        stats['read_toolchain_guide'] = True
                    if 'latest_ir' in blob or 'ir_preview' in blob:
                        stats['read_latest_ir'] = True
                    for layer in TOOLCHAIN_LAYERS:
                        if f'pto_stack_src/{layer}' in blob or f'/ptobench/toolchain_src/{layer}' in blob:
                            src_layers.add(layer)

    stats['ptobench_toolchain_subcommands'] = dict(sorted(subcmd_counts.items()))
    stats['read_toolchain_src_layers'] = sorted(src_layers)
    return stats


def _extract_final_strace_sched_us(session_root: Path) -> float | None:
    """Best-effort diagnostic parse of final worker's internal STRACE device_wall.sched median (us)."""
    wd = session_root / 'final' / 'worker_diagnostics'
    if not wd.is_dir():
        return None
    pat = re.compile(
        r'pid=(\d+).*?inv=(\d+).*?name=chip\.run\.runner_run\.device_wall\.sched\s+ts=\d+\s+dur=(\d+)'
    )
    by_inv: dict[int, list[float]] = {}
    for log_path in sorted(wd.rglob('worker_stderr.log')):
        for m in pat.finditer(log_path.read_text(encoding='utf-8', errors='ignore')):
            inv = int(m.group(2))
            dur_us = int(m.group(3)) / 1000.0
            by_inv.setdefault(inv, []).append(dur_us)
    if len(by_inv) < 10:
        return None
    # Last 10 invocations are the 10 measured rounds (taking max across ranks for multi-card L3).
    last10 = [max(by_inv[inv]) for inv in sorted(by_inv)[-10:]]
    last10.sort()
    return round((last10[4] + last10[5]) / 2.0, 2)


def audit_session(session_root: Path) -> dict[str, Any]:
    """Audit one completed E1_opt session root end-to-end."""
    baseline = _load_json_safe(session_root / 'baseline.json')
    final_res = _load_json_safe(session_root / 'final_result.json')
    default_tuning = baseline.get('compiler_tuning') or {}
    fx0 = next(iter((baseline.get('fixtures') or {}).values()), {})

    # Scan all staged actions to capture explored capabilities.
    explored_v2_layers: set[str] = set()
    explored_ptoas_flags: set[str] = set()
    explored_ccec_flags: set[str] = set()
    explored_simpler_knobs: set[str] = set()
    explored_pypto_knobs: set[str] = set()
    explored_ir_actions = 0
    explored_ir_pto: set[str] = set()
    explored_ir_cpp: set[str] = set()
    explored_tc_layers: dict[str, set[str]] = {}
    action_count = 0

    staging_dir = session_root / 'staging'
    if staging_dir.is_dir():
        for act_dir in sorted(staging_dir.glob('action_*')):
            cand_dir = act_dir / 'workspace' / 'candidate'
            if not cand_dir.is_dir():
                continue
            action_count += 1
            ci = _inspect_candidate_dir(cand_dir, default_tuning)
            explored_v2_layers.update(ci['v2_layers_used'])
            nd = ci['tuning_non_default']
            for f in nd.get('ptoas_flags') or ():
                explored_ptoas_flags.add(str(f))
            for fk in ('ccec_flags', 'ccec_aic_flags', 'ccec_aiv_flags', 'orch_cxx_flags'):
                for f in nd.get(fk) or ():
                    explored_ccec_flags.add(f'{fk}:{f}')
            for sk in (nd.get('simpler') or {}):
                explored_simpler_knobs.add(sk)
            for k in ('ring_task_window', 'ring_heap', 'ring_dep_pool', 'aicpu_thread_num',
                      'num_sub_workers', 'reset_persistent_windows', 'runtime_env'):
                if k in nd:
                    explored_simpler_knobs.add(k)
            for pk in (nd.get('pypto') or {}):
                explored_pypto_knobs.add(pk)
            for k in ('memory_planner', 'analyze_auto_scopes_for_deps', 'enable_pypto_l0c_double_buffer',
                      'strategy', 'runtime', 'verification_level', 'emit_source_loc', 'disabled_passes', 'pass_options'):
                if k in nd:
                    explored_pypto_knobs.add(k)
            if ci['ir_override_enabled']:
                explored_ir_actions += 1
                explored_ir_pto.update(ci['ir_edited_pto'])
                explored_ir_cpp.update(ci['ir_edited_cpp'])
            for layer, files in ci['toolchain_layers'].items():
                explored_tc_layers.setdefault(layer, set()).update(files)

    # Also check live workspace candidate in case agent explored overlays/IR via 0-budget CLI without submitting evaluate
    ws_dir = session_root / 'workspaces'
    live_tc_layers: dict[str, set[str]] = {}
    if ws_dir.is_dir():
        for w in sorted(ws_dir.iterdir()):
            ci_w = _inspect_candidate_dir(w / 'candidate', default_tuning)
            for layer, files in ci_w['toolchain_layers'].items():
                live_tc_layers.setdefault(layer, set()).update(files)

    # Winning candidate inspection (final/workspace/candidate)
    winning = _inspect_candidate_dir(session_root / 'final' / 'workspace' / 'candidate', default_tuning)
    transcript_stats = _scan_native_transcripts(session_root)
    final_strace_sched_us = _extract_final_strace_sched_us(session_root)

    return {
        'session_root': str(session_root),
        'status': final_res.get('status'),
        'final_verified_correctness': final_res.get('final_verified_correctness'),
        'final_integrity_passed': final_res.get('final_integrity_passed'),
        'baseline_latency_us': fx0.get('median_effective_us'),
        'legacy_strace_baseline_us': fx0.get('legacy_strace_median_us'),
        'baseline_cv_pct': fx0.get('cv_pct'),
        'timing_policy_version': (baseline.get('timing_policy') or {}).get('version'),
        'best_observed_latency_us': final_res.get('best_observed_latency_us'),
        'final_verified_latency_us': final_res.get('final_verified_latency_us'),
        'final_strace_sched_us_diagnostic': final_strace_sched_us,
        'final_verified_speedup': final_res.get('final_verified_speedup'),
        'hardware_actions_used': final_res.get('hardware_actions_used'),
        'finish_actions_used': final_res.get('finish_actions_used'),
        'elapsed_seconds': final_res.get('elapsed_seconds'),
        'selected_snapshot': final_res.get('selected_snapshot'),
        'staged_actions_audited': action_count,
        'capability_audit': {
            'explored': {
                'v2_layers': sorted(explored_v2_layers),
                'pypto_knobs': sorted(explored_pypto_knobs),
                'ptoas_flags': sorted(explored_ptoas_flags),
                'ccec_flags': sorted(explored_ccec_flags),
                'simpler_knobs': sorted(explored_simpler_knobs),
                'ir_override_actions': explored_ir_actions,
                'ir_edited_pto': sorted(explored_ir_pto),
                'ir_edited_cpp': sorted(explored_ir_cpp),
                'toolchain_overlays': {k: sorted(v) for k, v in sorted(explored_tc_layers.items())},
                'live_workspace_toolchain_overlays': {k: sorted(v) for k, v in sorted(live_tc_layers.items())},
            },
            'winning': {
                'v2_layers': winning['v2_layers_used'],
                'tuning_non_default': winning['tuning_non_default'],
                'ir_override_enabled': winning['ir_override_enabled'],
                'ir_override_mode': winning['ir_override_mode'],
                'ir_edited_pto': winning['ir_edited_pto'],
                'ir_edited_cpp': winning['ir_edited_cpp'],
                'toolchain_overlays': winning['toolchain_layers'],
            },
            'offline_cli_and_reads': transcript_stats,
        },
    }


def build_comparison(
    old_summary_path: Path,
    new_ledger_path: Path,
    case_ids: tuple[str, ...] = TARGET_CASE_ORDER,
) -> dict[str, Any]:
    old_by_case = _load_old_summary(old_summary_path)
    new_by_case = _load_new_ledger(new_ledger_path)

    rows: list[dict[str, Any]] = []
    old_speedups: list[float] = []
    new_speedups: list[float] = []
    new_diag_strace_speedups: list[float] = []

    for cid in case_ids:
        old_row = old_by_case.get(cid) or {}
        new_row = new_by_case.get(cid) or {}
        sr = Path(new_row['session_root']) if new_row.get('session_root') else None
        audit = audit_session(sr) if (sr is not None and sr.is_dir()) else {}

        old_sp = old_row.get('final_verified_speedup')
        new_sp = audit.get('final_verified_speedup') if audit else new_row.get('speedup')
        old_base = old_row.get('baseline_latency_us')
        diag_strace = audit.get('final_strace_sched_us_diagnostic')
        diag_strace_sp = (float(old_base) / float(diag_strace)) if (old_base and diag_strace and diag_strace > 0) else None
        if old_sp:
            old_speedups.append(float(old_sp))
        if new_sp:
            new_speedups.append(float(new_sp))
        if diag_strace_sp:
            new_diag_strace_speedups.append(float(diag_strace_sp))

        old_lat = old_row.get('final_verified_latency_us')
        new_lat = audit.get('final_verified_latency_us')
        speedup_ratio = (float(new_sp) / float(old_sp)) if (old_sp and new_sp) else None

        rows.append({
            'case_id': cid,
            'role': CASE_ROLES.get(cid, ''),
            'old': {
                'arm': 'E1_basic__deepseek-flash',
                'baseline_latency_us': old_base,
                'final_verified_latency_us': old_lat,
                'final_verified_speedup': old_sp,
                'hardware_actions_used': old_row.get('hardware_actions_used'),
                'elapsed_minutes': old_row.get('elapsed_minutes'),
                'status': old_row.get('status'),
                'correctness': old_row.get('final_verified_correctness'),
            },
            'new': {
                'arm': 'E1_opt_basic__deepseek-flash',
                'baseline_latency_us': audit.get('baseline_latency_us'),
                'baseline_cv_pct': audit.get('baseline_cv_pct'),
                'timing_policy_version': audit.get('timing_policy_version'),
                'final_verified_latency_us': new_lat,
                'final_strace_sched_us_diagnostic': diag_strace,
                'final_strace_equivalent_speedup': round(diag_strace_sp, 4) if diag_strace_sp is not None else None,
                'final_verified_speedup': new_sp,
                'hardware_actions_used': audit.get('hardware_actions_used') or new_row.get('hardware_actions_used'),
                'elapsed_minutes': round(audit['elapsed_seconds'] / 60.0, 2) if audit.get('elapsed_seconds') else None,
                'status': audit.get('status') or new_row.get('final_status'),
                'correctness': audit.get('final_verified_correctness') or new_row.get('correctness'),
                'integrity_passed': audit.get('final_integrity_passed'),
                'session_root': audit.get('session_root') or new_row.get('session_root'),
            },
            'delta': {
                'speedup_ratio_new_over_old': round(speedup_ratio, 4) if speedup_ratio is not None else None,
                'strace_speedup_ratio_new_over_old': (
                    round(diag_strace_sp / float(old_sp), 4) if (diag_strace_sp and old_sp) else None
                ),
                'latency_delta_us': round(float(new_lat) - float(old_lat), 2) if (new_lat is not None and old_lat is not None) else None,
            },
            'capability_audit': audit.get('capability_audit', {}),
        })

    old_gm = _geomean(old_speedups)
    new_gm = _geomean(new_speedups)
    new_strace_gm = _geomean(new_diag_strace_speedups)
    return {
        'schema_version': 1,
        'generated_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'old_arm': 'E1_basic__deepseek-flash',
        'new_arm': 'E1_opt_basic__deepseek-flash',
        'case_count': len(rows),
        'geomean_speedup': {
            'old_4cases': round(old_gm, 4) if old_gm is not None else None,
            'new_4cases': round(new_gm, 4) if new_gm is not None else None,
            'new_4cases_diag_strace_equivalent': round(new_strace_gm, 4) if new_strace_gm is not None else None,
            'ratio_new_over_old': round(new_gm / old_gm, 4) if (old_gm and new_gm) else None,
            'ratio_diag_strace_over_old': round(new_strace_gm / old_gm, 4) if (old_gm and new_strace_gm) else None,
        },
        'cases': rows,
    }


def _fmt_num(val: float | None, decimals: int = 2, suffix: str = '') -> str:
    if val is None:
        return 'N/A'
    return f'{val:.{decimals}f}{suffix}'


def render_markdown(report: dict[str, Any]) -> str:
    gm = report['geomean_speedup']
    lines = [
        '# PTOBench `opt` Full-Stack Acceptance & Same-Condition Comparison Report',
        '',
        f'- **Generated (UTC)**: `{report["generated_utc"]}`',
        '- **Comparison Arms**: `E1_basic__deepseek-flash` (Baseline) vs `E1_opt_basic__deepseek-flash` (`opt` Full-Stack + External CANN Referee)',
        '- **Fixed Experimental Controls**: `mode=basic`, `backend=pi`, `LLM_MODEL=deepseek-flash`, `LLM_API=openai-responses`, `LLM_REASONING=high`, `max_hardware_actions=60`, `finish_actions=1`, `PTOBENCH_SANDBOX=1`',
        '- **Timing Boundary Note**: Old arm (`ptobench-execution-boundary-20261108-v3`) timed internal `[STRACE]` `device_wall.sched` only (which excludes CANN RTS stream launch/AICPU boot-and-teardown overhead of `~140-160 us`). New `opt` arm (`ptobench-execution-boundary-opt-v1`) times full on-device execution end-to-end via the external tamper-proof CANN RTS preload referee (`libptobench_referee.so` `rtEventElapsedTime`) with HBM pre-staging, pre-round output buffer wipe/canary, and CSPRNG random-round + final-round `bench_audit`.',
        '',
        '## 1. 4-Case Side-by-Side Performance Comparison',
        '',
        '| Case | Role | Old Base (us) | New Base (us) | Old Final STRACE (us) | New Final Referee (us) | New Diag STRACE (us) | Old Speedup | New Referee Speedup | New STRACE-Equiv Speedup | Old Act | New Act | Status |',
        '| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |',
    ]
    for c in report['cases']:
        o, n = c['old'], c['new']
        st = f"{n.get('status')}/{n.get('correctness')}"
        lines.append(
            f"| `{c['case_id']}` | {c['role']} "
            f"| {_fmt_num(o.get('baseline_latency_us'))} "
            f"| {_fmt_num(n.get('baseline_latency_us'))} "
            f"| {_fmt_num(o.get('final_verified_latency_us'))} "
            f"| {_fmt_num(n.get('final_verified_latency_us'))} "
            f"| {_fmt_num(n.get('final_strace_sched_us_diagnostic'))} "
            f"| **{_fmt_num(o.get('final_verified_speedup'), 2, 'x')}** "
            f"| **{_fmt_num(n.get('final_verified_speedup'), 2, 'x')}** "
            f"| **{_fmt_num(n.get('final_strace_equivalent_speedup'), 2, 'x')}** "
            f"| {o.get('hardware_actions_used', 'N/A')} "
            f"| {n.get('hardware_actions_used', 'N/A')} "
            f"| `{st}` |"
        )
    old_acts = [c['old'].get('hardware_actions_used') for c in report['cases'] if isinstance(c['old'].get('hardware_actions_used'), int)]
    new_acts = [c['new'].get('hardware_actions_used') for c in report['cases'] if isinstance(c['new'].get('hardware_actions_used'), int)]
    acts_note = (
        f" while changing total hardware actions from `{sum(old_acts)}` to `{sum(new_acts)}`"
        if (old_acts and new_acts)
        else ""
    )
    lines.extend([
        f"| **4-Case Geomean** | — | — | — | — | — | — "
        f"| **{_fmt_num(gm.get('old_4cases'), 2, 'x')}** "
        f"| **{_fmt_num(gm.get('new_4cases'), 2, 'x')}** "
        f"| **{_fmt_num(gm.get('new_4cases_diag_strace_equivalent'), 2, 'x')}** | — | — | — |",
        '',
        '> **Timing Boundary Comparison Note**: Official `opt` scoring uses the tamper-proof external CANN RTS referee (`rtEventElapsedTime`, `ptobench-execution-boundary-opt-v1`), which captures full end-to-end on-device stream launch/AICPU boot/teardown overhead (`~150–185 us` floor on short kernels). For apples-to-apples diagnostic comparison against legacy `[STRACE]` `device_wall.sched` (never used for official scoring), the equivalent geomean across audited Cases moved from **`'
        + _fmt_num(gm.get('old_4cases'), 2, 'x')
        + '`** to **`'
        + _fmt_num(gm.get('new_4cases_diag_strace_equivalent'), 2, 'x')
        + '`** (`'
        + _fmt_num(gm.get('ratio_diag_strace_over_old'), 2, 'x')
        + '`)'
        + acts_note
        + '.',
        '',
        '## 2. Per-Case Full-Stack Capability Utilization Audit',
        '',
    ])

    for c in report['cases']:
        ca = c.get('capability_audit') or {}
        exp = ca.get('explored') or {}
        win = ca.get('winning') or {}
        cli = ca.get('offline_cli_and_reads') or {}
        lines.extend([
            f"### `{c['case_id']}` ({c['role']})",
            '',
            f"- **Session**: `{c['new'].get('session_root')}` (Integrity: `{c['new'].get('integrity_passed')}`, Policy: `{c['new'].get('timing_policy_version')}`, Elapsed: `{_fmt_num(c['new'].get('elapsed_minutes'))} min`)",
            f"- **4-Layer `tuning.json` v2 Explored**: layers=`{exp.get('v2_layers', [])}`, pypto=`{exp.get('pypto_knobs', [])}`, ptoas=`{exp.get('ptoas_flags', [])}`, ccec=`{exp.get('ccec_flags', [])}`, simpler=`{exp.get('simpler_knobs', [])}`",
            f"- **Winning `tuning.json` Non-Default Config**: `{json.dumps(win.get('tuning_non_default', {}), sort_keys=True)}`",
            f"- **IR Inspection & `.pto`/`.cpp` Override**: read `latest_ir`/`ir_preview`=`{cli.get('read_latest_ir', False)}`, explored IR-override actions=`{exp.get('ir_override_actions', 0)}` (pto=`{exp.get('ir_edited_pto', [])}`, cpp=`{exp.get('ir_edited_cpp', [])}`); winning `ir_override_enabled`=`{win.get('ir_override_enabled', False)}` (pto=`{win.get('ir_edited_pto', [])}`, cpp=`{win.get('ir_edited_cpp', [])}`)",
            f"- **Toolchain Source Overlays (`candidate/toolchain/`)**: explored=`{exp.get('toolchain_overlays', {})}`, winning=`{win.get('toolchain_overlays', {})}`, live_workspace=`{exp.get('live_workspace_toolchain_overlays', {})}`",
            f"- **0-Budget Local Tooling & Source Reads**: read `TOOLCHAIN_GUIDE.md`=`{cli.get('read_toolchain_guide', False)}`, read `pto_stack_src/` layers=`{cli.get('read_toolchain_src_layers', [])}`, `ptobench-toolchain` calls=`{cli.get('ptobench_toolchain_total', 0)}` (`{cli.get('ptobench_toolchain_subcommands', {})}`), direct `ptoas`=`{cli.get('direct_ptoas_calls', 0)}`, direct `ccec`=`{cli.get('direct_ccec_calls', 0)}`, total Pi tool calls=`{cli.get('total_tool_calls', 0)}`",
            '',
        ])

    return '\n'.join(lines) + '\n'


def assert_no_secrets(text: str) -> None:
    for pat in _SECRET_PATTERNS:
        if pat.search(text):
            raise RuntimeError(f'Secret-like pattern detected in report output ({pat.pattern}); aborting write!')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Audit E1_opt vs E1_basic 4-case comparison and capability usage.')
    parser.add_argument('--old-summary', type=Path, required=True)
    parser.add_argument('--new-ledger', type=Path, required=True)
    parser.add_argument('--out-json', type=Path, required=True)
    parser.add_argument('--out-md', type=Path, required=True)
    args = parser.parse_args(argv)

    report = build_comparison(args.old_summary, args.new_ledger)
    json_text = json.dumps(report, indent=2, ensure_ascii=False) + '\n'
    md_text = render_markdown(report)
    assert_no_secrets(json_text)
    assert_no_secrets(md_text)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json_text, encoding='utf-8')
    args.out_md.write_text(md_text, encoding='utf-8')
    print(json.dumps({
        'status': 'ok',
        'out_json': str(args.out_json),
        'out_md': str(args.out_md),
        'geomean_speedup': report['geomean_speedup'],
    }, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
