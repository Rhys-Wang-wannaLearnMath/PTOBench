#!/data1/home/ziruiwang/pypto-lib/.venv-official/bin/python
"""Audit all opt baselines (CV, old-vs-new drift, legacy 500us vs v2 wall-floor false positives)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import common


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = (len(s) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(s[lo], 3)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 3)


def _percentiles(values: list[float]) -> dict[str, float | None]:
    return {
        'count': len(values),
        'min': round(min(values), 3) if values else None,
        'p50': _percentile(values, 50),
        'p90': _percentile(values, 90),
        'p95': _percentile(values, 95),
        'p99': _percentile(values, 99),
        'p99_9': _percentile(values, 99.9),
        'max': round(max(values), 3) if values else None,
    }


def _topology_label(case: dict[str, Any], new_perf: dict[str, Any] | None = None) -> tuple[int, str]:
    ranks = 1
    if isinstance(new_perf, dict):
        fxs = new_perf.get('fixtures') or {}
        if isinstance(fxs, dict) and fxs:
            fx0 = next(iter(fxs.values()))
            lw = ((fx0.get('execution_contract') or {}).get('logical_workers')) if isinstance(fx0, dict) else None
            if isinstance(lw, int) and lw > 1:
                ranks = lw
    if ranks == 1:
        rt = case.get('runtime') or {}
        devs = rt.get('device_ids') if isinstance(rt, dict) else None
        if isinstance(devs, list) and len(devs) > 1:
            ranks = len(devs)
    return ranks, ('L2_1card' if ranks == 1 else f'L3_{ranks}card')


def build_audit(
    old_root: Path,
    new_root: Path,
    *,
    cases_dir: Path | None = None,
) -> dict[str, Any]:
    cases_dir = Path(cases_dir or (common.BENCHMARK_ROOT / 'cases')).resolve()
    old_root = Path(old_root).resolve()
    new_root = Path(new_root).resolve()

    rows: list[dict[str, Any]] = []
    missing_new: list[str] = []
    non_opt_v1: list[str] = []

    for case_json in sorted(cases_dir.rglob('case.json')):
        case = json.loads(case_json.read_text(encoding='utf-8'))
        case_id = case['case_id']
        rel = case_json.parent.relative_to(cases_dir)
        family = rel.parts[0]
        is_official = family != 'profile_validation'

        old_perf_p = old_root / rel / 'ref_performance.json'
        new_perf_p = new_root / rel / 'ref_performance.json'
        new_cert_p = new_root / rel / 'certification.json'

        if not new_perf_p.is_file() or not new_cert_p.is_file():
            missing_new.append(case_id)
            continue

        new_perf = json.loads(new_perf_p.read_text(encoding='utf-8'))
        new_cert = json.loads(new_cert_p.read_text(encoding='utf-8'))
        old_perf = json.loads(old_perf_p.read_text(encoding='utf-8')) if old_perf_p.is_file() else {}
        ranks, topo = _topology_label(case, new_perf)

        policy_ver = (
            (new_cert.get('timing_policy') or {}).get('version')
            or new_cert.get('policy_version')
            or (new_perf.get('timing_policy') or {}).get('version')
        )
        if policy_ver != 'ptobench-execution-boundary-opt-v1' or new_cert.get('status') != 'ready':
            non_opt_v1.append(case_id)

        new_fxs = new_perf.get('fixtures') or {}
        old_fxs = old_perf.get('fixtures') or {}
        fixture_rows: list[dict[str, Any]] = []
        for fx_id, fx in sorted(new_fxs.items()):
            old_fx = old_fxs.get(fx_id) or {}
            old_med = old_fx.get('median_effective_us')
            if old_med is None:
                old_med = fx.get('legacy_strace_median_us')
            new_med = fx.get('median_effective_us')
            ratio = round(new_med / old_med, 4) if (new_med and old_med and old_med > 0) else None
            diag = fx.get('referee_diagnostics') or {}
            fixture_rows.append({
                'fixture_id': fx_id,
                'old_median_us': old_med,
                'new_median_us': new_med,
                'ratio_new_over_old': ratio,
                'cv_pct': fx.get('cv_pct'),
                'has_referee_diagnostics': bool(diag),
                'max_wall_minus_dev_us': diag.get('max_wall_minus_dev_us'),
                'median_wall_minus_dev_us': diag.get('median_wall_minus_dev_us'),
                'max_syncs_per_rank': diag.get('max_syncs_per_rank'),
                'would_trigger_legacy_500us_count': int(diag.get('would_trigger_legacy_500us_count', 0) or 0),
                'triggered_v2_floor_count': int(diag.get('triggered_v2_floor_count', 0) or 0),
                'transient_wall_spikes': int(diag.get('transient_wall_spikes', 0) or 0),
            })

        f0 = fixture_rows[0] if fixture_rows else {}
        case_legacy_fp = sum(fr['would_trigger_legacy_500us_count'] for fr in fixture_rows)
        case_v2_fp = sum(fr['triggered_v2_floor_count'] for fr in fixture_rows)
        case_transient = sum(fr['transient_wall_spikes'] for fr in fixture_rows)
        max_diffs = [fr['max_wall_minus_dev_us'] for fr in fixture_rows if fr['max_wall_minus_dev_us'] is not None]
        cvs = [fr['cv_pct'] for fr in fixture_rows if fr['cv_pct'] is not None]
        ratios = [fr['ratio_new_over_old'] for fr in fixture_rows if fr['ratio_new_over_old'] is not None]
        syncs = [fr['max_syncs_per_rank'] for fr in fixture_rows if fr['max_syncs_per_rank'] is not None]

        rows.append({
            'case_id': case_id,
            'family': family,
            'is_official': is_official,
            'ranks': ranks,
            'topology': topo,
            'policy_version': policy_ver,
            'old_median_us': f0.get('old_median_us'),
            'new_median_us': f0.get('new_median_us'),
            'ratio_new_over_old': max(ratios) if ratios else None,
            'cv_pct': max(cvs) if cvs else None,
            'max_wall_minus_dev_us': max(max_diffs) if max_diffs else None,
            'max_syncs_per_rank': max(syncs) if syncs else None,
            'would_trigger_legacy_500us_count': case_legacy_fp,
            'triggered_v2_floor_count': case_v2_fp,
            'transient_wall_spikes': case_transient,
            'has_referee_diagnostics': all(fr['has_referee_diagnostics'] for fr in fixture_rows) and bool(fixture_rows),
            'fixtures': fixture_rows,
        })

    def _group_stats(subset: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            'cases': len(subset),
            'cv_pct': _percentiles([r['cv_pct'] for r in subset if r['cv_pct'] is not None]),
            'ratio_new_over_old': _percentiles([r['ratio_new_over_old'] for r in subset if r['ratio_new_over_old'] is not None]),
            'max_wall_minus_dev_us': _percentiles([r['max_wall_minus_dev_us'] for r in subset if r['max_wall_minus_dev_us'] is not None]),
            'legacy_500us_fp_cases': sum(1 for r in subset if r['would_trigger_legacy_500us_count'] > 0),
            'legacy_500us_fp_rounds': sum(r['would_trigger_legacy_500us_count'] for r in subset),
            'triggered_v2_floor_cases': sum(1 for r in subset if r['triggered_v2_floor_count'] > 0),
            'triggered_v2_floor_rounds': sum(r['triggered_v2_floor_count'] for r in subset),
            'transient_wall_spike_rounds': sum(r['transient_wall_spikes'] for r in subset),
        }

    topos = sorted({r['topology'] for r in rows})
    by_topology = {t: _group_stats([r for r in rows if r['topology'] == t]) for t in topos}
    official_rows = [r for r in rows if r['is_official']]
    legacy_fp_cases = sorted(
        [r for r in rows if r['would_trigger_legacy_500us_count'] > 0],
        key=lambda r: (-(r['max_wall_minus_dev_us'] or 0.0), r['case_id']),
    )
    v2_outliers = sorted(
        [r for r in rows if r['triggered_v2_floor_count'] > 0],
        key=lambda r: (-(r['max_wall_minus_dev_us'] or 0.0), r['case_id']),
    )

    return {
        'generated_at_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'old_root': str(old_root),
        'new_root': str(new_root),
        'summary': {
            'total_cases': len(rows),
            'official_cases': len(official_rows),
            'profile_validation_cases': len(rows) - len(official_rows),
            'missing_new_cases': missing_new,
            'non_opt_v1_cases': non_opt_v1,
            'certified_opt_v1_cases': len(rows) - len(non_opt_v1),
            'certified_official_cases': sum(1 for r in official_rows if r['case_id'] not in non_opt_v1),
            'cases_with_referee_diagnostics': sum(1 for r in rows if r['has_referee_diagnostics']),
            'triggered_v2_floor_case_count': len(v2_outliers),
            'triggered_v2_floor_total_rounds': sum(r['triggered_v2_floor_count'] for r in rows),
            'transient_wall_spike_case_count': sum(1 for r in rows if r['transient_wall_spikes'] > 0),
            'transient_wall_spike_total_rounds': sum(r['transient_wall_spikes'] for r in rows),
            'legacy_500us_fp_case_count': len(legacy_fp_cases),
            'legacy_500us_fp_total_rounds': sum(r['would_trigger_legacy_500us_count'] for r in rows),
            'all_cases_stats': _group_stats(rows),
            'official_cases_stats': _group_stats(official_rows),
        },
        'by_topology': by_topology,
        'legacy_500us_false_positive_cases': [
            {
                'case_id': r['case_id'],
                'topology': r['topology'],
                'new_median_us': r['new_median_us'],
                'max_wall_minus_dev_us': r['max_wall_minus_dev_us'],
                'max_syncs_per_rank': r['max_syncs_per_rank'],
                'would_trigger_legacy_500us_count': r['would_trigger_legacy_500us_count'],
                'triggered_v2_floor_count': r['triggered_v2_floor_count'],
            }
            for r in legacy_fp_cases
        ],
        'v2_floor_outliers': [
            {
                'case_id': r['case_id'],
                'topology': r['topology'],
                'new_median_us': r['new_median_us'],
                'max_wall_minus_dev_us': r['max_wall_minus_dev_us'],
                'max_syncs_per_rank': r['max_syncs_per_rank'],
                'triggered_v2_floor_count': r['triggered_v2_floor_count'],
            }
            for r in v2_outliers
        ],
        'cases': rows,
    }


def _fmt(v: float | None, suffix: str = '') -> str:
    return 'N/A' if v is None else f'{v:.2f}{suffix}'


def render_markdown(report: dict[str, Any]) -> str:
    s = report['summary']
    all_st = s['all_cases_stats']
    off_st = s['official_cases_stats']
    lines = [
        '# PTOBench `opt` Full Baseline & Referee v2 Zero-False-Positive Audit Report',
        '',
        f"- **Generated (UTC)**: `{report['generated_at_utc']}`",
        f"- **Legacy Sealed Root (untouched)**: `{report['old_root']}`",
        f"- **Certified `opt` Sealed Root**: `{report['new_root']}`",
        f"- **Total Cases Audited**: `{s['total_cases']}` (`{s['official_cases']}` official benchmark cases + `{s['profile_validation_cases']}` `profile_validation` cases)",
        f"- **Official Benchmark Certified (`ptobench-execution-boundary-opt-v1`)**: **`{s['certified_official_cases']} / {s['official_cases']}`** (all cases: `{s['certified_opt_v1_cases']} / {s['total_cases']}`, with Referee v2 diagnostics: `{s['cases_with_referee_diagnostics']} / {s['total_cases']}`)",
        f"- **Referee v2 Wall-Floor False Positives (`triggered_v2_floor_count > 0`)**: **`{s['triggered_v2_floor_case_count']} / {s['total_cases']}` cases (`{s['triggered_v2_floor_total_rounds']}` rounds)**",
        f"- **Transient OS Wakeup Spikes Absorbed by Majority Gate**: `{s['transient_wall_spike_case_count']}` cases (`{s['transient_wall_spike_total_rounds']}` rounds)",
        f"- **Legacy `500 us` Wall-Floor Would-Be False Positives**: **`{s['legacy_500us_fp_case_count']} / {s['total_cases']}` cases (`{s['legacy_500us_fp_total_rounds']}` rounds)**",
        '',
        '## 1. Topology Summary (L2 Single-Card vs L3 2/4/8-Card)',
        '',
        '| Topology | Cases | CV p50 / p95 / max (%) | New/Old Ratio p50 / p95 | `max(wall - dev)` p50 / p95 / p99 / max (us) | Legacy 500us FP Cases (Rounds) | v2 Floor FP Cases (Rounds) |',
        '| :--- | ---: | :--- | :--- | :--- | ---: | ---: |',
    ]
    for label, st in [('ALL', all_st), ('OFFICIAL_311', off_st), *report['by_topology'].items()]:
        cv = st['cv_pct']
        ra = st['ratio_new_over_old']
        wd = st['max_wall_minus_dev_us']
        lines.append(
            f"| `{label}` | {st['cases']} | "
            f"{_fmt(cv['p50'])} / {_fmt(cv['p95'])} / {_fmt(cv['max'])} | "
            f"{_fmt(ra['p50'], 'x')} / {_fmt(ra['p95'], 'x')} | "
            f"{_fmt(wd['p50'])} / {_fmt(wd['p95'])} / {_fmt(wd['p99'])} / {_fmt(wd['max'])} | "
            f"{st['legacy_500us_fp_cases']} ({st['legacy_500us_fp_rounds']}) | "
            f"{st['triggered_v2_floor_cases']} ({st['triggered_v2_floor_rounds']}) |"
        )

    lines.extend([
        '',
        '## 2. Referee v2 Wall-Floor Outliers (`triggered_v2_floor_count > 0`)',
        '',
    ])
    if not report['v2_floor_outliers']:
        lines.append('None — **0 false-positive wall-floor overrides** across all certified reference baselines.')
    else:
        lines.extend([
            '| Case ID | Topology | Median (us) | `max(wall - dev)` (us) | Max Syncs/Rank | v2 Triggered Rounds |',
            '| :--- | :--- | ---: | ---: | ---: | ---: |',
        ])
        for row in report['v2_floor_outliers']:
            lines.append(
                f"| `{row['case_id']}` | `{row['topology']}` | {_fmt(row['new_median_us'])} | "
                f"{_fmt(row['max_wall_minus_dev_us'])} | {row['max_syncs_per_rank']} | {row['triggered_v2_floor_count']} |"
            )

    lines.extend([
        '',
        '## 3. Legacy `500 us` Threshold Empirical False-Positive List',
        '',
    ])
    if not report['legacy_500us_false_positive_cases']:
        lines.append('None recorded.')
    else:
        lines.extend([
            '| Case ID | Topology | Median (us) | `max(wall - dev)` (us) | Max Syncs/Rank | Legacy 500us Rounds | v2 Triggered Rounds |',
            '| :--- | :--- | ---: | ---: | ---: | ---: | ---: |',
        ])
        for row in report['legacy_500us_false_positive_cases']:
            lines.append(
                f"| `{row['case_id']}` | `{row['topology']}` | {_fmt(row['new_median_us'])} | "
                f"{_fmt(row['max_wall_minus_dev_us'])} | {row['max_syncs_per_rank']} | "
                f"{row['would_trigger_legacy_500us_count']} | {row['triggered_v2_floor_count']} |"
            )

    if s['non_opt_v1_cases']:
        lines.extend([
            '',
            '## 4. Non-`opt-v1` / Uncertified Cases',
            '',
            *(f'- `{cid}`' for cid in s['non_opt_v1_cases']),
        ])

    return '\n'.join(lines) + '\n'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Audit all opt baselines and referee v2 false-positive telemetry.')
    parser.add_argument('--old-root', type=Path, required=True)
    parser.add_argument('--new-root', type=Path, required=True)
    parser.add_argument('--cases-dir', type=Path, default=None)
    parser.add_argument('--out-json', type=Path, required=True)
    parser.add_argument('--out-md', type=Path, required=True)
    args = parser.parse_args(argv)

    report = build_audit(args.old_root, args.new_root, cases_dir=args.cases_dir)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    args.out_md.write_text(render_markdown(report), encoding='utf-8')
    print(json.dumps({
        'total_cases': report['summary']['total_cases'],
        'official_cases': report['summary']['official_cases'],
        'certified_opt_v1_cases': report['summary']['certified_opt_v1_cases'],
        'triggered_v2_floor_case_count': report['summary']['triggered_v2_floor_case_count'],
        'legacy_500us_fp_case_count': report['summary']['legacy_500us_fp_case_count'],
        'out_json': str(args.out_json),
        'out_md': str(args.out_md),
    }, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
