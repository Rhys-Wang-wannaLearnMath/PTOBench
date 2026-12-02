"""Unit tests for evaluator/audit_311_baselines.py."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import audit_311_baselines as a311


def _write_case(cases_dir: Path, old_root: Path, new_root: Path, *, family: str, name: str,
                ranks: int, old_med: float, new_med: float, cv_pct: float,
                max_diff: float, legacy_cnt: int, v2_cnt: int, syncs: int = 2) -> None:
    rel = Path(family) / name
    cdir = cases_dir / rel
    cdir.mkdir(parents=True, exist_ok=True)
    case_json: dict = {
        'case_id': f'{family}.{name}',
        'fixture_ids': ['fixture_000'],
        'runtime': {'device_ids': list(range(ranks))} if ranks > 1 else {},
    }
    (cdir / 'case.json').write_text(json.dumps(case_json), encoding='utf-8')

    old_dir = old_root / rel
    old_dir.mkdir(parents=True, exist_ok=True)
    (old_dir / 'ref_performance.json').write_text(json.dumps({
        'status': 'ready',
        'fixtures': {'fixture_000': {'median_effective_us': old_med, 'mean_effective_us': old_med}},
    }), encoding='utf-8')

    new_dir = new_root / rel
    new_dir.mkdir(parents=True, exist_ok=True)
    (new_dir / 'certification.json').write_text(json.dumps({
        'status': 'ready',
        'timing_policy': {'version': 'ptobench-execution-boundary-opt-v1'},
    }), encoding='utf-8')
    (new_dir / 'ref_performance.json').write_text(json.dumps({
        'status': 'ready',
        'timing_policy': {'version': 'ptobench-execution-boundary-opt-v1'},
        'fixtures': {
            'fixture_000': {
                'median_effective_us': new_med,
                'mean_effective_us': new_med,
                'cv_pct': cv_pct,
                'legacy_strace_median_us': old_med,
                'referee_diagnostics': {
                    'wall_floor_policy': 'slack_v2_majority_gate',
                    'max_wall_minus_dev_us': max_diff,
                    'median_wall_minus_dev_us': max_diff * 0.5,
                    'max_syncs_per_rank': syncs,
                    'would_trigger_legacy_500us_count': legacy_cnt,
                    'triggered_v2_floor_count': v2_cnt,
                    'transient_wall_spikes': 0,
                },
            }
        },
    }), encoding='utf-8')


class Audit311BaselinesTests(unittest.TestCase):
    def test_build_audit_and_render_markdown_summarize_l2_l3_cv_drift_and_false_positives(self):
        with tempfile.TemporaryDirectory(prefix='ptobench-audit-311-') as tmp:
            root = Path(tmp)
            cases_dir = root / 'cases'
            old_root = root / 'sealed_old'
            new_root = root / 'sealed_new'

            _write_case(cases_dir, old_root, new_root, family='deepseek_v4', name='l2_small',
                        ranks=1, old_med=100.0, new_med=110.0, cv_pct=1.2,
                        max_diff=65.0, legacy_cnt=0, v2_cnt=0)
            _write_case(cases_dir, old_root, new_root, family='deepseek_v4', name='l3_tp2',
                        ranks=2, old_med=2000.0, new_med=2100.0, cv_pct=2.1,
                        max_diff=750.0, legacy_cnt=4, v2_cnt=0)
            _write_case(cases_dir, old_root, new_root, family='deepseek_v4', name='l3_ep8',
                        ranks=8, old_med=500.0, new_med=520.0, cv_pct=3.5,
                        max_diff=1400.0, legacy_cnt=10, v2_cnt=0)
            _write_case(cases_dir, old_root, new_root, family='profile_validation', name='val_case',
                        ranks=1, old_med=10.0, new_med=180.0, cv_pct=4.0,
                        max_diff=50.0, legacy_cnt=0, v2_cnt=0)

            report = a311.build_audit(old_root, new_root, cases_dir=cases_dir)
            self.assertEqual(report['summary']['total_cases'], 4)
            self.assertEqual(report['summary']['official_cases'], 3)
            self.assertEqual(report['summary']['certified_opt_v1_cases'], 4)
            self.assertEqual(report['summary']['triggered_v2_floor_case_count'], 0)
            self.assertEqual(report['summary']['triggered_v2_floor_total_rounds'], 0)
            self.assertEqual(report['summary']['legacy_500us_fp_case_count'], 2)
            self.assertEqual(report['summary']['legacy_500us_fp_total_rounds'], 14)

            groups = report['by_topology']
            self.assertEqual(groups['L2_1card']['cases'], 2)
            self.assertEqual(groups['L3_2card']['cases'], 1)
            self.assertEqual(groups['L3_8card']['cases'], 1)

            md = a311.render_markdown(report)
            self.assertIn('deepseek_v4.l3_ep8', md)
            self.assertIn('deepseek_v4.l3_tp2', md)
            self.assertIn('L2_1card', md)
            self.assertIn('L3_8card', md)
            self.assertIn('0 / 4', md)

    def test_v2_false_positive_outlier_is_explicitly_flagged(self):
        with tempfile.TemporaryDirectory(prefix='ptobench-audit-outlier-') as tmp:
            root = Path(tmp)
            cases_dir = root / 'cases'
            old_root = root / 'sealed_old'
            new_root = root / 'sealed_new'

            _write_case(cases_dir, old_root, new_root, family='deepseek_v4', name='outlier_case',
                        ranks=8, old_med=500.0, new_med=4500.0, cv_pct=1.0,
                        max_diff=4100.0, legacy_cnt=10, v2_cnt=8)

            report = a311.build_audit(old_root, new_root, cases_dir=cases_dir)
            self.assertEqual(report['summary']['triggered_v2_floor_case_count'], 1)
            self.assertEqual(report['summary']['triggered_v2_floor_total_rounds'], 8)
            self.assertEqual(report['v2_floor_outliers'][0]['case_id'], 'deepseek_v4.outlier_case')


if __name__ == '__main__':
    unittest.main()
