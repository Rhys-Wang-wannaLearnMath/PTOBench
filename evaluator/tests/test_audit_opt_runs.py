from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import audit_opt_runs as aor


class AuditOptRunsTests(unittest.TestCase):
    def test_build_comparison_audits_four_layers_ir_override_overlays_and_cli(self):
        with tempfile.TemporaryDirectory(prefix='ptobench-audit-test-') as tmp:
            root = Path(tmp)
            old_summary = root / 'old_summary.json'
            old_summary.write_text(json.dumps({
                'completed_cases': [
                    {
                        'case_id': 'deepseek_v4.moe_combine_pro',
                        'baseline_latency_us': 938.59,
                        'final_verified_latency_us': 21.31,
                        'final_verified_speedup': 44.04,
                        'hardware_actions_used': 20,
                        'elapsed_minutes': 45.6,
                        'status': 'completed',
                        'final_verified_correctness': 'passed',
                    },
                ]
            }), encoding='utf-8')

            sr = root / 'session_moe'
            (sr / 'baseline.json').parent.mkdir(parents=True)
            (sr / 'baseline.json').write_text(json.dumps({
                'compiler_tuning': {'memory_planner': 'PYPTO', 'analyze_auto_scopes_for_deps': False},
                'timing_policy': {'version': 'ptobench-execution-boundary-opt-v1'},
                'fixtures': {'fixture_000': {'median_effective_us': 1011.2, 'legacy_strace_median_us': 938.59, 'cv_pct': 0.85}},
            }), encoding='utf-8')
            (sr / 'final_result.json').write_text(json.dumps({
                'status': 'completed',
                'final_verified_correctness': 'passed',
                'final_integrity_passed': True,
                'final_verified_latency_us': 18.0,
                'final_verified_speedup': 56.18,
                'best_observed_latency_us': 17.9,
                'hardware_actions_used': 14,
                'finish_actions_used': 1,
                'elapsed_seconds': 600.0,
                'selected_snapshot': 'snapshot_000012',
            }), encoding='utf-8')

            act1 = sr / 'staging' / 'action_000001' / 'workspace' / 'candidate'
            act1.mkdir(parents=True)
            (act1 / 'tuning.json').write_text(json.dumps({
                'pypto': {'memory_planner': 'PTOAS'},
                'ptoas_flags': ['--enable-graph-sync-solver'],
                'ccec_flags': ['-O3'],
                'simpler': {'aicpu_thread_num': 8},
                'ir_override': {'enabled': True, 'mode': 'artifact', 'force_ptoas': False},
            }), encoding='utf-8')
            (act1 / 'toolchain' / 'pto_isa' / 'include' / 'pto').mkdir(parents=True)
            (act1 / 'toolchain' / 'pto_isa' / 'include' / 'pto' / 'TAdd.hpp').write_text('// edited\n', encoding='utf-8')
            art1 = act1 / 'ir_override' / 'artifact' / 'kernels' / 'aiv'
            art1.mkdir(parents=True)
            (art1 / 'k.cpp').write_text('// hand edited\n', encoding='utf-8')
            (act1 / 'ir_override' / 'ir_manifest.json').write_text(json.dumps({
                'files': {'kernels/aiv/k.cpp': hashlib.sha256(b'// orig\n').hexdigest()}
            }), encoding='utf-8')

            fin_cand = sr / 'final' / 'workspace' / 'candidate'
            fin_cand.mkdir(parents=True)
            (fin_cand / 'tuning.json').write_text((act1 / 'tuning.json').read_text(encoding='utf-8'), encoding='utf-8')
            (fin_cand / 'toolchain' / 'pto_isa' / 'include' / 'pto').mkdir(parents=True)
            (fin_cand / 'toolchain' / 'pto_isa' / 'include' / 'pto' / 'TAdd.hpp').write_text('// edited\n', encoding='utf-8')

            nat = sr / 'agent' / 'native'
            nat.mkdir(parents=True)
            events = [
                {'type': 'message', 'message': {'role': 'assistant', 'content': [
                    {'type': 'toolCall', 'name': 'read', 'arguments': {'path': '.benchmark_context/TOOLCHAIN_GUIDE.md'}},
                    {'type': 'toolCall', 'name': 'read', 'arguments': {'path': '/ptobench/toolchain_src/pto_isa/include/pto/TAdd.hpp'}},
                    {'type': 'toolCall', 'name': 'read', 'arguments': {'path': '../../pto_stack_src/simpler/pto_isa.pin'}},
                    {'type': 'toolCall', 'name': 'bash', 'arguments': {'command': 'ptobench-toolchain compile . && ptobench-toolchain lock-ir .'}},
                    {'type': 'toolCall', 'name': 'bash', 'arguments': {'command': 'ptobench-toolchain checkout pto-isa include/pto/TAdd.hpp .'}},
                ]}}
            ]
            (nat / 'sess.jsonl').write_text('\n'.join(json.dumps(e) for e in events) + '\n', encoding='utf-8')

            new_ledger = root / 'new_ledger.jsonl'
            new_ledger.write_text(json.dumps({
                'case_id': 'deepseek_v4.moe_combine_pro',
                'exit_code': 0,
                'final_status': 'completed',
                'correctness': 'passed',
                'speedup': 56.18,
                'hardware_actions_used': 14,
                'session_root': str(sr),
            }) + '\n', encoding='utf-8')

            report = aor.build_comparison(
                old_summary,
                new_ledger,
                case_ids=('deepseek_v4.moe_combine_pro',),
            )
            self.assertEqual(len(report['cases']), 1)
            c0 = report['cases'][0]
            self.assertAlmostEqual(c0['new']['final_verified_speedup'], 56.18, places=2)
            ca = c0['capability_audit']
            self.assertEqual(ca['explored']['ptoas_flags'], ['--enable-graph-sync-solver'])
            self.assertEqual(ca['explored']['ccec_flags'], ['ccec_flags:-O3'])
            self.assertEqual(ca['explored']['simpler_knobs'], ['aicpu_thread_num'])
            self.assertEqual(ca['explored']['ir_override_actions'], 1)
            self.assertEqual(ca['explored']['ir_edited_cpp'], ['kernels/aiv/k.cpp'])
            self.assertEqual(ca['explored']['toolchain_overlays'], {'pto_isa': ['include/pto/TAdd.hpp']})
            self.assertEqual(ca['offline_cli_and_reads']['ptobench_toolchain_total'], 3)
            self.assertTrue(ca['offline_cli_and_reads']['read_toolchain_guide'])
            self.assertEqual(ca['offline_cli_and_reads']['read_toolchain_src_layers'], ['pto_isa', 'simpler'])

            md = aor.render_markdown(report)
            self.assertIn('deepseek_v4.moe_combine_pro', md)
            self.assertIn('56.18x', md)
            aor.assert_no_secrets(md)

    def test_secret_sanitizer_catches_api_key_pattern(self):
        with self.assertRaises(RuntimeError):
            aor.assert_no_secrets('leaked sk-1234567890abcdef1234567890 here')
        with self.assertRaises(RuntimeError):
            aor.assert_no_secrets('Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9')


if __name__ == '__main__':
    unittest.main()
