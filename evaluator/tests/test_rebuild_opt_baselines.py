from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import common
import rebuild_opt_baselines as rob
import timing_policy


class RebuildOptBaselinesTests(unittest.TestCase):
    def test_init_sealed_opt_root_hardlinks_tensors_and_separates_metadata_inodes(self):
        with tempfile.TemporaryDirectory(prefix='ptobench-opt-init-') as tmp:
            src = Path(tmp) / 'sealed_assets'
            dst = Path(tmp) / 'sealed_assets_opt'
            fx = src / 'deepseek_v4' / 'moe_combine_pro' / 'fixtures' / 'fixture_000'
            (fx / 'in').mkdir(parents=True)
            (fx / 'out').mkdir(parents=True)
            (fx / 'in' / 'x.pt').write_bytes(b'TENSOR_IN')
            (fx / 'out' / 'y.pt').write_bytes(b'TENSOR_OUT')
            (fx / 'manifest.json').write_text('{}\n', encoding='utf-8')
            case_dir = src / 'deepseek_v4' / 'moe_combine_pro'
            (case_dir / 'ref').mkdir()
            (case_dir / 'ref' / 'ref_npu.py').write_text('pass\n', encoding='utf-8')
            (case_dir / 'ref_performance.json').write_text('{"median": 100}\n', encoding='utf-8')
            (case_dir / 'certification.json').write_text('{"status": "ready"}\n', encoding='utf-8')

            src_perf_sha = common.sha256_file(case_dir / 'ref_performance.json')
            src_perf_mtime = (case_dir / 'ref_performance.json').stat().st_mtime_ns
            src_pt_ino = (fx / 'out' / 'y.pt').stat().st_ino
            src_perf_ino = (case_dir / 'ref_performance.json').stat().st_ino

            stats = rob.init_sealed_opt_root(src, dst)
            self.assertGreaterEqual(stats['hardlinked'], 4)
            self.assertEqual(stats['copied_metadata'], 2)

            dst_case = dst / 'deepseek_v4' / 'moe_combine_pro'
            # Immutable tensors MUST share hardlinked inode (0 GiB extra storage).
            self.assertEqual((dst_case / 'fixtures/fixture_000/out/y.pt').stat().st_ino, src_pt_ino)
            self.assertEqual((dst_case / 'fixtures/fixture_000/in/x.pt').stat().st_ino, (fx / 'in' / 'x.pt').stat().st_ino)
            # Metadata JSONs MUST have distinct inodes.
            self.assertNotEqual((dst_case / 'ref_performance.json').stat().st_ino, src_perf_ino)
            self.assertNotEqual(
                (dst_case / 'certification.json').stat().st_ino,
                (case_dir / 'certification.json').stat().st_ino,
            )

            # Mutating opt metadata via common.write_json never touches source.
            common.write_json(dst_case / 'ref_performance.json', {'median': 42})
            self.assertEqual(common.sha256_file(case_dir / 'ref_performance.json'), src_perf_sha)
            self.assertEqual((case_dir / 'ref_performance.json').stat().st_mtime_ns, src_perf_mtime)

            # Idempotent re-run skips existing files cleanly.
            stats2 = rob.init_sealed_opt_root(src, dst)
            self.assertEqual(stats2['hardlinked'], 0)
            self.assertEqual(stats2['copied_metadata'], 0)
            self.assertGreaterEqual(stats2['skipped_existing'], 6)

            # Refuses mutating source in place.
            with self.assertRaises(ValueError):
                rob.init_sealed_opt_root(src, src)

    def test_parse_case_list_and_resume_skips_certified_case(self):
        self.assertEqual(rob._parse_case_list('a.b, c.d ,e.f', False), ['a.b', 'c.d', 'e.f'])
        with tempfile.TemporaryDirectory(prefix='ptobench-opt-resume-') as tmp:
            list_file = Path(tmp) / 'cases.txt'
            list_file.write_text('# comment\ndeepseek_v4.moe_combine_pro\n\ndeepseek_v4.lm_head_tp2_pro\n', encoding='utf-8')
            self.assertEqual(
                rob._parse_case_list(str(list_file), False),
                ['deepseek_v4.moe_combine_pro', 'deepseek_v4.lm_head_tp2_pro'],
            )

            # Build synthetic already-certified opt sealed dir and confirm resume skips subprocess run.
            case_id = 'deepseek_v4.moe_combine_pro'
            case_dir, _, case = common.case_paths(case_id)
            opt_root = Path(tmp) / 'opt_sealed'
            opt_case = opt_root / 'deepseek_v4' / 'moe_combine_pro'
            opt_case.mkdir(parents=True)
            pol = timing_policy.policy(case)
            common.write_json(opt_case / 'certification.json', {
                'status': 'ready',
                'case_id': case_id,
                'timing_policy': pol,
                'comparator_sha256': common.comparator_sha256(case_dir, case),
            })
            common.write_json(opt_case / 'ref_performance.json', {
                'status': 'ready',
                'timing_policy': pol,
                'fixtures': {
                    'fixture_000': {
                        'execution_contract': {'timing_policy': pol, 'sha256': 'abc'},
                        'samples_effective_us': [1000.0, 1005.0],
                        'median_effective_us': 1002.5,
                        'legacy_strace_median_us': 938.59,
                    }
                },
            })
            with mock.patch.object(rob.subprocess, 'run') as mock_run:
                res = rob.rebuild_case_timing_only(case_id, opt_root, resume=True, sync_repo_metadata=False)
                mock_run.assert_not_called()
            self.assertEqual(res['status'], 'skipped_certified')
            self.assertEqual(res['new_referee_median_us'], 1002.5)
            self.assertEqual(res['old_strace_median_us'], 938.59)


if __name__ == '__main__':
    unittest.main()
