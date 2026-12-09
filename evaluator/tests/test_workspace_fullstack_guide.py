from __future__ import annotations

from pathlib import Path
import stat
import tempfile
import unittest

import common
import workspace as workspace_mod
from modes.basic.prompt import make_prompt


class WorkspaceFullstackGuideTests(unittest.TestCase):
    def test_init_and_fork_workspace_have_ro_toolchain_guide_and_clean_candidate(self):
        case_dir, sealed, case = common.resolve_case('deepseek_v4.moe_combine_pro')
        with tempfile.TemporaryDirectory(prefix='ptobench-ws-guide-') as tmp:
            ws1 = Path(tmp) / 'worker_000'
            workspace_mod.init_workspace(case_dir, sealed, case, ws1)

            # candidate/ must stay completely clean (seed files + tuning.json only).
            cand_files = sorted(str(p.relative_to(ws1 / 'candidate')) for p in (ws1 / 'candidate').rglob('*') if p.is_file())
            self.assertEqual(cand_files, ['candidate.py', 'tuning.json'])

            guide = ws1 / '.benchmark_context' / 'TOOLCHAIN_GUIDE.md'
            self.assertTrue(guide.is_file())
            self.assertEqual(stat.S_IMODE(guide.lstat().st_mode), 0o640)
            lines = guide.read_text(encoding='utf-8').splitlines()
            self.assertLessEqual(len(lines), 160, f'TOOLCHAIN_GUIDE.md too long: {len(lines)} lines')
            guide_text = '\n'.join(lines)
            for expected in (
                'tuning.json', 'ptobench-toolchain', 'lock-ir', 'checkout',
                '../../pto_stack_src/', '$PTOBENCH_STACK_SRC_ROOT',
                'Bottleneck Signal', 'host_build_graph', 'PTO2_RING_SMP',
                'OptimizationStrategy', 'latest_ir/', 'ignored',
            ):
                self.assertIn(expected, guide_text)
            self.assertNotIn('/ptobench/', guide_text)
            for forbidden in ('perfetto', 'ptoanalyzer', 'raw_wiki'):
                self.assertNotIn(forbidden, guide_text.lower())

            readme_text = (ws1 / '.benchmark_context' / 'README.md').read_text(encoding='utf-8')
            self.assertIn('TOOLCHAIN_GUIDE.md', readme_text)
            self.assertIn('ptobench-toolchain compile .', readme_text)

            # Forked workspace also gets RO TOOLCHAIN_GUIDE.md and excludes .toolchain_build.
            build_junk = ws1 / 'candidate' / '.toolchain_build' / 'simpler' / 'huge.o'
            build_junk.parent.mkdir(parents=True)
            build_junk.write_bytes(b'\x00' * 1024)

            ws2 = Path(tmp) / 'worker_001'
            workspace_mod.fork_workspace(ws1, ws2)
            guide2 = ws2 / '.benchmark_context' / 'TOOLCHAIN_GUIDE.md'
            self.assertTrue(guide2.is_file())
            self.assertEqual(stat.S_IMODE(guide2.lstat().st_mode), 0o640)
            self.assertFalse((ws2 / 'candidate' / '.toolchain_build').exists())

    def test_toolchain_build_excluded_from_manifest_and_copy(self):
        with tempfile.TemporaryDirectory(prefix='ptobench-ws-excl-') as tmp:
            root = Path(tmp)
            ws = root / 'ws'
            (ws / 'candidate').mkdir(parents=True)
            (ws / 'candidate' / 'candidate.py').write_text('x = 1\n', encoding='utf-8')
            (ws / 'candidate' / 'tuning.json').write_text('{}\n', encoding='utf-8')
            m_before = workspace_mod.source_manifest(ws)

            # Place build cache inside BOTH workspace root and candidate/
            for base in (ws, ws / 'candidate'):
                cache = base / '.toolchain_build' / 'pypto_core' / 'objs'
                cache.mkdir(parents=True)
                (cache / 'soc.cpp.o').write_bytes(b'OBJ')

            m_after = workspace_mod.source_manifest(ws)
            self.assertEqual(m_after, m_before)

            copied = root / 'copied'
            workspace_mod.copy_candidate_tree(ws, copied)
            self.assertFalse((copied / '.toolchain_build').exists())
            self.assertTrue((copied / 'candidate.py').is_file())

    def test_basic_prompt_points_to_toolchain_guide_without_knowledge_leak(self):
        prompt = make_prompt(
            {'case': 'deepseek_v4.moe_combine_pro'},
            {'budget': {'max_hardware_actions': 60}},
            {'module': 'candidate.py', 'entry': 'moe_combine_test'},
            'Keep answers concise.',
        )
        self.assertIn('.benchmark_context/TOOLCHAIN_GUIDE.md', prompt)
        self.assertIn('ptobench-toolchain', prompt)
        self.assertIn('../../pto_stack_src/', prompt)
        self.assertIn('$PTOBENCH_STACK_SRC_ROOT', prompt)
        self.assertIn('Hardware-action budget: 60', prompt)
        for forbidden in ('perfetto', 'ptoanalyzer', 'wiki', 'knowledge'):
            self.assertNotIn(forbidden, prompt.lower())


if __name__ == '__main__':
    unittest.main()
