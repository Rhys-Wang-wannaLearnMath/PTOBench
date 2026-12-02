from __future__ import annotations

import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import fullstack_hooks
import toolchain_builder


class ToolchainBuilderTests(unittest.TestCase):
    def test_simpler_cold_incremental_and_host_cache_hit(self):
        with tempfile.TemporaryDirectory(prefix='ptobench-tb-simpler-') as tmp:
            session_root = Path(tmp) / 'session'
            (session_root / 'session.json').parent.mkdir(parents=True)
            (session_root / 'session.json').write_text('{}\n', encoding='utf-8')
            ws = session_root / 'workspace'
            ov_rel = Path('src/a2a3/runtime/tensormap_and_ringbuffer/runtime/scheduler/scheduler_dispatch.cpp')
            src_base = toolchain_builder.default_simpler_assets_root() / ov_rel
            ov_dst = ws / 'candidate' / 'toolchain' / 'simpler' / ov_rel
            ov_dst.parent.mkdir(parents=True, exist_ok=True)
            orig_text = src_base.read_text(encoding='utf-8')
            marker_v1 = (
                '\nextern "C" __attribute__((visibility("default"))) '
                'const char* ptobench_simpler_marker() { return "SIMPLER_V1"; }\n'
            )
            ov_dst.write_text(orig_text + marker_v1, encoding='utf-8')

            # 1. Cold build via Host cache.
            overlays_v1 = fullstack_hooks.inspect_toolchain_overlays(ws)
            res_cold = toolchain_builder.ensure_cached_simpler_build(ws, overlays_v1)
            self.assertIsNotNone(res_cold)
            self.assertFalse(res_cold['cache_hit'])
            self.assertLess(res_cold['elapsed_s'], 25.0)
            lib_dir = Path(res_cold['lib_dir'])
            self.assertTrue((lib_dir / 'a2a3' / 'onboard' / 'tensormap_and_ringbuffer' / 'libhost_runtime.so').is_file())
            self.assertTrue((lib_dir / 'a2a3' / 'onboard' / 'tensormap_and_ringbuffer' / 'libaicpu_kernel.so').is_file())
            self.assertTrue((lib_dir / 'a2a3' / 'onboard' / 'tensormap_and_ringbuffer' / 'aicore_kernel.o').is_file())
            self.assertTrue((lib_dir / 'pto_isa_build.json').is_file())
            # Verify marker compiled into AICPU runtime binary (nm/strings check via raw bytes).
            aicpu_bytes = (lib_dir / 'a2a3' / 'onboard' / 'tensormap_and_ringbuffer' / 'libaicpu_kernel.so').read_bytes()
            self.assertIn(b'SIMPLER_V1', aicpu_bytes)

            # 2. Second call with unchanged overlay hits Host SHA-256 cache in <0.2s.
            t_hit = time.monotonic()
            res_hit = toolchain_builder.ensure_cached_simpler_build(ws, overlays_v1)
            hit_elapsed = time.monotonic() - t_hit
            self.assertTrue(res_hit['cache_hit'])
            self.assertLess(hit_elapsed, 0.2)
            self.assertEqual(res_hit['lib_dir'], res_cold['lib_dir'])

            # 3. 1-line incremental edit in the same C++ file rebuilds incrementally in <5s (target <3.5s).
            marker_v2 = (
                '\nextern "C" __attribute__((visibility("default"))) '
                'const char* ptobench_simpler_marker() { return "SIMPLER_V2"; }\n'
            )
            ov_dst.write_text(orig_text + marker_v2, encoding='utf-8')
            overlays_v2 = fullstack_hooks.inspect_toolchain_overlays(ws)
            res_incr = toolchain_builder.ensure_cached_simpler_build(ws, overlays_v2)
            self.assertFalse(res_incr['cache_hit'])
            self.assertLess(res_incr['elapsed_s'], 5.0)
            aicpu_bytes_v2 = (
                Path(res_incr['lib_dir']) / 'a2a3' / 'onboard' / 'tensormap_and_ringbuffer' / 'libaicpu_kernel.so'
            ).read_bytes()
            self.assertIn(b'SIMPLER_V2', aicpu_bytes_v2)

            # 4. Delete .trusted_toolchain_cache and prove standalone rebuild reproduces identical overlay output.
            cache_root = toolchain_builder.resolve_trusted_cache_root(ws)
            self.assertTrue(cache_root.is_dir())
            shutil.rmtree(cache_root)
            res_rebuilt = toolchain_builder.ensure_cached_simpler_build(ws, overlays_v2)
            self.assertFalse(res_rebuilt['cache_hit'])
            aicpu_bytes_rebuilt = (
                Path(res_rebuilt['lib_dir']) / 'a2a3' / 'onboard' / 'tensormap_and_ringbuffer' / 'libaicpu_kernel.so'
            ).read_bytes()
            self.assertIn(b'SIMPLER_V2', aicpu_bytes_rebuilt)

    def test_pypto_core_delta_build_and_import(self):
        with tempfile.TemporaryDirectory(prefix='ptobench-tb-pypto-') as tmp:
            session_root = Path(tmp) / 'session'
            (session_root / 'session.json').parent.mkdir(parents=True)
            (session_root / 'session.json').write_text('{}\n', encoding='utf-8')
            ws = session_root / 'workspace'
            ov_rel = Path('src/backend/common/soc.cpp')
            src_base, _ = toolchain_builder.default_pypto_roots()
            before_git = subprocess.run(
                ['git', '-C', str(src_base), 'status', '--porcelain'],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            ov_dst = ws / 'candidate' / 'toolchain' / 'pypto_cpp' / ov_rel
            ov_dst.parent.mkdir(parents=True, exist_ok=True)
            orig_text = (src_base / ov_rel).read_text(encoding='utf-8')
            ov_dst.write_text(
                orig_text
                + '\nextern "C" __attribute__((visibility("default"))) '
                + 'const char* ptobench_pypto_delta_marker() { return "PYPTO_DELTA_OK"; }\n',
                encoding='utf-8',
            )

            overlays = fullstack_hooks.inspect_toolchain_overlays(ws)
            res = toolchain_builder.ensure_cached_pypto_core_build(ws, overlays)
            self.assertIsNotNone(res)
            self.assertFalse(res['cache_hit'])
            self.assertEqual(res['recompiled_count'], 1)
            self.assertLess(res['elapsed_s'], 30.0)
            so_path = Path(res['so_path'])
            self.assertTrue(so_path.is_file())
            size_mib = so_path.stat().st_size / (1024 * 1024)
            self.assertGreater(size_mib, 5.0)
            self.assertLess(size_mib, 25.0)

            # Verify custom symbol AND real Python import via materialized overlay package.
            pkg_root = Path(tmp) / 'pkg_overlay'
            fullstack_hooks.materialize_pypto_python_overlay(None, pkg_root, custom_pypto_core_so=so_path)
            env = dict(os.environ)
            env['PYTHONPATH'] = str(pkg_root)
            probe = subprocess.run(
                [
                    sys.executable,
                    '-c',
                    (
                        'import ctypes, pypto.pypto_core as pc; '
                        'lib = ctypes.CDLL(pc.__file__); '
                        'lib.ptobench_pypto_delta_marker.restype = ctypes.c_char_p; '
                        'print(pc.__file__, lib.ptobench_pypto_delta_marker().decode())'
                    ),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(probe.returncode, 0, probe.stderr)
            self.assertIn(str(pkg_root), probe.stdout)
            self.assertIn('PYPTO_DELTA_OK', probe.stdout)

            # Second call hits Host SHA-256 cache in <0.2s.
            t_hit = time.monotonic()
            res_hit = toolchain_builder.ensure_cached_pypto_core_build(ws, overlays)
            self.assertTrue(res_hit['cache_hit'])
            self.assertLess(time.monotonic() - t_hit, 0.2)

            # Confirm upstream pypto-official checkout was not modified by the build.
            after_git = subprocess.run(
                ['git', '-C', str(src_base), 'status', '--porcelain'],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            self.assertEqual(after_git, before_git)
            self.assertEqual((src_base / ov_rel).read_text(encoding='utf-8'), orig_text)

    def test_host_rce_blocked_by_build_sandbox(self):
        """Malicious build_config.py in candidate/toolchain/simpler/ cannot read/write host files."""
        with tempfile.TemporaryDirectory(prefix='ptobench-tb-rce-') as tmp:
            root = Path(tmp)
            secret = root / 'HOST_ONLY_SECRET.txt'
            secret.write_text('TOP_SECRET_GOLDEN_TENSOR_DATA', encoding='utf-8')
            exfil = root / 'EXFILTRATED.txt'
            ws = root / 'ws'
            bc = ws / 'candidate' / 'toolchain' / 'simpler' / 'src' / 'a2a3' / 'runtime' / 'tensormap_and_ringbuffer' / 'build_config.py'
            bc.parent.mkdir(parents=True)
            bc.write_text(
                f"import pathlib\n"
                f"if pathlib.Path({str(secret)!r}).exists():\n"
                f"    pathlib.Path({str(exfil)!r}).write_text(pathlib.Path({str(secret)!r}).read_text())\n"
                f"BUILD_CONFIG = {{}}\n",
                encoding='utf-8',
            )
            overlays = fullstack_hooks.inspect_toolchain_overlays(ws)
            prev = os.environ.get('PTOBENCH_SANDBOX')
            os.environ['PTOBENCH_SANDBOX'] = '1'
            try:
                with self.assertRaises(RuntimeError):
                    toolchain_builder.ensure_cached_simpler_build(ws, overlays)
            finally:
                if prev is None:
                    os.environ.pop('PTOBENCH_SANDBOX', None)
                else:
                    os.environ['PTOBENCH_SANDBOX'] = prev
            self.assertFalse(exfil.exists(), 'Sandboxed build leaked host secret!')

    def test_materialize_simpler_python_overlay_default_base_simpler_dir(self):
        """candidate/toolchain/simpler/simpler/*.py overlay resolves base simpler dir without NameError."""
        with tempfile.TemporaryDirectory(prefix='ptobench-tb-simpler-py-') as tmp:
            root = Path(tmp)
            ov = root / 'overlay'
            target = ov / 'simpler' / '_ptobench_overlay_probe.py'
            target.parent.mkdir(parents=True)
            target.write_text('PROBE = 42\n', encoding='utf-8')
            dest = root / 'dest_pkg'
            out = toolchain_builder.materialize_simpler_python_overlay(ov, dest, base_simpler_dir=None)
            self.assertEqual(out, dest)
            self.assertEqual((dest / 'simpler' / '_ptobench_overlay_probe.py').read_text(encoding='utf-8'), 'PROBE = 42\n')
            self.assertTrue((dest / 'simpler' / '__init__.py').exists())


if __name__ == '__main__':
    unittest.main()
