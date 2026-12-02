"""Unit tests for fullstack_hooks: 4-layer flag plumbing and pypto_python + pto_isa overlays."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import fullstack_hooks as fh


class FullstackHooksTests(unittest.TestCase):
    def test_untouched_workspace_has_zero_overlays(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            (ws / "candidate").mkdir(parents=True)
            (ws / "candidate/candidate.py").write_text("pass\n", encoding="utf-8")
            self.assertEqual(fh.inspect_toolchain_overlays(ws), {})

    def test_overlay_rejects_symlinks_and_outside_pto_isa_roots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            secret = root / "secret.txt"
            secret.write_text("nope", encoding="utf-8")
            bad_layer = ws / "candidate/toolchain/pypto_python"
            bad_layer.mkdir(parents=True)
            (bad_layer / "link.py").symlink_to(secret)
            with self.assertRaisesRegex(ValueError, "symlinks are forbidden"):
                fh.inspect_toolchain_overlays(ws)

            base_isa = root / "base_isa"
            (base_isa / "include").mkdir(parents=True)
            (base_isa / "include/a.hpp").write_text("// base\n", encoding="utf-8")
            bad_isa_overlay = root / "bad_isa_overlay"
            (bad_isa_overlay / "tests").mkdir(parents=True)
            (bad_isa_overlay / "tests/evil.hpp").write_text("// bad\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must reside under"):
                fh.materialize_pto_isa_overlay(base_isa, bad_isa_overlay, root / "merged_isa")

    def test_pypto_python_and_pto_isa_sparse_overlays_take_effect(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            # 1) Sparse pypto_python overlay adding a marker module.
            ov_py = ws / "candidate/toolchain/pypto_python/ir/_opt_probe_marker.py"
            ov_py.parent.mkdir(parents=True)
            ov_py.write_text("MARKER_VALUE = 'PYPTO_OVERLAY_ACTIVE_42'\n", encoding="utf-8")

            # 2) Sparse pto_isa overlay overriding a header.
            ov_isa = ws / "candidate/toolchain/pto_isa/include/custom_opt_header.hpp"
            ov_isa.parent.mkdir(parents=True)
            ov_isa.write_text("#define PTOBENCH_CUSTOM_ISA 1\n", encoding="utf-8")

            overlays = fh.inspect_toolchain_overlays(ws)
            self.assertEqual(set(overlays), {"pypto_python", "pto_isa"})
            self.assertEqual(len(overlays["pypto_python"]["sha256"]), 64)
            self.assertEqual(len(overlays["pto_isa"]["sha256"]), 64)

            pkg_root = fh.materialize_pypto_python_overlay(
                Path(overlays["pypto_python"]["source_dir"]), root / "pypto_pkg"
            )
            env = {**os.environ, "PYTHONPATH": f"{pkg_root}:{os.environ.get('PYTHONPATH', '')}"}
            out = subprocess.check_output(
                [sys.executable, "-c", "import pypto.ir._opt_probe_marker as m; print(m.MARKER_VALUE)"],
                env=env,
                text=True,
            )
            self.assertEqual(out.strip(), "PYPTO_OVERLAY_ACTIVE_42")

            from pypto.runtime.pto_isa import ensure_pto_isa_root
            pinned = Path(ensure_pto_isa_root())
            merged_isa = fh.materialize_pto_isa_overlay(
                pinned, Path(overlays["pto_isa"]["source_dir"]), root / "merged_isa"
            )
            self.assertTrue((merged_isa / "include/custom_opt_header.hpp").is_file())
            self.assertIn("PTOBENCH_CUSTOM_ISA", (merged_isa / "include/custom_opt_header.hpp").read_text())

            # Verify worker_startup.install honors custom_pto_isa_sha256 in a fresh subprocess.
            wmeta = root / "worker.json"
            wmeta.write_text(
                json.dumps({"pto_isa_root": str(merged_isa), "custom_pto_isa_sha256": overlays["pto_isa"]["sha256"]}),
                encoding="utf-8",
            )
            probe_isa = subprocess.check_output(
                [
                    sys.executable,
                    "-c",
                    f"import worker_startup; worker_startup.install({str(wmeta)!r}); "
                    f"import pypto.runtime.pto_isa as p, simpler_setup.pto_isa as r; "
                    f"assert p._resolve_pinned_pto_isa_root() == r.ensure_pto_isa_root() == {str(merged_isa)!r}; "
                    f"print('CUSTOM_ISA_OK')",
                ],
                env=os.environ,
                text=True,
            )
            self.assertEqual(probe_isa.strip(), "CUSTOM_ISA_OK")

    def test_ptoas_ccec_orch_and_disabled_passes_hooks_in_subprocess(self):
        # Run in an isolated Python subprocess so global monkeypatches don't leak across tests.
        script = r"""
import os
import fullstack_hooks as fh
from pypto.backend import pto_backend as pb
from pypto.runtime.debug import pto_rebuild as pr
from pypto.ir.pass_manager import PassManager, OptimizationStrategy
from simpler_setup.toolchain import CCECToolchain
from simpler_setup.kernel_compiler import KernelCompiler

# Capture baseline cache token BEFORE installing hooks.
kc_before = KernelCompiler(platform="a2a3")
tok_aiv_before = kc_before.incore_compile_cache_token("aiv")
tok_aic_before = kc_before.incore_compile_cache_token("aic")
base_passes = [getattr(f, "__name__", "") for f in PassManager._get_pass_factories(OptimizationStrategy.Default, analyze_auto_scopes_for_deps=False)]
assert "skew_cross_core_pipeline" in base_passes

fh.install_fullstack_hooks({
    "pypto": {"disabled_passes": ["skew_cross_core_pipeline"], "enable_pypto_l0c_double_buffer": True},
    "ptoas_flags": ["--enable-graph-sync-solver", "--plan-memory-impl=modern"],
    "ccec_flags": ["-mllvm", "-cce-aicore-misched=3"],
    "ccec_aic_flags": ["-mllvm", "-cce-aicore-ra-opt"],
    "ccec_aiv_flags": ["--cce-mask-opt"],
    "orch_cxx_flags": ["-funroll-loops"],
})

# 1) ptoas_flags conflict resolution in BOTH pto_backend and pto_rebuild.
from pypto.pypto_core import backend as _bc
_bc.set_backend_type(_bc.BackendType.Ascend910B)
pb_flags = pb._get_ptoas_flags()
pr_flags = pr._ptoas_flags("module {}")
assert "--enable-insert-sync" not in pb_flags and "--enable-graph-sync-solver" in pb_flags, pb_flags
assert "--enable-insert-sync" not in pr_flags and "--enable-graph-sync-solver" in pr_flags, pr_flags
assert "--plan-memory-impl=modern" in pb_flags and "--plan-memory-impl=modern" in pr_flags

# 2) ccec_flags reach CCECToolchain and invalidate KernelCompiler.incore_compile_cache_token.
ccec = CCECToolchain(platform="a2a3")
aiv_flags = ccec.get_compile_flags("aiv")
aic_flags = ccec.get_compile_flags("aic")
assert "-cce-aicore-misched=3" in aiv_flags and "--cce-mask-opt" in aiv_flags and "-cce-aicore-ra-opt" not in aiv_flags
assert "-cce-aicore-misched=3" in aic_flags and "-cce-aicore-ra-opt" in aic_flags and "--cce-mask-opt" not in aic_flags

tok_aiv_after = kc_before.incore_compile_cache_token("aiv")
tok_aic_after = kc_before.incore_compile_cache_token("aic")
assert tok_aiv_after != tok_aiv_before
assert tok_aic_after != tok_aic_before

# 3) orch_cxx_flags reach KernelCompiler._orchestration_compile_flags.
from simpler_setup.toolchain import GxxToolchain
orch_flags = kc_before._orchestration_compile_flags(GxxToolchain())
assert "-funroll-loops" in orch_flags, orch_flags

# 4) disabled_passes filtered out of PassManager._get_pass_factories.
after_passes = [getattr(f, "__name__", "") for f in PassManager._get_pass_factories(OptimizationStrategy.Default, analyze_auto_scopes_for_deps=False)]
assert "skew_cross_core_pipeline" not in after_passes

# 5) Re-installing fullstack hooks updates active flags dynamically without stale closures.
fh.install_fullstack_hooks({
    "pypto": {"disabled_passes": [], "pass_options": {"k": 7}},
    "ptoas_flags": ["--plan-memory-impl=legacy"],
    "ccec_flags": ["-O2"],
    "ccec_aic_flags": [],
    "ccec_aiv_flags": [],
    "orch_cxx_flags": ["-O2"],
})
pb_flags2 = pb._get_ptoas_flags()
assert "--plan-memory-impl=legacy" in pb_flags2 and "--plan-memory-impl=modern" not in pb_flags2, pb_flags2
aiv_flags2 = ccec.get_compile_flags("aiv")
assert "-O2" in aiv_flags2 and "-cce-aicore-misched=3" not in aiv_flags2, aiv_flags2
assert fh.get_pass_options() == {"k": 7}
restored_passes = [getattr(f, "__name__", "") for f in PassManager._get_pass_factories(OptimizationStrategy.Default, analyze_auto_scopes_for_deps=False)]
assert "skew_cross_core_pipeline" in restored_passes

# 6) install_simpler_runtime_override redirects KernelCompiler.PROJECT_ROOT & BinaryCacheContext revision.
import tempfile, simpler_setup.kernel_compiler as skc, pypto.runtime.device_runner as dr
rev_before = dr._runtime_revision(kc_before)
with tempfile.TemporaryDirectory() as fake_src:
    fh.install_simpler_runtime_override(None, simpler_src_root=fake_src, simpler_sha256="a" * 64)
    assert str(skc.PROJECT_ROOT) == os.path.realpath(fake_src)
    rev_after = dr._runtime_revision(kc_before)
    assert rev_after != rev_before, (rev_before, rev_after)
print("ALL_HOOKS_VERIFIED")
"""
        proc = subprocess.run([sys.executable, "-c", script], env=os.environ, capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("ALL_HOOKS_VERIFIED", proc.stdout)


if __name__ == "__main__":
    unittest.main()
