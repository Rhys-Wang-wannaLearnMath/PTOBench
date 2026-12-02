"""Unit tests for readable IR mirroring and SHA-256 .pto/.cce override replay."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import common
import ir_override


SAMPLE_KERNEL_CPP = """// header
// --- ptoas-generated code ---
static __aicore__ void foo_kernel() {
    // ORIGINAL_PTOAS_BODY
}
// --- Kernel entry point ---
extern "C" void kernel_entry() { foo_kernel(); }
"""

SAMPLE_PTO = """module {
  func.func @foo_kernel() {
    %0 = pto.alloc_tile addr = 0 : !pto.tile<16x16xf32>
    return
  }
}
"""


class IrOverrideTests(unittest.TestCase):
    def _make_build_tree(self, root: Path, *, l3: bool = False) -> Path:
        b = root / "build_output"
        stages = [b / "next_levels" / "rank_0", b / "next_levels" / "rank_1"] if l3 else [b]
        for s in stages:
            (s / "ptoas").mkdir(parents=True)
            (s / "kernels" / "aiv").mkdir(parents=True)
            (s / "orchestration").mkdir(parents=True)
            (s / "report").mkdir(parents=True)
            (s / "dfx_outputs").mkdir(parents=True)
            (s / "ptoas" / "u0.pto").write_text(SAMPLE_PTO, encoding="utf-8")
            (s / "ptoas" / "u0.cpp").write_text("AICORE void foo_kernel() { /* orig */ }\n", encoding="utf-8")
            (s / "kernels" / "aiv" / "foo_kernel.cpp").write_text(SAMPLE_KERNEL_CPP, encoding="utf-8")
            (s / "kernels" / "aiv" / "foo_kernel.o").write_bytes(b"\x7fELF_FAKE_OBJ")
            (s / "kernels" / "aiv" / "foo_kernel.elf").write_bytes(b"\x7fELF_FAKE_ELF")
            (s / "orchestration" / "orch.cpp").write_text("// orch\n", encoding="utf-8")
            (s / "orchestration" / "orch.so").write_bytes(b"\x7fELF_FAKE_SO")
            (s / "report" / "perf_hints.log").write_text("hint\n", encoding="utf-8")
            (s / "dfx_outputs" / "swimlane.json").write_text("{}\n", encoding="utf-8")
            (s / "kernel_config.py").write_text("RUNTIME_CONFIG = {}\n", encoding="utf-8")
            (s / "compiled_meta.json").write_text("{}\n", encoding="utf-8")
        if l3:
            (b / "orchestration").mkdir(parents=True)
            (b / "orchestration" / "host_orch.py").write_text("# host orch\n", encoding="utf-8")
            (b / "distributed_meta.json").write_text("{}\n", encoding="utf-8")
        return b

    def test_mirror_readable_ir_filters_binaries_and_supports_l2_and_l3(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b_l2 = self._make_build_tree(root / "l2", l3=False)
            dst_l2 = root / "latest_ir_l2"
            copied = ir_override.mirror_readable_ir(b_l2, dst_l2)
            self.assertIn("ptoas/u0.pto", copied)
            self.assertIn("kernels/aiv/foo_kernel.cpp", copied)
            self.assertIn("compiled_meta.json", copied)
            self.assertIn("report/perf_hints.log", copied)
            self.assertFalse((dst_l2 / "kernels/aiv/foo_kernel.o").exists())
            self.assertFalse((dst_l2 / "kernels/aiv/foo_kernel.elf").exists())
            self.assertFalse((dst_l2 / "orchestration/orch.so").exists())
            self.assertFalse((dst_l2 / "dfx_outputs/swimlane.json").exists())

            b_l3 = self._make_build_tree(root / "l3", l3=True)
            dst_l3 = root / "latest_ir_l3"
            copied_l3 = ir_override.mirror_readable_ir(b_l3, dst_l3)
            self.assertIn("distributed_meta.json", copied_l3)
            self.assertIn("orchestration/host_orch.py", copied_l3)
            self.assertIn("next_levels/rank_0/kernels/aiv/foo_kernel.cpp", copied_l3)
            self.assertIn("next_levels/rank_1/ptoas/u0.pto", copied_l3)
            self.assertFalse((dst_l3 / "next_levels/rank_0/kernels/aiv/foo_kernel.o").exists())

    def test_hand_edited_cpp_preserved_even_when_mtime_clobbered_by_snapshot_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_dir = self._make_build_tree(root, l3=False)
            ws = root / "ws"
            (ws / "candidate").mkdir(parents=True)
            ir_override.lock_ir(build_dir, ws)

            # Hand-edit the kernel .cpp without changing .pto.
            art_cpp = ws / "candidate/ir_override/artifact/kernels/aiv/foo_kernel.cpp"
            art_cpp.write_text(
                SAMPLE_KERNEL_CPP.replace("ORIGINAL_PTOAS_BODY", "HAND_EDITED_INTRINSIC_BODY"),
                encoding="utf-8",
            )

            # Simulate snapshot copy that makes u0.pto NEWER than u0.cpp!
            snap_ws = root / "snapshot_000001"
            shutil.copytree(ws, snap_ws)
            snap_pto = snap_ws / "candidate/ir_override/artifact/ptoas/u0.pto"
            snap_pto_cpp = snap_ws / "candidate/ir_override/artifact/ptoas/u0.cpp"
            os.utime(snap_pto_cpp, (1_700_000_000, 1_700_000_000))
            os.utime(snap_pto, (1_800_000_000, 1_800_000_000))  # .pto newer than .cpp!

            replay_dir = root / "replay"
            with mock.patch.object(ir_override.subprocess, "run") as mock_run:
                report = ir_override.prepare_artifact_replay(snap_ws, replay_dir)
                mock_run.assert_not_called()

            self.assertEqual(report["regenerated_pto"], [])
            self.assertIn("ptoas/u0.pto", report["preserved_pto"])
            replayed_cpp = (replay_dir / "kernels/aiv/foo_kernel.cpp").read_text(encoding="utf-8")
            self.assertIn("HAND_EDITED_INTRINSIC_BODY", replayed_cpp)

    def test_edited_pto_triggers_ptoas_with_custom_flags_and_splices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_dir = self._make_build_tree(root, l3=False)
            ws = root / "ws"
            (ws / "candidate").mkdir(parents=True)
            ir_override.lock_ir(build_dir, ws)

            # Edit .pto content (changes SHA-256).
            art_pto = ws / "candidate/ir_override/artifact/ptoas/u0.pto"
            art_pto.write_text(SAMPLE_PTO + "\n// edited pto\n", encoding="utf-8")

            seen_cmds = []

            def fake_ptoas(cmd, **kwargs):
                seen_cmds.append(cmd)
                out_idx = cmd.index("-o") + 1
                Path(cmd[out_idx]).write_text("AICORE void foo_kernel() { /* NEW_PTOAS_BODY */ }\n", encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            replay_dir = root / "replay"
            with (
                mock.patch("pypto.backend._ptoas_locate.find_ptoas_binary", return_value="/fake/ptoas"),
                mock.patch.object(ir_override.subprocess, "run", side_effect=fake_ptoas),
            ):
                report = ir_override.prepare_artifact_replay(
                    ws,
                    replay_dir,
                    ptoas_flags=["--enable-graph-sync-solver", "--plan-memory-impl=modern"],
                )

            self.assertEqual(len(seen_cmds), 1)
            self.assertNotIn("--enable-insert-sync", seen_cmds[0])
            self.assertIn("--enable-graph-sync-solver", seen_cmds[0])
            self.assertIn("--plan-memory-impl=modern", seen_cmds[0])
            self.assertEqual(report["regenerated_pto"], ["ptoas/u0.pto"])
            self.assertEqual(report["spliced_cpps"], ["kernels/aiv/foo_kernel.cpp"])
            spliced = (replay_dir / "kernels/aiv/foo_kernel.cpp").read_text(encoding="utf-8")
            self.assertIn("NEW_PTOAS_BODY", spliced)

    def test_surgical_patch_mode_overlays_cpp(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            compiled_dir = self._make_build_tree(root, l3=False)
            ws = root / "ws"
            patch_file = ws / "candidate/ir_override/files/kernels/aiv/foo_kernel.cpp"
            patch_file.parent.mkdir(parents=True)
            patch_file.write_text("// SURGICAL_PATCHED_CPP\n", encoding="utf-8")

            patched = ir_override.apply_surgical_patches(ws, compiled_dir)
            self.assertEqual(patched, ["kernels/aiv/foo_kernel.cpp"])
            self.assertEqual(
                (compiled_dir / "kernels/aiv/foo_kernel.cpp").read_text(encoding="utf-8"),
                "// SURGICAL_PATCHED_CPP\n",
            )
            self.assertFalse((compiled_dir / "kernels/aiv/foo_kernel.o").exists())


if __name__ == "__main__":
    unittest.main()
