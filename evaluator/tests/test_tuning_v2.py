"""Unit tests for Schema v2 full-stack tuning validation and projection."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import common
import tuning


class TuningV2ValidationTests(unittest.TestCase):
    def test_v1_defaults_and_flat_keys_preserved(self):
        case = common.case_paths("deepseek_v4.moe_combine_pro")[2]
        base = tuning.defaults(case)
        self.assertEqual(tuning.validate({}, case), base)
        self.assertEqual(base["memory_planner"], "PYPTO")
        self.assertIs(base["analyze_auto_scopes_for_deps"], False)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "candidate").mkdir()
            (root / "candidate" / "tuning.json").write_text(
                json.dumps({"memory_planner": "DSA_RP", "analyze_auto_scopes_for_deps": True}),
                encoding="utf-8",
            )
            loaded = common.read_tuning(root, case)
            self.assertEqual(loaded["memory_planner"], "DSA_RP")
            self.assertTrue(loaded["analyze_auto_scopes_for_deps"])

    def test_grouped_four_layer_v2_validates_and_projects_l2_and_l3(self):
        payload = {
            "schema_version": 2,
            "pypto": {
                "memory_planner": "PTOAS",
                "analyze_auto_scopes_for_deps": True,
                "enable_pypto_l0c_double_buffer": True,
                "strategy": "Default",
                "runtime": "host_build_graph",
                "verification_level": "NONE",
                "emit_source_loc": False,
                "disabled_passes": ["skew_cross_core_pipeline"],
                "pass_options": {"max_unroll": 4, "aggressive": True},
            },
            "ptoas_flags": ["--enable-graph-sync-solver", "--plan-memory-impl=modern", "--enable-vexpdif-fusion"],
            "ccec_flags": ["-O3", "-mllvm", "-cce-aicore-misched=3", "--cce-mask-opt"],
            "ccec_aic_flags": ["-mllvm", "-cce-aicore-ra-opt"],
            "ccec_aiv_flags": ["-mllvm", "-cce-aicore-vec-misched=2"],
            "orch_cxx_flags": ["-O3", "-funroll-loops"],
            "simpler": {
                "ring_task_window": 32768,
                "ring_heap": 4 * 1024 * 1024 * 1024,
                "ring_dep_pool": [16384, 16384, 16384, 16384],
                "aicpu_thread_num": 4,
                "num_sub_workers": 2,
                "reset_persistent_windows": False,
                "runtime_env": {
                    "PTO2_RING_SMP": 1,
                    "SIMPLER_OP_EXECUTE_TIMEOUT_US": 60_000_000,
                    "SIMPLER_STREAM_SYNC_TIMEOUT_MS": 60_000,
                },
            },
            "ir_override": {"enabled": True, "mode": "artifact", "force_ptoas": False},
        }

        # L2 Case projection
        l2_case = common.case_paths("deepseek_v4.moe_combine_pro")[2]
        updates, rt_l2 = common.environment(l2_case, None, tuning=payload)
        self.assertEqual(rt_l2.aicpu_thread_num, 4)
        self.assertEqual(rt_l2.ring_task_window, 32768)
        self.assertEqual(rt_l2.ring_heap, 4 * 1024 * 1024 * 1024)
        self.assertEqual(rt_l2.ring_dep_pool, [16384, 16384, 16384, 16384])
        self.assertEqual(updates["PTO2_RING_SMP"], "1")
        self.assertEqual(updates["SIMPLER_STREAM_SYNC_TIMEOUT_MS"], "60000")
        fs = rt_l2._ptobench_fullstack_tuning
        self.assertEqual(fs["ptoas_flags"], payload["ptoas_flags"])
        self.assertEqual(fs["ccec_flags"], payload["ccec_flags"])
        self.assertEqual(fs["pypto"]["runtime"], "host_build_graph")
        self.assertEqual(fs["ir_override"]["enabled"], True)

        # L3 Distributed Case projection (aicpu_thread_num + num_sub_workers + runtime)
        l3_case = common.case_paths("deepseek_v4.lm_head_tp2_pro")[2]
        _, rt_l3 = common.environment(l3_case, None, tuning=payload)
        self.assertIsNotNone(rt_l3.distributed_config)
        self.assertEqual(rt_l3.distributed_config.aicpu_thread_num, 4)
        self.assertEqual(rt_l3.distributed_config.num_sub_workers, 2)
        self.assertEqual(rt_l3.distributed_config.runtime, "host_build_graph")
        self.assertEqual(rt_l3._ptobench_tuning_record["resolved_run_config"]["distributed_aicpu_thread_num"], 4)

    def test_ptoas_sync_flag_conflict_resolution(self):
        base = ["--enable-insert-sync", "--pto-level=level3", "--arch=a2"]
        # Alternative sync solver drops default --enable-insert-sync automatically.
        resolved = tuning.resolve_ptoas_flags(base, ["--enable-graph-sync-solver", "--plan-memory-impl=modern"])
        self.assertNotIn("--enable-insert-sync", resolved)
        self.assertIn("--enable-graph-sync-solver", resolved)
        self.assertIn("--pto-level=level3", resolved)

        # Sentinel --no-enable-insert-sync strips default and omits itself.
        resolved2 = tuning.resolve_ptoas_flags(base, ["--no-enable-insert-sync", "--enable-vexpdif-fusion"])
        self.assertNotIn("--enable-insert-sync", resolved2)
        self.assertNotIn("--no-enable-insert-sync", resolved2)
        self.assertIn("--enable-vexpdif-fusion", resolved2)

        # Explicit --pto-level override replaces base level without duplication.
        resolved3 = tuning.resolve_ptoas_flags(base, ["--pto-level=level2"])
        self.assertEqual(resolved3.count("--pto-level=level2"), 1)
        self.assertNotIn("--pto-level=level3", resolved3)

    def test_unsafe_compiler_flags_and_bounds_rejected(self):
        bad_payloads = [
            {"ccec_flags": ["-o", "/tmp/evil"]},
            {"ccec_flags": ["-o/tmp/evil"]},
            {"ccec_flags": ["-I/etc"]},
            {"ccec_flags": ["-isystem/tmp"]},
            {"ccec_flags": ["-include", "/etc/passwd"]},
            {"ccec_flags": ["-fplugin=/tmp/p.so"]},
            {"ccec_flags": ["-Xclang", "-load"]},
            {"ccec_flags": ["-Wl,-rpath,/tmp"]},
            {"ccec_flags": ["-L/tmp"]},
            {"ccec_flags": ["--crash-diagnostics-dir=/tmp"]},
            {"ccec_flags": ["-O3; rm -rf /"]},
            {"ccec_flags": ["@response_file"]},
            {"ccec_flags": ["-mllvm"]},  # dangling -mllvm
            {"ccec_flags": ["-mllvm", "-stats-file=/tmp/x"]},
            {"ptoas_flags": ["--pto-seam-ir-file=/tmp/x"]},
            {"ptoas_flags": ["--dot-cfg"]},
            {"ptoas_flags": ["-mllvm", "-cce-aicore-misched=3"]},  # -mllvm not allowed in ptoas
            {"orch_cxx_flags": ["-fplugin=foo"]},
            {"ring_heap": 17_179_869_184 + 1},  # > 16 GiB
            {"ring_heap": 1024},  # < 64 KiB
            {"ring_task_window": True},  # bool not int
            {"aicpu_thread_num": 1},  # 0 or 2..16 only
            {"aicpu_thread_num": 32},
            {"num_sub_workers": 99},
            {"runtime_env": {"LD_PRELOAD": "/tmp/evil.so"}},
            {"runtime_env": {"SIMPLER_STREAM_SYNC_TIMEOUT_MS": 999_999}},
            {"enable_pmu": True},
            {"pypto": {"enable_chip_swimlane": 1}},
            {"memory_planner": "PYPTO", "pypto": {"memory_planner": "PTOAS"}},  # duplicate
            {"pass_options": None},
            {"ir_override": {"enabled": True, "mode": "exec"}},
        ]
        for bad in bad_payloads:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    tuning.validate(bad)


if __name__ == "__main__":
    unittest.main()
