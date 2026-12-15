import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "evaluator"))
sys.path.insert(0, str(REPO / "formal_data"))

import common
import isolation
import pi_shell_wrapper
import sandbox_supervisor
import session
import session_actions
from modes._shared import config as shared_config
from modes._shared import provider as shared_provider
import append_parallel_ledger
import idle_reverify_ledger


class DeviceOverrideTests(unittest.TestCase):
    def _case(self, cid):
        suite, name = cid.split(".", 1)
        return common.read_json(REPO / "cases" / suite / name / "case.json")

    def test_single_npu_override_including_default_device6(self):
        c1 = self._case("deepseek_v4_flash_mtp.sample_pro")
        c10 = self._case("deepseek_v4_flash_dspark.prefill_csa_pro")
        with patch.dict(os.environ, {"PTOBENCH_DEVICE_IDS": "5"}):
            self.assertEqual(common._environment_profile(c1)["device"], 5)
            self.assertEqual(common._environment_profile(c10)["device"], 5)

    def test_two_npu_override(self):
        c8 = self._case("deepseek_v4.lm_head_tp2_pro")
        with patch.dict(os.environ, {"PTOBENCH_DEVICE_IDS": "4,6"}):
            prof = common._environment_profile(c8)
            self.assertEqual(prof["device"], 4)
            self.assertEqual(prof["runtime"]["device_ids"], [4, 6])

    def test_fail_closed_on_arity_mismatch_or_duplicates(self):
        c1 = self._case("deepseek_v4_flash_mtp.sample_pro")
        c8 = self._case("deepseek_v4.lm_head_tp2_pro")
        with patch.dict(os.environ, {"PTOBENCH_DEVICE_IDS": "1,3"}):
            with self.assertRaises(ValueError):
                common._environment_profile(c1)
        with patch.dict(os.environ, {"PTOBENCH_DEVICE_IDS": "1"}):
            with self.assertRaises(ValueError):
                common._environment_profile(c8)
        with patch.dict(os.environ, {"PTOBENCH_DEVICE_IDS": "1,1"}):
            with self.assertRaises(ValueError):
                common._environment_profile(c8)

    def test_execution_lock_and_marker_shard_by_device_ids(self):
        env_no_dev = {k: v for k, v in os.environ.items() if k != "PTOBENCH_DEVICE_IDS"}
        with patch.dict(os.environ, env_no_dev, clear=True):
            self.assertEqual(session.execution_scope_suffix(), "")
            self.assertEqual(session_actions._marker_path().name, "active_action.json")
        with patch.dict(os.environ, {"PTOBENCH_DEVICE_IDS": "3,1"}):
            self.assertEqual(session.execution_scope_suffix(), ".dev_1_3")
            self.assertEqual(session_actions._marker_path().name, "active_action.dev_1_3.json")
        with patch.dict(os.environ, {"PTOBENCH_DEVICE_IDS": "4,5,6,7"}):
            self.assertEqual(session.execution_scope_suffix(), ".dev_4_5_6_7")
            self.assertEqual(session_actions._marker_path().name, "active_action.dev_4_5_6_7.json")


class IsolationEnvTests(unittest.TestCase):
    def test_host_overrides_stripped_and_build_caps_preserved(self):
        env = {
            **os.environ,
            "PTOBENCH_DEVICE_IDS": "1",
            "PTOBENCH_LLM_MODEL": "MiniMax-M4",
            "PTOBENCH_LLM_BASE_URL": "https://cf.api.fan/v1",
            "CMAKE_BUILD_PARALLEL_LEVEL": "16",
            "MAKEFLAGS": "-j16",
            "OMP_NUM_THREADS": "8",
        }
        cleaned = isolation.clean_environment(env)
        self.assertNotIn("PTOBENCH_DEVICE_IDS", cleaned)
        self.assertNotIn("PTOBENCH_LLM_MODEL", cleaned)
        self.assertNotIn("PTOBENCH_LLM_BASE_URL", cleaned)
        self.assertEqual(cleaned["CMAKE_BUILD_PARALLEL_LEVEL"], "16")
        self.assertEqual(cleaned["MAKEFLAGS"], "-j16")
        self.assertEqual(cleaned["OMP_NUM_THREADS"], "8")

        agent_env = isolation.agent_environment(env)
        self.assertNotIn("PTOBENCH_DEVICE_IDS", agent_env)
        self.assertEqual(agent_env["CMAKE_BUILD_PARALLEL_LEVEL"], "16")
        self.assertEqual(agent_env["MAKEFLAGS"], "-j16")
        self.assertEqual(agent_env["OMP_NUM_THREADS"], "8")

        # Host-side CLI broker MUST forward PTOBENCH_DEVICE_IDS while clean/agent envs keep it stripped
        cli_env = sandbox_supervisor._build_cli_environment(env, Path("/tmp/sess"), "/usr/bin/bwrap")
        self.assertEqual(cli_env["PTOBENCH_DEVICE_IDS"], "1")
        self.assertEqual(cli_env["CMAKE_BUILD_PARALLEL_LEVEL"], "16")

        # Pi shell wrapper MUST preserve build/thread caps
        for key in ("CMAKE_BUILD_PARALLEL_LEVEL", "MAKEFLAGS", "OMP_NUM_THREADS"):
            self.assertIn(key, pi_shell_wrapper.ALLOWED_NAMES)


class ProviderOverrideAllModesTests(unittest.TestCase):
    def test_all_implemented_modes_honor_env_overrides(self):
        mode_dirs = sorted(
            p for p in (REPO / "modes").iterdir()
            if p.is_dir() and (p / ".env").is_file() and (p / "mode.yaml").is_file()
        )
        self.assertGreaterEqual(len(mode_dirs), 10)
        overrides = {
            "PTOBENCH_LLM_BASE_URL": "https://cf.api.fan/v1",
            "PTOBENCH_LLM_MODEL": "gpt-6.3-astra",
            "PTOBENCH_LLM_REASONING": "high",
        }
        base_profile = shared_config.load_profile("pi", "default")
        with patch.dict(os.environ, overrides):
            for mdir in mode_dirs:
                cfg = shared_provider.configure(base_profile, mdir)
                self.assertEqual(cfg["mode_provider"]["base_url"], "https://cf.api.fan/v1", mdir.name)
                self.assertEqual(cfg["mode_provider"]["model"]["id"], "gpt-6.3-astra", mdir.name)
                self.assertEqual(cfg["reasoning"], "high", mdir.name)


class LedgerAndIdleReverifyTests(unittest.TestCase):
    def test_append_and_idle_reverify_clears_device_ids_and_writes_fields(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs = root / "runs"
            snaps = root / "snapshots"
            opt_id = "opt_test"
            cid = "deepseek_v4_flash_mtp.sample_pro"
            sid = "20261214T000000Z_abc"
            rdir = runs / opt_id / cid / sid
            sdir = snaps / opt_id / cid / sid / "snapshot_000005"
            (rdir / "final").mkdir(parents=True)
            (sdir / "source" / "candidate").mkdir(parents=True)
            # Copy actual case candidate so workspace.copy_candidate_tree succeeds
            src_cand = REPO / "cases/deepseek_v4_flash_mtp/sample_pro/public/candidate"
            for f in src_cand.rglob("*"):
                if f.is_file():
                    dst = sdir / "source" / "candidate" / f.relative_to(src_cand)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(f.read_bytes())
            (rdir / "final/selection.json").write_text(json.dumps({"event_seq": 5}))
            (rdir / "final_result.json").write_text(json.dumps({
                "status": "completed",
                "final_verified_latency_us": 600.0,
                "final_verified_speedup": 3.45,
            }))

            ledger = root / "parallel_runs_for_idle_reverify.jsonl"
            append_parallel_ledger.append_entry(
                ledger_path=ledger,
                experiment="E1",
                mode="basic",
                model="MiniMax-M4",
                case_id=cid,
                device_count=1,
                worker_id="W0",
                physical_npus=[1],
                concurrency_level=4,
                runs_root=runs,
                snapshots_root=snaps,
                opt_id=opt_id,
                run_dir=rdir,
            )

            seen_envs = []

            def fake_eval(argv, env, result_path):
                seen_envs.append(dict(env))
                result_path.write_text(json.dumps({
                    "schema_version": 1,
                    "official_score": True,
                    "verdict": "PASS",
                    "runs": [{
                        "fixture_id": "fixture_000",
                        "passed": True,
                        "median_effective_us": 580.0,
                        "speedup": 3.5772,
                    }],
                }))
                return 0

            with patch.dict(os.environ, {"PTOBENCH_DEVICE_IDS": "5"}):
                done, failed = idle_reverify_ledger.process_ledger(
                    ledger_path=ledger,
                    out_dir=root / "reverify_out",
                    sealed_root=Path("/data2/ziruiwang/ptobench/sealed_assets_opt"),
                    python_bin=sys.executable,
                    skip_idle_check=True,
                    eval_runner=fake_eval,
                )

            self.assertEqual((done, failed), (1, 0))
            self.assertEqual(len(seen_envs), 1)
            self.assertNotIn("PTOBENCH_DEVICE_IDS", seen_envs[0])
            rec = json.loads(ledger.read_text().splitlines()[0])
            self.assertEqual(rec["idle_reverify_status"], "completed")
            self.assertEqual(rec["idle_reverify_ms"], 0.58)
            self.assertEqual(rec["idle_reverify_speedup"], 3.5772)
            self.assertEqual(rec["idle_reverify_correctness"], "passed")
            self.assertTrue(rec["idle_reverify_integrity_passed"])
            self.assertTrue(Path(rec["idle_reverify_result_path"]).is_file())

            # Idempotent deduplication: re-appending same run_dir must not create a second line
            append_parallel_ledger.append_entry(
                ledger_path=ledger,
                experiment="E1",
                mode="basic",
                model="MiniMax-M4",
                case_id=cid,
                device_count=1,
                worker_id="W0",
                physical_npus=[1],
                concurrency_level=4,
                runs_root=runs,
                snapshots_root=snaps,
                opt_id=opt_id,
                run_dir=rdir,
            )
            self.assertEqual(len(ledger.read_text().splitlines()), 1)

    def test_parse_evaluate_result_uses_geomean_for_multi_fixture_latency(self):
        with tempfile.TemporaryDirectory() as td:
            res = Path(td) / "result.json"
            res.write_text(json.dumps({
                "schema_version": 1,
                "official_score": True,
                "verdict": "PASS",
                "runs": [
                    {"fixture_id": "f0", "passed": True, "median_effective_us": 100.0, "speedup": 2.0},
                    {"fixture_id": "f1", "passed": True, "median_effective_us": 400.0, "speedup": 8.0},
                ],
            }))
            parsed = idle_reverify_ledger.parse_evaluate_result(res, 0)
            # Geometric mean of 100us and 400us is 200us = 0.2ms (NOT arithmetic mean 0.25ms)
            self.assertEqual(parsed["ms"], 0.2)
            self.assertEqual(parsed["speedup"], 4.0)

    def test_append_ledger_uses_selected_event_seq_not_attempt_id_and_skips_failed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs, snaps = root / "runs", root / "snapshots"
            rdir = runs / "opt" / "suite.case" / "run1"
            rdir.mkdir(parents=True)
            (snaps / "opt" / "suite.case" / "run1" / "snapshot_000003").mkdir(parents=True)
            (snaps / "opt" / "suite.case" / "run1" / "snapshot_000005").mkdir(parents=True)
            (rdir / "final_result.json").write_text(json.dumps({
                "status": "completed",
                "best_observed_attempt_id": 3,
                "selected_event_seq": 5,
            }))
            self.assertTrue(
                append_parallel_ledger._find_best_snapshot_dir(rdir, snaps, "opt", "suite.case").endswith("snapshot_000005")
            )
            # Failed run with no selection must return None, not snaps[-1]
            (rdir / "final_result.json").write_text(json.dumps({"status": "failed", "selected_snapshot": None}))
            self.assertIsNone(append_parallel_ledger._find_best_snapshot_dir(rdir, snaps, "opt", "suite.case"))


if __name__ == "__main__":
    unittest.main()
