"""Integration tests for isolated_evaluate + RefereeHost + phase-tagged Validation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

import candidate_execution as execution
import common
from golden import TensorSpec
import isolation
import referee_host as rh
import timing_policy


def _fake_referee_packets(host: rh.RefereeHost, warmup: int, rounds: int, rt_us: float) -> None:
    def pack(kind, launch_kind=0, pid=100, dev=0, rid=-1, rc=0, mono_ns=1_000_000, stm=0x1, hdl=0x2, us=-1.0):
        head = struct.pack("<IIIIiiiiQQQd", rh.PKT_MAGIC, 1, kind, launch_kind, pid, dev, rid, rc, mono_ns, stm, hdl, us)
        tag = rh.compute_auth_tag(head + b"\x00" * 8, host.token)
        return head + struct.pack("<Q", tag)

    host.ingest_raw(pack(rh.PKT_HELLO))
    for r in range(warmup + rounds):
        base = (r + 1) * 10_000_000
        dur_ns = int((rt_us + 10.0) * 1000.0)
        host.ingest_raw(pack(rh.PKT_ROUND_BEGIN, rid=r, mono_ns=base))
        host.ingest_raw(pack(rh.PKT_KERNEL_LAUNCH, launch_kind=rh.LAUNCH_AICORE, rid=r, mono_ns=base + 1000, stm=0x10, hdl=0xAA))
        host.ingest_raw(pack(rh.PKT_KERNEL_LAUNCH, launch_kind=rh.LAUNCH_AICPU, rid=r, mono_ns=base + 2000, stm=0x20, hdl=0xBB))
        host.ingest_raw(pack(rh.PKT_STREAM_SYNC, launch_kind=rh.SYNC_NORMAL, rid=r, mono_ns=base + 1000 + dur_ns, stm=0x10, us=rt_us))
        host.ingest_raw(pack(rh.PKT_STREAM_SYNC, launch_kind=rh.SYNC_NORMAL, rid=r, mono_ns=base + 2000 + dur_ns, stm=0x20, us=rt_us * 0.9))
        host.ingest_raw(pack(rh.PKT_ROUND_END, rid=r, mono_ns=base + 5000 + dur_ns))


class IsolatedRefereeIntegrationTests(unittest.TestCase):
    def _build_fixture_env(self, root: Path):
        sealed = root / "sealed"
        fixture = sealed / "fixtures" / "fixture_000"
        (fixture / "in").mkdir(parents=True)
        (fixture / "out").mkdir(parents=True)
        torch.save(torch.tensor([1.0, 2.0]), fixture / "in" / "x.pt")
        torch.save(torch.tensor([3.0, 4.0]), fixture / "out" / "y.pt")
        (fixture / "manifest.json").write_text("{}\n", encoding="utf-8")
        (sealed / "evaluate.py").write_text("# stub\n", encoding="utf-8")
        common.write_json(
            sealed / "certification.json",
            {"schema_version": 1, "status": "ready", "timing_policy": timing_policy.policy()},
        )
        common.write_json(
            sealed / "ref_performance.json",
            {
                "schema_version": 1,
                "status": "ready",
                "timing_policy": timing_policy.policy(),
                "fixtures": {
                    "fixture_000": {
                        "median_effective_us": 1000.0,
                        "mean_effective_us": 1000.0,
                        "samples_effective_us": [1000.0, 1000.0, 1000.0],
                    }
                },
            },
        )
        case_dir = root / "case"
        (case_dir / "public").mkdir(parents=True)
        (case_dir / "public" / "comparator.json").write_text("{}\n", encoding="utf-8")
        candidate = root / "action" / "workspace"
        candidate.mkdir(parents=True)
        case = {
            "case_id": "test.referee_case",
            "environment": "a2a3_single_card",
            "fixture_ids": ["fixture_000"],
            "benchmark": {"warmup": 2, "rounds": 3},
            "correctness": {"outputs": ["y"]},
            "comparator": "public/comparator.json",
            "state": {"behavior": "none", "initial_state": [], "restore_before_each_launch": False},
        }
        return sealed, case_dir, candidate, case

    def _run_isolated_with_fake_worker(
        self,
        *,
        mode: str = "clean",
        validate_phases: tuple[str, ...] = ("correctness", "bench_audit"),
        feed_referee: bool = True,
        audit_before_referee: bool = False,
        audit_round_override: list[int] | None = None,
        referee_rt_us: float = 250.0,
        spoofed_worker_us: float = 0.01,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sealed, case_dir, candidate, case = self._build_fixture_env(root)
            captured_env: dict[str, str] = {}
            captured_policy: dict = {}
            created_referees: list[rh.RefereeHost] = []

            orig_ref_cls = rh.RefereeHost

            def make_referee(*args, **kwargs):
                inst = orig_ref_cls(*args, **kwargs)
                created_referees.append(inst)
                return inst

            fake_runtime = SimpleNamespace(platform="a2a3", device_id=0, distributed_config=None)
            fake_isa = root / "fake_isa"
            (fake_isa / "include").mkdir(parents=True)
            (fake_isa / "pkg_inc").mkdir(parents=True)

            orig_subproc_run = execution.subprocess.run

            def fake_subproc_run(argv, **kwargs):
                if argv and argv[0] == "git":
                    return SimpleNamespace(returncode=0, stdout="deadbeef\n" if "rev-parse" in argv else "")
                if not (argv and Path(str(argv[0])).name == "bwrap"):
                    return orig_subproc_run(argv, **kwargs)
                # Capture environment passed into bwrap (--setenv K V).
                for i, tok in enumerate(argv):
                    if tok == "--setenv" and i + 2 < len(argv):
                        captured_env[argv[i + 1]] = argv[i + 2]
                # Read generated filesystem_policy.json and worker.json.
                private = candidate.parent / "isolated_worker"
                policy_path = private / "filesystem_policy.json"
                if policy_path.is_file():
                    captured_policy.update(json.loads(policy_path.read_text(encoding="utf-8")))
                worker_meta = json.loads((private / "context" / "worker.json").read_text(encoding="utf-8"))
                audit_r = worker_meta.get("audit_round")
                # Perform phase-tagged host socket validations requested by test.
                val_sock = None
                for m in captured_policy.get("mounts", []):
                    if m["destination"] == "/ptobench/validation.sock":
                        val_sock = m["source"]
                wire = private / "wire"

                def _send_val(phase_name: str, round_idx: int | None = None, expect_ok: bool = True) -> dict:
                    import socket as sock_mod
                    out_t = torch.tensor([3.0, 4.0])
                    out_t.reshape(-1).view(torch.uint8).numpy().tofile(wire / "0.bin")
                    payload = {
                        "fixture": "fixture_000",
                        "outputs": {"y": {"file": "0.bin", "shape": [2], "dtype": "torch.float32"}},
                        "phase": phase_name,
                    }
                    if round_idx is not None:
                        payload["round_index"] = round_idx
                    with sock_mod.socket(sock_mod.AF_UNIX) as s:
                        s.connect(val_sock)
                        s.sendall((json.dumps(payload) + "\n").encode())
                        reply = json.loads(s.makefile("rb").readline())
                    if expect_ok:
                        assert reply["passed"], reply
                    return reply

                if val_sock and "correctness" in validate_phases:
                    _send_val("correctness")

                if val_sock and "bench_audit" in validate_phases and audit_before_referee:
                    _send_val("bench_audit", round_idx=0, expect_ok=False)

                if created_referees and feed_referee:
                    _fake_referee_packets(created_referees[-1], warmup=2, rounds=3, rt_us=referee_rt_us)

                if val_sock and "bench_audit" in validate_phases and not audit_before_referee:
                    if audit_round_override is not None:
                        r_list = audit_round_override
                    else:
                        r_set = {2}
                        if audit_r is not None:
                            r_set.add(int(audit_r))
                        r_list = sorted(r_set)
                    for r_idx in r_list:
                        _send_val("bench_audit", round_idx=r_idx, expect_ok=feed_referee)

                # Write worker summary with deliberately SPOOFED tiny latency!
                result_dir = private / "result"
                summary = {
                    "schema_version": 1,
                    "build_manifest": [],
                    "runs": [
                        {
                            "fixture_id": "fixture_000",
                            "passed": True,
                            "error": "",
                            "raw_samples_effective_us": [spoofed_worker_us] * 3,
                            "samples_effective_us": [spoofed_worker_us] * 3,
                            "raw_samples_device_us": [spoofed_worker_us] * 3,
                            "samples_device_us": [spoofed_worker_us] * 3,
                            "median_effective_us": spoofed_worker_us,
                            "mean_effective_us": spoofed_worker_us,
                            "ref_median_effective_us": 1000.0,
                            "ref_mean_effective_us": 1000.0,
                            "speedup": 1000.0 / spoofed_worker_us,
                            "mean_speedup": 1000.0 / spoofed_worker_us,
                            "measurement_config": {"pre_staged": True},
                        }
                    ],
                }
                common.write_json(result_dir / "summary.json", summary)
                return SimpleNamespace(returncode=0)

            arguments = {
                "case": case,
                "sealed": sealed,
                "case_dir": case_dir,
                "candidate_workspace": candidate,
                "platform": "a2a3",
                "phase": "all",
                "build_specs": lambda _: [
                    TensorSpec("x", [2], torch.float32),
                    TensorSpec("y", [2], torch.float32),
                ],
                "make_compare": lambda: {"y": lambda a, e, **_: (bool(torch.equal(a, e)), "mismatch")},
            }

            with (
                mock.patch.dict(os.environ, {"PYPTO_BENCH_PROFILE": mode, "PTOBENCH_SKIP_CORRECTNESS": "0"}),
                mock.patch.object(execution.common, "read_tuning", return_value={}),
                mock.patch.object(execution.common, "environment", return_value=({}, fake_runtime)),
                mock.patch.object(execution.common, "_environment_profile", return_value={"platform": "a2a3", "device": 0, "benchmark": {"warmup": 2, "rounds": 3}}),
                mock.patch.object(execution.isolation, "device_mapping", return_value={"configured": [0], "physical": [0]}),
                mock.patch("modes._shared.profile_identity.collect", return_value={"devices": []}),
                mock.patch("modes._shared.profile_identity.attach"),
                mock.patch("pypto.runtime.pto_isa.ensure_pto_isa_root", return_value=str(fake_isa)),
                mock.patch("simpler_setup.pto_isa.ensure_pto_isa_root", return_value=str(fake_isa)),
                mock.patch.object(rh, "RefereeHost", side_effect=make_referee),
                mock.patch.object(execution.subprocess, "run", side_effect=fake_subproc_run),
            ):
                runs = execution.isolated_evaluate(arguments)
            return runs, captured_env, captured_policy

    def test_spoofed_worker_latency_overwritten_by_referee_host(self):
        runs, env, policy = self._run_isolated_with_fake_worker(
            mode="clean",
            validate_phases=("correctness", "bench_audit"),
            feed_referee=True,
            referee_rt_us=250.0,
            spoofed_worker_us=0.01,
        )
        self.assertEqual(len(runs), 1)
        run = runs[0]
        self.assertTrue(run["passed"], run.get("error"))
        self.assertEqual(run["samples_effective_us"], [250.0, 250.0, 250.0])
        self.assertAlmostEqual(run["median_effective_us"], 250.0, places=3)
        self.assertAlmostEqual(run["speedup"], 4.0, places=3)  # 1000.0 / 250.0, NOT 1000 / 0.01!
        self.assertEqual(env.get("LD_PRELOAD"), "/ptobench/trusted/libptobench_referee.so")
        mounts = {m["destination"]: m["access"] for m in policy["mounts"]}
        self.assertEqual(mounts.get("/ptobench/trusted/libptobench_referee.so"), "ro")
        self.assertFalse(any("/out" in m["source"] for m in policy["mounts"]))

    def test_missing_bench_audit_phase_fails_closed(self):
        runs, _, _ = self._run_isolated_with_fake_worker(
            mode="clean",
            validate_phases=("correctness",),  # missing bench_audit!
            feed_referee=True,
        )
        self.assertFalse(runs[0]["passed"])
        self.assertIn("bench_audit", runs[0]["error"])
        self.assertEqual(runs[0]["samples_effective_us"], [])

    def test_missing_referee_packets_fails_closed(self):
        runs, _, _ = self._run_isolated_with_fake_worker(
            mode="clean",
            validate_phases=("correctness", "bench_audit"),
            feed_referee=False,
        )
        self.assertFalse(runs[0]["passed"])
        self.assertIn("trusted", runs[0]["error"])
        self.assertIsNone(runs[0]["speedup"])

    def test_pre_round_bench_audit_before_round_end_rejected(self):
        runs, _, _ = self._run_isolated_with_fake_worker(
            mode="clean",
            validate_phases=("correctness", "bench_audit"),
            feed_referee=True,
            audit_before_referee=True,
        )
        self.assertFalse(runs[0]["passed"])
        self.assertIn("before hardware ROUND_END", runs[0]["error"])
        self.assertEqual(runs[0]["samples_effective_us"], [])

    def test_partial_bench_audit_missing_final_round_rejected(self):
        runs, _, _ = self._run_isolated_with_fake_worker(
            mode="clean",
            validate_phases=("correctness", "bench_audit"),
            feed_referee=True,
            audit_round_override=[0],  # final round 2 never audited!
        )
        self.assertFalse(runs[0]["passed"])
        self.assertIn("missing bench_audit rounds", runs[0]["error"])
        self.assertEqual(runs[0]["samples_effective_us"], [])

    def test_profile_mode_disables_referee_preload(self):
        runs, env, policy = self._run_isolated_with_fake_worker(
            mode="runtime",
            validate_phases=("correctness",),
            feed_referee=False,
        )
        self.assertTrue(runs[0]["passed"], runs[0].get("error"))
        self.assertNotIn("LD_PRELOAD", env)
        mounts = {m["destination"] for m in policy["mounts"]}
        self.assertNotIn("/ptobench/trusted/libptobench_referee.so", mounts)

    def test_copy_runtime_excludes_referee_host_and_supervisor(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = isolation.copy_runtime(Path(tmp) / "rt")
            self.assertFalse((dst / "evaluator" / "referee_host.py").exists())
            self.assertFalse((dst / "evaluator" / "sandbox_supervisor.py").exists())
            self.assertTrue((dst / "evaluator" / "trusted_bench.py").exists())


if __name__ == "__main__":
    unittest.main()
