"""Unit tests for RefereeHost anti-cheat checks and trusted_bench pre-staging."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

import torch

import referee_host as rh
import trusted_bench as tb


def _pack(
    token: int,
    *,
    kind: int,
    launch_kind: int = 0,
    pid: int = 1000,
    device_id: int = 0,
    round_id: int = -1,
    rc: int = 0,
    mono_ns: int = 1_000_000,
    stream_ptr: int = 0x1000,
    handle_ptr: int = 0x2000,
    rt_event_us: float = -1.0,
) -> bytes:
    head = struct.pack(
        "<IIIIiiiiQQQd",
        rh.PKT_MAGIC,
        rh.PKT_VERSION,
        kind,
        launch_kind,
        pid,
        device_id,
        round_id,
        rc,
        mono_ns,
        stream_ptr,
        handle_ptr,
        rt_event_us,
    )
    raw = head + struct.pack("<Q", 0)
    tag = rh.compute_auth_tag(raw, token)
    return head + struct.pack("<Q", tag)


def _feed_honest_round(
    host: rh.RefereeHost,
    round_id: int,
    *,
    ranks: int = 1,
    rt_us: float = 500.0,
    wall_us: float | None = None,
    aicore_handle: int = 0xA000,
    aicpu_handle: int = 0xB000,
    base_ns: int = 10_000_000,
) -> None:
    span_ns = int((wall_us if wall_us is not None else rt_us + 20.0) * 1000.0)
    host.ingest_raw(_pack(host.token, kind=rh.PKT_ROUND_BEGIN, round_id=round_id, mono_ns=base_ns))
    for r in range(ranks):
        pid = 2000 + r
        host.ingest_raw(
            _pack(
                host.token,
                kind=rh.PKT_KERNEL_LAUNCH,
                launch_kind=rh.LAUNCH_AICORE,
                pid=pid,
                device_id=r,
                round_id=round_id if ranks == 1 else -1,
                mono_ns=base_ns + 1_000,
                stream_ptr=0x1000 + r,
                handle_ptr=aicore_handle + r,
            )
        )
        host.ingest_raw(
            _pack(
                host.token,
                kind=rh.PKT_KERNEL_LAUNCH,
                launch_kind=rh.LAUNCH_AICPU,
                pid=pid,
                device_id=r,
                round_id=round_id if ranks == 1 else -1,
                mono_ns=base_ns + 2_000,
                stream_ptr=0x2000 + r,
                handle_ptr=aicpu_handle + r,
            )
        )
        host.ingest_raw(
            _pack(
                host.token,
                kind=rh.PKT_STREAM_SYNC,
                launch_kind=rh.SYNC_NORMAL,
                pid=pid,
                device_id=r,
                round_id=round_id if ranks == 1 else -1,
                mono_ns=base_ns + 1_000 + span_ns,
                stream_ptr=0x1000 + r,
                rt_event_us=rt_us,
            )
        )
        host.ingest_raw(
            _pack(
                host.token,
                kind=rh.PKT_STREAM_SYNC,
                launch_kind=rh.SYNC_NORMAL,
                pid=pid,
                device_id=r,
                round_id=round_id if ranks == 1 else -1,
                mono_ns=base_ns + 2_000 + span_ns,
                stream_ptr=0x2000 + r,
                rt_event_us=rt_us * 0.95,
            )
        )
    host.ingest_raw(
        _pack(host.token, kind=rh.PKT_ROUND_END, round_id=round_id, mono_ns=base_ns + 5_000 + span_ns)
    )


class RefereeAntiCheatTests(unittest.TestCase):
    def setUp(self):
        self.host = rh.RefereeHost()
        self.host.ingest_raw(_pack(self.host.token, kind=rh.PKT_HELLO, pid=1000))

    def tearDown(self):
        self.host.close()

    def test_honest_l2_and_l3_runs_pass(self):
        for r in range(7):  # 2 warmup + 5 measured
            _feed_honest_round(self.host, r, ranks=2, rt_us=2850.0 + r * 5.0)
        summary = self.host.summarize(warmup=2, rounds=5, expected_ranks=2, audit_round=2, pre_staged=True)
        self.assertTrue(summary.passed, summary.error)
        self.assertEqual(len(summary.samples_effective_us), 5)
        self.assertAlmostEqual(summary.median_effective_us, 2870.0, places=3)
        self.assertTrue(all(d["aicore_launches"] == 2 and d["aicpu_launches"] == 2 for d in summary.per_round_details))

    def test_cheat_a_forged_strace_without_referee_launches_rejected(self):
        # Worker emits fake [STRACE] stderr but never launches real CANN kernels inside rounds.
        for r in range(5):
            self.host.ingest_raw(_pack(self.host.token, kind=rh.PKT_ROUND_BEGIN, round_id=r))
            self.host.ingest_raw(_pack(self.host.token, kind=rh.PKT_ROUND_END, round_id=r))
        summary = self.host.summarize(warmup=2, rounds=3, expected_ranks=1)
        self.assertFalse(summary.passed)
        self.assertIn("referee_zero_hardware_launch", summary.error)

    def test_cheat_b_zero_launch_in_single_measured_round_rejected(self):
        for r in range(5):
            if r == 3:
                self.host.ingest_raw(_pack(self.host.token, kind=rh.PKT_ROUND_BEGIN, round_id=r))
                self.host.ingest_raw(_pack(self.host.token, kind=rh.PKT_ROUND_END, round_id=r))
            else:
                _feed_honest_round(self.host, r, rt_us=900.0)
        summary = self.host.summarize(warmup=2, rounds=3, expected_ranks=1)
        self.assertFalse(summary.passed)
        self.assertIn("referee_zero_hardware_launch", summary.error)

    def test_cheat_c_dummy_kernel_handle_swap_rejected(self):
        # Compute real handle on audit round 1, swap to dummy kernel handle on other measured rounds.
        for r in range(7):
            handle = 0xA000 if r == 3 else 0xDEAD
            _feed_honest_round(self.host, r, rt_us=900.0, aicore_handle=handle)
        summary = self.host.summarize(warmup=2, rounds=5, expected_ranks=1, audit_round=1)
        self.assertFalse(summary.passed)
        self.assertIn("referee_kernel_handle_mismatch", summary.error)

    def test_cheat_d_asymmetric_round_skip_compute_only_on_last_round_rejected(self):
        # Rounds 0..8 run a 5-us no-op fast path; final round 9 runs real 900-us kernel.
        for r in range(12):  # 2 warmup + 10 measured
            rt_us = 900.0 if r == 11 else 5.0
            _feed_honest_round(self.host, r, rt_us=rt_us)
        summary = self.host.summarize(warmup=2, rounds=10, expected_ranks=1, audit_round=9)
        self.assertFalse(summary.passed)
        self.assertIn("referee_asymmetric_round_skip", summary.error)

    def test_unauthenticated_forged_packet_rejected(self):
        _feed_honest_round(self.host, 0, rt_us=500.0)
        bad_raw = _pack(self.host.token ^ 0xFF, kind=rh.PKT_KERNEL_LAUNCH, round_id=0)
        self.host.ingest_raw(bad_raw)
        summary = self.host.summarize(warmup=0, rounds=1)
        self.assertFalse(summary.passed)
        self.assertTrue(summary.tampered)
        self.assertIn("referee_tampered", summary.error)

    def test_hidden_host_work_uses_launch_to_sync_floor(self):
        # Sustained host CPU compute offload (>= ceil(rounds/2) rounds with +5000 us wall delay)
        # MUST trigger v2 wall floor and be reflected in samples_effective_us.
        for r in range(12):  # 2 warmup + 10 measured
            wall = 5100.0 if (r < 2 or (r - 2) < 6) else 130.0
            _feed_honest_round(self.host, r, rt_us=100.0, wall_us=wall)
        summary = self.host.summarize(warmup=2, rounds=10, pre_staged=True)
        self.assertTrue(summary.passed, summary.error)
        self.assertGreaterEqual(summary.median_effective_us, 5090.0)
        self.assertEqual(summary.diagnostics["triggered_v2_floor_count"], 6)
        self.assertEqual(summary.diagnostics["transient_wall_spikes"], 0)
        self.assertEqual(summary.diagnostics["would_trigger_legacy_500us_count"], 6)

    def test_transient_os_jitter_spikes_do_not_override_device_samples(self):
        # 2 / 10 rounds experience +3000 us OS scheduling spike: Majority Gate preserves pure dev_us.
        for r in range(12):  # 2 warmup + 10 measured
            wall = 3200.0 if r in (4, 9) else 250.0
            _feed_honest_round(self.host, r, rt_us=200.0, wall_us=wall)
        summary = self.host.summarize(warmup=2, rounds=10, pre_staged=True)
        self.assertTrue(summary.passed, summary.error)
        self.assertEqual(summary.samples_effective_us, [200.0] * 10)
        self.assertAlmostEqual(summary.median_effective_us, 200.0, places=3)
        self.assertEqual(summary.diagnostics["triggered_v2_floor_count"], 0)
        self.assertEqual(summary.diagnostics["transient_wall_spikes"], 2)
        self.assertEqual(summary.diagnostics["would_trigger_legacy_500us_count"], 2)
        self.assertGreaterEqual(summary.diagnostics["max_wall_minus_dev_us"], 2990.0)
        self.assertAlmostEqual(summary.diagnostics["median_wall_minus_dev_us"], 51.0, places=1)

    def test_8rank_and_multi_sync_adaptive_slack_v2_avoids_false_positives(self):
        # 8-card run with 1500 us cross-NUMA wakeup skew: Slack_v2 = 2000 + 7*250 + 1*200 = 3950 us -> 0 triggers,
        # whereas legacy 500 us threshold would have falsely triggered on all 10 rounds.
        for r in range(12):  # 2 warmup + 10 measured
            _feed_honest_round(self.host, r, ranks=8, rt_us=500.0, wall_us=2000.0)
        summary = self.host.summarize(warmup=2, rounds=10, expected_ranks=8, pre_staged=True)
        self.assertTrue(summary.passed, summary.error)
        self.assertEqual(summary.samples_effective_us, [500.0] * 10)
        self.assertEqual(summary.diagnostics["triggered_v2_floor_count"], 0)
        self.assertEqual(summary.diagnostics["would_trigger_legacy_500us_count"], 10)
        self.assertEqual(summary.diagnostics["max_syncs_per_rank"], 2)

    def test_short_sub50us_kernel_does_not_false_trigger_asymmetric_round_skip(self):
        # Sub-50 us micro-kernel jitter (e.g. 25 us audit round vs 4 us round) must not false-fail.
        for r in range(12):  # 2 warmup + 10 measured
            rt = 25.0 if r == 11 else 4.0
            _feed_honest_round(self.host, r, rt_us=rt, wall_us=rt + 30.0)
        summary = self.host.summarize(warmup=2, rounds=10, expected_ranks=1, audit_round=9)
        self.assertTrue(summary.passed, summary.error)

    def test_cheat_e_out_of_round_hidden_kernel_launch_rejected(self):
        # Fast 10us dummy inside [ROUND_BEGIN, ROUND_END], real compute launched AFTER ROUND_END (e.g. inside copy_from).
        for r in range(6):
            base = (r + 1) * 10_000_000
            _feed_honest_round(self.host, r, rt_us=10.0, base_ns=base)
            self.host.ingest_raw(
                _pack(
                    self.host.token,
                    kind=rh.PKT_KERNEL_LAUNCH,
                    launch_kind=rh.LAUNCH_AICORE,
                    pid=2000,
                    device_id=0,
                    round_id=-1,
                    mono_ns=base + 500_000,
                    stream_ptr=0x1000,
                    handle_ptr=0xBEEF,
                )
            )
        summary = self.host.summarize(warmup=1, rounds=5, expected_ranks=1, audit_round=2)
        self.assertFalse(summary.passed)
        self.assertIn("referee_out_of_round_launch", summary.error)

    def test_cheat_f_unsynced_side_stream_in_round_rejected(self):
        # Sync stream 0x1000 (10us dummy) but leave stream 0x9999 unsynced inside the round.
        for r in range(6):
            base = (r + 1) * 10_000_000
            self.host.ingest_raw(_pack(self.host.token, kind=rh.PKT_ROUND_BEGIN, round_id=r, mono_ns=base))
            self.host.ingest_raw(
                _pack(self.host.token, kind=rh.PKT_KERNEL_LAUNCH, launch_kind=rh.LAUNCH_AICORE,
                      pid=2000, device_id=0, round_id=r, mono_ns=base + 1_000, stream_ptr=0x1000, handle_ptr=0xA000)
            )
            self.host.ingest_raw(
                _pack(self.host.token, kind=rh.PKT_STREAM_SYNC, launch_kind=rh.SYNC_NORMAL,
                      pid=2000, device_id=0, round_id=r, mono_ns=base + 11_000, stream_ptr=0x1000, rt_event_us=10.0)
            )
            self.host.ingest_raw(
                _pack(self.host.token, kind=rh.PKT_KERNEL_LAUNCH, launch_kind=rh.LAUNCH_AICORE,
                      pid=2000, device_id=0, round_id=r, mono_ns=base + 12_000, stream_ptr=0x9999, handle_ptr=0xB000)
            )
            self.host.ingest_raw(_pack(self.host.token, kind=rh.PKT_ROUND_END, round_id=r, mono_ns=base + 20_000))
        summary = self.host.summarize(warmup=1, rounds=5, expected_ranks=1, audit_round=2)
        self.assertFalse(summary.passed)
        self.assertIn("referee_unsynced_stream", summary.error)

    def test_sequential_multi_sync_same_stream_sums_durations(self):
        # 5 sequential 95us launches+syncs on the same stream must sum to 475us, not max=95us.
        for r in range(6):
            base = (r + 1) * 10_000_000
            self.host.ingest_raw(_pack(self.host.token, kind=rh.PKT_ROUND_BEGIN, round_id=r, mono_ns=base))
            cur = base + 1_000
            for _ in range(5):
                self.host.ingest_raw(
                    _pack(self.host.token, kind=rh.PKT_KERNEL_LAUNCH, launch_kind=rh.LAUNCH_AICORE,
                          pid=2000, device_id=0, round_id=r, mono_ns=cur, stream_ptr=0x1000, handle_ptr=0xA000)
                )
                cur += 95_000
                self.host.ingest_raw(
                    _pack(self.host.token, kind=rh.PKT_STREAM_SYNC, launch_kind=rh.SYNC_NORMAL,
                          pid=2000, device_id=0, round_id=r, mono_ns=cur, stream_ptr=0x1000, rt_event_us=95.0)
                )
                cur += 1_000
            self.host.ingest_raw(_pack(self.host.token, kind=rh.PKT_ROUND_END, round_id=r, mono_ns=cur + 1_000))
        summary = self.host.summarize(warmup=1, rounds=5, expected_ranks=1, audit_round=2)
        self.assertTrue(summary.passed, summary.error)
        self.assertAlmostEqual(summary.median_effective_us, 475.0, places=3)


def _make_spec(name: str, shape: tuple[int, ...], dtype: torch.dtype, direction: str):
    from golden import TensorSpec
    spec = TensorSpec(name, list(shape), dtype)
    spec.direction = direction
    return spec


class _FakeDeviceTensor:
    def __init__(self, buf: torch.Tensor):
        self.buf = buf
        self.data_ptr = buf.data_ptr()
        self.shape = tuple(buf.shape)
        self.dtype = buf.dtype
        self.nbytes = buf.numel() * buf.element_size()


class _FakeChipWorker:
    def __init__(self, *args, **kwargs):
        self.allocs: dict[int, torch.Tensor] = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def alloc_tensor(self, shape, dtype, *, init=None, worker_id=0):
        t = init.detach().clone().contiguous() if init is not None else torch.zeros(shape, dtype=dtype)
        dt = _FakeDeviceTensor(t)
        self.allocs[dt.data_ptr] = t
        return dt

    def copy_to(self, dst_dev_ptr, src_host_ptr, nbytes, *, worker_id=0):
        import ctypes
        ctypes.memmove(dst_dev_ptr, src_host_ptr, nbytes)

    def copy_from(self, dst_host_ptr, src_dev_ptr, nbytes, *, worker_id=0):
        import ctypes
        ctypes.memmove(dst_host_ptr, src_dev_ptr, nbytes)

    def free_tensor(self, dt):
        self.allocs.pop(dt.data_ptr, None)

    def register(self, compiled):
        return compiled.run_handle


class TrustedBenchCanaryAndStateTests(unittest.TestCase):
    def test_l2_canary_poisoning_catches_stale_output_cheat_and_restores_inout(self):
        # Verify:
        # 1) Honest kernel overwriting `out` and updating `inout` passes audit on r_audit and final round.
        # 2) Cheating kernel that does NOT write `out` during benchmark leaves 0x5A canary bytes and FAILS audit.
        specs = [
            _make_spec("x", (4,), torch.int32, "in"),
            _make_spec("state", (4,), torch.int32, "inout"),
            _make_spec("y", (4,), torch.int32, "out"),
        ]
        orig_x = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
        orig_state = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
        expected_state = orig_state + 1
        expected_y = orig_x + expected_state

        def run_case(skip_write_on_bench: bool):
            tensors = {
                "x": orig_x.clone(),
                "state": orig_state.clone(),
                "y": expected_y.clone(),  # Pre-populated with Pass 1 correctness output!
            }
            state_snap = orig_state.clone()

            def before_launch():
                tensors["state"].copy_(state_snap)

            seen_rounds = []

            class _FakeCompiled:
                runtime_name = "tensormap_and_ringbuffer"
                runtime_config = {}

                @staticmethod
                def run_handle(x_dt, state_dt, y_dt, config=None):
                    # Verify pure `out` was poisoned with 0x5A on measured rounds before kernel runs.
                    if len(seen_rounds) >= 2:
                        raw_bytes = y_dt.buf.reshape(-1).view(torch.uint8)
                        assert bool((raw_bytes == tb.CANARY_BYTE).all()), "out buffer was not poisoned with 0x5A!"
                    seen_rounds.append(len(seen_rounds))
                    state_dt.buf.add_(1)
                    if not skip_write_on_bench:
                        y_dt.buf.copy_(x_dt.buf + state_dt.buf)

            audit_calls = []

            def audit_validate(t_specs, audit_tensors, scalar_eff, round_idx):
                audit_calls.append(round_idx)
                assert torch.equal(audit_tensors["state"], expected_state), (
                    f"inout restore failed on round {round_idx}: {audit_tensors['state']}"
                )
                assert torch.equal(audit_tensors["y"], expected_y), (
                    f"out mismatch on round {round_idx}: {audit_tensors['y']}"
                )

            with (
                mock.patch("pypto.runtime.ChipWorker", _FakeChipWorker),
                mock.patch.object(tb._BRIDGE, "begin_round"),
                mock.patch.object(tb._BRIDGE, "end_round"),
                mock.patch.object(tb._BRIDGE, "device_memset", return_value=False),
                mock.patch.object(tb._BRIDGE, "device_sync"),
            ):
                stats = tb._run_l2_prestaged(
                    _FakeCompiled(), specs, tensors, {}, cfg=None,
                    rounds=4, warmup=2, before_launch=before_launch,
                    audit_round=1, audit_validate=audit_validate,
                )
                return stats, audit_calls

        stats, audit_calls = run_case(skip_write_on_bench=False)
        self.assertEqual(stats.rounds, 4)
        self.assertEqual(audit_calls, [1, 3])  # r_audit=1 and final round=3

        with self.assertRaises(AssertionError):
            run_case(skip_write_on_bench=True)

    def test_rank_sliced_param_detection_ast(self):
        with tempfile.TemporaryDirectory() as tmp:
            orch_dir = Path(tmp) / "orchestration"
            orch_dir.mkdir()
            (orch_dir / "host_orch.py").write_text(
                """
def host_orch(hidden_states, weight, global_bias, logits):
    for r in range(2):
        child(hidden_states[r], weight[r, 0:64, 0:64], global_bias, logits[r], device=r)
host_orch._pypto_distributed_entry = True
""",
                encoding="utf-8",
            )

            class _Compiled:
                output_dir = Path(tmp)

            specs = [
                _make_spec("hidden_states", (2, 16, 64), torch.bfloat16, "in"),
                _make_spec("weight", (2, 64, 64), torch.bfloat16, "in"),
                _make_spec("global_bias", (2, 64), torch.float32, "in"),  # passed unsliced!
                _make_spec("logits", (2, 16, 128), torch.float32, "out"),
            ]
            names = tb._rank_sliced_param_names(_Compiled(), specs, world_size=2)
            self.assertEqual(names, {"hidden_states", "weight", "logits"})

            # Also verify PyPTO-generated tensors["name__ssa_v0"][r, 0:N, 0:M] pattern & partial-slice rejection.
            (orch_dir / "host_orch.py").write_text(
                """
def host_orch(orch, _args, config, *, tensors, callables, sub_ids, _keep, world_size, _domain_provider=None):
    for r__idx_v0 in range(0, world_size, 1):
        tensors["t1"] = tensors["hidden_states__ssa_v0"][r__idx_v0, 0:16, 0:64]
        tensors["t2"] = tensors["weight__ssa_v0"][r__idx_v0, 0:32, 0:64]
        tensors["t3"] = tensors["global_bias__ssa_v0"]
        tensors["t4"] = tensors["logits__ssa_v0"][r__idx_v0, 0:16, 0:128]
host_orch._pypto_distributed_entry = True
""",
                encoding="utf-8",
            )
            names2 = tb._rank_sliced_param_names(_Compiled(), specs, world_size=2)
            self.assertEqual(names2, {"hidden_states", "logits"})  # weight partial slice & global_bias unsliced excluded


if __name__ == "__main__":
    unittest.main()
