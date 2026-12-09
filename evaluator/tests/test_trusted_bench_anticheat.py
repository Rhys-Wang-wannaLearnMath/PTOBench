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

            # Verify dynamic-dim host_orch pattern: `DYN = tensors["hidden_states__ssa_v0"].shape[1]`
            # and `[r, 0:DYN, 0:64]` preserves both `hidden_states` (.shape read) and `logits`.
            (orch_dir / "host_orch.py").write_text(
                """
def host_orch(orch, _args, config, *, tensors, callables, sub_ids, _keep, world_size, _domain_provider=None):
    DYN = tensors["hidden_states__ssa_v0"].shape[1]
    for r__idx_v0 in range(0, world_size, 1):
        tensors["t1"] = tensors["hidden_states__ssa_v0"][r__idx_v0, 0:DYN, 0:64]
        tensors["t2"] = tensors["weight__ssa_v0"][r__idx_v0, 0:DYN, 0:64]
        tensors["t4"] = tensors["logits__ssa_v0"][r__idx_v0, 0:DYN, 0:128]
host_orch._pypto_distributed_entry = True
""",
                encoding="utf-8",
            )
            names3 = tb._rank_sliced_param_names(_Compiled(), specs, world_size=2)
            # DYN == 16 matches hidden_states.shape[1]==16 and logits.shape[1]==16,
            # but NOT weight.shape[1]==64 (partial slice still rejected!).
            self.assertEqual(names3, {"hidden_states", "logits"})

    def test_l2_reset_out_preserved_warmup_wiped_and_mutating_in_restored(self):
        # Covers three real benchmark edge cases:
        # 1) pl.Out tensor listed in reset_input_names (compressor_ratio4_branches) must be restored, not 0x5A-poisoned.
        # 2) Sparse zero-initialized pl.Out tensor (moe_dispatch_combine recv_expert_count) must be wiped to 0x00 on
        #    WARMUP rounds too, not only measured rounds.
        # 3) On mutating L2 cases (before_launch != None), an `in` tensor mutated in-place on device (decode_csa_flash)
        #    must be restored from host tensors before each launch.
        specs = [
            _make_spec("in_state", (4,), torch.int32, "in"),
            _make_spec("reset_out", (4,), torch.int32, "out"),
            _make_spec("sparse_cnt", (4,), torch.int32, "out"),
        ]
        orig_in = torch.tensor([5, 6, 7, 8], dtype=torch.int32)
        orig_reset_out = torch.tensor([100, 200, 300, 400], dtype=torch.int32)
        tensors = {
            "in_state": orig_in.clone(),
            "reset_out": orig_reset_out.clone(),
            "sparse_cnt": torch.tensor([9, 9, 9, 9], dtype=torch.int32),
        }

        def before_launch():
            tensors["reset_out"].copy_(orig_reset_out)

        class _FakeCompiled:
            runtime_name = "tensormap_and_ringbuffer"
            runtime_config = {}

            @staticmethod
            def run_handle(in_dt, reset_out_dt, cnt_dt, config=None):
                # Must see restored in_state, restored reset_out (never 0x5A), and 0x00-wiped sparse_cnt even in warmup!
                assert torch.equal(in_dt.buf, orig_in), f"in_state not restored: {in_dt.buf}"
                assert torch.equal(reset_out_dt.buf, orig_reset_out), f"reset_out poisoned: {reset_out_dt.buf}"
                assert torch.equal(cnt_dt.buf, torch.zeros(4, dtype=torch.int32)), f"sparse_cnt not wiped: {cnt_dt.buf}"
                in_dt.buf.add_(99)  # Simulate undocumented in-place mutation of `in` tensor
                reset_out_dt.buf.add_(1)
                cnt_dt.buf.add_(2)

        audit_calls = []

        def audit_validate(t_specs, audit_tensors, scalar_eff, round_idx):
            audit_calls.append(round_idx)
            assert torch.equal(audit_tensors["reset_out"], orig_reset_out + 1)
            assert torch.equal(audit_tensors["sparse_cnt"], torch.full((4,), 2, dtype=torch.int32))

        with (
            mock.patch("pypto.runtime.ChipWorker", _FakeChipWorker),
            mock.patch.object(tb._BRIDGE, "begin_round"),
            mock.patch.object(tb._BRIDGE, "end_round"),
            mock.patch.object(tb._BRIDGE, "device_memset", return_value=False),
            mock.patch.object(tb._BRIDGE, "device_sync"),
        ):
            tb._run_l2_prestaged(
                _FakeCompiled(), specs, tensors, {}, cfg=None,
                rounds=3, warmup=2, before_launch=before_launch,
                reset_input_names={"reset_out"},
                output_canary_bytes={"reset_out": 0x5A, "sparse_cnt": 0x00},
                audit_round=0, audit_validate=audit_validate,
            )
        self.assertEqual(audit_calls, [0, 2])

    def test_l3_prestaged_enables_reset_persistent_windows(self):
        # L3 benchmark rounds are independent single-step runs; persistent comm windows (e.g. moe_ep_ep2/4
        # AtomicAdd/WaitGe signals) must be reset between rounds.
        specs = [_make_spec("x", (2, 4), torch.float32, "in"), _make_spec("y", (2, 4), torch.float32, "out")]
        tensors = {"x": torch.ones((2, 4)), "y": torch.zeros((2, 4))}
        seen_prepare_kwargs = {}

        class _FakeRT:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def register(self, compiled):
                return lambda *args, config=None: None

        class _FakeCompiled:
            output_dir = None

            def prepare(self, cfg, **kwargs):
                seen_prepare_kwargs.update(kwargs)
                return _FakeRT()

        with (
            mock.patch.object(tb._BRIDGE, "begin_round"),
            mock.patch.object(tb._BRIDGE, "end_round"),
        ):
            tb._run_l3_prestaged(
                _FakeCompiled(), specs, tensors, {}, cfg=None,
                rounds=2, warmup=1, reset_persistent_windows=False,
            )
        self.assertTrue(seen_prepare_kwargs.get("persistent"))
        self.assertTrue(seen_prepare_kwargs.get("reset_persistent_windows"))

    def test_l3_resident_prestages_stackable_non_resident_io(self):
        # Non-resident rank-sliced tensors in resident L3 cases (e.g. deepseek_v4_flash_dspark.prefill_layer_*)
        # must also be pre-staged in HBM so no PCIe H2D/D2H occurs inside [ROUND_BEGIN, ROUND_END].
        w_spec = _make_spec("w", (2, 4), torch.float32, "in")
        w_spec.resident = "stacked"
        x_spec = _make_spec("x", (2, 4), torch.float32, "in")
        st_spec = _make_spec("st", (2, 4), torch.float32, "inout")
        y_spec = _make_spec("y", (2, 4), torch.float32, "out")
        specs = [w_spec, x_spec, st_spec, y_spec]
        tensors = {
            "w": torch.full((2, 4), 2.0),
            "x": torch.full((2, 4), 3.0),
            "st": torch.full((2, 4), 1.0),
            "y": torch.zeros((2, 4)),
        }

        class _FakeShard:
            def __init__(self, buf: torch.Tensor):
                self.buf = buf
                self.data_ptr = buf.data_ptr()
                self.nbytes = buf.numel() * buf.element_size()

        class _FakeStacked:
            def __init__(self, t: torch.Tensor):
                self.tensor = t.detach().clone().contiguous()
                self.shards = [_FakeShard(self.tensor[r]) for r in range(t.shape[0])]
                self.worker_ids = list(range(t.shape[0]))

        allocated_names = []
        call_arg_types = []

        class _FakeRT:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def alloc_stacked_tensor(self, t):
                return _FakeStacked(t)

            def copy_to(self, dst_ptr, src_ptr, nbytes, *, worker_id=0):
                import ctypes
                ctypes.memmove(dst_ptr, src_ptr, nbytes)

            def copy_stacked_from(self, h, dst):
                dst.copy_(h.tensor)

            def free_stacked_tensor(self, h):
                pass

            def __call__(self, *args, config=None):
                call_arg_types.append([type(a) for a in args])
                w_h, x_h, st_h, y_h = args
                st_h.tensor.add_(1.0)
                y_h.tensor.copy_(w_h.tensor + x_h.tensor + st_h.tensor)

        class _FakeCfg:
            class distributed_config:
                device_ids = [0, 1]

        class _FakeCompiled:
            output_dir = None

            def prepare(self, cfg, **kwargs):
                return _FakeRT()

        orig_st = tensors["st"].clone()

        def before_launch():
            tensors["st"].copy_(orig_st)

        audit_calls = []

        def audit_validate(t_specs, audit_tensors, scalar_eff, round_idx):
            audit_calls.append(round_idx)
            assert torch.equal(audit_tensors["st"], torch.full((2, 4), 2.0))
            assert torch.equal(audit_tensors["y"], torch.full((2, 4), 7.0))

        import golden.runner as gr

        with (
            mock.patch.object(tb, "_rank_sliced_param_names", return_value={"w", "x", "st", "y"}),
            mock.patch.object(gr, "_l3_pure_out_names", return_value={"y"}),
            mock.patch.object(gr, "_resident_loop_sizes", return_value=(3, 1)),
            mock.patch.object(gr, "_alloc_empty_stacked_tensor", side_effect=lambda rt, s: _FakeStacked(torch.zeros(s.shape, dtype=s.dtype))),
            mock.patch.object(tb._BRIDGE, "begin_round"),
            mock.patch.object(tb._BRIDGE, "end_round"),
        ):
            tb._run_l3_resident_trusted(
                _FakeCompiled(), specs, tensors, {}, _FakeCfg(),
                golden_outputs=None, rtol=0.0, atol=0.0, compare_fn={},
                benchmark_enabled=True, before_launch=before_launch,
                audit_round=0, audit_validate=audit_validate,
            )
        # All 4 tensors (resident `w` + non-resident stackable `x`, `st`, `y`) must be passed as _FakeStacked!
        self.assertTrue(call_arg_types)
        self.assertTrue(all(all(t is _FakeStacked for t in row) for row in call_arg_types))
        self.assertEqual(audit_calls, [0, 2])

    def test_install_runner_hooks_captures_launch_reset_snapshot_names(self):
        # Case-local reset_input_names (e.g. prefill_cp_csa_cp2_pro SCRATCH_INPUTS) passed to golden.runner
        # must be forwarded into _run_l3_prestaged alongside initial_state names.
        import golden.runner as gr

        captured_reset = {}

        def fake_l3_prestaged(*args, reset_input_names=None, **kwargs):
            captured_reset["names"] = set(reset_input_names or ())
            return tb.TrustedBenchStats(warmup=1, rounds=1, effective_us=[1.0], device_us=[1.0], pre_staged=True)

        x_spec = _make_spec("scratch_buf", (2,), torch.float32, "in")
        tensors = {"scratch_buf": torch.zeros((2,))}
        with (
            mock.patch.dict("os.environ", {"PYPTO_BENCH_RESET_INPUTS": "each_launch"}),
            mock.patch.object(tb, "bootstrap", return_value=True),
            mock.patch.object(tb, "_run_l3_prestaged", side_effect=fake_l3_prestaged),
            tb.install_runner_hooks(reset_input_names={"kv_cache"}),
        ):
            snap = gr._launch_reset_snapshot([x_spec], tensors, reset_input_names=("scratch_buf",))
            self.assertIn("scratch_buf", snap)
            gr._run_benchmark_l3(None, [x_spec], tensors, {}, None, 1, 1)
        self.assertEqual(captured_reset.get("names"), {"kv_cache", "scratch_buf"})

    def test_l2_all_out_initial_state_snapshotted_allocated_and_restored(self):
        # Regression: L2 cases whose case.json initial_state tensors are all compiler-stamped `out`
        # (e.g. deepseek_v4.indexer_compressor_pro) have zero `inout` params, so golden.runner's
        # _launch_reset_snapshot returned None -> before_launch=None and alloc_tensor(init=None).
        import golden.runner as gr

        specs = [
            _make_spec("kv", (4,), torch.float32, "out"),
            _make_spec("kv_state", (4,), torch.float32, "out"),
        ]
        tensors = {
            "kv": torch.zeros(4, dtype=torch.float32),
            "kv_state": torch.zeros(4, dtype=torch.float32),
        }

        class _FakeCompiled:
            runtime_name = "tensormap_and_ringbuffer"
            runtime_config = {}

            @staticmethod
            def run_handle(kv_dt, state_dt, config=None):
                assert torch.equal(state_dt.buf, torch.zeros(4, dtype=torch.float32)), f"state dirty: {state_dt.buf}"
                state_dt.buf.add_(7.0)
                kv_dt.buf.copy_(state_dt.buf)

        audit_calls = []

        def audit_validate(t_specs, audit_tensors, scalar_eff, round_idx):
            audit_calls.append(round_idx)
            assert torch.equal(audit_tensors["kv"], torch.full((4,), 7.0))
            assert torch.equal(audit_tensors["kv_state"], torch.full((4,), 7.0))

        with (
            mock.patch.dict("os.environ", {"PYPTO_BENCH_RESET_INPUTS": "each_launch"}),
            mock.patch.object(tb, "bootstrap", return_value=True),
            mock.patch("pypto.runtime.ChipWorker", _FakeChipWorker),
            mock.patch.object(tb._BRIDGE, "begin_round"),
            mock.patch.object(tb._BRIDGE, "end_round"),
            mock.patch.object(tb._BRIDGE, "device_memset", return_value=False),
            mock.patch.object(tb._BRIDGE, "device_sync"),
            tb.install_runner_hooks(
                reset_input_names=["kv_state"],
                output_canary_bytes={"kv": 0x5A, "kv_state": 0x00},
                audit_round=0,
                audit_validate=audit_validate,
            ),
        ):
            snap = gr._launch_reset_snapshot(specs, tensors)
            self.assertIsNotNone(snap)
            self.assertIn("kv_state", snap)
            # Simulate Pass 1 mutating host tensors in place before Pass 2 benchmark loop.
            tensors["kv_state"].fill_(99.0)
            gr._restore_launch_snapshot(tensors, snap)
            self.assertTrue(torch.equal(tensors["kv_state"], torch.zeros(4, dtype=torch.float32)))
            gr._run_benchmark(
                _FakeCompiled(), specs, tensors, {}, cfg=None,
                rounds=3, warmup=2,
                before_launch=lambda: gr._restore_launch_snapshot(tensors, snap),
            )
        self.assertEqual(audit_calls, [0, 2])

    def test_l3_replicated_readonly_inputs_prestaged_per_rank_and_cleaned_up(self):
        # Regression: L3 CP2/CP4/CP8 cases pass hundreds of MB of shared read-only weights
        # (without a leading world_size dim) directly to `make_tensor_arg(orch._worker, tensors["w__ssa_v0"])`.
        # `_run_l3_prestaged` must pre-stage them once per rank outside the timing loop and restore globals/free in finally.
        import tempfile, types
        from pathlib import Path

        specs = [
            _make_spec("x_hc", (2, 4), torch.float32, "in"),
            _make_spec("wq_b", (4, 4), torch.float32, "in"),
            _make_spec("x_out", (2, 4), torch.float32, "out"),
        ]
        tensors = {
            "x_hc": torch.arange(8, dtype=torch.float32).reshape(2, 4),
            "wq_b": torch.ones((4, 4), dtype=torch.float32) * 3.0,
            "x_out": torch.zeros((2, 4), dtype=torch.float32),
        }

        host_orch_src = """
def make_tensor_arg(worker, arg):
    return ("wire", arg)

def _submit_chip(orch, cid, ta, config, worker):
    orch.submits.append((worker, list(ta)))

def cp_entry(orch, _args, config, *, tensors, callables, sub_ids, _keep, world_size, _domain_provider=None):
    for rank__idx_v0 in range(0, world_size, 1):
        tensors["t0"] = tensors["x_hc__ssa_v0"][rank__idx_v0, 0:4]
        tensors["t1"] = tensors["x_out__ssa_v0"][rank__idx_v0, 0:4]
        ta = [
            make_tensor_arg(orch._worker, tensors["t0"]),
            make_tensor_arg(orch._worker, tensors["wq_b__ssa_v0"]),
            make_tensor_arg(orch._worker, tensors["t1"]),
        ]
        _submit_chip(orch, 0, ta, config, rank__idx_v0)

cp_entry._pypto_distributed_entry = True
"""
        with tempfile.TemporaryDirectory() as tmp:
            orch_dir = Path(tmp) / "orchestration"
            orch_dir.mkdir(parents=True)
            (orch_dir / "host_orch.py").write_text(host_orch_src, encoding="utf-8")

            mod_ns = {}
            exec(host_orch_src, mod_ns)
            entry_fn = mod_ns["cp_entry"]
            orig_make = mod_ns["make_tensor_arg"]
            orig_submit = mod_ns["_submit_chip"]

            alloc_calls = []
            free_calls = []
            submitted = []

            class _FakeOrch:
                _worker = object()
                submits = submitted

            class _FakeDistWorker:
                def __init__(self, compiled):
                    self._states = {compiled: {"entry_fn": entry_fn}}

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

                def alloc_tensor(self, shape, dtype, *, init=None, worker_id=0):
                    dt = _FakeDeviceTensor(init.detach().clone().contiguous())
                    dt.worker_id = worker_id
                    alloc_calls.append((worker_id, tuple(shape)))
                    return dt

                def free_tensor(self, dt, *, worker_id=0):
                    free_calls.append((worker_id, dt.worker_id))

                def register(self, compiled):
                    def _run(*ordered, config=None):
                        tmap = {
                            "x_hc__ssa_v0": ordered[0],
                            "wq_b__ssa_v0": ordered[1],
                            "x_out__ssa_v0": ordered[2],
                        }
                        entry_fn(_FakeOrch(), None, config, tensors=tmap, callables={}, sub_ids={}, _keep=[], world_size=2)
                    return _run

            class _FakeCompiled:
                output_dir = tmp

                def prepare(self, cfg, *, persistent=True, reset_persistent_windows=True):
                    return _FakeDistWorker(self)

            compiled = _FakeCompiled()
            cfg = types.SimpleNamespace(distributed_config=types.SimpleNamespace(device_ids=[0, 1]))
            rep_names = tb._replicated_input_param_names(compiled, specs, 2, {"x_hc", "x_out"})
            self.assertEqual(rep_names, {"wq_b"})

            with (
                mock.patch.object(tb._BRIDGE, "begin_round"),
                mock.patch.object(tb._BRIDGE, "end_round"),
            ):
                stats = tb._run_l3_prestaged(compiled, specs, tensors, {}, cfg, rounds=2, warmup=1)

            self.assertTrue(stats.pre_staged)
            # Allocated once per rank (2 ranks), NOT per round (3 rounds).
            self.assertEqual(alloc_calls, [(0, (4, 4)), (1, (4, 4))])
            self.assertEqual(free_calls, [(0, 0), (1, 1)])
            # Globals restored cleanly after exit.
            self.assertIs(entry_fn.__globals__["make_tensor_arg"], orig_make)
            self.assertIs(entry_fn.__globals__["_submit_chip"], orig_submit)
            # Every rank received its own rank-matched pre-staged DeviceTensor for wq_b.
            self.assertEqual(len(submitted), 6)  # 3 rounds * 2 ranks
            for worker_id, ta in submitted:
                wire_tag, w_arg = ta[1]
                self.assertEqual(wire_tag, "wire")
                self.assertIsInstance(w_arg, _FakeDeviceTensor)
                self.assertEqual(w_arg.worker_id, worker_id)


if __name__ == "__main__":
    unittest.main()
