"""Trusted Host SOCK_SEQPACKET referee collector and anti-cheat validator."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import secrets
import socket
import statistics
import struct
import tempfile
import threading
from typing import Any


PACKET_FMT = "<IIIIiiiiQQQdQ"
PACKET_SIZE = struct.calcsize(PACKET_FMT)
assert PACKET_SIZE == 72

PKT_MAGIC = 0x50544F52
PKT_VERSION = 1

PKT_HELLO = 1
PKT_ROUND_BEGIN = 2
PKT_KERNEL_LAUNCH = 3
PKT_STREAM_SYNC = 4
PKT_ROUND_END = 5

LAUNCH_NONE = 0
LAUNCH_AICORE = 1
LAUNCH_AICPU = 2
LAUNCH_HCCL = 3

SYNC_NORMAL = 0
SYNC_FORCED_END_ROUND = 1
SYNC_DEVICE = 2

_MASK64 = (1 << 64) - 1
_WALL_FLOOR_LEGACY_MIN_SLACK_US = 500.0
_WALL_FLOOR_LEGACY_REL_SLACK = 0.25
_WALL_FLOOR_V2_BASE_SLACK_US = 2000.0
_WALL_FLOOR_V2_PER_RANK_US = 250.0
_WALL_FLOOR_V2_REL_SLACK = 0.50
_WALL_FLOOR_V2_PER_SYNC_US = 200.0
_ROUND_SKIP_MIN_AUDIT_US = 50.0
_ROUND_SKIP_RATIO = 0.20


def _mix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def compute_auth_tag(raw_72: bytes, token: int) -> int:
    words = struct.unpack("<8Q", raw_72[:64])
    h = _mix64(token ^ 0xA0761D6478BD642F)
    for idx, word in enumerate(words):
        h = _mix64(h ^ word ^ ((token * (idx + 1)) & _MASK64))
    return _mix64(h ^ token)


def decode_packet(raw: bytes, token: int) -> dict[str, Any]:
    if len(raw) != PACKET_SIZE:
        raise ValueError(f"invalid referee packet length: {len(raw)}")
    (
        magic,
        version,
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
        auth_tag,
    ) = struct.unpack(PACKET_FMT, raw)
    if magic != PKT_MAGIC or version != PKT_VERSION:
        raise ValueError("invalid referee packet header")
    if auth_tag != compute_auth_tag(raw, token):
        raise ValueError("referee packet authentication failed")
    return {
        "kind": kind,
        "launch_kind": launch_kind,
        "pid": pid,
        "device_id": device_id,
        "round_id": round_id,
        "rc": rc,
        "mono_ns": mono_ns,
        "stream_ptr": stream_ptr,
        "handle_ptr": handle_ptr,
        "rt_event_us": rt_event_us,
    }


@dataclass
class RoundTelemetry:
    round_id: int
    begin_pid: int
    begin_mono_ns: int
    end_mono_ns: int | None = None
    end_rc: int | None = None
    forced_syncs: int = 0
    launches: list[dict[str, Any]] = field(default_factory=list)
    syncs: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RefereeSummary:
    passed: bool
    error: str
    samples_effective_us: list[float]
    samples_device_us: list[float]
    launch_to_sync_us: list[float]
    median_effective_us: float | None
    mean_effective_us: float | None
    per_round_details: list[dict[str, Any]]
    hello_pids: list[int]
    tampered: bool = False
    diagnostics: dict[str, Any] = field(default_factory=dict)


class RefereeHost:
    """Trusted host-side SOCK_SEQPACKET server for libptobench_referee.so."""

    def __init__(self, *, token: int | None = None) -> None:
        self.token = (secrets.randbits(63) | 1) if token is None else int(token)
        if self.token <= 0:
            raise ValueError("referee token must be positive")
        self._ipc = tempfile.TemporaryDirectory(prefix="ptobench-referee-")
        self.socket_path = Path(self._ipc.name) / "referee.sock"
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self._server.bind(str(self.socket_path))
        self._server.listen(8)
        self._server.settimeout(0.1)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._active_round_id: int | None = None
        self._benchmark_started: bool = False
        self._out_of_round_launches: list[dict[str, Any]] = []
        self.rounds: dict[int, RoundTelemetry] = {}
        self.hello_pids: list[int] = []
        self.tampered = False
        self.tamper_reason = ""
        self._client_threads: list[threading.Thread] = []
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()

    @property
    def token_hex(self) -> str:
        return f"{self.token:016x}"

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            th = threading.Thread(target=self._serve_client, args=(conn,), daemon=True)
            th.start()
            self._client_threads.append(th)

    def _serve_client(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(0.2)
            while True:
                try:
                    raw = conn.recv(512)
                except socket.timeout:
                    if self._stop.is_set():
                        break
                    continue
                except OSError:
                    break
                if not raw:
                    break
                self.ingest_raw(raw)

    def ingest_raw(self, raw: bytes) -> None:
        try:
            pkt = decode_packet(raw, self.token)
        except ValueError as err:
            with self._lock:
                self.tampered = True
                if not self.tamper_reason:
                    self.tamper_reason = str(err)
            return
        self.ingest_packet(pkt)

    def ingest_packet(self, pkt: dict[str, Any]) -> None:
        kind = pkt["kind"]
        with self._lock:
            if kind == PKT_HELLO:
                self.hello_pids.append(pkt["pid"])
                return
            if kind == PKT_ROUND_BEGIN:
                rid = pkt["round_id"]
                if self._active_round_id is not None or rid in self.rounds:
                    self.tampered = True
                    self.tamper_reason = f"duplicate or overlapping round_begin({rid})"
                    return
                self._active_round_id = rid
                self._benchmark_started = True
                self.rounds[rid] = RoundTelemetry(
                    round_id=rid,
                    begin_pid=pkt["pid"],
                    begin_mono_ns=pkt["mono_ns"],
                )
                return
            if kind == PKT_ROUND_END:
                rid = pkt["round_id"]
                if self._active_round_id != rid or rid not in self.rounds:
                    self.tampered = True
                    self.tamper_reason = f"unexpected round_end({rid})"
                    return
                rec = self.rounds[rid]
                rec.end_mono_ns = pkt["mono_ns"]
                rec.end_rc = pkt["rc"]
                rec.forced_syncs = pkt["launch_kind"]
                self._active_round_id = None
                return
            if self._active_round_id is None:
                # Launches BEFORE the first ROUND_BEGIN belong to Pass 1 correctness.
                # Any kernel launch AFTER benchmark rounds have started and outside
                # [ROUND_BEGIN, ROUND_END] (e.g., hidden inside copy_from) is forbidden.
                if self._benchmark_started and kind == PKT_KERNEL_LAUNCH:
                    self._out_of_round_launches.append(pkt)
                return
            rec = self.rounds[self._active_round_id]
            if kind == PKT_KERNEL_LAUNCH:
                rec.launches.append(pkt)
            elif kind == PKT_STREAM_SYNC:
                rec.syncs.append(pkt)

    def has_round_ended(self, round_id: int) -> bool:
        """Return True iff the given referee round has cleanly recorded ROUND_END."""
        with self._lock:
            rec = self.rounds.get(int(round_id))
            return rec is not None and rec.end_mono_ns is not None and rec.end_rc in (None, 0)

    def close(self) -> None:
        self._stop.set()
        self._accept_thread.join(timeout=5)
        for th in self._client_threads:
            th.join(timeout=5)
        try:
            self._server.close()
        except OSError:
            pass
        self._ipc.cleanup()

    def summarize(
        self,
        *,
        warmup: int,
        rounds: int,
        expected_ranks: int = 1,
        audit_round: int | None = None,
        pre_staged: bool = True,
    ) -> RefereeSummary:
        """Compute authoritative latency samples and enforce all anti-cheat invariants."""
        with self._lock:
            tampered = self.tampered
            tamper_reason = self.tamper_reason
            hello_pids = list(self.hello_pids)
            all_rounds = dict(self.rounds)
            out_of_round_launches = list(self._out_of_round_launches)

        def fail(reason: str) -> RefereeSummary:
            return RefereeSummary(
                passed=False,
                error=reason,
                samples_effective_us=[],
                samples_device_us=[],
                launch_to_sync_us=[],
                median_effective_us=None,
                mean_effective_us=None,
                per_round_details=[],
                hello_pids=hello_pids,
                tampered=tampered,
            )

        if tampered:
            return fail(f"referee_tampered: {tamper_reason}")
        if out_of_round_launches:
            return fail(
                f"referee_out_of_round_launch: {len(out_of_round_launches)} kernel launch(es) "
                "occurred outside [ROUND_BEGIN, ROUND_END] after benchmark start"
            )
        if not hello_pids:
            return fail("referee_no_connection: preload referee never connected")
        if warmup < 0 or rounds <= 0:
            return fail(f"referee_invalid_schedule: warmup={warmup}, rounds={rounds}")

        total_expected = warmup + rounds
        for rid in range(total_expected):
            if rid not in all_rounds:
                return fail(f"referee_missing_round: round {rid} absent (expected 0..{total_expected - 1})")
            rec = all_rounds[rid]
            if rec.end_mono_ns is None:
                return fail(f"referee_unclosed_round: round {rid} never ended")
            if rec.end_rc not in (None, 0):
                return fail(f"referee_round_end_error: round {rid} end_rc={rec.end_rc}")

        def rank_key(pkt: dict[str, Any]) -> tuple[int, int]:
            dev = pkt["device_id"]
            return (dev, pkt["pid"]) if dev >= 0 else (-1, pkt["pid"])

        measured_details: list[dict[str, Any]] = []
        measured_eff: list[float] = []
        measured_dev: list[float] = []
        measured_l2s: list[float] = []
        signatures: dict[int, list[tuple[int, int, int, int]]] = {}
        handle_sigs: dict[int, list[tuple[int, int, int]]] = {}

        for rid in range(total_expected):
            rec = all_rounds[rid]
            if not rec.launches:
                return fail(f"referee_zero_hardware_launch: round {rid} recorded 0 kernel launches")

            by_rank_launches: dict[tuple[int, int], list[dict[str, Any]]] = {}
            for pkt in rec.launches:
                if pkt["rc"] != 0:
                    return fail(f"referee_hardware_launch_error: round {rid} rc={pkt['rc']}")
                by_rank_launches.setdefault(rank_key(pkt), []).append(pkt)

            by_rank_syncs: dict[tuple[int, int], list[dict[str, Any]]] = {}
            for pkt in rec.syncs:
                if pkt["rc"] != 0:
                    return fail(f"referee_hardware_sync_error: round {rid} rc={pkt['rc']}")
                by_rank_syncs.setdefault(rank_key(pkt), []).append(pkt)

            if len(by_rank_launches) < expected_ranks:
                return fail(
                    f"referee_missing_rank_launch: round {rid} active_ranks={len(by_rank_launches)} "
                    f"< expected={expected_ranks}"
                )

            per_rank_event_us: list[float] = []
            per_rank_l2s_us: list[float] = []
            rank_sig: list[tuple[int, int, int, int]] = []
            rank_handles: list[tuple[int, int, int]] = []

            for rk, r_launches in sorted(by_rank_launches.items()):
                aicore_cnt = sum(1 for p in r_launches if p["launch_kind"] == LAUNCH_AICORE)
                aicpu_cnt = sum(1 for p in r_launches if p["launch_kind"] == LAUNCH_AICPU)
                hccl_cnt = sum(1 for p in r_launches if p["launch_kind"] == LAUNCH_HCCL)
                if aicore_cnt == 0 and aicpu_cnt == 0:
                    return fail(f"referee_zero_hardware_launch: round {rid} rank={rk} has 0 AICore/AICPU launches")

                r_syncs = by_rank_syncs.get(rk, [])
                if not r_syncs:
                    return fail(f"referee_missing_sync: round {rid} rank={rk} never synchronized")

                # Every stream launched on this rank MUST synchronize after its last launch in this round.
                last_launch_by_stm: dict[int, int] = {}
                for p in r_launches:
                    stm = int(p["stream_ptr"])
                    ns = int(p["mono_ns"])
                    if ns > last_launch_by_stm.get(stm, -1):
                        last_launch_by_stm[stm] = ns
                last_sync_by_stm: dict[int, int] = {}
                last_dev_sync_ns = -1
                for p in r_syncs:
                    stm = int(p["stream_ptr"])
                    ns = int(p["mono_ns"])
                    if ns > last_sync_by_stm.get(stm, -1):
                        last_sync_by_stm[stm] = ns
                    if p["launch_kind"] == SYNC_DEVICE and ns > last_dev_sync_ns:
                        last_dev_sync_ns = ns
                for stm, last_l_ns in sorted(last_launch_by_stm.items()):
                    if last_sync_by_stm.get(stm, -1) < last_l_ns and last_dev_sync_ns < last_l_ns:
                        return fail(
                            f"referee_unsynced_stream: round {rid} rank={rk} stream={hex(stm)} "
                            "was launched without a subsequent sync inside the round"
                        )

                # Sum serialized rt_event_us segments per stream, then take max across parallel streams.
                per_stream_event_us: dict[int, float] = {}
                for p in r_syncs:
                    ev = p["rt_event_us"]
                    if isinstance(ev, (int, float)) and math.isfinite(ev) and ev > 0.0:
                        stm = int(p["stream_ptr"])
                        per_stream_event_us[stm] = per_stream_event_us.get(stm, 0.0) + float(ev)
                if per_stream_event_us:
                    per_rank_event_us.append(max(per_stream_event_us.values()))

                r_min_launch = min(p["mono_ns"] for p in r_launches)
                r_max_sync = max(p["mono_ns"] for p in r_syncs)
                if r_max_sync >= r_min_launch:
                    per_rank_l2s_us.append((r_max_sync - r_min_launch) / 1000.0)

                rank_sig.append((rk[0], aicore_cnt, aicpu_cnt, hccl_cnt))
                for p in r_launches:
                    rank_handles.append((rk[0], p["launch_kind"], p["handle_ptr"]))

            min_launch_ns = min(p["mono_ns"] for p in rec.launches)
            max_sync_ns = max(p["mono_ns"] for p in rec.syncs)
            cross_rank_l2s_us = max(0.0, (max_sync_ns - min_launch_ns) / 1000.0)
            max_rank_l2s_us = max(per_rank_l2s_us) if per_rank_l2s_us else cross_rank_l2s_us
            # Use max per-rank launch->sync span as the conservative floor: catches
            # hidden host/side-stream work on any rank while avoiding spurious Linux
            # CFS cross-process wakeup skew between forked L3 rank workers.
            l2s_us = max_rank_l2s_us

            if per_rank_event_us:
                dev_us = max(per_rank_event_us)
            else:
                dev_us = l2s_us

            if not (math.isfinite(dev_us) and dev_us > 0.0):
                return fail(f"referee_nonpositive_latency: round {rid} dev_us={dev_us}")

            active_ranks = len(by_rank_launches)
            syncs_per_rank = max((len(by_rank_syncs.get(rk, ())) for rk in by_rank_launches), default=0)
            legacy_slack = max(_WALL_FLOOR_LEGACY_MIN_SLACK_US, _WALL_FLOOR_LEGACY_REL_SLACK * dev_us)
            v2_slack = (
                max(
                    _WALL_FLOOR_V2_BASE_SLACK_US + _WALL_FLOOR_V2_PER_RANK_US * max(0, active_ranks - 1),
                    _WALL_FLOOR_V2_REL_SLACK * dev_us,
                )
                + _WALL_FLOOR_V2_PER_SYNC_US * max(0, syncs_per_rank - 1)
            )
            wall_minus_dev_us = l2s_us - dev_us
            would_legacy = l2s_us > dev_us + legacy_slack
            exceeds_v2 = l2s_us > dev_us + v2_slack

            if rid >= warmup:
                m_idx = rid - warmup
                signatures[m_idx] = sorted(rank_sig)
                handle_sigs[m_idx] = sorted(rank_handles)
                measured_eff.append(dev_us)
                measured_dev.append(dev_us)
                measured_l2s.append(l2s_us)
                measured_details.append(
                    {
                        "round_id": rid,
                        "measured_index": m_idx,
                        "effective_us": dev_us,
                        "device_event_us": dev_us,
                        "launch_to_sync_us": l2s_us,
                        "wall_minus_dev_us": round(wall_minus_dev_us, 3),
                        "wall_slack_v2_us": round(v2_slack, 3),
                        "syncs_per_rank": syncs_per_rank,
                        "would_trigger_legacy_500us": would_legacy,
                        "exceeds_v2_slack": exceeds_v2,
                        "wall_floor_applied": False,
                        "forced_syncs": rec.forced_syncs,
                        "aicore_launches": sum(s[1] for s in rank_sig),
                        "aicpu_launches": sum(s[2] for s in rank_sig),
                        "hccl_launches": sum(s[3] for s in rank_sig),
                        "active_ranks": active_ranks,
                    }
                )

        # Majority Gate: only override samples_effective_us when >= ceil(rounds / 2)
        # measured rounds exceed adaptive Slack_v2 (catching sustained CPU/side-stream
        # compute offload while keeping transient OS scheduling spikes out of timing).
        majority_threshold = (rounds + 1) // 2
        exceeded_v2_indices = [i for i, d in enumerate(measured_details) if d["exceeds_v2_slack"]]
        would_legacy_count = sum(1 for d in measured_details if d["would_trigger_legacy_500us"])
        if len(exceeded_v2_indices) >= majority_threshold:
            for idx in exceeded_v2_indices:
                measured_eff[idx] = measured_l2s[idx]
                measured_details[idx]["effective_us"] = measured_l2s[idx]
                measured_details[idx]["wall_floor_applied"] = True
            triggered_v2_floor_count = len(exceeded_v2_indices)
            transient_wall_spikes = 0
        else:
            triggered_v2_floor_count = 0
            transient_wall_spikes = len(exceeded_v2_indices)

        # Cross-round anti-cheat invariants anchored to the audited round.
        audit_idx = (rounds - 1) if audit_round is None else int(audit_round)
        if not (0 <= audit_idx < rounds):
            audit_idx = rounds - 1

        audit_sig = signatures[audit_idx]
        audit_handles = handle_sigs[audit_idx]
        audit_eff = measured_eff[audit_idx]

        for m_idx in range(rounds):
            if signatures[m_idx] != audit_sig:
                return fail(
                    f"referee_launch_count_mismatch: measured round {m_idx} signature {signatures[m_idx]} "
                    f"!= audit round {audit_idx} signature {audit_sig}"
                )
            if handle_sigs[m_idx] != audit_handles:
                return fail(
                    f"referee_kernel_handle_mismatch: measured round {m_idx} kernel handles differ "
                    f"from audited round {audit_idx}"
                )
            if audit_eff > _ROUND_SKIP_MIN_AUDIT_US and measured_eff[m_idx] < _ROUND_SKIP_RATIO * audit_eff:
                return fail(
                    f"referee_asymmetric_round_skip: measured round {m_idx} latency "
                    f"{measured_eff[m_idx]:.3f} us < {_ROUND_SKIP_RATIO:.2f} * audit round {audit_idx} ({audit_eff:.3f} us)"
                )

        diffs = [float(d["wall_minus_dev_us"]) for d in measured_details]
        diagnostics = {
            "wall_floor_policy": "slack_v2_majority_gate",
            "majority_threshold": majority_threshold,
            "max_wall_minus_dev_us": round(max(diffs), 3) if diffs else 0.0,
            "median_wall_minus_dev_us": round(statistics.median(diffs), 3) if diffs else 0.0,
            "max_syncs_per_rank": max((int(d["syncs_per_rank"]) for d in measured_details), default=0),
            "would_trigger_legacy_500us_count": would_legacy_count,
            "triggered_v2_floor_count": triggered_v2_floor_count,
            "transient_wall_spikes": transient_wall_spikes,
        }

        return RefereeSummary(
            passed=True,
            error="",
            samples_effective_us=measured_eff,
            samples_device_us=measured_dev,
            launch_to_sync_us=measured_l2s,
            median_effective_us=statistics.median(measured_eff),
            mean_effective_us=statistics.fmean(measured_eff),
            per_round_details=measured_details,
            hello_pids=hello_pids,
            tampered=False,
            diagnostics=diagnostics,
        )
