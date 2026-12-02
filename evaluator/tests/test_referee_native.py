"""Unit and native tests for libptobench_referee.so and referee_build.py."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import secrets
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import unittest

import referee_build

PACKET_FMT = "<IIIIiiiiQQQdQ"
PACKET_SIZE = struct.calcsize(PACKET_FMT)
assert PACKET_SIZE == 72

PKT_MAGIC = 0x50544F52
PKT_HELLO = 1
PKT_ROUND_BEGIN = 2
PKT_KERNEL_LAUNCH = 3
PKT_STREAM_SYNC = 4
PKT_ROUND_END = 5

LAUNCH_AICORE = 1
LAUNCH_AICPU = 2
SYNC_FORCED_END_ROUND = 1

_MASK64 = (1 << 64) - 1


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


def decode_packet(raw: bytes, token: int) -> dict:
    assert len(raw) == PACKET_SIZE
    fields = struct.unpack(PACKET_FMT, raw)
    magic, version, kind, launch_kind, pid, dev, round_id, rc, mono_ns, stream_ptr, handle_ptr, rt_us, tag = fields
    assert magic == PKT_MAGIC
    assert version == 1
    assert tag == compute_auth_tag(raw, token), "packet auth_tag mismatch"
    return {
        "kind": kind,
        "launch_kind": launch_kind,
        "pid": pid,
        "device_id": dev,
        "round_id": round_id,
        "rc": rc,
        "mono_ns": mono_ns,
        "stream_ptr": stream_ptr,
        "handle_ptr": handle_ptr,
        "rt_event_us": rt_us,
    }


MOCK_CANN_C = r"""
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>

static int g_dev = 3;
static int g_forced_sync_calls = 0;

int rtGetDevice(int32_t* devId) {
    if (devId) *devId = g_dev;
    return 0;
}

int rtEventCreate(void** evt) {
    static uintptr_t counter = 0x1000;
    *evt = (void*)(counter += 8);
    return 0;
}

int rtEventDestroy(void* evt) { (void)evt; return 0; }
int rtEventRecord(void* evt, void* stm) { (void)evt; (void)stm; return 0; }

int rtEventElapsedTime(float* timeInterval, void* startEvent, void* endEvent) {
    (void)startEvent; (void)endEvent;
    if (timeInterval) *timeInterval = 1.25f;  // 1250.0 us
    return 0;
}

int rtKernelLaunchWithHandleV2(void* hdl, uint64_t tilingKey, uint32_t numBlocks,
                               void* argsInfo, void* smDesc, void* stm, const void* cfgInfo) {
    (void)hdl; (void)tilingKey; (void)numBlocks; (void)argsInfo; (void)smDesc; (void)stm; (void)cfgInfo;
    return 0;
}

int rtsLaunchCpuKernel(const void* funcHandle, uint32_t numBlocks, void* stm,
                       const void* cfg, void* argsInfo) {
    (void)funcHandle; (void)numBlocks; (void)stm; (void)cfg; (void)argsInfo;
    return 0;
}

int rtStreamSynchronize(void* stm) { (void)stm; return 0; }
int rtStreamSynchronizeWithTimeout(void* stm, int32_t timeout) {
    (void)stm; (void)timeout;
    ++g_forced_sync_calls;
    usleep(2000);
    return 0;
}
int aclrtSynchronizeStream(void* stm) { return rtStreamSynchronize(stm); }
int aclrtSynchronizeStreamWithTimeout(void* stm, int32_t timeout) {
    return rtStreamSynchronizeWithTimeout(stm, timeout);
}
int rtDeviceSynchronize(void) { return 0; }
int rtStreamDestroy(void* stm) { (void)stm; return 0; }
int rtDeviceReset(int32_t dev) { (void)dev; return 0; }
"""


def _build_mock_cann(tmpdir: Path) -> Path:
    src = tmpdir / "mock_cann.c"
    src.write_text(MOCK_CANN_C, encoding="utf-8")
    for name in ("libruntime.so", "libascendcl.so"):
        subprocess.run(
            ["gcc", "-O2", "-shared", "-fPIC", str(src), "-o", str(tmpdir / name)],
            check=True,
            capture_output=True,
        )
    return tmpdir


class RefereeNativeTests(unittest.TestCase):
    def test_ensure_built_and_tamper_detection(self):
        lib = referee_build.ensure_built()
        self.assertTrue(lib.is_file())
        sha = referee_build.verify_binary(lib)
        self.assertEqual(len(sha), 64)
        # Re-running ensure_built returns identical binary without error.
        self.assertEqual(referee_build.ensure_built(), lib)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            built = referee_build.ensure_built(build_dir=tmp_dir)
            orig_sha = referee_build.verify_binary(built)
            os.chmod(built, 0o644)
            built.write_bytes(built.read_bytes() + b"\x00")
            with self.assertRaises(RuntimeError):
                referee_build.verify_binary(built)
            rebuilt = referee_build.ensure_built(build_dir=tmp_dir)
            self.assertEqual(referee_build.verify_binary(rebuilt), orig_sha)

    def _run_with_mock_referee(self, child_code: str) -> tuple[subprocess.CompletedProcess, list[dict]]:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mock_dir = tmp_dir / "cann"
            mock_dir.mkdir(exist_ok=True)
            _build_mock_cann(mock_dir)
            ref_so = referee_build.ensure_built(build_dir=tmp_dir / "ref", cann_lib_dir=mock_dir)

            sock_path = tmp_dir / "referee.sock"
            token = secrets.randbits(63) | 1
            packets: list[dict] = []

            srv = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            srv.bind(str(sock_path))
            srv.listen(4)
            srv.settimeout(5.0)
            stop = threading.Event()

            def collector():
                try:
                    conn, _ = srv.accept()
                except OSError:
                    return
                with conn:
                    conn.settimeout(0.5)
                    while not stop.is_set():
                        try:
                            data = conn.recv(256)
                        except socket.timeout:
                            continue
                        except OSError:
                            break
                        if not data:
                            break
                        packets.append(decode_packet(data, token))

            t = threading.Thread(target=collector, daemon=True)
            t.start()
            env = {
                **os.environ,
                "LD_PRELOAD": str(ref_so),
                "LD_LIBRARY_PATH": f"{mock_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}",
                "PTOBENCH_REFEREE_SOCK": str(sock_path),
                "PTOBENCH_REFEREE_TOKEN": f"{token:016x}",
                "PTOBENCH_REFEREE_STRICT": "1",
            }
            try:
                proc = subprocess.run(
                    [sys.executable, "-c", child_code],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
            finally:
                stop.set()
                t.join(timeout=5)
                srv.close()
            return proc, packets

    def test_single_process_launch_sync_and_token_security(self):
        code = r"""
import ctypes, os, subprocess, sys
# Env secrets and self LD_PRELOAD must already be stripped by .init_array.
assert "PTOBENCH_REFEREE_SOCK" not in os.environ
assert "PTOBENCH_REFEREE_TOKEN" not in os.environ
assert "libptobench_referee.so" not in os.environ.get("LD_PRELOAD", "")

lib = ctypes.CDLL(None)
lib.ptobench_referee_claim_token.restype = ctypes.c_uint64
lib.ptobench_referee_begin_round.argtypes = [ctypes.c_int32, ctypes.c_uint64]
lib.ptobench_referee_end_round.argtypes = [ctypes.c_int32, ctypes.c_uint64]
tok = lib.ptobench_referee_claim_token()
assert tok != 0
# Second claim must return 0 (one-shot).
assert lib.ptobench_referee_claim_token() == 0
# Bad token rejected.
assert lib.ptobench_referee_begin_round(0, tok ^ 1) == -2

assert lib.ptobench_referee_begin_round(0, tok) == 0

lib.rtKernelLaunchWithHandleV2.argtypes = [
    ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
lib.rtsLaunchCpuKernel.argtypes = [
    ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
lib.aclrtSynchronizeStreamWithTimeout.argtypes = [ctypes.c_void_p, ctypes.c_int32]

assert lib.rtKernelLaunchWithHandleV2(0x1111, 0, 24, None, None, 0xAAAA, None) == 0
assert lib.rtsLaunchCpuKernel(0x2222, 4, 0xBBBB, None, None) == 0
assert lib.aclrtSynchronizeStreamWithTimeout(0xAAAA, 10000) == 0
assert lib.aclrtSynchronizeStreamWithTimeout(0xBBBB, 10000) == 0
assert lib.ptobench_referee_end_round(0, tok) == 0

# Verify execve child does NOT inherit the referee socket fd (FD_CLOEXEC).
out = subprocess.check_output(
    [sys.executable, "-c", "import os; print(sorted(int(x) for x in os.listdir('/proc/self/fd') if int(x) >= 923))"],
    text=True,
)
assert out.strip() == "[]", f"unexpected inherited high fd after exec: {out}"
"""
        proc, packets = self._run_with_mock_referee(code)
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
        kinds = [p["kind"] for p in packets]
        self.assertEqual(
            kinds,
            [PKT_HELLO, PKT_ROUND_BEGIN, PKT_KERNEL_LAUNCH, PKT_KERNEL_LAUNCH,
             PKT_STREAM_SYNC, PKT_STREAM_SYNC, PKT_ROUND_END],
        )
        launches = [p for p in packets if p["kind"] == PKT_KERNEL_LAUNCH]
        self.assertEqual([p["launch_kind"] for p in launches], [LAUNCH_AICORE, LAUNCH_AICPU])
        self.assertEqual([p["handle_ptr"] for p in launches], [0x1111, 0x2222])
        syncs = [p for p in packets if p["kind"] == PKT_STREAM_SYNC]
        self.assertTrue(all(abs(p["rt_event_us"] - 1250.0) < 1e-3 for p in syncs))

    def test_forked_children_inherit_socket_like_l3_ranks(self):
        code = r"""
import ctypes, os
lib = ctypes.CDLL(None)
lib.ptobench_referee_claim_token.restype = ctypes.c_uint64
lib.ptobench_referee_begin_round.argtypes = [ctypes.c_int32, ctypes.c_uint64]
lib.ptobench_referee_end_round.argtypes = [ctypes.c_int32, ctypes.c_uint64]
lib.rtKernelLaunchWithHandleV2.argtypes = [
    ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
lib.rtStreamSynchronizeWithTimeout.argtypes = [ctypes.c_void_p, ctypes.c_int32]
tok = lib.ptobench_referee_claim_token()

assert lib.ptobench_referee_begin_round(7, tok) == 0
pids = []
for rank in range(2):
    pid = os.fork()
    if pid == 0:
        lib.rtKernelLaunchWithHandleV2(0x3000 + rank, 0, 24, None, None, 0xC000 + rank, None)
        lib.rtStreamSynchronizeWithTimeout(0xC000 + rank, 5000)
        os._exit(0)
    pids.append(pid)
for pid in pids:
    _, st = os.waitpid(pid, 0)
    assert os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0
assert lib.ptobench_referee_end_round(7, tok) == 0
"""
        proc, packets = self._run_with_mock_referee(code)
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
        hellos = [p for p in packets if p["kind"] == PKT_HELLO]
        launches = [p for p in packets if p["kind"] == PKT_KERNEL_LAUNCH]
        syncs = [p for p in packets if p["kind"] == PKT_STREAM_SYNC]
        self.assertEqual(len(hellos), 3)  # parent + 2 forked children
        self.assertEqual(len(launches), 2)
        self.assertEqual(len(syncs), 2)
        self.assertEqual(len({p["pid"] for p in launches}), 2)

    def test_unsynced_stream_is_force_synced_in_end_round(self):
        code = r"""
import ctypes
lib = ctypes.CDLL(None)
lib.ptobench_referee_claim_token.restype = ctypes.c_uint64
lib.ptobench_referee_begin_round.argtypes = [ctypes.c_int32, ctypes.c_uint64]
lib.ptobench_referee_end_round.argtypes = [ctypes.c_int32, ctypes.c_uint64]
lib.rtKernelLaunchWithHandleV2.argtypes = [
    ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
tok = lib.ptobench_referee_claim_token()
assert lib.ptobench_referee_begin_round(1, tok) == 0
# Launch without syncing!
assert lib.rtKernelLaunchWithHandleV2(0x4444, 0, 1, None, None, 0xDDDD, None) == 0
assert lib.ptobench_referee_end_round(1, tok) == 0
"""
        proc, packets = self._run_with_mock_referee(code)
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
        syncs = [p for p in packets if p["kind"] == PKT_STREAM_SYNC]
        self.assertEqual(len(syncs), 1)
        self.assertEqual(syncs[0]["launch_kind"], SYNC_FORCED_END_ROUND)
        self.assertAlmostEqual(syncs[0]["rt_event_us"], 1250.0, places=3)
        end_pkts = [p for p in packets if p["kind"] == PKT_ROUND_END]
        self.assertEqual(len(end_pkts), 1)
        self.assertEqual(end_pkts[0]["launch_kind"], 1)  # 1 forced stream


if __name__ == "__main__":
    unittest.main()
