"""Unit tests for self-contained modes/ptomni/profile_digest.py."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest


def _write_profile_session(
    root: Path,
    *,
    seq: int = 1,
    scopes: dict[str, dict] | None = None,
    pmu_csv: str | None = None,
    perf_hints: str | None = None,
    memory_report: str | None = None,
    pipeline_profile: dict | None = None,
    extra_events: list[dict] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    art_dir = root / f"staging/action_{seq:06d}/artifacts"
    out_dir = art_dir / ".benchmark_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    index_files = []
    if scopes:
        for rel_scope, files in scopes.items():
            scope_dir = out_dir / rel_scope if rel_scope else out_dir
            scope_dir.mkdir(parents=True, exist_ok=True)
            for fname, payload in files.items():
                fp = scope_dir / fname
                text = payload if isinstance(payload, str) else json.dumps(payload)
                fp.write_text(text, encoding="utf-8")
                index_files.append({"path": str(fp.relative_to(art_dir)), "kind": "file"})

    if pmu_csv is not None:
        fp = out_dir / "pmu.csv"
        fp.write_text(pmu_csv, encoding="utf-8")
        index_files.append({"path": str(fp.relative_to(art_dir)), "kind": "file"})
    if perf_hints is not None:
        fp = out_dir / "perf_hints.log"
        fp.write_text(perf_hints, encoding="utf-8")
        index_files.append({"path": str(fp.relative_to(art_dir)), "kind": "file"})
    if memory_report is not None:
        fp = out_dir / "memory_after_AllocateMemoryAddr.txt"
        fp.write_text(memory_report, encoding="utf-8")
        index_files.append({"path": str(fp.relative_to(art_dir)), "kind": "file"})
    if pipeline_profile is not None:
        fp = out_dir / "pipeline_profile.json"
        fp.write_text(json.dumps(pipeline_profile), encoding="utf-8")
        index_files.append({"path": str(fp.relative_to(art_dir)), "kind": "file"})

    index_path = art_dir / "index.json"
    index_path.write_text(json.dumps({"schema_version": 2, "event_seq": seq, "files": index_files}), encoding="utf-8")

    events = list(extra_events or [])
    events.append({
        "seq": seq,
        "action": "profile",
        "mode": "combined",
        "workspace": "worker_000",
        "exit_code": 0,
        "error_code": None,
        "artifact_index": str(index_path.relative_to(root)),
        "profile_artifacts_path": str(art_dir.relative_to(root)),
    })
    (root / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    return root


def _sample_swimlane(gap_heavy: bool = False, comm_heavy: bool = False) -> dict:
    # clock_freq_hz = 50_000_000 -> 50 cycles = 1 us
    if gap_heavy:
        # Total span: 0..50000 cycles (1000 us), AICore active only 10000..15000 (100 us) -> 90% gap
        aicore = [
            [0, 1001, 1, 10000, 14000, 10],
            [1, 1002, 1, 14000, 15000, 10],
        ]
        aicpu = [[0, 1, 0, 50000]]
    elif comm_heavy:
        aicore = [
            [0, 1003, 1, 1000, 41000, 10],
            [1, 1001, 1, 41000, 46000, 10],
        ]
        aicpu = [[0, 1, 900, 46200]]
    else:
        # Total span: 1000..51000 cycles (1000 us), AICore active 1200..50800 (992 us) -> INCORE_BOUND
        aicore = [
            [0, 1001, 1, 1200, 31200, 10],
            [1, 1002, 1, 31200, 46200, 10],
            [2, 1004, 1, 46200, 50800, 10],
        ]
        aicpu = [[0, 1, 1000, 51000]]
    return {
        "chip_swimlane_level": 4,
        "metadata": {"clock_freq_hz": 50_000_000, "num_cores": 60},
        "aicore_tasks": aicore,
        "aicpu_tasks": aicpu,
        "aicpu_scheduler_phases": [],
        "aicpu_orchestrator_phases": [],
    }


def _sample_deps_and_names() -> tuple[dict, dict]:
    deps = {
        "tasks": [
            {"task_id": "1001", "kernel_ids": [0, -1, -1]},
            {"task_id": "1002", "kernel_ids": [-1, 1, -1]},
            {"task_id": "1003", "kernel_ids": [-1, 2, -1]},
            {"task_id": "1004", "kernel_ids": [-1, 3, -1]},
        ]
    }
    names = {
        "callable_id_to_name": {
            "0": "moe_matmul_proj",
            "1": "softmax_reduce",
            "2": "hccl_allreduce_sync",
            "3": "epilogue_cast",
        }
    }
    return deps, names


def test_single_scope_incore_bound_digest_and_line_limit(tmp_path):
    mod = importlib.import_module("modes.ptomni.profile_digest")
    deps, names = _sample_deps_and_names()
    pmu = (
        "thread_id,core_id,task_id,func_id,core_type,pmu_total_cycles,vec_busy_cycles,"
        "cube_busy_cycles,scalar_busy_cycles,mte1_busy_cycles,mte2_busy_cycles,mte3_busy_cycles,icache_miss,icache_req,event_type\n"
        "0,0,0x1,0,0,100000,10000,55000,5000,15000,40000,5000,10,100,2\n"
        "0,20,0x2,1,1,100000,35000,0,15000,0,50000,10000,10,100,2\n"
    )
    hints = (
        "[perf_hint PH001] TileInnermostDimGranularity: tile.load has innermost dim = 128B\n"
        "[perf_hint PH001] TileInnermostDimGranularity: tile.store has innermost dim = 256B\n"
        "[perf_hint PH-MR-001] MemoryReuse: software pipelining reduced to 1 stage\n"
    )
    mem = "UB peak: 196608 bytes (192.0 KB)\nL1 peak: 524288 bytes (512.0 KB)\n"
    root = _write_profile_session(
        tmp_path / "sess_incore",
        scopes={"": {
            "chip_swimlane_records.json": _sample_swimlane(gap_heavy=False),
            "deps.json": deps,
            "name_map__kernel__001.json": names,
        }},
        pmu_csv=pmu,
        perf_hints=hints,
        memory_report=mem,
        pipeline_profile={"total_seconds": 1.25},
    )

    digest = mod.format_profile_digest(root)
    lines = digest.splitlines()
    assert lines[0].startswith("[PTOmni Profile Digest]")
    assert len(lines) <= 18, f"Digest exceeded 18 lines ({len(lines)}):\n{digest}"
    assert "INCORE_BOUND" in digest
    assert "moe_matmul_proj" in digest
    assert "softmax_reduce" in digest
    assert "Cube" in digest and "Vec" in digest and "MTE" in digest
    assert "UB" in digest or "L1" in digest
    assert "PH001" in digest


def test_scheduling_and_comm_bottleneck_classifications(tmp_path):
    mod = importlib.import_module("modes.ptomni.profile_digest")
    deps, names = _sample_deps_and_names()

    sched_root = _write_profile_session(
        tmp_path / "sess_sched",
        scopes={"": {
            "chip_swimlane_records.json": _sample_swimlane(gap_heavy=True),
            "deps.json": deps,
            "name_map__001.json": names,
        }},
    )
    sched_digest = mod.format_profile_digest(sched_root)
    assert len(sched_digest.splitlines()) <= 18
    assert "SCHEDULING_BOUND" in sched_digest

    comm_root = _write_profile_session(
        tmp_path / "sess_comm",
        scopes={"": {
            "chip_swimlane_records.json": _sample_swimlane(comm_heavy=True),
            "deps.json": deps,
            "name_map__001.json": names,
        }},
    )
    comm_digest = mod.format_profile_digest(comm_root)
    assert len(comm_digest.splitlines()) <= 18
    assert "COMM_OR_SYNC_BOUND" in comm_digest


def test_multi_scope_l3_aggregation(tmp_path):
    mod = importlib.import_module("modes.ptomni.profile_digest")
    deps, names = _sample_deps_and_names()
    root = _write_profile_session(
        tmp_path / "sess_l3",
        scopes={
            "scope_0": {
                "chip_swimlane_records.json": _sample_swimlane(gap_heavy=False),
                "deps.json": deps,
                "name_map__001.json": names,
            },
            "scope_1": {
                "chip_swimlane_records.json": _sample_swimlane(gap_heavy=True),
                "deps.json": deps,
                "name_map__002.json": names,
            },
        },
    )
    digest = mod.format_profile_digest(root)
    assert len(digest.splitlines()) <= 18
    assert "scopes=2" in digest
    assert "moe_matmul_proj" in digest


def test_missing_and_malformed_artifacts_degrade_gracefully(tmp_path):
    mod = importlib.import_module("modes.ptomni.profile_digest")

    # 1. No events.jsonl at all.
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    d0 = mod.format_profile_digest(empty_root)
    assert d0.startswith("[PTOmni Profile Digest]")
    assert len(d0.splitlines()) <= 18

    # 2. Corrupt swimlane + missing PMU CSV + corrupt CSV row.
    bad_root = _write_profile_session(
        tmp_path / "bad",
        scopes={"": {"chip_swimlane_records.json": "{not-json"}},
        pmu_csv="pmu_total_cycles,cube_busy_cycles\nbad,row\n",
    )
    d1 = mod.format_profile_digest(bad_root)
    assert d1.startswith("[PTOmni Profile Digest]")
    assert len(d1.splitlines()) <= 18

    # 3. Path traversal in events.jsonl is refused safely.
    esc_root = tmp_path / "escape"
    esc_root.mkdir()
    (esc_root / "events.jsonl").write_text(
        json.dumps({
            "seq": 1,
            "action": "profile",
            "mode": "combined",
            "exit_code": 0,
            "profile_artifacts_path": "../../etc",
        }) + "\n",
        encoding="utf-8",
    )
    d2 = mod.format_profile_digest(esc_root)
    assert d2.startswith("[PTOmni Profile Digest]")
    assert "unavailable" in d2.lower() or "invalid" in d2.lower()


def test_profile_digest_skips_rejected_non_hardware_profile_events(tmp_path):
    mod = importlib.import_module("modes.ptomni.profile_digest")
    deps, names = _sample_deps_and_names()
    root = _write_profile_session(
        tmp_path / "sess_rej",
        seq=1,
        scopes={"": {
            "chip_swimlane_records.json": _sample_swimlane(gap_heavy=False),
            "deps.json": deps,
            "name_map__001.json": names,
        }},
    )
    # Append a rejected profile event (hardware_action=False) after seq=1.
    with (root / "events.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "seq": 2, "action": "profile", "mode": "combined", "exit_code": 2,
            "error_code": "invalid_request", "hardware_action": False, "state": "rejected",
        }) + "\n")
    digest = mod.format_profile_digest(root)
    assert "seq=1" in digest
    assert "INCORE_BOUND" in digest


def test_profile_digest_parses_bare_tile_alloc_and_handles_malformed_meta_and_newlines(tmp_path):
    mod = importlib.import_module("modes.ptomni.profile_digest")
    sw = _sample_swimlane(gap_heavy=False)
    sw["metadata"]["clock_freq_hz"] = "not-a-number"
    deps = {"tasks": [{"task_id": "1001", "kernel_ids": [0]}, {"task_id": "1002", "kernel_ids": 123}]}
    names = {"callable_id_to_name": {"0": "bad_kernel\n" + "\n".join(f"line{i}" for i in range(25))}}
    alloc_py = "x = pl.tile.alloc(pl.Mem.Vec, 16384)\ny = pl.tile.alloc(pl.Mem.Vec, 65536)\nz = pl.tile.alloc(pl.Mem.Mat, 131072)\n"
    root = _write_profile_session(
        tmp_path / "sess_minor",
        scopes={"": {
            "chip_swimlane_records.json": sw,
            "deps.json": deps,
            "name_map__001.json": names,
            "kernel_after_AllocateMemoryAddr.py": alloc_py,
        }},
    )
    digest = mod.format_profile_digest(root)
    assert len(digest.splitlines()) <= 18
    assert "VEC=64.0KB" in digest
    assert "MAT=128.0KB" in digest


