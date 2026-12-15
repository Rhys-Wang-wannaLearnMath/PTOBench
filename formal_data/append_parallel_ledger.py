#!/usr/bin/env python3
"""Append one locked JSONL entry to <experiment_root>/parallel_runs_for_idle_reverify.jsonl
conforming strictly to E2_AND_PARALLEL_REVERIFY_PLAN.md §4.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path


def _find_best_snapshot_dir(run_dir: Path, snapshots_root: Path, opt_id: str, case_id: str) -> str | None:
    snap_session = snapshots_root / opt_id / case_id / run_dir.name
    # 1. Prefer final/selection.json if present (exact official selected champion snapshot)
    sel_p = run_dir / "final" / "selection.json"
    if sel_p.exists():
        try:
            sel = json.loads(sel_p.read_text(encoding="utf-8"))
            sid = sel.get("snapshot_id") or sel.get("snapshot_dir")
            if sid:
                cand = Path(sid) if Path(sid).is_absolute() else (snap_session / sid)
                if cand.is_dir():
                    return str(cand)
            seq = sel.get("event_seq") or sel.get("attempt_id")
            if seq is not None:
                cand = snap_session / f"snapshot_{int(seq):06d}"
                if cand.is_dir():
                    return str(cand)
        except Exception:
            pass

    # 2. Fallback: selected_snapshot / selected_event_seq from final_result.json (never best_observed_attempt_id)
    fr_p = run_dir / "final_result.json"
    if fr_p.exists():
        try:
            fr = json.loads(fr_p.read_text(encoding="utf-8"))
            sel_snap = fr.get("selected_snapshot")
            if sel_snap:
                cand = Path(sel_snap) if Path(sel_snap).is_absolute() else (snap_session / sel_snap)
                if cand.is_dir():
                    return str(cand)
            sel_seq = fr.get("selected_event_seq")
            if sel_seq is not None:
                cand = snap_session / f"snapshot_{int(sel_seq):06d}"
                if cand.is_dir():
                    return str(cand)
            # If final_result explicitly failed with no selected snapshot, do not pick an arbitrary failed snapshot
            if fr.get("status") != "completed":
                return None
        except Exception:
            pass

    # 3. Fallback only for completed runs whose selection.json/snapshot_id was unavailable
    final_ws = run_dir / "final" / "workspace"
    if final_ws.is_dir():
        return str(final_ws)
    return None


def append_entry(
    *,
    ledger_path: Path,
    experiment: str,
    mode: str,
    model: str,
    case_id: str,
    device_count: int,
    worker_id: str,
    physical_npus: list[int],
    concurrency_level: int,
    runs_root: Path,
    snapshots_root: Path,
    opt_id: str,
    run_dir: Path | None = None,
) -> dict:
    if run_dir is None:
        cdir = runs_root / opt_id / case_id
        all_rdirs = sorted([p for p in cdir.iterdir() if p.is_dir()]) if cdir.is_dir() else []
        completed_rdirs = [p for p in all_rdirs if (p / "final_result.json").exists()]
        rdirs = completed_rdirs or all_rdirs
        if not rdirs:
            raise FileNotFoundError(f"No run directory found under {cdir}")
        run_dir = rdirs[-1]

    fr_p = run_dir / "final_result.json"
    fr = json.loads(fr_p.read_text(encoding="utf-8")) if fr_p.exists() else {}
    lat_us = fr.get("final_verified_latency_us")
    sp = fr.get("final_verified_speedup")
    best_snap = _find_best_snapshot_dir(run_dir, snapshots_root, opt_id, case_id)

    entry = {
        "experiment": experiment,
        "mode": mode,
        "model": model,
        "case_id": case_id,
        "device_count": int(device_count),
        "worker_id": worker_id,
        "physical_npus": [int(x) for x in physical_npus],
        "concurrency_level": int(concurrency_level),
        "run_dir": str(run_dir),
        "best_snapshot_dir": best_snap,
        "parallel_final_ms": round(lat_us / 1000.0, 4) if isinstance(lat_us, (int, float)) else None,
        "parallel_speedup": round(sp, 4) if isinstance(sp, (int, float)) else None,
        "idle_reverify_status": "pending" if best_snap else "skipped_no_snapshot",
        "idle_reverify_ms": None,
        "idle_reverify_speedup": None,
        "idle_reverify_correctness": None,
        "idle_reverify_integrity_passed": None,
        "idle_reverify_result_path": None,
    }

    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = ledger_path.with_suffix(ledger_path.suffix + ".lock")
    with lock_path.open("a", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            # Idempotent deduplication by resolved run_dir
            run_dir_resolved = str(Path(run_dir).resolve())
            if ledger_path.exists():
                for line in ledger_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not line.strip():
                        continue
                    try:
                        existing = json.loads(line)
                    except Exception:
                        continue
                    ex_rd = existing.get("run_dir")
                    if ex_rd and str(Path(ex_rd).resolve()) == run_dir_resolved:
                        return existing
            with ledger_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                f.flush()
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
    return entry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", required=True, type=Path)
    ap.add_argument("--experiment", required=True, choices=["E1", "E2"])
    ap.add_argument("--mode", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--case-id", required=True)
    ap.add_argument("--device-count", required=True, type=int)
    ap.add_argument("--worker-id", required=True)
    ap.add_argument("--physical-npus", required=True, help="Comma-separated physical NPU IDs, e.g. 1 or 1,3")
    ap.add_argument("--concurrency-level", required=True, type=int)
    ap.add_argument("--runs-root", required=True, type=Path)
    ap.add_argument("--snapshots-root", required=True, type=Path)
    ap.add_argument("--optimizer-id", required=True)
    ap.add_argument("--run-dir", default=None, type=Path)
    args = ap.parse_args()

    npus = [int(x.strip()) for x in args.physical_npus.split(",") if x.strip()]
    entry = append_entry(
        ledger_path=args.ledger,
        experiment=args.experiment,
        mode=args.mode,
        model=args.model,
        case_id=args.case_id,
        device_count=args.device_count,
        worker_id=args.worker_id,
        physical_npus=npus,
        concurrency_level=args.concurrency_level,
        runs_root=args.runs_root,
        snapshots_root=args.snapshots_root,
        opt_id=args.optimizer_id,
        run_dir=args.run_dir,
    )
    print(f"LEDGER_APPENDED {entry['experiment']} {entry['mode']} {entry['model']} {entry['case_id']} snap={entry['best_snapshot_dir']}")


if __name__ == "__main__":
    main()
