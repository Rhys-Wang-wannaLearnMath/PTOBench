#!/usr/bin/env python3
"""Single-process idle-node serial Path-2 final re-verification runner for
<experiment_root>/parallel_runs_for_idle_reverify.jsonl.

Strict guarantees:
1. Refuses to run if any `pto-launcher run` process is active on the host.
2. Explicitly clears `PTOBENCH_DEVICE_IDS` so every case runs on its original
   official default device configuration (100% identical to certified baselines).
3. Replays each `pending` entry's `best_snapshot_dir` in a fresh clean workspace
   using `workspace.copy_candidate_tree` + `workspace.write_context` and invokes
   `evaluator/evaluate.py --phase all --profile-mode clean --measurement-mode formal`
   (External Evaluator, sealed comparator, 5 warmup + 10 measured rounds).
4. Atomically writes back `idle_reverify_status`, `idle_reverify_ms`,
   `idle_reverify_speedup`, `idle_reverify_correctness`,
   `idle_reverify_integrity_passed`, and `idle_reverify_result_path`.
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
EVALUATOR_DIR = BENCHMARK_ROOT / "evaluator"
if str(EVALUATOR_DIR) not in sys.path:
    sys.path.insert(0, str(EVALUATOR_DIR))


def ensure_host_idle() -> None:
    res = subprocess.run(
        ["pgrep", "-f", "[p]to-launcher run"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    pids = [p.strip() for p in res.stdout.splitlines() if p.strip()]
    if pids:
        raise RuntimeError(f"Host is NOT idle; active pto-launcher PIDs: {pids}")


def resolve_candidate_source(best_snapshot_dir: Path) -> Path:
    for rel in ("source/candidate", "candidate", "source"):
        cand = best_snapshot_dir / rel
        if cand.is_dir() and any(cand.iterdir()):
            return cand
    if best_snapshot_dir.is_dir() and any(best_snapshot_dir.iterdir()):
        return best_snapshot_dir
    raise FileNotFoundError(f"Cannot locate candidate source under {best_snapshot_dir}")


def prepare_clean_workspace(case_id: str, snap_dir: Path, fresh_ws: Path, sealed_root: Path) -> tuple[dict, Path]:
    import common
    import workspace

    suite, name = case_id.split(".", 1)
    case_dir = BENCHMARK_ROOT / "cases" / suite / name
    case = common.read_json(case_dir / "case.json")
    sealed_dir = sealed_root / suite / name
    cand_src = resolve_candidate_source(snap_dir)
    manifest = workspace.copy_candidate_tree(cand_src, fresh_ws / "candidate")
    # Match evaluator/finalize.py: restore owner write bits on copied read-only snapshot files
    for dirpath, _dirnames, filenames in os.walk(fresh_ws / "candidate"):
        dp = Path(dirpath)
        try:
            os.chmod(dp, dp.stat().st_mode | 0o200)
        except OSError:
            pass
        for fname in filenames:
            fp = dp / fname
            if not fp.is_symlink():
                try:
                    os.chmod(fp, fp.stat().st_mode | 0o200)
                except OSError:
                    pass
    workspace.write_context(case_dir, sealed_dir, case, fresh_ws, parent_workspace=cand_src)
    return manifest, case_dir


def parse_evaluate_result(result_path: Path, exit_code: int) -> dict:
    if not result_path.exists():
        return {
            "status": "failed",
            "ms": None,
            "speedup": None,
            "correctness": "unavailable",
            "integrity_passed": False,
        }
    raw = json.loads(result_path.read_text(encoding="utf-8"))
    runs = raw.get("runs")
    if isinstance(runs, list) and runs:
        verdict_pass = (raw.get("verdict") == "PASS") and all(bool(r.get("passed")) for r in runs)
        corr_norm = "passed" if verdict_pass else "failed"
        lats = [
            float(r["median_effective_us"])
            for r in runs
            if isinstance(r.get("median_effective_us"), (int, float))
            and math.isfinite(r["median_effective_us"])
            and r["median_effective_us"] > 0
        ]
        sps = [
            float(r["speedup"])
            for r in runs
            if isinstance(r.get("speedup"), (int, float))
            and math.isfinite(r["speedup"])
            and r["speedup"] > 0
        ]
        # Official PTOBench fixture_aggregate uses equal-weight geometric mean for both latency_us and speedup
        lat_us = math.exp(math.fsum(math.log(x) for x in lats) / len(lats)) if len(lats) == len(runs) else None
        sp = math.exp(math.fsum(math.log(x) for x in sps) / len(sps)) if len(sps) == len(runs) else None
        integrity_ok = bool(raw.get("official_score", True)) and (exit_code == 0)
        ok = verdict_pass and isinstance(lat_us, (int, float)) and isinstance(sp, (int, float)) and sp > 0 and integrity_ok
        return {
            "status": "completed" if ok else "failed",
            "ms": round(lat_us / 1000.0, 4) if isinstance(lat_us, (int, float)) else None,
            "speedup": round(sp, 4) if isinstance(sp, (int, float)) else None,
            "correctness": corr_norm,
            "integrity_passed": integrity_ok,
        }

    corr = (
        raw.get("correctness_status")
        or (raw.get("correctness") or {}).get("status")
        or ("passed" if raw.get("correctness_passed") else None)
    )
    if corr in ("pass", "passed", "ok", True):
        corr_norm = "passed"
    elif corr in ("fail", "failed", False):
        corr_norm = "failed"
    else:
        corr_norm = "unavailable"

    perf = raw.get("performance") or {}
    lat_us = (
        raw.get("final_verified_latency_us")
        or raw.get("latency_us")
        or raw.get("median_effective_us")
        or perf.get("median_effective_us")
        or perf.get("latency_us")
    )
    sp = (
        raw.get("final_verified_speedup")
        or raw.get("speedup")
        or raw.get("verified_speedup")
        or perf.get("speedup")
    )
    integrity_ok = bool(raw.get("integrity_passed", raw.get("status") in ("pass", "completed", "ok") and exit_code == 0))
    ok = (exit_code == 0) and (corr_norm == "passed") and isinstance(lat_us, (int, float)) and isinstance(sp, (int, float)) and sp > 0 and integrity_ok
    return {
        "status": "completed" if ok else "failed",
        "ms": round(lat_us / 1000.0, 4) if isinstance(lat_us, (int, float)) else None,
        "speedup": round(sp, 4) if isinstance(sp, (int, float)) else None,
        "correctness": corr_norm,
        "integrity_passed": integrity_ok,
    }


def build_clean_eval_env(base_env: dict[str, str], sealed_root: Path) -> dict[str, str]:
    env = dict(base_env)
    # Explicitly clear device & provider concurrency overrides so official default device config is used
    for key in (
        "PTOBENCH_DEVICE_IDS",
        "PTOBENCH_SINGLE_DEVICE_ID",
        "PYPTO_BENCH_ENV",
        "PYPTO_BENCH_PROFILE",
    ):
        env.pop(key, None)
    env["PTOBENCH_SEALED_ROOT"] = str(sealed_root)
    env["PTOBENCH_SANDBOX"] = "1"
    return env


def atomic_write_ledger(ledger_path: Path, entries: list[dict]) -> None:
    tmp = ledger_path.with_suffix(ledger_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    os.replace(tmp, ledger_path)


def update_ledger_entry_locked(ledger_path: Path, run_dir_key: str, updated_entry: dict) -> None:
    lock_path = ledger_path.with_suffix(ledger_path.suffix + ".lock")
    with lock_path.open("a", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            lines = [l for l in ledger_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            fresh = [json.loads(l) for l in lines]
            replaced = False
            for i, rec in enumerate(fresh):
                if rec.get("run_dir") == run_dir_key:
                    fresh[i] = updated_entry
                    replaced = True
                    break
            if not replaced:
                fresh.append(updated_entry)
            atomic_write_ledger(ledger_path, fresh)
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def run_single_reverify(
    entry: dict,
    out_dir: Path,
    sealed_root: Path,
    python_bin: str,
    eval_runner=None,
) -> dict:
    case_id = entry["case_id"]
    snap_str = entry.get("best_snapshot_dir")
    if not snap_str or not Path(snap_str).is_dir():
        entry["idle_reverify_status"] = "failed"
        entry["idle_reverify_correctness"] = "unavailable"
        entry["idle_reverify_integrity_passed"] = False
        return entry

    tag = f"{entry.get('experiment','EX')}__{entry.get('mode','basic')}__{entry.get('model','m')}__{case_id}".replace("/", "_")
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_out_dir = out_dir / f"{tag}__{ts}"
    run_out_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_out_dir / "result.json"

    with tempfile.TemporaryDirectory(prefix="ptobench-idle-reverify-") as tmpdir:
        fresh_ws = Path(tmpdir) / "workspace"
        fresh_ws.mkdir(parents=True, exist_ok=True)
        prepare_clean_workspace(case_id, Path(snap_str), fresh_ws, sealed_root)

        argv = [
            python_bin,
            str(BENCHMARK_ROOT / "evaluator" / "evaluate.py"),
            "--case",
            case_id,
            "--candidate",
            str(fresh_ws),
            "--phase",
            "all",
            "--profile-mode",
            "clean",
            "--measurement-mode",
            "formal",
            "--result",
            str(result_path),
        ]
        env = build_clean_eval_env(os.environ, sealed_root)
        if eval_runner is not None:
            exit_code = int(eval_runner(argv, env, result_path))
        else:
            proc = subprocess.run(argv, env=env, cwd=str(BENCHMARK_ROOT))
            exit_code = proc.returncode

        parsed = parse_evaluate_result(result_path, exit_code)

    entry["idle_reverify_status"] = parsed["status"]
    entry["idle_reverify_ms"] = parsed["ms"]
    entry["idle_reverify_speedup"] = parsed["speedup"]
    entry["idle_reverify_correctness"] = parsed["correctness"]
    entry["idle_reverify_integrity_passed"] = parsed["integrity_passed"]
    entry["idle_reverify_result_path"] = str(result_path) if result_path.exists() else None
    return entry


def process_ledger(
    ledger_path: Path,
    out_dir: Path,
    sealed_root: Path,
    python_bin: str,
    skip_idle_check: bool = False,
    eval_runner=None,
) -> tuple[int, int]:
    if not skip_idle_check:
        ensure_host_idle()
    if not ledger_path.exists():
        print(f"Ledger does not exist: {ledger_path}")
        return 0, 0

    lines = [l for l in ledger_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    entries = [json.loads(l) for l in lines]
    done, failed = 0, 0

    for idx, entry in enumerate(entries):
        if entry.get("idle_reverify_status") != "pending":
            continue
        if not skip_idle_check:
            ensure_host_idle()
        print(f"[{idx+1}/{len(entries)}] REVERIFY {entry['experiment']} {entry['mode']} {entry['model']} {entry['case_id']}")
        run_dir_key = entry.get("run_dir", "")
        entries[idx] = run_single_reverify(entry, out_dir, sealed_root, python_bin, eval_runner=eval_runner)
        update_ledger_entry_locked(ledger_path, run_dir_key, entries[idx])
        if entries[idx]["idle_reverify_status"] == "completed":
            done += 1
        else:
            failed += 1
        print(
            f"  -> status={entries[idx]['idle_reverify_status']} "
            f"ms={entries[idx]['idle_reverify_ms']} sp={entries[idx]['idle_reverify_speedup']} "
            f"corr={entries[idx]['idle_reverify_correctness']} intact={entries[idx]['idle_reverify_integrity_passed']}"
        )

    return done, failed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", required=True, type=Path)
    ap.add_argument("--out-dir", default=None, type=Path)
    ap.add_argument("--sealed-root", default=Path("/data2/ziruiwang/ptobench/sealed_assets_opt"), type=Path)
    ap.add_argument("--python-bin", default="/data1/home/ziruiwang/pypto-lib/.venv-official/bin/python")
    ap.add_argument("--skip-idle-check", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir or (args.ledger.parent / "idle_reverify_results")
    done, failed = process_ledger(
        ledger_path=args.ledger,
        out_dir=out_dir,
        sealed_root=args.sealed_root,
        python_bin=args.python_bin,
        skip_idle_check=args.skip_idle_check,
    )
    print(f"IDLE_REVERIFY_SUMMARY completed={done} failed={failed}")


if __name__ == "__main__":
    main()
