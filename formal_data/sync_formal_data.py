#!/usr/bin/env python3
"""Sync and organize formal PTOBench-40 basic-mode results (ds / gpt-6.2-sol / MiniMax-M4)
into /data1/home/ziruiwang/pypto-lib/benchmarks/PTOBench/formal_data.

Lightweight & non-destructive:
- Copies only small metadata (final_result.json, events.jsonl, baseline.json) and final candidate/ source files.
- Creates a `raw_run` symlink pointing to the full /data2 run directory (0 GB binary duplication).
- Incorporates any single-shot formal reverification JSONs under formal_data/reverify/.
- Generates summary.csv, summary.json, and README.md.
"""
import csv
import datetime
import fcntl
import json
import math
import os
import re
import shutil
from pathlib import Path

FORMAL_ROOT = Path(__file__).resolve().parent
NEW_QROOT = Path("/data2/ziruiwang/PTOBench/ptobench_40_opt_eba4ddd_basic_20261211")
OLD_QROOT = Path("/data2/ziruiwang/PTOBench/ptobench_40_deepseek_flash_high_basic_ptomni_20261203")
REVERIFY_DIR = FORMAL_ROOT / "reverify"

# Track definitions: (short_key, display_name, out_subdir, primary_runs_dir, fallback_runs_dir)
TRACKS = [
    (
        "ds",
        "basic(deepseek-flash)",
        "basic_deepseek_flash",
        NEW_QROOT / "runs" / "ptobench40_opt_basic_deepseek_flash_high",
        None,
    ),
    (
        "gpt",
        "basic(gpt-6.2-sol)",
        "basic_gpt62sol",
        NEW_QROOT / "runs" / "ptobench40_opt_basic_gpt62sol_high",
        OLD_QROOT / "runs" / "ptobench40_basic_gpt62sol_high",
    ),
    (
        "mm4",
        "basic(MiniMax-M4)",
        "basic_minimax_m4",
        NEW_QROOT / "runs" / "ptobench40_opt_basic_minimax_m4_high",
        None,
    ),
    (
        "gpt63",
        "basic(gpt-6.3-astra)",
        "basic_gpt63astra",
        NEW_QROOT / "runs" / "ptobench40_opt_basic_gpt63astra_high",
        None,
    ),
]


def load_cases():
    cfgs = sorted((NEW_QROOT / "configs").glob("*_basic_ds__*.yaml"))
    cases = []
    for p in cfgs:
        num = p.name[:3]
        cid = re.search(r"^case:\s*(\S+)", p.read_text(encoding="utf-8"), re.MULTILINE).group(1)
        cases.append((num, cid))
    return cases


def find_latest_completed_run(primary: Path, fallback: Path | None, cid: str):
    for src_tag, root in (("new_opt", primary), ("reused_1203", fallback)):
        if root is None:
            continue
        cdir = root / cid
        if not cdir.is_dir():
            continue
        rdirs = sorted([p for p in cdir.iterdir() if p.is_dir() and (p / "final_result.json").exists()])
        if rdirs:
            return src_tag, rdirs[-1]
    return None, None


def load_reverify(short: str, num: str):
    p = REVERIFY_DIR / f"{short}_{num}_formal.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return p, data
    except Exception:
        return None


def sync_lightweight_case_dir(dst_dir: Path, rdir: Path):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("final_result.json", "events.jsonl", "baseline.json", "launcher_result.json"):
        src = rdir / fname
        if src.exists():
            shutil.copy2(src, dst_dir / fname)
    # Symlink raw_run -> /data2/...
    link = dst_dir / "raw_run"
    if link.is_symlink() or link.exists():
        if link.is_symlink() and link.resolve() == rdir.resolve():
            pass
        else:
            if link.is_dir() and not link.is_symlink():
                shutil.rmtree(link)
            else:
                link.unlink()
            link.symlink_to(rdir)
    else:
        link.symlink_to(rdir)

    # Copy small final candidate source files if present (skip build_output / binaries)
    cand_src = None
    for cand_guess in (rdir / "final" / "workspace" / "candidate", rdir / "final" / "candidate", rdir / "workspaces" / "worker_000" / "candidate"):
        if cand_guess.is_dir():
            cand_src = cand_guess
            break
    if cand_src is not None:
        cand_dst = dst_dir / "candidate"
        if cand_dst.exists():
            shutil.rmtree(cand_dst)
        def ignore_heavy(dirpath, names):
            ignored = []
            for n in names:
                if n in ("__pycache__", "build_output", ".benchmark_outputs") or n.endswith((".bin", ".so", ".o", ".a")):
                    ignored.append(n)
            return ignored
        shutil.copytree(cand_src, cand_dst, ignore=ignore_heavy)


def parse_reverify_metrics(rv: dict):
    # Handle evaluate.py --result JSON structure cleanly
    runs = rv.get("runs")
    if isinstance(runs, list) and runs:
        verdict_pass = (rv.get("verdict") == "PASS") and all(bool(r.get("passed")) for r in runs)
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
        lat = math.exp(math.fsum(math.log(x) for x in lats) / len(lats)) if len(lats) == len(runs) else None
        sp = math.exp(math.fsum(math.log(x) for x in sps) / len(sps)) if len(sps) == len(runs) else None
        ok = verdict_pass and isinstance(sp, (int, float)) and sp > 0
        return ok, sp, lat
    status = rv.get("status")
    corr = rv.get("correctness_status") or (rv.get("correctness") or {}).get("status")
    perf = rv.get("performance") or {}
    sp = rv.get("speedup") or rv.get("verified_speedup") or perf.get("speedup")
    lat = rv.get("latency_us") or rv.get("median_effective_us") or perf.get("median_effective_us") or perf.get("latency_us")
    ok = (status in ("pass", "completed", "ok") or corr == "pass") and isinstance(sp, (int, float)) and sp > 0
    return ok, sp, lat


def load_idle_reverify_map() -> dict[str, dict]:
    """Map resolved run_dir -> idle-reverify record (completed or failed) from E1 ledger."""
    ledger_p = NEW_QROOT / "parallel_runs_for_idle_reverify.jsonl"
    out: dict[str, dict] = {}
    if not ledger_p.is_file():
        return out
    for line in ledger_p.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if rec.get("experiment") == "E1" and rec.get("idle_reverify_status") in ("completed", "failed"):
            rd = rec.get("run_dir")
            if rd:
                out[str(Path(rd).resolve())] = rec
    return out


SHORT_TO_MODEL = {
    "ds": "deepseek-flash",
    "gpt": "gpt-6.2-sol",
    "mm4": "MiniMax-M4",
    "gpt63": "gpt-6.3-astra",
}


def main():
    REVERIFY_DIR.mkdir(parents=True, exist_ok=True)
    lock_p = FORMAL_ROOT / ".sync.lock"
    with lock_p.open("a", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            _sync_locked()
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def _sync_locked():
    idle_map = load_idle_reverify_map()
    cases = load_cases()
    summary_rows = []
    stats = {k: {"done": 0, "pass": 0, "fail": 0, "sps": [], "wall_m": 0.0} for k, *_ in TRACKS}

    for num, cid in cases:
        row = {"num": num, "case_id": cid}
        for short, display, subdir, primary, fallback in TRACKS:
            src_tag, rdir = find_latest_completed_run(primary, fallback, cid)
            if rdir is None:
                row[short] = None
                continue

            fr = json.loads((rdir / "final_result.json").read_text(encoding="utf-8"))
            st = fr.get("status")
            sp = fr.get("final_verified_speedup")
            lat = fr.get("final_verified_latency_us")
            hw = fr.get("hardware_actions_used")
            el_m = round((fr.get("elapsed_seconds") or 0) / 60.0, 1)
            err = fr.get("error_code") or ""
            note = src_tag

            # Apply formal reverification if present (e.g., ds #023, gpt #019)
            rv_pair = load_reverify(short, num)
            if rv_pair is not None:
                rv_path, rv_data = rv_pair
                ok, rv_sp, rv_lat = parse_reverify_metrics(rv_data)
                if ok:
                    st = "completed"
                    sp = rv_sp
                    lat = rv_lat
                    err = ""
                    note = f"{src_tag}+formal_reverified"

            # Apply idle-node Path-2 reverify from parallel ledger strictly matching this run_dir
            idle_rec = idle_map.get(str(rdir.resolve()))
            if idle_rec is not None:
                if idle_rec.get("idle_reverify_status") == "completed" and isinstance(idle_rec.get("idle_reverify_speedup"), (int, float)):
                    st = "completed"
                    sp = idle_rec["idle_reverify_speedup"]
                    lat = idle_rec["idle_reverify_ms"] * 1000.0 if isinstance(idle_rec.get("idle_reverify_ms"), (int, float)) else lat
                    err = ""
                    note = f"{src_tag}+idle_reverified"
                elif idle_rec.get("idle_reverify_status") == "failed":
                    st = "failed"
                    sp = None
                    lat = None
                    err = "idle_reverify_failed"
                    note = f"{src_tag}+idle_reverify_failed"

            case_dst = FORMAL_ROOT / subdir / f"{num}_{cid}"
            sync_lightweight_case_dir(case_dst, rdir)
            if rv_pair is not None:
                shutil.copy2(rv_pair[0], case_dst / "reverify_formal.json")

            is_pass = (st == "completed" and isinstance(sp, (int, float)) and sp > 0)
            stats[short]["done"] += 1
            stats[short]["wall_m"] += el_m
            if is_pass:
                stats[short]["pass"] += 1
                stats[short]["sps"].append(sp)
            else:
                stats[short]["fail"] += 1

            row[short] = {
                "status": "PASS" if is_pass else f"FAIL({err or st})",
                "speedup": round(sp, 4) if isinstance(sp, (int, float)) else None,
                "latency_us": round(lat, 2) if isinstance(lat, (int, float)) else None,
                "hw": hw,
                "elapsed_min": el_m,
                "source": note,
                "raw_run": str(rdir),
            }
        summary_rows.append(row)

    # Write summary.json
    out_json = {
        "updated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tracks": {},
        "cases": summary_rows,
    }
    for short, display, subdir, *_ in TRACKS:
        s = stats[short]
        gm = math.exp(sum(math.log(x) for x in s["sps"]) / len(s["sps"])) if s["sps"] else None
        am = sum(s["sps"]) / len(s["sps"]) if s["sps"] else None
        out_json["tracks"][short] = {
            "display": display,
            "completed": s["done"],
            "pass": s["pass"],
            "fail": s["fail"],
            "geomean_pass": round(gm, 4) if gm else None,
            "mean_pass": round(am, 4) if am else None,
            "total_hours": round(s["wall_m"] / 60.0, 2),
        }
    (FORMAL_ROOT / "summary.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Write summary.csv
    with (FORMAL_ROOT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "num", "case_id",
            "ds_status", "ds_speedup", "ds_hw", "ds_min", "ds_source",
            "gpt_status", "gpt_speedup", "gpt_hw", "gpt_min", "gpt_source",
            "mm4_status", "mm4_speedup", "mm4_hw", "mm4_min", "mm4_source",
            "gpt63_status", "gpt63_speedup", "gpt63_hw", "gpt63_min", "gpt63_source",
        ])
        for r in summary_rows:
            vals = [r["num"], r["case_id"]]
            for short in ("ds", "gpt", "mm4", "gpt63"):
                c = r[short]
                if c is None:
                    vals.extend(["", "", "", "", ""])
                else:
                    vals.extend([c["status"], c["speedup"] or "", c["hw"] or "", c["elapsed_min"], c["source"]])
            w.writerow(vals)

    # Write README.md
    md = [
        "# PTOBench-40 Formal Data (`basic` mode, `reasoning=high`)",
        "",
        f"- **Updated (UTC)**: `{out_json['updated_utc']}`",
        "- **Tracks**: `basic(deepseek-flash)`, `basic(gpt-6.2-sol)` (reusing 24 valid 12/03 runs + `#019` formal reverify + `#022` kept FAIL + 16 new runs), `basic(MiniMax-M4)`, `basic(gpt-6.3-astra)`",
        "- **Refresh command**: `python3 formal_data/sync_formal_data.py`",
        "",
        "## Track Summary",
        "",
        "| Track | Completed | PASS / FAIL | PASS Geomean | PASS Mean | Total Wall Time |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for short in ("ds", "gpt", "mm4", "gpt63"):
        t = out_json["tracks"][short]
        gm_s = f"**{t['geomean_pass']:.2f}x**" if t["geomean_pass"] else "-"
        am_s = f"{t['mean_pass']:.2f}x" if t["mean_pass"] else "-"
        md.append(f"| `{t['display']}` | {t['completed']} / 40 | {t['pass']} / {t['fail']} | {gm_s} | {am_s} | {t['total_hours']:.1f} h |")

    md.extend([
        "",
        "## Per-Case Results (`#001`–`#040`)",
        "",
        "| # | Case | `deepseek-flash` | `gpt-6.2-sol` | `MiniMax-M4` | `gpt-6.3-astra` |",
        "|---|---|---|---|---|---|",
    ])
    for r in summary_rows:
        cells = []
        for short in ("ds", "gpt", "mm4", "gpt63"):
            c = r[short]
            if c is None:
                cells.append("-")
            elif c["status"] == "PASS":
                tag = " ✓" if "reverified" in c["source"] else ""
                cells.append(f"**{c['speedup']:.2f}x**{tag} (`hw={c['hw']}, {c['elapsed_min']:.0f}m`)")
            else:
                cells.append(f"❌ `{c['status']}` (`hw={c['hw']}, {c['elapsed_min']:.0f}m`)")
        md.append(f"| #{r['num']} | `{r['case_id']}` | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")

    (FORMAL_ROOT / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Synced formal_data: ds={stats['ds']['done']}/40, gpt={stats['gpt']['done']}/40, mm4={stats['mm4']['done']}/40, gpt63={stats['gpt63']['done']}/40")


if __name__ == "__main__":
    main()
