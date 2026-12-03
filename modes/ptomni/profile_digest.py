"""Self-contained Combined Profile -> concise <=18-line bottleneck scorecard."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re

_COMM_RE = re.compile(r"(?:allreduce|allgather|reducescatter|alltoall|hccl|broadcast|barrier|sync)", re.I)
_HINT_RE = re.compile(r"\[perf_hint\s+([A-Za-z0-9_-]+)\]")
_MEM_RE = re.compile(r"\b(UB|L1|L0[ABC]?|Mat|Vec|Acc)\b[^\n]{0,80}?(\d+(?:\.\d+)?)\s*(B|bytes|KB|KiB|MB|MiB)\b", re.I)


def _safe_under(root: Path, rel: str | None) -> Path | None:
    if not isinstance(rel, str) or not rel or rel.startswith("/"):
        return None
    try:
        base = root.resolve(strict=True)
        target = (base / rel).resolve(strict=True)
        target.relative_to(base)
        return target
    except (OSError, ValueError):
        return None


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _find_profile_event(session_root: Path, event_seq: int | None) -> dict | None:
    ledger = session_root / "events.jsonl"
    if not ledger.is_file():
        return None
    matched = None
    for raw in ledger.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw.strip():
            continue
        try:
            ev = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(ev, dict) or ev.get("action") != "profile":
            continue
        if event_seq is not None:
            if ev.get("seq") == event_seq:
                return ev
        else:
            matched = ev
    return matched


def _resolve_artifact_files(session_root: Path, event: dict) -> tuple[Path | None, list[Path]]:
    art_dir = _safe_under(session_root, event.get("profile_artifacts_path"))
    idx_path = _safe_under(session_root, event.get("artifact_index"))
    if art_dir is not None and art_dir.is_file():
        art_dir = art_dir.parent
    if art_dir is None and idx_path is not None and idx_path.is_file():
        art_dir = idx_path.parent
    if art_dir is None or not art_dir.is_dir():
        return None, []
    files: list[Path] = []
    if idx_path and idx_path.is_file():
        idx = _read_json(idx_path) or {}
        for item in idx.get("files") or ():
            if isinstance(item, dict) and item.get("kind", "file") == "file":
                p = _safe_under(art_dir, item.get("path"))
                if p and p.is_file():
                    files.append(p)
    if not files:
        files = sorted(p for p in art_dir.rglob("*") if p.is_file() and not p.is_symlink())
    return art_dir, files


def _merge_intervals(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    ordered = sorted(intervals)
    cur_s, cur_e = ordered[0]
    total = 0
    for s, e in ordered[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    return total + (cur_e - cur_s)


def _task_name_map(scope_dir: Path) -> dict[str, str]:
    callables: dict[str, str] = {}
    for nm_path in sorted(scope_dir.glob("name_map*.json")):
        data = _read_json(nm_path) or {}
        mapping = data.get("callable_id_to_name")
        if isinstance(mapping, dict):
            for k, v in mapping.items():
                if isinstance(v, str) and v:
                    callables[str(k)] = v
    task_names: dict[str, str] = {}
    deps = _read_json(scope_dir / "deps.json") or {}
    for task in deps.get("tasks") or ():
        if not isinstance(task, dict):
            continue
        tid = str(task.get("task_id", ""))
        kids = task.get("kernel_ids") or ()
        kid = next((k for k in kids if isinstance(k, int) and k >= 0), None)
        if tid and kid is not None:
            task_names[tid] = callables.get(str(kid), f"kernel_{kid}")
    return task_names


def _parse_swimlanes(files: list[Path]) -> dict:
    sw_files = [p for p in files if p.name == "chip_swimlane_records.json"]
    total_span_us = 0.0
    total_active_us = 0.0
    kernel_us: dict[str, float] = defaultdict(float)
    kernel_cnt: Counter[str] = Counter()
    valid_scopes = 0

    for sw_path in sw_files:
        data = _read_json(sw_path)
        if not data:
            continue
        meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
        freq = float(meta.get("clock_freq_hz") or 50_000_000)
        if freq <= 0:
            freq = 50_000_000.0
        names = _task_name_map(sw_path.parent)
        aicore_iv: list[tuple[int, int]] = []
        all_iv: list[tuple[int, int]] = []

        for row in data.get("aicore_tasks") or ():
            if not isinstance(row, list) or len(row) < 5:
                continue
            try:
                s, e = int(row[3]), int(row[4])
            except (TypeError, ValueError):
                continue
            if e <= s:
                continue
            aicore_iv.append((s, e))
            all_iv.append((s, e))
            tid = str(row[1])
            label = names.get(tid, f"task_{tid}")
            kernel_us[label] += (e - s) * 1e6 / freq
            kernel_cnt[label] += 1

        for row in data.get("aicpu_tasks") or ():
            if isinstance(row, list) and len(row) >= 4:
                try:
                    s, e = int(row[2]), int(row[3])
                    if e > s:
                        all_iv.append((s, e))
                except (TypeError, ValueError):
                    pass

        for phase_key in ("aicpu_scheduler_phases", "aicpu_orchestrator_phases"):
            for group in data.get(phase_key) or ():
                if not isinstance(group, list):
                    continue
                for ph in group:
                    if isinstance(ph, dict):
                        try:
                            s, e = int(ph["start_cycles"]), int(ph["end_cycles"])
                            if e > s:
                                all_iv.append((s, e))
                        except (KeyError, TypeError, ValueError):
                            pass

        if not all_iv:
            continue
        valid_scopes += 1
        span_cyc = max(e for _, e in all_iv) - min(s for s, _ in all_iv)
        active_cyc = _merge_intervals(aicore_iv)
        total_span_us += span_cyc * 1e6 / freq
        total_active_us += active_cyc * 1e6 / freq

    gap_us = max(0.0, total_span_us - total_active_us)
    gap_pct = (100.0 * gap_us / total_span_us) if total_span_us > 0 else 0.0
    total_k_us = sum(kernel_us.values())
    comm_us = sum(v for k, v in kernel_us.items() if _COMM_RE.search(k))
    comm_pct = (100.0 * comm_us / total_k_us) if total_k_us > 0 else 0.0
    if valid_scopes == 0:
        bottleneck = "UNAVAILABLE"
    elif comm_pct >= 35.0:
        bottleneck = "COMM_OR_SYNC_BOUND"
    elif gap_pct >= 35.0:
        bottleneck = "SCHEDULING_BOUND"
    else:
        bottleneck = "INCORE_BOUND"
    top_tasks = sorted(kernel_us.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
    return {
        "scopes": valid_scopes,
        "span_us": total_span_us,
        "active_us": total_active_us,
        "gap_us": gap_us,
        "gap_pct": gap_pct,
        "bottleneck": bottleneck,
        "total_k_us": total_k_us,
        "top_tasks": [(k, v, kernel_cnt[k]) for k, v in top_tasks],
    }


def _parse_pmu(files: list[Path]) -> dict[str, float] | None:
    totals: dict[str, int] = defaultdict(int)
    keys = (
        "pmu_total_cycles", "cube_busy_cycles", "vec_busy_cycles",
        "scalar_busy_cycles", "mte1_busy_cycles", "mte2_busy_cycles", "mte3_busy_cycles",
    )
    for pmu_path in [p for p in files if p.name == "pmu.csv"]:
        try:
            with pmu_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                for row in csv.DictReader(fh):
                    try:
                        tot = int(row.get("pmu_total_cycles") or 0)
                    except ValueError:
                        continue
                    if tot <= 0:
                        continue
                    for k in keys:
                        try:
                            totals[k] += max(0, int(row.get(k) or 0))
                        except ValueError:
                            pass
        except OSError:
            continue
    denom = totals["pmu_total_cycles"]
    if denom <= 0:
        return None
    mte = totals["mte1_busy_cycles"] + totals["mte2_busy_cycles"] + totals["mte3_busy_cycles"]
    return {
        "cube": 100.0 * totals["cube_busy_cycles"] / denom,
        "vec": 100.0 * totals["vec_busy_cycles"] / denom,
        "mte": 100.0 * mte / denom,
        "mte2": 100.0 * totals["mte2_busy_cycles"] / denom,
        "scalar": 100.0 * totals["scalar_busy_cycles"] / denom,
    }


def _parse_compiler_notes(files: list[Path]) -> tuple[list[str], list[str], float | None]:
    mem_peaks: dict[str, str] = {}
    hint_counts: Counter[str] = Counter()
    compile_s = None
    for p in files:
        if p.name == "memory_after_AllocateMemoryAddr.txt" or p.name.endswith("_after_AllocateMemoryAddr.py"):
            try:
                text = p.read_text(encoding="utf-8", errors="replace")[:65536]
            except OSError:
                continue
            for m in _MEM_RE.finditer(text):
                mem_peaks.setdefault(m.group(1).upper(), f"{m.group(2)}{m.group(3)}")
        elif p.name == "perf_hints.log":
            try:
                for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                    m = _HINT_RE.search(line)
                    if m:
                        hint_counts[m.group(1)] += 1
            except OSError:
                continue
        elif p.name == "pipeline_profile.json" and compile_s is None:
            data = _read_json(p) or {}
            if isinstance(data.get("total_seconds"), (int, float)):
                compile_s = float(data["total_seconds"])
    mem_items = [f"{k}={v}" for k, v in sorted(mem_peaks.items())[:4]]
    hint_items = [f"{k}x{c}" for k, c in hint_counts.most_common(3)]
    return mem_items, hint_items, compile_s


def format_profile_digest(session_root: Path | str, event_seq: int | None = None) -> str:
    root = Path(session_root)
    event = _find_profile_event(root, event_seq)
    if event is None:
        return "[PTOmni Profile Digest] No completed profile event found."
    art_dir, files = _resolve_artifact_files(root, event)
    if art_dir is None:
        return f"[PTOmni Profile Digest] seq={event.get('seq')} profile artifacts unavailable or invalid."

    sw = _parse_swimlanes(files)
    pmu = _parse_pmu(files)
    mem_items, hint_items, compile_s = _parse_compiler_notes(files)

    lines = [
        f"[PTOmni Profile Digest] seq={event.get('seq')} mode={event.get('mode', 'combined')} "
        f"scopes={sw['scopes']} bottleneck={sw['bottleneck']}"
    ]
    if sw["scopes"] > 0:
        active_pct = 100.0 - sw["gap_pct"]
        lines.append(
            f"  Span: {sw['span_us']:.1f}us | AICore active: {sw['active_us']:.1f}us ({active_pct:.1f}%) "
            f"| AICPU/dispatch gap: {sw['gap_us']:.1f}us ({sw['gap_pct']:.1f}%)"
        )
    else:
        lines.append("  Swimlane: unavailable or empty")

    if pmu is not None:
        lines.append(
            f"  PMU pipes: Cube={pmu['cube']:.1f}% Vec={pmu['vec']:.1f}% "
            f"MTE={pmu['mte']:.1f}% (MTE2={pmu['mte2']:.1f}%) Scalar={pmu['scalar']:.1f}%"
        )
    else:
        lines.append("  PMU pipes: unavailable")

    if mem_items or hint_items or compile_s is not None:
        parts = []
        if mem_items:
            parts.append("Mem(" + ", ".join(mem_items) + ")")
        if hint_items:
            parts.append("Hints(" + ", ".join(hint_items) + ")")
        if compile_s is not None:
            parts.append(f"Compile={compile_s:.2f}s")
        lines.append("  Compiler: " + " | ".join(parts))

    if sw["top_tasks"]:
        lines.append("  Top-3 tasks (sum core-time):")
        denom = sw["total_k_us"] or 1.0
        for idx, (name, dur_us, cnt) in enumerate(sw["top_tasks"], 1):
            share = 100.0 * dur_us / denom
            lines.append(f"    {idx}. {name}: {dur_us:.1f}us ({share:.1f}%, n={cnt})")
    return "\n".join(lines[:18])
