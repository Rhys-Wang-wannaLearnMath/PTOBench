"""Self-contained Combined Profile -> concise <=18-line bottleneck scorecard."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv, json, re
from pathlib import Path

_COMM_RE = re.compile(r"(?:allreduce|allgather|reducescatter|alltoall|hccl|broadcast|barrier|sync)", re.I)
_HINT_RE = re.compile(r"\[perf_hint\s+([A-Za-z0-9_-]+)\]")
_MEM_RE = re.compile(r"\b(UB|L1|L0[ABC]?|Mat|Vec|Acc)\b[^\n]{0,80}?(\d+(?:\.\d+)?)\s*(B|bytes|KB|KiB|MB|MiB)\b", re.I)
_ALLOC_RE = re.compile(r"pl\.Mem\.(UB|L1|L0[ABC]?|Mat|Vec|Acc)\s*,\s*(\d+)\b", re.I)


def _safe_under(root: Path, rel: str | None) -> Path | None:
    if not isinstance(rel, str) or not rel or rel.startswith("/"): return None
    try:
        base = root.resolve(strict=True); target = (base / rel).resolve(strict=True)
        target.relative_to(base); return target
    except (OSError, ValueError): return None
def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError): return None
def _find_profile_event(root: Path, event_seq: int | None) -> dict | None:
    ledger = root / "events.jsonl"
    if not ledger.is_file(): return None
    matched = None
    for raw in ledger.read_text(encoding="utf-8", errors="replace").splitlines():
        try: ev = json.loads(raw) if raw.strip() else None
        except ValueError: continue
        if isinstance(ev, dict) and ev.get("action") == "profile" and ev.get("hardware_action") is not False and ev.get("state") != "rejected":
            if event_seq is not None and ev.get("seq") == event_seq: return ev
            if event_seq is None: matched = ev
    return matched
def _resolve_files(root: Path, event: dict) -> tuple[Path | None, list[Path]]:
    art_dir, idx = _safe_under(root, event.get("profile_artifacts_path")), _safe_under(root, event.get("artifact_index"))
    if art_dir and art_dir.is_file(): art_dir = art_dir.parent
    if art_dir is None and idx and idx.is_file(): art_dir = idx.parent
    if not art_dir or not art_dir.is_dir(): return None, []
    files = [p for item in ((_read_json(idx) or {}).get("files") or ())
             if isinstance(item, dict) and item.get("kind", "file") == "file"
             for p in (_safe_under(art_dir, item.get("path")),) if p and p.is_file()] if idx and idx.is_file() else []
    return art_dir, files or sorted(p for p in art_dir.rglob("*") if p.is_file() and not p.is_symlink())
def _merge_intervals(intervals: list[tuple[int, int]]) -> int:
    if not intervals: return 0
    ordered = sorted(intervals)
    cur_s, cur_e, total = ordered[0][0], ordered[0][1], 0
    for s, e in ordered[1:]:
        if s <= cur_e: cur_e = max(cur_e, e)
        else: total += cur_e - cur_s; cur_s, cur_e = s, e
    return total + (cur_e - cur_s)
def _task_names(scope_dir: Path) -> dict[str, str]:
    callables = {}
    for p in sorted(scope_dir.glob("name_map*.json")):
        m = (_read_json(p) or {}).get("callable_id_to_name")
        if isinstance(m, dict): callables.update({str(k): v for k, v in m.items() if isinstance(v, str) and v})
    names = {}
    for t in (_read_json(scope_dir / "deps.json") or {}).get("tasks") or ():
        if isinstance(t, dict) and t.get("task_id") is not None and isinstance(t.get("kernel_ids"), list):
            kid = next((k for k in t["kernel_ids"] if isinstance(k, int) and k >= 0), None)
            if kid is not None: names[str(t["task_id"])] = callables.get(str(kid), f"kernel_{kid}")
    return names


def _parse_swimlanes(files: list[Path]) -> dict:
    span_us = active_us = 0.0
    kernel_us, kernel_cnt, scopes = defaultdict(float), Counter(), 0
    for sw_path in (p for p in files if p.name == "chip_swimlane_records.json"):
        data = _read_json(sw_path)
        if not data: continue
        meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
        try: freq = float(meta.get("clock_freq_hz") or 50_000_000)
        except (TypeError, ValueError): freq = 50_000_000.0
        freq = freq if freq > 0 else 50_000_000.0
        names, aicore_iv, all_iv = _task_names(sw_path.parent), [], []
        for row in data.get("aicore_tasks") or ():
            if isinstance(row, list) and len(row) >= 5:
                try: s, e = int(row[3]), int(row[4])
                except (TypeError, ValueError): continue
                if e > s:
                    aicore_iv.append((s, e)); all_iv.append((s, e))
                    lbl = names.get(str(row[1]), f"task_{row[1]}")
                    kernel_us[lbl] += (e - s) * 1e6 / freq; kernel_cnt[lbl] += 1
        for row in data.get("aicpu_tasks") or ():
            if isinstance(row, list) and len(row) >= 4:
                try:
                    s, e = int(row[2]), int(row[3])
                    if e > s: all_iv.append((s, e))
                except (TypeError, ValueError): pass
        for key in ("aicpu_scheduler_phases", "aicpu_orchestrator_phases"):
            for grp_list in data.get(key) or ():
                for ph in (grp_list if isinstance(grp_list, list) else ()):
                    if isinstance(ph, dict):
                        try:
                            s, e = int(ph["start_cycles"]), int(ph["end_cycles"])
                            if e > s: all_iv.append((s, e))
                        except (KeyError, TypeError, ValueError): pass
        if all_iv:
            scopes += 1
            span_us += (max(e for _, e in all_iv) - min(s for s, _ in all_iv)) * 1e6 / freq
            active_us += _merge_intervals(aicore_iv) * 1e6 / freq
    gap_us = max(0.0, span_us - active_us)
    gap_pct = (100.0 * gap_us / span_us) if span_us > 0 else 0.0
    total_k = sum(kernel_us.values())
    comm_pct = (100.0 * sum(v for k, v in kernel_us.items() if _COMM_RE.search(k)) / total_k) if total_k > 0 else 0.0
    bn = ("UNAVAILABLE" if not scopes else "COMM_OR_SYNC_BOUND" if comm_pct >= 35.0
          else "SCHEDULING_BOUND" if gap_pct >= 35.0 else "INCORE_BOUND")
    top = [(k, v, kernel_cnt[k]) for k, v in sorted(kernel_us.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]
    return {"scopes": scopes, "span_us": span_us, "active_us": active_us, "gap_us": gap_us,
            "gap_pct": gap_pct, "bottleneck": bn, "total_k_us": total_k, "top_tasks": top}
def _parse_pmu(files: list[Path]) -> dict[str, float] | None:
    keys = ("pmu_total_cycles", "cube_busy_cycles", "vec_busy_cycles", "scalar_busy_cycles",
            "mte1_busy_cycles", "mte2_busy_cycles", "mte3_busy_cycles")
    totals: dict[str, int] = defaultdict(int)
    for p in (f for f in files if f.name == "pmu.csv"):
        try:
            with p.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                for row in csv.DictReader(fh):
                    try:
                        if int(row.get("pmu_total_cycles") or 0) <= 0: continue
                    except ValueError: continue
                    for k in keys:
                        try: totals[k] += max(0, int(row.get(k) or 0))
                        except ValueError: pass
        except OSError: continue
    d = totals["pmu_total_cycles"]
    if d <= 0: return None
    mte = totals["mte1_busy_cycles"] + totals["mte2_busy_cycles"] + totals["mte3_busy_cycles"]
    return {"cube": 100.0 * totals["cube_busy_cycles"] / d, "vec": 100.0 * totals["vec_busy_cycles"] / d,
            "mte": 100.0 * mte / d, "mte2": 100.0 * totals["mte2_busy_cycles"] / d, "scalar": 100.0 * totals["scalar_busy_cycles"] / d}
def _parse_compiler(files: list[Path]) -> tuple[list[str], list[str], float | None]:
    mem, peaks, hints, compile_s = {}, {}, Counter(), None
    for p in files:
        try:
            if p.name == "memory_after_AllocateMemoryAddr.txt" or p.name.endswith("_after_AllocateMemoryAddr.py"):
                txt = p.read_text(encoding="utf-8", errors="replace")[:65536]
                for m in _MEM_RE.finditer(txt): mem.setdefault(m.group(1).upper(), f"{m.group(2)}{m.group(3)}")
                for m in _ALLOC_RE.finditer(txt):
                    bank, sz = m.group(1).upper(), int(m.group(2))
                    if sz > peaks.get(bank, 0): peaks[bank] = sz
            elif p.name == "perf_hints.log":
                for m in _HINT_RE.finditer(p.read_text(encoding="utf-8", errors="replace")): hints[m.group(1)] += 1
            elif p.name == "pipeline_profile.json" and compile_s is None:
                val = (_read_json(p) or {}).get("total_seconds")
                if isinstance(val, (int, float)): compile_s = float(val)
        except OSError: continue
    for b, sz in peaks.items(): mem.setdefault(b, f"{sz / 1024:.1f}KB" if sz >= 1024 else f"{sz}B")
    return [f"{k}={v}" for k, v in sorted(mem.items())[:4]], [f"{k}x{c}" for k, c in hints.most_common(3)], compile_s


def format_profile_digest(session_root: Path | str, event_seq: int | None = None) -> str:
    event = _find_profile_event(Path(session_root), event_seq)
    if event is None: return "[PTOmni Profile Digest] No completed profile event found."
    art_dir, files = _resolve_files(Path(session_root), event)
    if art_dir is None: return f"[PTOmni Profile Digest] seq={event.get('seq')} profile artifacts unavailable or invalid."
    sw, pmu, (mem, hints, compile_s) = _parse_swimlanes(files), _parse_pmu(files), _parse_compiler(files)
    lines = [
        f"[PTOmni Profile Digest] seq={event.get('seq')} mode={event.get('mode', 'combined')} scopes={sw['scopes']} bottleneck={sw['bottleneck']}",
        (f"  Span: {sw['span_us']:.1f}us | AICore active: {sw['active_us']:.1f}us ({100.0 - sw['gap_pct']:.1f}%) | AICPU/dispatch gap: {sw['gap_us']:.1f}us ({sw['gap_pct']:.1f}%)"
         if sw["scopes"] > 0 else "  Swimlane: unavailable or empty"),
        (f"  PMU pipes: Cube={pmu['cube']:.1f}% Vec={pmu['vec']:.1f}% MTE={pmu['mte']:.1f}% (MTE2={pmu['mte2']:.1f}%) Scalar={pmu['scalar']:.1f}%"
         if pmu else "  PMU pipes: unavailable"),
    ]
    comp = ([f"Mem({', '.join(mem)})"] if mem else []) + ([f"Hints({', '.join(hints)})"] if hints else []) + ([f"Compile={compile_s:.2f}s"] if compile_s is not None else [])
    if comp: lines.append("  Compiler: " + " | ".join(comp))
    if sw["top_tasks"]:
        lines.append("  Top-3 tasks (sum core-time):")
        denom = sw["total_k_us"] or 1.0
        lines.extend(f"    {i}. {n.splitlines()[0]}: {d:.1f}us ({100.0 * d / denom:.1f}%, n={c})" for i, (n, d, c) in enumerate(sw["top_tasks"], 1))
    return "\n".join("\n".join(lines).splitlines()[:18])
