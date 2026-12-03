"""Session-local Unix socket guard: Scoreboard, Champion snapshot/restore, and Profile digest."""
from __future__ import annotations

import grp, hashlib, json, os, shutil, socket, stat, threading
from pathlib import Path
from typing import Any
import file_tree
from modes.ptomni import profile_digest

_SKIP = frozenset({"__pycache__", ".toolchain_build", ".pytest_cache"})
_CLIENT_TIMEOUT = 5.0


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError): return None
def _read_events(root: Path) -> list[dict[str, Any]]:
    ledger = root / "events.jsonl"
    if not ledger.is_file(): return []
    out = []
    for line in ledger.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            item = json.loads(line) if line.strip() else None
            if isinstance(item, dict): out.append(item)
        except ValueError: continue
    return out
def _accepted(ev: dict[str, Any], action: str) -> bool:
    return ev.get("action") == action and ev.get("hardware_action") is not False and ev.get("state") != "rejected"
def _remaining(root: Path, ev: dict[str, Any], all_ev: list[dict[str, Any]]) -> int | str | None:
    raw_max = ((_read_json(root / "session.json") or {}).get("budget") or {}).get("max_hardware_actions")
    if raw_max == "unlimited": return "unlimited"
    if not isinstance(raw_max, int) or raw_max <= 0: return None
    used = ev["hardware_actions_used"] if isinstance(ev.get("hardware_actions_used"), int) else sum(1 for e in all_ev if e.get("hardware_action") is not False)
    return max(0, raw_max - used)
def _eval_outcome(ev: dict[str, Any]) -> tuple[bool, float | None]:
    obs = ev.get("observation") if isinstance(ev.get("observation"), dict) else {}
    res = ev.get("result") if isinstance(ev.get("result"), dict) else {}
    corr = str(ev.get("correctness_status") or obs.get("correctness") or res.get("correctness") or "").lower()
    passed = ev.get("exit_code") == 0 and ev.get("error_code") is None and corr in ("pass", "passed")
    lat = ev.get("latency_us") or obs.get("latency_us")
    if lat is None and isinstance(res.get("runs"), list) and res["runs"] and isinstance(res["runs"][0], dict):
        lat = res["runs"][0].get("median_effective_us")
    try: return passed, (float(lat) if lat is not None and float(lat) > 0 else None)
    except (TypeError, ValueError): return passed, None
def _has_deep_overlay(cand: Path) -> bool:
    for sub in ("ir_override", "toolchain"):
        if not (cand / sub).is_dir(): continue
        for parent, dirs, files in os.walk(cand / sub, followlinks=False):
            dirs[:] = [d for d in dirs if d not in _SKIP]
            if any(not (Path(parent) / n).is_symlink() and (Path(parent) / n).is_file() for n in files): return True
    return False


class GuardServer:
    """Broker-side JSON-lines Unix socket server for ptomni_guard.ts."""

    def __init__(self, session_root: Path, default_workspace: Path, socket_path: Path, state_dir: Path):
        self.session_root, self.default_workspace = Path(session_root).resolve(), Path(default_workspace).resolve()
        self.path, self.state_dir = Path(socket_path), Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.unlink(missing_ok=True)
        self._lock, self._stop = threading.Lock(), threading.Event()
        self._stagnant_streak = self._last_eval_seq = 0
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        dir_fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try: self._sock.bind(f"/proc/self/fd/{dir_fd}/{self.path.name}")
        finally: os.close(dir_fd)
        os.chown(self.path, -1, grp.getgrnam("ptobench-share").gr_gid); self.path.chmod(0o660)
        self._sock.listen(16); self._sock.settimeout(0.25)
        self._thread = threading.Thread(target=self._serve, name="ptomni-guard", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        try: self._sock.close()
        except OSError: pass
        self._thread.join(timeout=2.0); self.path.unlink(missing_ok=True)

    def _serve(self) -> None:
        while not self._stop.is_set():
            try: conn, _ = self._sock.accept()
            except socket.timeout: continue
            except OSError: break
            with conn:
                conn.settimeout(_CLIENT_TIMEOUT)
                try:
                    with conn.makefile("rb") as stream: raw = stream.readline(1024 * 1024)
                    if not raw: continue
                    req = json.loads(raw.decode("utf-8"))
                    reply = self._handle(req if isinstance(req, dict) else {})
                except Exception as exc:
                    reply = {"ok": False, "isError": True, "content": [{"type": "text", "text": f"Guard error: {exc}"}]}
                try: conn.sendall((json.dumps(reply, ensure_ascii=False) + "\n").encode("utf-8"))
                except OSError: pass

    def _resolve_ws(self, raw: Any) -> Path | None:
        ws_root = (self.session_root / "workspaces").resolve()
        target = self.default_workspace if (not isinstance(raw, str) or raw.strip() in ("", ".")) else (
            Path(raw.strip()) if Path(raw.strip()).is_absolute() else ws_root / raw.strip())
        try:
            res = target.resolve(strict=True)
            return res if len(res.relative_to(ws_root).parts) == 1 and (res / "candidate").is_dir() else None
        except (OSError, ValueError): return None
    def _snapshot(self, cand_src: Path, meta: dict[str, Any]) -> None:
        dst, tmp = self.state_dir / "champion_candidate", self.state_dir / f".champion_tmp_{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
        files = {}
        for parent, dirs, names in os.walk(cand_src, followlinks=False):
            dirs[:] = [d for d in sorted(dirs) if d not in _SKIP]
            rel_dir = Path(parent).relative_to(cand_src); (tmp / rel_dir).mkdir(parents=True, exist_ok=True)
            for name in sorted(names):
                sp = Path(parent) / name
                if sp.is_symlink() or not stat.S_ISREG(sp.lstat().st_mode): continue
                with file_tree.open_file(sp) as fd, os.fdopen(os.dup(fd), "rb") as stream: data = stream.read()
                (tmp / rel_dir / name).write_bytes(data)
                files[(rel_dir / name).as_posix()] = hashlib.sha256(data).hexdigest()
        shutil.rmtree(dst, ignore_errors=True); tmp.rename(dst)
        file_tree.atomic_bytes(self.state_dir / "champion.json", (json.dumps({**meta, "files": files}, indent=2) + "\n").encode(), mode=0o640)
    def _snapshot_source(self, ev: dict[str, Any], ws: Path) -> Path:
        raw = ev.get("source_snapshot")
        if isinstance(raw, str) and raw and not raw.startswith("/"):
            try:
                p = (self.session_root / raw / "candidate").resolve(strict=True)
                p.relative_to(self.session_root)
                if p.is_dir(): return p
            except (OSError, ValueError): pass
        return ws / "candidate"
    def _post_evaluate(self, req: dict[str, Any]) -> dict[str, Any]:
        all_ev = _read_events(self.session_root)
        evals = [e for e in all_ev if _accepted(e, "evaluate")]
        if not evals: return {"ok": True, "text": "[PTOmni Scoreboard] No completed evaluate event yet."}
        ev = evals[-1]; seq = int(ev.get("seq") or 0)
        ws = self._resolve_ws(ev.get("workspace") or req.get("workspace")) or self.default_workspace
        passed, lat = _eval_outcome(ev)
        rem = _remaining(self.session_root, ev, all_ev)
        champ = _read_json(self.state_dir / "champion.json")
        prev_best = float(champ["latency_us"]) if champ and champ.get("latency_us") else None
        is_new_best = passed and lat is not None and (prev_best is None or lat < prev_best)
        if seq > self._last_eval_seq:
            self._last_eval_seq = seq
            cand_src = self._snapshot_source(ev, ws)
            py_only = not _has_deep_overlay(cand_src)
            if is_new_best:
                self._snapshot(cand_src, {"seq": seq, "workspace": ws.name, "latency_us": lat, "content_sha256": ev.get("content_sha256")})
                champ = _read_json(self.state_dir / "champion.json")
            self._stagnant_streak = 0 if (not py_only or prev_best is None or (passed and lat is not None and lat <= prev_best * 0.98)) else self._stagnant_streak + 1
        cur = f"PASS {lat:.2f}us" if (passed and lat is not None) else f"FAIL ({ev.get('error_code') or ev.get('correctness_status') or 'error'})"
        champ_s = f"seq={champ['seq']} {champ['latency_us']:.2f}us ({champ['workspace']})" if champ else "none"
        lines = [f"[PTOmni Scoreboard] seq={seq} Current: {cur}{' *NEW CHAMPION*' if is_new_best else ''} | Champion: {champ_s} | Remaining Budget: {rem if rem is not None else 'unknown'}"]
        if self._stagnant_streak >= 3:
            lines.append("[Stagnation Nudge] 3 consecutive Python-only tries with <2% gain; dive into IR (`ptobench-toolchain lock-ir`) or C++/runtime overlays (`candidate/toolchain/` + `ptobench-toolchain build`).")
        if rem == 1 and champ and (not passed or lat is None or lat > float(champ["latency_us"])):
            lines.append(f"[FINAL BUDGET = 1 WARNING] Current candidate trails Champion ({champ['latency_us']:.2f}us); call `restore_champion` before your final action unless you have a verified fix.")
        return {"ok": True, "text": "\n".join(lines)}
    def _post_profile(self) -> dict[str, Any]:
        text, all_ev = profile_digest.format_profile_digest(self.session_root), _read_events(self.session_root)
        profs, evals = [e for e in all_ev if _accepted(e, "profile")], [e for e in all_ev if _accepted(e, "evaluate")]
        champ = _read_json(self.state_dir / "champion.json")
        if profs and champ and _remaining(self.session_root, profs[-1], all_ev) == 1:
            passed, lat = _eval_outcome(evals[-1]) if evals else (False, None)
            if not passed or lat is None or lat > float(champ["latency_us"]):
                text += f"\n[FINAL BUDGET = 1 WARNING] Current candidate trails Champion ({champ['latency_us']:.2f}us); call `restore_champion` before your final action unless you have a verified fix."
        return {"ok": True, "text": text}
    def _restore_champion(self, req: dict[str, Any]) -> dict[str, Any]:
        args = req.get("arguments") if isinstance(req.get("arguments"), dict) else {}
        ws = self._resolve_ws(args.get("workspace"))
        if ws is None: return {"isError": True, "content": [{"type": "text", "text": "Invalid target workspace inside Session."}]}
        champ, snap = _read_json(self.state_dir / "champion.json"), self.state_dir / "champion_candidate"
        if not champ or not snap.is_dir(): return {"isError": True, "content": [{"type": "text", "text": "No verified Champion snapshot exists yet."}]}
        gid, cand, count = grp.getgrnam("ptobench-share").gr_gid, ws / "candidate", 0
        with file_tree.open_directory(cand) as cand_fd:
            for child in list(cand.iterdir()):
                if child.name not in _SKIP: file_tree.remove_at(cand_fd, child.name)
        for parent, _, names in os.walk(snap, followlinks=False):
            dst_dir = cand / Path(parent).relative_to(snap); dst_dir.mkdir(parents=True, exist_ok=True)
            os.chown(dst_dir, -1, gid); dst_dir.chmod(0o2770)
            for name in names:
                dp = dst_dir / name
                file_tree.atomic_bytes(dp, (Path(parent) / name).read_bytes(), mode=0o660)
                os.chown(dp, -1, gid); count += 1
        return {"isError": False, "details": champ, "content": [{"type": "text", "text": f"Restored Champion (seq={champ['seq']}, latency={champ['latency_us']:.2f}us) into {ws.name}/candidate/ ({count} files)."}]}

    def _handle(self, req: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            action = req.get("action")
            if action == "registered":
                file_tree.atomic_bytes(self.state_dir / "guard_registration.json", (json.dumps({"names": req.get("names", []), "active_names": req.get("active_names", [])}, indent=2) + "\n").encode(), mode=0o640)
                reply: dict[str, Any] = {"ok": True}
            elif action == "post_evaluate": reply = self._post_evaluate(req)
            elif action == "post_profile": reply = self._post_profile()
            elif action == "restore_champion": reply = self._restore_champion(req)
            else: reply = {"ok": False, "isError": True, "content": [{"type": "text", "text": f"Unknown guard action: {action}"}]}
            with (self.state_dir / "guard_calls.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"action": action, "workspace": req.get("workspace"), "ok": reply.get("ok", not reply.get("isError"))}) + "\n")
            return reply
