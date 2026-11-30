"""Frozen, bounded Wiki access with hash verification and source provenance."""
from __future__ import annotations

import hashlib
import grp
import json
import os
import re
import stat
from pathlib import Path, PurePosixPath
from typing import Any


class WikiError(ValueError):
    """Wiki snapshot or query is invalid."""


_WORD = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def inventory(root: str | Path) -> tuple[dict[str, str], list[str]]:
    root = Path(root)
    try:
        if not stat.S_ISDIR(root.lstat().st_mode):
            raise WikiError("Wiki root must be a regular directory")
    except OSError as error:
        raise WikiError("Wiki source is unavailable") from error
    files: dict[str, str] = {}
    directories = [""]
    for parent, children, names in os.walk(root, followlinks=False):
        for name in children:
            path = Path(parent) / name
            if not stat.S_ISDIR(path.lstat().st_mode):
                raise WikiError("Wiki contains a link or special node")
            directories.append(path.relative_to(root).as_posix())
        for name in names:
            path = Path(parent) / name
            if not stat.S_ISREG(path.lstat().st_mode):
                raise WikiError("Wiki contains a link or special node")
            files[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files, sorted(directories)


def _check_no_symlink(path: Path, boundary: Path) -> None:
    current = boundary
    try:
        parts = path.relative_to(boundary).parts
    except ValueError as error:
        raise WikiError("Wiki destination escapes its owner") from error
    for part in parts:
        current = current / part
        if current.is_symlink():
            raise WikiError("Wiki destination contains a symbolic link")


def freeze_wiki(source: str | Path, session_root: str | Path, workspace: str | Path) -> dict:
    source, session_root, workspace = map(Path, (source, session_root, workspace))
    files, directories = inventory(source)
    if "INDEX.md" not in files:
        raise WikiError("Wiki INDEX.md is missing")
    snapshot = session_root / "method/resources/pypto_wiki"
    visible = workspace / ".mode_resources/pypto_wiki"
    _check_no_symlink(snapshot, session_root)
    _check_no_symlink(visible, workspace)
    if snapshot.exists() or visible.parent.exists():
        raise WikiError("Wiki destinations already exist")
    try:
        gid = grp.getgrnam("ptobench-share").gr_gid
    except KeyError as error:
        raise WikiError("Wiki reader group is unavailable") from error
    visible.parent.mkdir(mode=0o750)
    os.chown(visible.parent, -1, gid)
    visible.parent.chmod(0o750)
    entries = []
    for target in (snapshot, visible):
        target.parent.mkdir(parents=True, exist_ok=True)
        for relative in directories:
            path = target / relative
            path.mkdir(exist_ok=True)
            os.chown(path, -1, gid)
            path.chmod(0o750)
        for relative, digest in files.items():
            data = (source / relative).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise WikiError("Wiki changed while freezing")
            path = target / relative
            path.write_bytes(data)
            os.chown(path, -1, gid)
            path.chmod(0o640)
    for relative, digest in sorted(files.items()):
        entries.append({
            "path": relative, "source_sha256": digest,
            "snapshot_sha256": hashlib.sha256((snapshot / relative).read_bytes()).hexdigest(),
            "visible_sha256": hashlib.sha256((visible / relative).read_bytes()).hexdigest(),
            "source_path": str(Path("pto_wiki/pypto_wiki") / relative),
            "snapshot_path": str(snapshot.relative_to(session_root) / relative),
            "visible_path": str(visible.relative_to(workspace) / relative),
        })
    readonly(snapshot)
    content_sha256 = hashlib.sha256(json.dumps(
        {"files": files, "directories": directories}, sort_keys=True).encode()).hexdigest()
    return {"schema_version": 1, "source": str(source), "snapshot_path": str(snapshot),
            "visible_path": str(visible.absolute()), "directories": directories,
            "files": entries, "content_sha256": content_sha256}


def readonly(root: str | Path) -> None:
    files, directories = inventory(root)
    for relative in files:
        (Path(root) / relative).chmod(0o440)
    for relative in reversed(directories):
        (Path(root) / relative).chmod(0o550)


def verify_wiki(manifest: dict) -> dict:
    mismatches = []
    expected = {entry["path"]: entry["source_sha256"] for entry in manifest["files"]}
    for key in ("snapshot_path", "visible_path"):
        try:
            files, directories = inventory(manifest[key])
            if files != expected or directories != manifest["directories"]:
                mismatches.append(key)
        except (OSError, ValueError, KeyError, TypeError):
            mismatches.append(key)
    return {"unchanged": not mismatches, "mismatches": mismatches,
            "content_sha256": manifest["content_sha256"]}


class WikiReader:
    def __init__(self, manifest: dict, *, exposure_log: str | Path | None = None):
        if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
            raise WikiError("Wiki manifest schema is invalid")
        self.manifest = manifest
        self.root = Path(manifest.get("snapshot_path", ""))
        self.exposure_log = Path(exposure_log) if exposure_log is not None else None
        entries = manifest.get("files")
        if not isinstance(entries, list) or any(
                not isinstance(item, dict) or set(item) != {
                    "path", "source_sha256", "snapshot_sha256", "visible_sha256",
                    "source_path", "snapshot_path", "visible_path",
                } for item in entries):
            raise WikiError("Wiki manifest file list is invalid")
        self._entries = {item["path"]: item for item in entries}
        if len(self._entries) != len(entries):
            raise WikiError("Wiki manifest has duplicate paths")
        if self.exposure_log is not None:
            session_root = self.root.parents[2]
            try:
                self.exposure_log.absolute().relative_to(session_root / "method/ptomni")
            except ValueError as error:
                raise WikiError("Wiki exposure log must stay inside method/ptomni") from error

    def search(self, query: str, context: dict[str, Any] | None = None, *,
               limit: int = 3, max_chars: int = 2400) -> dict:
        if not isinstance(query, str) or not query.strip():
            raise WikiError("Wiki query must be nonempty text")
        if not isinstance(context, (dict, type(None))):
            raise WikiError("Wiki applicability context must be an object")
        if type(limit) is not int or not 1 <= limit <= 10:
            raise WikiError("Wiki result limit must be between 1 and 10")
        if type(max_chars) is not int or not 1 <= max_chars <= 12000:
            raise WikiError("Wiki excerpt limit must be between 1 and 12000 characters")
        if not self._verify_snapshot():
            return self._record(query, {"status": "corrupt", "hits": [], "source_refs": [],
                                        "snapshot_sha256": self.manifest.get("content_sha256")})

        query_terms = set(_WORD.findall(query.casefold()))
        index = (self.root / "INDEX.md").read_text(encoding="utf-8")
        index_targets = self._index_targets(index, query_terms)
        scored = []
        for relative in self._entries:
            if relative == "INDEX.md" or not relative.lower().endswith(".md"):
                continue
            path = self._safe_snapshot_path(relative)
            text = path.read_text(encoding="utf-8")
            terms = set(_WORD.findall((relative + " " + text).casefold()))
            score = len(query_terms & terms)
            if score == 0:
                continue
            if index_targets and not self._is_index_selected(relative, index_targets):
                continue
            applicability = self._applicability(text, context or {})
            if applicability == "mismatch":
                continue
            entry = self._entries[relative]
            scored.append((score, relative, text, entry, applicability))

        if not scored:
            all_matches = self._matching_paths(query_terms)
            status = "not_applicable" if all_matches else "no_match"
            return self._record(query, {"status": status, "hits": [], "source_refs": [],
                                        "snapshot_sha256": self.manifest["content_sha256"]})

        scored.sort(key=lambda item: (-item[0], item[1]))
        remaining = max_chars
        hits = []
        for score, relative, text, entry, applicability in scored[:limit]:
            excerpt = self._excerpt(text, query_terms, remaining)
            if not excerpt:
                break
            hit = {
                "source_ref": relative,
                "source_path": entry["source_path"],
                "source_sha256": entry["source_sha256"],
                "snapshot_sha256": entry["snapshot_sha256"],
                "applicability": applicability,
                "relevance": score,
                "excerpt": excerpt,
            }
            hits.append(hit)
            remaining -= len(excerpt)
            if remaining <= 0:
                break
        result = {
            "status": "ok" if hits else "no_match", "hits": hits,
            "source_refs": [hit["source_ref"] for hit in hits],
            "snapshot_sha256": self.manifest["content_sha256"],
        }
        return self._record(query, result)

    def _verify_snapshot(self) -> bool:
        try:
            files, directories = inventory(self.root)
        except (OSError, ValueError):
            return False
        expected = {path: item.get("source_sha256") for path, item in self._entries.items()}
        if files != expected or directories != self.manifest.get("directories"):
            return False
        if any(item.get("snapshot_sha256") != files.get(path)
               for path, item in self._entries.items()):
            return False
        digest = hashlib.sha256(json.dumps({"files": expected, "directories": directories},
                                           sort_keys=True).encode()).hexdigest()
        return digest == self.manifest.get("content_sha256")

    def _safe_snapshot_path(self, relative: str) -> Path:
        path = PurePosixPath(relative)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise WikiError("Wiki manifest contains an unsafe relative path")
        current = self.root
        for part in path.parts:
            current = current / part
            if current.is_symlink():
                raise WikiError("Wiki snapshot contains a symbolic link")
        return current

    @staticmethod
    def _index_targets(index: str, query_terms: set[str]) -> set[str]:
        targets = set()
        for line in index.splitlines():
            links = _LINK.findall(line)
            line_terms = set(_WORD.findall(line.casefold()))
            if query_terms & line_terms:
                targets.update(target for _, target in links if not target.startswith(("http:", "https:")))
        return targets

    @staticmethod
    def _is_index_selected(relative: str, targets: set[str]) -> bool:
        path = PurePosixPath(relative)
        return any(relative == target or target.endswith("/README.md")
                   and relative.startswith(str(PurePosixPath(target).parent) + "/")
                   for target in targets)

    @staticmethod
    def _applicability(text: str, context: dict[str, Any]) -> str:
        heading = next((line for line in text.splitlines() if line.lower().startswith("> **local reading edition:**")), "")
        if not heading:
            return "unspecified"
        baseline = heading.casefold()
        checked = False
        for key, aliases in (("device", ("device", "hardware", "architecture")),
                             ("cann_version", ("cann_version", "cann")),
                             ("ptoas_version", ("ptoas_version", "ptoas")),
                             ("pypto_version", ("pypto_version", "pypto"))):
            supplied = next((context[name] for name in aliases if context.get(name) is not None), None)
            if supplied is None:
                continue
            checked = True
            normalized = str(supplied).casefold().replace("ascend", "").strip()
            if normalized and normalized not in baseline:
                if key == "device" and normalized.startswith("910b") and "910b" in baseline:
                    continue
                return "mismatch"
        return "matched" if checked else "unspecified"

    def _matching_paths(self, query_terms: set[str]) -> list[str]:
        matches = []
        for relative in self._entries:
            if relative == "INDEX.md" or not relative.endswith(".md"):
                continue
            text = self._safe_snapshot_path(relative).read_text(encoding="utf-8")
            if query_terms & set(_WORD.findall((relative + " " + text).casefold())):
                matches.append(relative)
        return matches

    @staticmethod
    def _excerpt(text: str, query_terms: set[str], limit: int) -> str:
        if limit <= 0:
            return ""
        lines = text.splitlines()
        selected = [line.strip() for line in lines if line.strip() and
                    (not query_terms or query_terms & set(_WORD.findall(line.casefold())))]
        if not selected:
            selected = [line.strip() for line in lines if line.strip()]
        excerpt = "\n".join(selected)
        return excerpt[:limit].rstrip()

    def _record(self, query: str, result: dict) -> dict:
        if self.exposure_log is not None:
            if self.exposure_log.is_symlink():
                raise WikiError("Wiki exposure log cannot be a symbolic link")
            for parent in self.exposure_log.parents:
                if parent.exists() and parent.is_symlink():
                    raise WikiError("Wiki exposure log path cannot contain a symbolic link")
            row = {"query": query, "status": result["status"], "source_refs": result["source_refs"],
                   "snapshot_sha256": result.get("snapshot_sha256")}
            self.exposure_log.parent.mkdir(parents=True, exist_ok=True)
            with self.exposure_log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
        return result
