"""Self-contained pypto_wiki snapshot freezing, verification, and read-only archiving."""
from __future__ import annotations

import grp
import hashlib
import json
import os
from pathlib import Path
import stat

import file_tree


def inventory(root: Path) -> tuple[dict[str, str], list[str]]:
    root = Path(root)
    if not stat.S_ISDIR(root.lstat().st_mode):
        raise ValueError("Wiki root must be a directory, not a link or special node")
    files: dict[str, str] = {}
    directories = [""]
    for parent, children, names in os.walk(root, followlinks=False):
        for name in children:
            path = Path(parent) / name
            if not stat.S_ISDIR(path.lstat().st_mode):
                raise ValueError("Wiki contains a link or special node")
            directories.append(path.relative_to(root).as_posix())
        for name in names:
            path = Path(parent) / name
            if not stat.S_ISREG(path.lstat().st_mode):
                raise ValueError("Wiki contains a link or special node")
            files[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files, sorted(directories)


def _share_gid() -> int:
    return grp.getgrnam("ptobench-share").gr_gid


def readonly_archive(root: Path) -> None:
    """Lock a file or directory read-only, atomically re-owning foreign-UID files first."""
    root = Path(root)
    uid = os.getuid()
    gid = _share_gid()

    def lock_file(path: Path) -> None:
        st = path.lstat()
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing non-regular archive file: {path}")
        if st.st_uid != uid:
            file_tree.atomic_bytes(path, path.read_bytes(), mode=0o440)
            os.chown(path, -1, gid)
        else:
            path.chmod(0o440)

    st = root.lstat()
    if stat.S_ISREG(st.st_mode):
        lock_file(root)
        return
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"Refusing non-directory archive path: {root}")
    dirs: list[Path] = []
    for parent, children, names in os.walk(root, followlinks=False):
        dirs.append(Path(parent))
        for name in children:
            child = Path(parent) / name
            if not stat.S_ISDIR(child.lstat().st_mode):
                raise ValueError(f"Refusing link or special node in archive: {child}")
        for name in names:
            lock_file(Path(parent) / name)
    for directory in reversed(dirs):
        if directory.lstat().st_uid == uid:
            directory.chmod(0o550)


def freeze_wiki(source: Path, session_root: Path, workspace: Path) -> dict:
    source, session_root, workspace = Path(source), Path(session_root), Path(workspace)
    files, directories = inventory(source)
    if "INDEX.md" not in files:
        raise ValueError("Wiki INDEX.md is missing")
    snapshot = session_root / "method/resources/pypto_wiki"
    visible = workspace / ".mode_resources/pypto_wiki"
    if snapshot.exists() or snapshot.is_symlink() or visible.parent.exists() or visible.parent.is_symlink():
        raise ValueError("Wiki destinations already exist")
    gid = _share_gid()
    visible.parent.mkdir(mode=0o750)
    os.chown(visible.parent, -1, gid)
    visible.parent.chmod(0o750)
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
                raise ValueError("Wiki changed while freezing")
            path = target / relative
            path.write_bytes(data)
            os.chown(path, -1, gid)
            path.chmod(0o640)
    entries = [
        {
            "path": relative,
            "source_sha256": digest,
            "snapshot_sha256": hashlib.sha256((snapshot / relative).read_bytes()).hexdigest(),
            "visible_sha256": hashlib.sha256((visible / relative).read_bytes()).hexdigest(),
            "source_path": str(Path("pto_wiki/pypto_wiki") / relative),
            "snapshot_path": str(snapshot.relative_to(session_root) / relative),
            "visible_path": str(visible.relative_to(workspace) / relative),
        }
        for relative, digest in sorted(files.items())
    ]
    readonly_archive(snapshot)
    content_sha = hashlib.sha256(
        json.dumps({"files": files, "directories": directories}, sort_keys=True).encode()
    ).hexdigest()
    return {
        "schema_version": 1,
        "source": str(source),
        "snapshot_path": str(snapshot),
        "visible_path": str(visible.absolute()),
        "directories": directories,
        "files": entries,
        "content_sha256": content_sha,
    }


def verify_wiki(manifest: dict) -> dict:
    mismatches = []
    expected = {entry["path"]: entry["source_sha256"] for entry in manifest["files"]}
    for key in ("snapshot_path", "visible_path"):
        try:
            files, directories = inventory(Path(manifest[key]))
            if files != expected or directories != manifest["directories"]:
                mismatches.append(key)
        except (OSError, ValueError):
            mismatches.append(key)
    return {
        "unchanged": not mismatches,
        "mismatches": mismatches,
        "content_sha256": manifest["content_sha256"],
    }
