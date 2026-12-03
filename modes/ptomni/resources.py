"""Self-contained pypto_wiki snapshot freezing, verification, and read-only archiving."""
from __future__ import annotations

import grp, hashlib, json, os, stat
from pathlib import Path
import file_tree


def inventory(root: Path) -> tuple[dict[str, str], list[str]]:
    root = Path(root)
    if not stat.S_ISDIR(root.lstat().st_mode):
        raise ValueError("Wiki root must be a directory, not a link or special node")
    files, dirs = {}, [""]
    for parent, children, names in os.walk(root, followlinks=False):
        for name in children:
            p = Path(parent) / name
            if not stat.S_ISDIR(p.lstat().st_mode): raise ValueError("Wiki contains a link or special node")
            dirs.append(p.relative_to(root).as_posix())
        for name in names:
            p = Path(parent) / name
            if not stat.S_ISREG(p.lstat().st_mode): raise ValueError("Wiki contains a link or special node")
            files[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return files, sorted(dirs)


def readonly_archive(root: Path) -> None:
    """Lock a file or directory read-only, atomically re-owning foreign-UID files first."""
    root, uid, gid = Path(root), os.getuid(), grp.getgrnam("ptobench-share").gr_gid

    def lock_file(p: Path) -> None:
        st = p.lstat()
        if not stat.S_ISREG(st.st_mode): raise ValueError(f"Refusing non-regular archive file: {p}")
        if st.st_uid != uid:
            with file_tree.open_file(p) as fd, os.fdopen(os.dup(fd), "rb") as s: data = s.read()
            file_tree.atomic_bytes(p, data, mode=0o440); os.chown(p, -1, gid)
        else:
            p.chmod(0o440)

    st = root.lstat()
    if stat.S_ISREG(st.st_mode): lock_file(root); return
    if not stat.S_ISDIR(st.st_mode): raise ValueError(f"Refusing non-directory archive path: {root}")
    dirs: list[Path] = []
    for parent, children, names in os.walk(root, followlinks=False):
        dirs.append(Path(parent))
        for name in children:
            if not stat.S_ISDIR((Path(parent) / name).lstat().st_mode):
                raise ValueError(f"Refusing link or special node in archive: {name}")
        for name in names: lock_file(Path(parent) / name)
    for d in reversed(dirs):
        if d.lstat().st_uid == uid: d.chmod(0o550)


def freeze_wiki(source: Path, session_root: Path, workspace: Path) -> dict:
    source, session_root, workspace = Path(source), Path(session_root), Path(workspace)
    files, dirs = inventory(source)
    if "INDEX.md" not in files: raise ValueError("Wiki INDEX.md is missing")
    snapshot, visible = session_root / "method/resources/pypto_wiki", workspace / ".mode_resources/pypto_wiki"
    if snapshot.exists() or snapshot.is_symlink() or visible.parent.exists() or visible.parent.is_symlink():
        raise ValueError("Wiki destinations already exist")
    gid = grp.getgrnam("ptobench-share").gr_gid
    visible.parent.mkdir(mode=0o750); os.chown(visible.parent, -1, gid); visible.parent.chmod(0o750)
    for target in (snapshot, visible):
        target.parent.mkdir(parents=True, exist_ok=True)
        for rel in dirs:
            p = target / rel; p.mkdir(exist_ok=True); os.chown(p, -1, gid); p.chmod(0o750)
        for rel, dig in files.items():
            data = (source / rel).read_bytes()
            if hashlib.sha256(data).hexdigest() != dig: raise ValueError("Wiki changed while freezing")
            p = target / rel; p.write_bytes(data); os.chown(p, -1, gid); p.chmod(0o640)
    entries = [
        {"path": rel, "source_sha256": dig,
         "snapshot_sha256": hashlib.sha256((snapshot / rel).read_bytes()).hexdigest(),
         "visible_sha256": hashlib.sha256((visible / rel).read_bytes()).hexdigest(),
         "source_path": str(Path("pto_wiki/pypto_wiki") / rel),
         "snapshot_path": str(snapshot.relative_to(session_root) / rel),
         "visible_path": str(visible.relative_to(workspace) / rel)}
        for rel, dig in sorted(files.items())
    ]
    readonly_archive(snapshot)
    sha = hashlib.sha256(json.dumps({"files": files, "directories": dirs}, sort_keys=True).encode()).hexdigest()
    return {"schema_version": 1, "source": str(source), "snapshot_path": str(snapshot),
            "visible_path": str(visible.absolute()), "directories": dirs, "files": entries, "content_sha256": sha}


def verify_wiki(manifest: dict) -> dict:
    mismatches, expected = [], {e["path"]: e["source_sha256"] for e in manifest["files"]}
    for key in ("snapshot_path", "visible_path"):
        try:
            files, dirs = inventory(Path(manifest[key]))
            if files != expected or dirs != manifest["directories"]: mismatches.append(key)
        except (OSError, ValueError):
            mismatches.append(key)
    return {"unchanged": not mismatches, "mismatches": mismatches, "content_sha256": manifest["content_sha256"]}
