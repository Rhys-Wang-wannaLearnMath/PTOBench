"""Deterministic builder and SHA-256 verifier for libptobench_referee.so."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import common


NATIVE_SOURCE = Path(__file__).resolve().parent / "native" / "ptobench_referee.cpp"
DEFAULT_BUILD_DIR = Path(__file__).resolve().parent / ".build"
LIBRARY_NAME = "libptobench_referee.so"
STAMP_NAME = "libptobench_referee.stamp.json"
DEFAULT_CANN_LIB_DIR = "/usr/local/Ascend/cann-9.0.0/cann-9.0.0/lib64"


def resolve_cann_lib_dir(cann_lib_dir: str | Path | None = None) -> str:
    if cann_lib_dir is not None:
        return str(Path(cann_lib_dir).expanduser().resolve())
    cann_root = common.profile_values().get("cann_root") or "/usr/local/Ascend/cann-9.0.0/cann"
    candidate = (Path(cann_root) / "lib64").resolve()
    if (candidate / "libruntime.so").is_file():
        return str(candidate)
    return DEFAULT_CANN_LIB_DIR


def _build_key(source_sha256: str, cann_lib_dir: str) -> str:
    payload = json.dumps(
        {"source_sha256": source_sha256, "cann_lib_dir": cann_lib_dir, "flags": "O2-std17-Werror-v1"},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def ensure_built(
    *,
    build_dir: Path | None = None,
    cann_lib_dir: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Compile libptobench_referee.so deterministically and verify its SHA-256 stamp."""
    if not NATIVE_SOURCE.is_file():
        raise FileNotFoundError(f"referee source is missing: {NATIVE_SOURCE}")
    out_dir = DEFAULT_BUILD_DIR if build_dir is None else Path(build_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_path = out_dir / LIBRARY_NAME
    stamp_path = out_dir / STAMP_NAME
    lock_path = out_dir / ".referee_build.lock"

    resolved_cann_lib = resolve_cann_lib_dir(cann_lib_dir)
    source_sha = common.sha256_file(NATIVE_SOURCE)
    expected_key = _build_key(source_sha, resolved_cann_lib)

    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if not force and lib_path.is_file() and stamp_path.is_file():
            try:
                stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
                if (
                    stamp.get("build_key") == expected_key
                    and stamp.get("source_sha256") == source_sha
                    and stamp.get("binary_sha256") == common.sha256_file(lib_path)
                ):
                    return lib_path
            except (OSError, ValueError):
                pass

        with tempfile.NamedTemporaryFile(
            dir=out_dir, prefix=".libptobench_referee.", suffix=".so", delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)

        try:
            cmd = [
                "g++",
                "-O2",
                "-shared",
                "-fPIC",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fvisibility=hidden",
                f'-DPTOBENCH_CANN_LIB_DIR="{resolved_cann_lib}"',
                str(NATIVE_SOURCE),
                "-o",
                str(tmp_path),
                "-ldl",
                "-pthread",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"failed to compile {LIBRARY_NAME} (rc={proc.returncode}): "
                    f"{proc.stderr.strip() or proc.stdout.strip()}"
                )
            os.chmod(tmp_path, 0o555)
            tmp_path.replace(lib_path)
            binary_sha = common.sha256_file(lib_path)
            common.write_json(
                stamp_path,
                {
                    "schema_version": 1,
                    "build_key": expected_key,
                    "source_sha256": source_sha,
                    "cann_lib_dir": resolved_cann_lib,
                    "binary_sha256": binary_sha,
                },
            )
            return lib_path
        finally:
            tmp_path.unlink(missing_ok=True)


def verify_binary(lib_path: Path | None = None) -> str:
    """Verify libptobench_referee.so matches its source stamp and return its SHA-256."""
    path = ensure_built() if lib_path is None else Path(lib_path).resolve()
    stamp_path = path.parent / STAMP_NAME
    stamp = common.read_json(stamp_path)
    actual_sha = common.sha256_file(path)
    if stamp.get("binary_sha256") != actual_sha:
        raise RuntimeError(f"referee binary digest mismatch: {path}")
    return actual_sha
