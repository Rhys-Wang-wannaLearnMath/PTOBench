"""Mode-local combined-profile fixture session builder for basic_wiki-tool tests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

MODE = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
REAL_FIXTURES = FIXTURES / "real_single_card"


def fixture_session(
    root: Path,
    *,
    fixture_dir: Path = FIXTURES,
    artifact_subdir: str = "",
    include: set[str] | None = None,
    overrides: dict[str, bytes] | None = None,
    extra_artifacts: dict[str, bytes] | None = None,
    session_id: str = "fixture-session",
    candidate_sha256: str = "a" * 64,
):
    if str(MODE) not in sys.path:
        sys.path.insert(0, str(MODE))
    from pto_analyzer import ProfileRef

    include = include or {path.name for path in fixture_dir.iterdir() if path.is_file()}
    overrides = overrides or {}
    archive = root / "staging" / "action_000001" / "artifacts"
    archive.mkdir(parents=True)
    entries = []
    protected = {}
    for name in sorted(include):
        data = overrides[name] if name in overrides else (fixture_dir / name).read_bytes()
        relative = Path(artifact_subdir) / name
        path = archive / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        entries.append({"kind": "file", "path": relative.as_posix(), "sha256": digest})
        protected[relative.as_posix()] = {"kind": "file", "sha256": digest}
    for name, data in sorted((extra_artifacts or {}).items()):
        relative = Path(name)
        path = archive / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        entries.append({"kind": "file", "path": relative.as_posix(), "sha256": digest})
        protected[relative.as_posix()] = {"kind": "file", "sha256": digest}

    index_data = json.dumps({"event_seq": 1, "files": entries}).encode()
    (archive / "index.json").write_bytes(index_data)
    protected["index.json"] = {"kind": "file", "sha256": hashlib.sha256(index_data).hexdigest()}
    (root / "protection").mkdir()
    event = {
        "seq": 1,
        "action": "profile",
        "mode": "combined",
        "state": "completed",
        "integrity_passed": True,
        "attempt_id": 1,
        "case_id": "fixture.case",
        "content_sha256": candidate_sha256,
        "artifact_index": "staging/action_000001/artifacts/index.json",
        "profile_artifacts_path": "staging/action_000001/artifacts",
    }
    session_data = json.dumps({"session_id": session_id, "case_id": "fixture.case", "session_root": str(root)}).encode()
    event_data = (json.dumps(event) + "\n").encode()
    (root / "session.json").write_bytes(session_data)
    (root / "events.jsonl").write_bytes(event_data)
    manifest = {"roots": {
        "session": {"entries": {"": {"kind": "file", "sha256": hashlib.sha256(session_data).hexdigest()}}},
        "events": {"entries": {"": {"kind": "file", "sha256": hashlib.sha256(event_data).hexdigest()}}},
        "action_artifacts_1": {"entries": protected},
    }}
    (root / "protection" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return ProfileRef.from_event(root, 1)
