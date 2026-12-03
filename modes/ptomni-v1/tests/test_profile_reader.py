import importlib
import hashlib
import json
from pathlib import Path

import pytest

_m_66839 = importlib.import_module("modes.ptomni-v1.contracts")
EventRef = _m_66839.EventRef
_m_28458 = importlib.import_module("modes.ptomni-v1.pto_analyzer.tests.test_toolset")
fixture_session = _m_28458.fixture_session


def _event_ref(root):
    events_path = root / "events.jsonl"
    row = json.loads(events_path.read_text().splitlines()[0])
    row["workspace"] = "worker_000"
    row["correctness_status"] = "not_run"
    events_path.write_text(json.dumps(row) + "\n")
    protection_path = root / "protection/manifest.json"
    manifest = json.loads(protection_path.read_text())
    manifest["roots"]["events"]["entries"][""]["sha256"] = hashlib.sha256(events_path.read_bytes()).hexdigest()
    protection_path.write_text(json.dumps(manifest))
    return EventRef.from_dict({
        "session_id": row.get("run_id", "fixture-session"), "case_id": row.get("case_id", "fixture.case"),
        "event_seq": row["seq"], "action": row["action"], "state": row["state"],
        "integrity_passed": row["integrity_passed"], "correctness_status": "not_run",
        "workspace_id": row.get("workspace", "worker_000"),
        "candidate_sha256": row["content_sha256"], "mode": row["mode"],
    })


def test_profile_reader_is_bound_to_event_and_returns_bounded_provenance(tmp_path):
    _m_39819 = importlib.import_module("modes.ptomni-v1.profile_reader")
    ProfileReader = _m_39819.ProfileReader

    root = tmp_path / "session"
    profile = fixture_session(root)
    ref = _event_ref(root)
    archive = root / "staging/action_000001/artifacts/perf_hints.log"
    original_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    log = root / "method/ptomni/profile_reads.jsonl"
    reader = ProfileReader(root, allowed_events=[ref], audit_path=log)

    first = reader.read(ref, "perf_hints.log", limit=32)
    second = reader.read(ref, "perf_hints.log", limit=32, cursor=first["next_cursor"])

    assert first["status"] == second["status"] == "present"
    assert first["source_ref"] == second["source_ref"] == "perf_hints.log"
    assert first["profile"]["event_id"] == profile.event_id
    assert first["sha256"] == original_hash
    assert len(first["content"]) <= 32
    assert first["content"] + second["content"]
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == 2
    assert all(row["event_id"] == profile.event_id for row in rows)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == original_hash


def test_profile_reader_rejects_unbound_events_and_unsafe_selectors(tmp_path):
    _m_51982 = importlib.import_module("modes.ptomni-v1.profile_reader")
    ProfileReadError = _m_51982.ProfileReadError
    ProfileReader = _m_51982.ProfileReader

    root = tmp_path / "session"
    fixture_session(root)
    reader = ProfileReader(root, allowed_events=[_event_ref(root)])

    with pytest.raises(ProfileReadError, match="authorized"):
        reader.read(EventRef.from_dict({**_event_ref(root).to_dict(), "event_seq": 2}), "perf_hints.log")
    with pytest.raises(ProfileReadError, match="selector"):
        reader.read(_event_ref(root), "../events.jsonl")
    with pytest.raises(ProfileReadError, match="selector"):
        reader.read(_event_ref(root), "/etc/passwd")


def test_profile_reader_reports_empty_missing_and_corrupt_artifacts(tmp_path):
    _m_51263 = importlib.import_module("modes.ptomni-v1.profile_reader")
    ProfileReader = _m_51263.ProfileReader

    empty_root = tmp_path / "empty"
    fixture_session(empty_root, include={"perf_hints.log"}, overrides={"perf_hints.log": b""})
    empty_ref = _event_ref(empty_root)
    empty = ProfileReader(empty_root).read(empty_ref, "perf_hints.log")
    assert empty["status"] == "empty"
    assert empty["content"] == ""

    root = tmp_path / "corrupt"
    fixture_session(root, include={"perf_hints.log"})
    ref = _event_ref(root)
    artifact = root / "staging/action_000001/artifacts/perf_hints.log"
    artifact.write_text("tampered")
    bad = ProfileReader(root).read(ref, "perf_hints.log")
    assert bad["status"] == "invalid_data"
    assert bad["content"] is None

    assert ProfileReader(root).read(ref, "not-indexed.json")["status"] == "no_match"


def test_profile_reader_paginates_matching_artifacts_without_exposing_roots(tmp_path):
    _m_71238 = importlib.import_module("modes.ptomni-v1.profile_reader")
    ProfileReader = _m_71238.ProfileReader

    root = tmp_path / "session"
    fixture_session(root, include={"deps.json", "chip_swimlane_records.json"})
    ref = _event_ref(root)
    reader = ProfileReader(root)

    first = reader.read(ref, "*.json", limit=40)
    assert first["status"] == "present"
    assert first["source_ref"] == "chip_swimlane_records.json"
    assert "staging" not in json.dumps(first)
    pages = [first]
    cursor = first["next_cursor"]
    while cursor:
        page = reader.read(ref, "*.json", limit=40, cursor=cursor)
        pages.append(page)
        cursor = page["next_cursor"]
    assert {page["source_ref"] for page in pages} == {"chip_swimlane_records.json", "deps.json"}
    assert all(len(page["content"]) <= 40 for page in pages if page["content"] is not None)


def test_profile_reader_tool_exposes_only_authorized_events_and_audits_calls(tmp_path):
    _m_71706 = importlib.import_module("modes.ptomni-v1.profile_reader")
    ProfileReaderToolAdapter = _m_71706.ProfileReaderToolAdapter

    root = tmp_path / "session"
    fixture_session(root)
    ref = _event_ref(root)
    adapter = ProfileReaderToolAdapter(root, [ref])

    specs = adapter.specifications()
    assert [spec["name"] for spec in specs] == ["ptomni_profile_read"]
    result = adapter.call("ptomni_profile_read", {
        "event_seq": ref.event_seq, "selector": "perf_hints.log", "limit": 32,
    })
    assert result["profile"]["event_id"] == ref.event_id
    assert len(result["content"]) <= 32
    with pytest.raises(PermissionError, match="authorized"):
        adapter.call("ptomni_profile_read", {
            "event_seq": ref.event_seq + 1, "selector": "perf_hints.log",
        })
    assert (root / "method/ptomni/profile_reads.jsonl").is_file()


def test_tuner_profile_reader_discovers_new_profile_from_its_workspace(tmp_path):
    import shutil

    _m_49672 = importlib.import_module("modes.ptomni-v1.profile_reader")
    TunerProfileReaderToolAdapter = _m_49672.TunerProfileReaderToolAdapter

    root = tmp_path / "session"
    fixture_session(root)
    parent_ref = _event_ref(root)
    first = json.loads((root / "events.jsonl").read_text().splitlines()[0])
    source = root / "staging/action_000001/artifacts"
    destination = root / "staging/action_000002/artifacts"
    shutil.copytree(source, destination)
    index_path = destination / "index.json"
    index = json.loads(index_path.read_text())
    index["event_seq"] = 2
    index_path.write_text(json.dumps(index))
    manifest_path = root / "protection/manifest.json"
    protection = json.loads(manifest_path.read_text())
    entries = dict(protection["roots"]["action_artifacts_1"]["entries"])
    entries["index.json"]["sha256"] = hashlib.sha256(index_path.read_bytes()).hexdigest()
    protection["roots"]["action_artifacts_2"] = {"entries": entries}
    second = {
        **first, "seq": 2, "workspace": "worker_001", "content_sha256": "b" * 64,
        "attempt_id": 2, "artifact_index": "staging/action_000002/artifacts/index.json",
        "profile_artifacts_path": "staging/action_000002/artifacts",
    }
    events_path = root / "events.jsonl"
    events_path.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n")
    protection["roots"]["events"]["entries"][""]["sha256"] = hashlib.sha256(events_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(protection))

    adapter = TunerProfileReaderToolAdapter(root, [parent_ref], "worker_001")
    result = adapter.call("ptomni_profile_read", {"event_seq": 2, "selector": "perf_hints.log"})

    assert result["profile"]["event_id"] == "fixture-session:2"
    assert result["profile"]["candidate_sha256"] == "b" * 64
    assert result["status"] == "present"
