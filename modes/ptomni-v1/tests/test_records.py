import importlib
import json
from pathlib import Path

import pytest

_m_66839 = importlib.import_module("modes.ptomni-v1.contracts")
RunState = _m_66839.RunState


ROOT = Path(__file__).resolve().parents[3]
FIXTURE = Path(__file__).parent / "fixtures/round_archive.json"


def records_api():
    assert (ROOT / "modes/ptomni-v1/records.py").is_file(), "Task 4 Run Records are missing"
    return importlib.import_module("modes.ptomni-v1.records")


@pytest.fixture
def archive(tmp_path):
    spec = json.loads(FIXTURE.read_text(encoding="utf-8"))
    session_root = tmp_path / "session"
    session_root.mkdir()
    (session_root / "session.json").write_text(json.dumps({
        "session_id": "fixture-session", "case_id": "fixture.case", "session_root": str(session_root),
    }), encoding="utf-8")
    _write_events(session_root, spec["baseline_events"])
    api = records_api()
    records = api.Records(session_root)
    records.initialize(RunState.from_dict(spec["run_state"]))
    return api, records, session_root, spec


def _write_events(root, events):
    path = root / "events.jsonl"
    previous = path.read_text(encoding="utf-8") if path.exists() else ""
    with path.open("w", encoding="utf-8") as stream:
        stream.write(previous)
        for event in events:
            stream.write(json.dumps(event, separators=(",", ":")) + "\n")


def _reach_curating(records, root, spec):
    records.start_round()
    records.write_round_plan(spec["round_plan"])
    records.advance("executing")
    _write_events(root, spec["committed_events"])
    recovered = records.recover()
    records.write_experiment(spec["experiment"])
    assert [ref["event_seq"] for ref in records.read_event_refs(0)] == [2, 3]
    records.advance("assembling")
    records.write_assembler_decision(spec["assembler_decision"])
    candidate = spec["experiment"]["candidate_ref"]
    records.advance("verifying")
    records.advance("curating", current_candidate=candidate, best_candidate=candidate)
    return recovered


def test_round_lifecycle_writes_contracts_and_keeps_old_round_memory(archive):
    _, records, root, spec = archive
    recovered = _reach_curating(records, root, spec)

    assert recovered["event_refs"] == [spec["experiment"]["profile_refs"][0], spec["experiment"]["evaluate_refs"][0]]
    assert records.read_round_plan(0) == spec["round_plan"]
    assert records.read_experiment(0, "Compute") == spec["experiment"]
    assert records.read_assembler_decision(0) == spec["assembler_decision"]

    records.append_case_memory(spec["curator_update"])
    records.advance("closed")
    round_dir = root / "method/ptomni/rounds/round_000"
    assert records.read_run_state().round_status == "closed"
    assert (round_dir / "event_refs.jsonl").is_file()
    memory_before = (root / "method/ptomni/CASE_MEMORY.md").read_text(encoding="utf-8")
    plan_before = (round_dir / "round_plan.json").read_bytes()

    records.start_round()
    next_plan = json.loads(json.dumps(spec["round_plan"]))
    next_plan.update(round_id=1, parent_candidate_ref=spec["experiment"]["candidate_ref"],
                     selected_tuners=["Compute"],
                     tuner_tasks={"Compute": spec["round_plan"]["tuner_tasks"]["Compute"]})
    records.write_round_plan(next_plan)
    records.advance("executing")
    records.advance("assembling")
    records.write_assembler_decision(spec["assembler_decision"])
    records.advance("verifying")
    records.advance("curating")
    next_update = {**spec["curator_update"], "round_id": 1,
                   "updated_summary": "Round 1 retains the passing Candidate for further investigation.",
                   "round_entry": "The existing candidate remains the next Parent.",
                   "source_refs": ["rounds/round_001/round_plan.json", "fixture-session:3"]}
    records.append_case_memory(next_update)

    assert records.read_run_state().round == 1
    assert (round_dir / "round_plan.json").read_bytes() == plan_before
    memory_after = (root / "method/ptomni/CASE_MEMORY.md").read_text(encoding="utf-8")
    assert "<!-- round:000:start -->" in memory_after
    assert "Compute changed the mapping" in memory_after
    assert "<!-- round:001:start -->" in memory_after
    assert "Round 1 retains the passing Candidate" in memory_after
    assert memory_after != memory_before


def test_case_memory_accepts_structured_curator_fields(archive):
    _, records, root, spec = archive
    _reach_curating(records, root, spec)
    update = {**spec["curator_update"],
              "updated_summary": {"best_candidate": "worker_001", "status": "pass"},
              "round_entry": {"changes": ["structured handoff"], "evidence": {"latency": 1.0}}}

    records.append_case_memory(update)

    saved = json.loads((root / "method/ptomni/rounds/round_000/curator/update.json").read_text())
    assert saved["updated_summary"] == update["updated_summary"]
    assert saved["round_entry"] == update["round_entry"]
    memory = records.read_case_memory()
    assert '"best_candidate": "worker_001"' in memory
    assert '"structured handoff"' in memory


def test_case_memory_preserves_curator_markers_and_workspace_sources(archive):
    _, records, root, spec = archive
    _reach_curating(records, root, spec)
    source = root / "workspaces/worker_001/candidate.py"
    source.parent.mkdir(parents=True)
    source.write_text("candidate", encoding="utf-8")
    update = {**spec["curator_update"],
              "updated_summary": "<!-- current-summary:start -->\nkept\n<!-- current-summary:end -->",
              "round_entry": "<!-- round:000:start --> retained",
              "source_refs": ["workspaces/worker_001/candidate.py"]}

    records.append_case_memory(update)

    saved = json.loads((root / "method/ptomni/rounds/round_000/curator/update.json").read_text())
    assert saved["updated_summary"] == update["updated_summary"]
    assert saved["round_entry"] == update["round_entry"]
    memory = records.read_case_memory()
    assert update["updated_summary"] in memory
    assert update["round_entry"] in memory
    assert "- `workspaces/worker_001/candidate.py`" in memory


def test_stage_order_and_duplicate_writes_are_strict_and_idempotent(archive):
    api, records, _, spec = archive
    records.start_round()

    with pytest.raises(api.RecordsError, match="planning"):
        records.advance("assembling")
    records.write_round_plan(spec["round_plan"])
    records.write_round_plan(spec["round_plan"])
    changed = json.loads(json.dumps(spec["round_plan"]))
    changed["problem_statement"] = "conflicting overwrite"
    with pytest.raises(api.RecordsError, match="already exists"):
        records.write_round_plan(changed)

    records.advance("executing")
    with pytest.raises(api.RecordsError, match="assembling"):
        records.advance("verifying")


def test_recovery_imports_committed_events_and_resumes_only_curator(archive):
    _, records, root, spec = archive
    _reach_curating(records, root, spec)

    recovered = records.recover()
    assert recovered["resume"] == "curator"
    assert recovered["replay_actions"] == []
    assert [ref["event_seq"] for ref in recovered["event_refs"]] == [2, 3]
    assert records.recover()["event_refs"] == recovered["event_refs"]

    records.append_case_memory(spec["curator_update"])
    assert records.recover()["resume"] == "close_round"
    records.advance("closed")
    assert records.recover()["replay_actions"] == []


def test_committed_event_references_must_match_the_session_ledger(archive):
    api, records, _, spec = archive
    records.start_round()
    bad_ref = dict(spec["experiment"]["evaluate_refs"][0], event_seq=99)

    with pytest.raises(api.RecordsError, match="does not match a committed Event"):
        records.record_event(bad_ref)


def test_failed_evaluate_without_mode_is_recorded_as_clean_event(archive):
    _, records, root, spec = archive
    records.start_round()
    records.write_round_plan(spec["round_plan"])
    records.advance("executing")
    _write_events(root, spec["committed_events"])
    failed = {
        "run_id": "fixture-session", "seq": 4, "action": "evaluate", "mode": None,
        "workspace": "worker_001",
        "content_sha256": spec["experiment"]["candidate_ref"]["candidate_sha256"],
        "exit_code": 1, "error_code": "action_failed", "hardware_action": True,
        "action_started": True, "integrity_passed": True, "correctness_status": "not_run",
        "result": None, "state": "completed",
    }
    _write_events(root, [failed])
    reference = {
        "session_id": "fixture-session", "case_id": "fixture.case", "event_seq": 4,
        "action": "evaluate", "state": "completed", "integrity_passed": True,
        "correctness_status": "not_run", "workspace_id": "worker_001",
        "candidate_sha256": failed["content_sha256"], "mode": "clean",
    }

    assert records.record_event(reference) == reference
    assert records.read_event_refs(0)[-1] == reference


def test_writing_results_persists_their_committed_event_refs(archive):
    _, records, root, spec = archive
    records.start_round()
    records.write_round_plan(spec["round_plan"])
    records.advance("executing")
    _write_events(root, spec["committed_events"])

    records.write_experiment(spec["experiment"])

    assert [ref["event_seq"] for ref in records.read_event_refs(0)] == [2, 3]


def test_recovery_does_not_import_event_history_from_a_previous_round(archive):
    _, records, root, spec = archive
    _reach_curating(records, root, spec)
    records.append_case_memory(spec["curator_update"])
    records.advance("closed")
    records.start_round()

    assert records.recover()["event_refs"] == []


def test_unverified_candidate_cannot_become_current_or_best(archive):
    api, records, _, spec = archive
    records.start_round()
    records.write_round_plan(spec["round_plan"])
    records.advance("executing")
    records.advance("assembling")
    records.write_assembler_decision({
        "selected_candidate_ref": None,
        "selected_workspace_ref": None,
        "source_candidates": [spec["run_state"]["current_candidate"]],
        "composition_attempted": False,
        "composition_workspace_ref": None,
        "composition_evaluate_ref": None,
        "decision_reason": "No verified candidate is available.",
        "evidence_refs": [],
        "next_parent_candidate_ref": None,
        "status": "incomplete",
    })
    records.advance("verifying")
    candidate = spec["experiment"]["candidate_ref"]

    with pytest.raises(api.RecordsError, match="no passing Evaluate Event"):
        records.advance("curating", current_candidate=candidate, best_candidate=candidate)


def test_case_memory_write_failure_is_atomic_and_leaves_round_curating(archive, monkeypatch):
    api, records, root, spec = archive
    _reach_curating(records, root, spec)
    memory = root / "method/ptomni/CASE_MEMORY.md"
    old = memory.read_bytes()
    replace = api.os.replace

    def fail_memory_replace(source, destination):
        if Path(destination) == memory:
            raise OSError("simulated storage failure")
        return replace(source, destination)

    monkeypatch.setattr(api.os, "replace", fail_memory_replace)
    with pytest.raises(OSError, match="simulated storage failure"):
        records.append_case_memory(spec["curator_update"])

    assert memory.read_bytes() == old
    assert records.read_run_state().round_status == "curating"
    assert records.recover()["resume"] == "write_case_memory"


def test_curator_source_must_be_a_regular_in_run_file(archive):
    api, records, root, spec = archive
    _reach_curating(records, root, spec)
    update = {**spec["curator_update"], "source_refs": ["workspaces/missing/candidate.py"]}

    with pytest.raises(api.RecordsError, match="does not point to an in-Run record"):
        records.append_case_memory(update)


def test_records_refuse_a_symlinked_round_archive_directory(archive, tmp_path):
    api, records, root, _ = archive
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "method/ptomni/rounds").symlink_to(outside, target_is_directory=True)

    with pytest.raises(api.RecordsError, match="symlink"):
        records.start_round()
    assert list(outside.iterdir()) == []


def test_initialize_repairs_missing_initial_memory_without_replacing_run_state(archive):
    _, records, root, spec = archive
    state_path = root / "method/ptomni/run_state.json"
    previous_state = state_path.read_bytes()
    memory = root / "method/ptomni/CASE_MEMORY.md"
    memory.unlink()

    records.initialize(RunState.from_dict(spec["run_state"]))

    assert state_path.read_bytes() == previous_state
    assert "No rounds recorded." in memory.read_text(encoding="utf-8")


def test_interrupted_atomic_state_write_keeps_old_state_and_recovers_round_start(archive, monkeypatch):
    api, records, root, _ = archive
    old_state = (root / "method/ptomni/run_state.json").read_bytes()
    replace = api.os.replace
    failed = False

    def fail_run_state_replace(source, destination):
        nonlocal failed
        if Path(destination).name == "run_state.json" and not failed:
            failed = True
            raise OSError("simulated crash before state commit")
        return replace(source, destination)

    monkeypatch.setattr(api.os, "replace", fail_run_state_replace)
    with pytest.raises(OSError, match="simulated crash"):
        records.start_round()

    assert (root / "method/ptomni/run_state.json").read_bytes() == old_state
    assert list((root / "method/ptomni").glob("run_state.json.*.tmp"))
    monkeypatch.setattr(api.os, "replace", replace)
    records.start_round()
    assert records.read_run_state().round_status == "planning"


def test_corrupt_run_state_json_fails_closed(archive):
    api, records, root, _ = archive
    (root / "method/ptomni/run_state.json").write_text("{truncated", encoding="utf-8")

    with pytest.raises(api.RecordsError, match="invalid JSON"):
        records.read_run_state()
