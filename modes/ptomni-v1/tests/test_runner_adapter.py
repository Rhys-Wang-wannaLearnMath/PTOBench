import importlib
import json
import os
from pathlib import Path
import sys

import pytest

_m_64780 = importlib.import_module("modes.ptomni-v1.contracts")
RoundPlan = _m_64780.RoundPlan
RunState = _m_64780.RunState
WorkspaceRef = _m_64780.WorkspaceRef


ROOT = Path(__file__).resolve().parents[3]
FIXTURE = Path(__file__).parent / "fixtures/round_archive.json"
RESULTS = Path(__file__).parent / "fixtures/ptobench_results.json"


def adapter_api():
    assert (ROOT / "modes/ptomni-v1/runner_adapter.py").is_file(), "Task 5 RunnerAdapter is missing"
    return importlib.import_module("modes.ptomni-v1.runner_adapter")


@pytest.fixture
def adapter_context(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "evaluator"))
    bench_workspace = importlib.import_module("workspace")
    contract_fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    root = tmp_path / "session"
    workspace_root = root / "workspaces/worker_000"
    candidate = workspace_root / "candidate"
    candidate.mkdir(parents=True)
    (candidate / "kernel.py").write_text("kernel = 1\n", encoding="utf-8")
    context = workspace_root / ".benchmark_context"
    context.mkdir()
    (context / "workspace.json").write_text(json.dumps({
        "case_id": "fixture.case", "workspace": str(workspace_root), "parent_workspace": None,
    }), encoding="utf-8")
    manifest = bench_workspace.source_manifest(workspace_root)
    source = contract_fixture["run_state"]
    for key in ("current_candidate", "best_candidate"):
        source[key]["candidate_sha256"] = manifest["content_sha256"]
    state = RunState.from_dict(source)
    plan_data = contract_fixture["round_plan"]
    plan_data["parent_candidate_ref"]["candidate_sha256"] = manifest["content_sha256"]
    plan = RoundPlan.from_dict(plan_data, run_state=state)
    record = {
        "session_id": state.session_id,
        "case_id": state.case_ref.case_id,
        "session_root": str(root),
        "status": "running",
        "exploration_closed": False,
        "budget": {"max_hardware_actions": 4, "finish_actions": 1},
        "usage": {"hardware_actions": 0, "finish_actions": 0},
        "profile_strategy": "combined",
        "profiling_modes": ["combined"],
        "workspaces": {"worker_000": {"path": "workspaces/worker_000", "parent": None}},
    }
    root.mkdir(exist_ok=True)
    (root / "session.json").write_text(json.dumps(record), encoding="utf-8")
    (root / "events.jsonl").write_text("", encoding="utf-8")
    fake_cli = tmp_path / "fake_ptobench.py"
    fake_cli.write_text(FAKE_CLI, encoding="utf-8")
    fake_cli.chmod(0o755)
    adapter = adapter_api().RunnerAdapter(
        root, state, plan, command=(sys.executable, str(fake_cli)),
    )
    parent = WorkspaceRef.from_dict(contract_fixture["run_state"]["case_ref"] | {
        "workspace_id": "worker_000", "parent_workspace_id": None, "owner": "host", "round_id": 0,
    })
    return adapter, parent, state, plan, root, manifest


FAKE_CLI = r'''import hashlib, json, os, shutil, sys
from pathlib import Path

root = Path(os.environ["PTOBENCH_SESSION_ROOT"])
record_path = root / "session.json"
record = json.loads(record_path.read_text())
action, workspace_arg = sys.argv[1:]
workspace = Path(workspace_arg).resolve()
workspace_id = workspace.name
scenario = os.environ.get("PTOMNI_FAKE_SCENARIO", "pass")
if action == "fork":
    scenario = "pass"
results = json.loads(Path(os.environ["PTOMNI_FAKE_RESULTS"]).read_text())
response = dict(results["scenarios"][scenario])
events_path = root / "events.jsonl"
events = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
seq = len(events) + 1
child = None
if action == "fork":
    child_id = f"worker_{max(int(item[8:]) for item in record['workspaces']) + 1:03d}"
    child = root / "workspaces" / child_id
    shutil.copytree(workspace, child)
    child_context = child / ".benchmark_context" / "workspace.json"
    child_context.write_text(json.dumps({"case_id": record["case_id"], "workspace": str(child),
                                        "parent_workspace": str(workspace)}))
    record["workspaces"][child_id] = {"path": f"workspaces/{child_id}", "parent": workspace_id}
    record_path.write_text(json.dumps(record))
    workspace_id = child_id
    response["workspace"] = str(child)
elif scenario == "rejected":
    response["workspace"] = str(workspace)
else:
    response["workspace"] = str(workspace)
if os.environ.get("PTOMNI_FAKE_FOREIGN_PATH"):
    response["workspace"] = os.environ["PTOMNI_FAKE_FOREIGN_PATH"]

candidate = workspace / "candidate"
files = []
for path in sorted(candidate.rglob("*")):
    if path.is_file():
        files.append({"path": path.relative_to(candidate).as_posix(),
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
serialized = json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
digest = hashlib.sha256(serialized).hexdigest()
hardware_action = action in {"profile", "evaluate"} and scenario != "rejected"
if hardware_action:
    record["usage"]["hardware_actions"] += 1
    record_path.write_text(json.dumps(record))
response["event_seq"] = seq
event = {
    "run_id": record["session_id"], "seq": seq, "action": action,
    "mode": "combined" if action == "profile" else "clean" if action == "evaluate" else None,
    "workspace": workspace_id,
    "content_sha256": digest if hardware_action else None,
    "exit_code": response["exit_code"], "error_code": response["error_code"],
    "hardware_action": hardware_action, "action_started": hardware_action,
    "integrity_passed": response["integrity_passed"], "repaired_paths": [],
    "result": {}, "snapshot_id": None, "hardware_actions_used": record["usage"]["hardware_actions"],
    "state": "rejected" if scenario == "rejected" else "completed",
    "correctness_status": "pass" if action == "evaluate" and scenario == "pass" else
                          "fail" if action == "evaluate" and scenario == "failure" else
                          "unavailable" if scenario == "interrupted" else "not_run",
    "latency_us": response["latency_us"],
}
if os.environ.get("PTOMNI_FAKE_FOREIGN_WORKSPACE"):
    event["workspace"] = "worker_777"
if not os.environ.get("PTOMNI_FAKE_NO_EVENT"):
    with events_path.open("a") as stream:
        stream.write(json.dumps(event) + "\n")
if os.environ.get("PTOMNI_FAKE_STALE_SEQ"):
    response["event_seq"] = max(1, seq - 1)
if scenario == "malformed":
    print("not json")
else:
    print(json.dumps(response))
raise SystemExit(response["exit_code"])
'''


def test_fake_cli_actions_preserve_event_identity_and_do_not_retry(adapter_context, monkeypatch):
    adapter, parent, _, _, root, expected_manifest = adapter_context
    monkeypatch.setenv("PTOMNI_FAKE_RESULTS", str(RESULTS))

    profile = adapter.profile(parent, {"role": "Host", "action": "parent_profile"})
    fork = adapter.fork(parent, "Compute", 0)
    candidate = adapter.evaluate(fork, {"role": "Compute", "action": "tuner_evaluate"})
    repeated = adapter.evaluate(fork, {"role": "Compute", "action": "tuner_evaluate"})

    assert profile.status == "PASS"
    assert profile.event_ref.event_seq == 1
    assert profile.event_ref.mode == "combined"
    assert fork.workspace_id == "worker_001"
    assert candidate.event_ref.event_seq == 3
    assert candidate.event_ref.candidate_sha256 == expected_manifest["content_sha256"]
    assert candidate.source_manifest["content_sha256"] == expected_manifest["content_sha256"]
    assert repeated.event_ref.event_seq == 4
    assert len((root / "events.jsonl").read_text(encoding="utf-8").splitlines()) == 4


def test_tuner_can_profile_its_assigned_candidate(adapter_context, monkeypatch):
    adapter, parent, _, _, root, expected_manifest = adapter_context
    monkeypatch.setenv("PTOMNI_FAKE_RESULTS", str(RESULTS))

    fork = adapter.fork(parent, "Compute", 0)
    profile = adapter.profile(fork.workspace_ref, {"role": "Compute", "action": "tuner_profile"})

    assert profile.status == "PASS"
    assert profile.event_ref.action == "profile"
    assert profile.event_ref.workspace_id == fork.workspace_id
    assert profile.event_ref.candidate_sha256 == expected_manifest["content_sha256"]
    assert profile.event_ref.event_seq == 2
    assert len((root / "events.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_registered_workspace_snapshot_matches_manifest_and_stays_stable(adapter_context, tmp_path, monkeypatch):
    adapter, parent, _, _, _, expected_manifest = adapter_context
    monkeypatch.setenv("PTOMNI_FAKE_RESULTS", str(RESULTS))

    fork = adapter.fork(parent, "Compute", 0)
    workspace = fork.workspace_ref
    assert adapter.workspace_path(workspace) == adapter.session_root / "workspaces/worker_001"
    assert adapter.candidate_manifest(workspace) == expected_manifest
    snapshot = tmp_path / "snapshot"

    manifest = adapter.snapshot_candidate(workspace, snapshot)

    assert manifest == expected_manifest
    assert (snapshot / "kernel.py").read_text() == "kernel = 1\n"
    (adapter.workspace_path(workspace) / "candidate/kernel.py").write_text("kernel = 2\n")
    assert (snapshot / "kernel.py").read_text() == "kernel = 1\n"


@pytest.mark.parametrize(
    ("scenario", "status", "error_code", "event_ref"),
    [
        ("failure", "FAIL", "action_failed", True),
        ("rejected", "REJECTED", "budget_exceeded", False),
        ("interrupted", "FAIL", "interrupted", True),
        ("malformed", "INCOMPLETE", "invalid_cli_output", True),
    ],
)
def test_action_outcomes_keep_event_and_budget_evidence(adapter_context, monkeypatch,
                                                        scenario, status, error_code, event_ref):
    adapter, parent, _, _, _, _ = adapter_context
    monkeypatch.setenv("PTOMNI_FAKE_RESULTS", str(RESULTS))
    monkeypatch.setenv("PTOMNI_FAKE_SCENARIO", scenario)
    fork = adapter.fork(parent, "Compute", 0)

    result = adapter.evaluate(fork, {"role": "Compute", "action": "tuner_evaluate"})

    assert result.status == status
    assert result.error_code == error_code
    assert (result.event_ref is not None) is event_ref
    assert result.event_seq == 2
    assert result.workspace_id == fork.workspace_id
    assert result.candidate_sha256
    assert result.remaining_hardware_actions is not None


def test_round_plan_and_workspace_authorization_fail_before_cli(adapter_context, monkeypatch):
    adapter, parent, _, _, root, _ = adapter_context
    monkeypatch.setenv("PTOMNI_FAKE_RESULTS", str(RESULTS))
    before = (root / "events.jsonl").read_bytes()

    with pytest.raises(adapter_api().RunnerError, match="not authorized"):
        adapter.evaluate(parent, {"role": "Assembler", "action": "tuner_evaluate"})
    with pytest.raises(adapter_api().RunnerError, match="not registered"):
        adapter.profile(WorkspaceRef("fixture-session", "fixture.case", "worker_999", "worker_000",
                                     "Compute", 0), {"role": "Host", "action": "parent_profile"})

    assert (root / "events.jsonl").read_bytes() == before


def test_exhausted_local_budget_rejects_before_launching_cli(adapter_context):
    adapter, parent, _, _, root, _ = adapter_context
    record_path = root / "session.json"
    session = json.loads(record_path.read_text(encoding="utf-8"))
    session["usage"]["hardware_actions"] = 4
    record_path.write_text(json.dumps(session), encoding="utf-8")

    outcome = adapter.profile(parent, {"role": "Host", "action": "parent_profile"})

    assert (outcome.status, outcome.error_code, outcome.remaining_hardware_actions) == (
        "REJECTED", "budget_exceeded", 0)
    assert outcome.event_seq is None
    assert (root / "events.jsonl").read_bytes() == b""


def test_exhausted_session_status_maps_to_budget_rejection(adapter_context):
    adapter, parent, _, _, root, _ = adapter_context
    record_path = root / "session.json"
    session = json.loads(record_path.read_text(encoding="utf-8"))
    session["status"] = "exhausted"
    session["usage"]["hardware_actions"] = 4
    record_path.write_text(json.dumps(session), encoding="utf-8")

    outcome = adapter.profile(parent, {"role": "Host", "action": "parent_profile"})

    assert (outcome.status, outcome.error_code, outcome.remaining_hardware_actions) == (
        "REJECTED", "budget_exceeded", 0)


def test_profile_refuses_a_session_without_combined_profile_support(adapter_context):
    adapter, parent, _, _, root, _ = adapter_context
    record_path = root / "session.json"
    session = json.loads(record_path.read_text(encoding="utf-8"))
    session["profile_strategy"] = "split"
    session["profiling_modes"] = ["runtime", "pmu", "compiler"]
    record_path.write_text(json.dumps(session), encoding="utf-8")
    before = (root / "events.jsonl").read_bytes()

    with pytest.raises(adapter_api().RunnerError, match="combined Profile"):
        adapter.profile(parent, {"role": "Host", "action": "parent_profile"})

    assert (root / "events.jsonl").read_bytes() == before


def test_parent_profile_refuses_a_candidate_that_does_not_match_round_plan(adapter_context,
                                                                           monkeypatch):
    adapter, parent, _, _, root, _ = adapter_context
    monkeypatch.setenv("PTOMNI_FAKE_RESULTS", str(RESULTS))
    candidate_source = root / "workspaces/worker_000/candidate/kernel.py"
    candidate_source.write_text("kernel = 2\n", encoding="utf-8")
    before = (root / "events.jsonl").read_bytes()

    with pytest.raises(adapter_api().RunnerError, match="Parent Candidate"):
        adapter.profile(parent, {"role": "Host", "action": "parent_profile"})

    assert (root / "events.jsonl").read_bytes() == before


def test_cli_must_return_the_new_matching_event(adapter_context, monkeypatch):
    adapter, parent, _, _, root, _ = adapter_context
    monkeypatch.setenv("PTOMNI_FAKE_RESULTS", str(RESULTS))
    fork = adapter.fork(parent, "Compute", 0)
    monkeypatch.setenv("PTOMNI_FAKE_STALE_SEQ", "1")

    with pytest.raises(adapter_api().RunnerError, match="before this action"):
        adapter.evaluate(fork, {"role": "Compute", "action": "tuner_evaluate"})

    assert len((root / "events.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_action_event_must_match_requested_workspace(adapter_context, monkeypatch):
    adapter, parent, _, _, _, _ = adapter_context
    monkeypatch.setenv("PTOMNI_FAKE_RESULTS", str(RESULTS))
    fork = adapter.fork(parent, "Compute", 0)
    monkeypatch.setenv("PTOMNI_FAKE_FOREIGN_WORKSPACE", "1")

    with pytest.raises(adapter_api().RunnerError, match="workspace does not match"):
        adapter.evaluate(fork, {"role": "Compute", "action": "tuner_evaluate"})


def test_cli_cannot_return_an_unregistered_workspace_path(adapter_context, monkeypatch):
    adapter, parent, _, _, _, _ = adapter_context
    monkeypatch.setenv("PTOMNI_FAKE_RESULTS", str(RESULTS))
    fork = adapter.fork(parent, "Compute", 0)
    monkeypatch.setenv("PTOMNI_FAKE_FOREIGN_PATH", "/tmp/not-a-registered-worker")

    with pytest.raises(adapter_api().RunnerError, match="unregistered workspace"):
        adapter.evaluate(fork, {"role": "Compute", "action": "tuner_evaluate"})


def test_cli_result_without_a_committed_event_fails_closed(adapter_context, monkeypatch):
    adapter, parent, _, _, _, _ = adapter_context
    monkeypatch.setenv("PTOMNI_FAKE_RESULTS", str(RESULTS))
    fork = adapter.fork(parent, "Compute", 0)
    monkeypatch.setenv("PTOMNI_FAKE_NO_EVENT", "1")

    with pytest.raises(adapter_api().RunnerError, match="not committed"):
        adapter.evaluate(fork, {"role": "Compute", "action": "tuner_evaluate"})


def test_public_cli_action_contract_uses_existing_cpu_session_support(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "evaluator/tests"))
    from action_test_support import ActionTestBase

    support = ActionTestBase()
    support.setUp()
    try:
        evaluator_session = importlib.import_module("session")
        evaluator_workspace = importlib.import_module("workspace")
        root = support.handle.session_root
        record = evaluator_session.read_session(root)
        parent_path = support.handle.initial_workspace
        manifest = evaluator_workspace.source_manifest(parent_path)
        state_data = {
            "schema_version": 1,
            "run_id": "cpu-adapter-run",
            "session_id": record["session_id"],
            "case_ref": {"session_id": record["session_id"], "case_id": record["case_id"]},
            "current_candidate": {
                "session_id": record["session_id"], "case_id": record["case_id"],
                "workspace_id": "worker_000", "candidate_sha256": manifest["content_sha256"],
            },
            "best_candidate": {
                "session_id": record["session_id"], "case_id": record["case_id"],
                "workspace_id": "worker_000", "candidate_sha256": manifest["content_sha256"],
            },
            "round": 0, "round_status": "idle", "stop_status": "continue",
        }
        state = RunState.from_dict(state_data)
        plan_data = json.loads(FIXTURE.read_text(encoding="utf-8"))["round_plan"]
        plan_data.update(run_id=state.run_id, session_id=state.session_id,
                         case_id=state.case_ref.case_id)
        plan_data["parent_candidate_ref"] = state.current_candidate.to_dict()
        plan = RoundPlan.from_dict(plan_data, run_state=state)
        parent = WorkspaceRef(state.session_id, state.case_ref.case_id, "worker_000", None, "host", 0)
        adapter = adapter_api().RunnerAdapter(root, state, plan, environment=support.env)

        profile = adapter.profile(parent, {"role": "Host", "action": "parent_profile"})
        fork = adapter.fork(parent, "Compute", 0)
        evaluation = adapter.evaluate(fork, {"role": "Compute", "action": "tuner_evaluate"})

        assert (profile.status, profile.event_ref.action, profile.event_ref.mode) == (
            "PASS", "profile", "combined")
        assert (fork.status, fork.workspace_id, fork.event_ref.action) == (
            "PASS", "worker_001", "fork")
        assert (evaluation.status, evaluation.event_ref.action, evaluation.event_ref.correctness_status) == (
            "PASS", "evaluate", "pass")
        assert evaluation.latency_us == 10.0
        assert [event.event_seq for event in adapter.read_events()] == [1, 2, 3]
        assert evaluator_session.read_session(root)["usage"]["hardware_actions"] == 2
    finally:
        support.doCleanups()
