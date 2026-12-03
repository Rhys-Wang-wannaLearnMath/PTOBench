import importlib
import json
import hashlib
import os
from pathlib import Path

_m_28497 = importlib.import_module("modes.ptomni-v1.host")
Host = _m_28497.Host
_m_87863 = importlib.import_module("modes.ptomni-v1.records")
Records = _m_87863.Records
_m_88216 = importlib.import_module("modes.ptomni-v1.tests.test_host_round")
FakeRoles = _m_88216.FakeRoles
FakeRunner = _m_88216.FakeRunner
bind_candidate_fixture = _m_88216.bind_candidate_fixture
bench_workspace = _m_88216.bench_workspace
_m_64780 = importlib.import_module("modes.ptomni-v1.contracts")
RunState = _m_64780.RunState


FIXTURE = Path(__file__).parent / "fixtures/round_inputs.json"


def _setup(tmp_path):
    data = json.loads(FIXTURE.read_text())
    root = tmp_path / "session"
    (root / "workspaces/worker_000/candidate").mkdir(parents=True)
    (root / "workspaces/worker_000/candidate/kernel.py").write_text("pass\n")
    (root / "events.jsonl").write_text("")
    bind_candidate_fixture(data, root)
    (root / "session.json").write_text(json.dumps({
        "session_id": "fixture-session", "case_id": "fixture.case", "session_root": str(root),
        "workspaces": {"worker_000": {"path": "workspaces/worker_000", "parent": None}},
    }))
    records = Records(root)
    records.initialize(RunState.from_dict(data["run_state"]))
    return data, root, records


def test_tuners_fork_from_one_parent_and_dossier_is_read_only(tmp_path):
    data, root, records = _setup(tmp_path)
    log = []
    runner = FakeRunner(data, root, call_log=log)
    roles = FakeRoles(data, call_log=log, root=root)

    result = Host(records, roles, runner_factory=lambda *_: runner).run_round()

    assert result["status"] == "closed"
    assert [entry for entry in log if entry.startswith("Fork:")] == [
        "Fork:Compute", "Fork:Dataflow", "Fork:Schedule",
    ]
    for role in ("Compute", "Dataflow", "Schedule"):
        view = json.loads((root / f"method/ptomni/rounds/round_000/tuner_{role.lower()}/workspace.json").read_text())
        assert view["parent_workspace_ref"]["workspace_id"] == "worker_000"
        assert view["workspace_ref"]["owner"] == role
        assert view["candidate_ref"]["candidate_sha256"] == view["source_manifest"]["content_sha256"]
        actual = bench_workspace.source_manifest(root / "workspaces" / view["workspace_ref"]["workspace_id"])
        assert actual == view["source_manifest"]

    contexts = {role: context for role, context in roles.contexts.items() if role in {"Compute", "Dataflow", "Schedule"}}
    assert all(set(contexts[role]["workspace_ref"]) >= {"workspace_id", "owner"} for role in contexts)
    assert contexts["Compute"]["workspace_ref"]["workspace_id"] == "worker_001"
    assert contexts["Compute"]["parent_workspace_path"] == str(root / "workspaces/worker_000")
    assert contexts["Compute"]["workspace_path"] == str(root / "workspaces/worker_001")
    assert "worker_002" not in json.dumps(contexts["Compute"])
    dossier_path = root / "method/ptomni/rounds/round_000/assembler/dossier/dossier.json"
    dossier = json.loads(dossier_path.read_text())
    assert set(dossier["tuners"]) == {"Compute", "Dataflow", "Schedule"}
    assert dossier["shared_profile_event_ref"]["event_seq"] == 1
    assert all(item["source_manifest"]["files"] for item in dossier["tuners"].values())
    assert "-pass" in (dossier_path.parent / "diffs/Compute.diff").read_text()
    snapshot = dossier_path.parent / "snapshots/Compute/kernel.py"
    assert "compute = 1" in snapshot.read_text()
    manifest_entry = dossier["tuners"]["Compute"]["source_manifest"]["files"][0]
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == manifest_entry["sha256"]
    assert not (os.stat(dossier_path).st_mode & 0o222)
    assert not (os.stat(snapshot).st_mode & 0o222)


def test_assembler_without_composition_does_not_fork(tmp_path):
    data, root, records = _setup(tmp_path)
    log = []
    runner = FakeRunner(data, root, call_log=log)
    roles = FakeRoles(data, call_log=log)

    Host(records, roles, runner_factory=lambda *_: runner).run_round()

    assert "Fork:Assembler" not in log
    assert roles.assembler_workspace is None
    assert roles.contexts["Assembler"]["dossier_mount"] == ".ptomni_dossier"


def test_requested_composition_uses_host_fork_from_parent(tmp_path):
    data, root, records = _setup(tmp_path)
    log = []
    runner = FakeRunner(data, root, call_log=log)
    roles = FakeRoles(data, assembler_requests_composition=True, call_log=log, root=root)

    Host(records, roles, runner_factory=lambda *_: runner).run_round()

    assert [entry for entry in log if entry.startswith("Fork:")] == [
        "Fork:Compute", "Fork:Dataflow", "Fork:Schedule", "Fork:Assembler",
    ]
    assert roles.assembler_workspace["workspace_id"] == "worker_004"
    assert roles.assembler_workspace["parent_workspace_id"] == "worker_000"
    assert roles.assembler_workspace["owner"] == "Assembler"
    assembler_calls = [item for item in roles.invocations if item[0] == "Assembler"]
    assert assembler_calls[0][2] is None
    assert assembler_calls[1][2]["workspace_id"] == "worker_004"
    assert assembler_calls[1][1]["composition_workspace_ref"]["workspace_id"] == "worker_004"


def test_failed_tuner_fork_is_kept_in_dossier_while_other_tuners_continue(tmp_path):
    data, root, records = _setup(tmp_path)
    log = []
    runner = FakeRunner(data, root, fork_fail_owner="Compute", call_log=log)
    roles = FakeRoles(data, call_log=log, root=root)

    Host(records, roles, runner_factory=lambda *_: runner).run_round()

    dossier = json.loads((root / "method/ptomni/rounds/round_000/assembler/dossier/dossier.json").read_text())
    assert set(dossier["tuners"]) == {"Compute", "Dataflow", "Schedule"}
    assert dossier["tuners"]["Compute"]["status"] == "failed"
    assert dossier["tuners"]["Compute"]["failure"] == "RecordsError"
    assert dossier["tuners"]["Compute"]["source_manifest"] is None
    assert "Dataflow" in roles.calls and "Schedule" in roles.calls
