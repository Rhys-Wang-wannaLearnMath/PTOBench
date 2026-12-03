import importlib
import json
from pathlib import Path

_m_52421 = importlib.import_module("modes.ptomni-v1.contracts")
CandidateRef = _m_52421.CandidateRef
EventRef = _m_52421.EventRef
WorkspaceRef = _m_52421.WorkspaceRef
_m_69928 = importlib.import_module("modes.ptomni-v1.host")
Host = _m_69928.Host
_m_54285 = importlib.import_module("modes.ptomni-v1.tests.test_host_round")
FakeRoles = _m_54285.FakeRoles
FakeRunner = _m_54285.FakeRunner
bench_workspace = _m_54285.bench_workspace
bind_candidate_fixture = _m_54285.bind_candidate_fixture
_m_89922 = importlib.import_module("modes.ptomni-v1.records")
Records = _m_89922.Records
_m_33645 = importlib.import_module("modes.ptomni-v1.contracts")
RunState = _m_33645.RunState


FIXTURE = Path(__file__).parent / "fixtures/round_inputs.json"
HANDOFF = {
    "hypothesis": "The tuner change may improve clean execution.",
    "changes": ["Updated candidate/kernel.py."],
    "rationale": "The shared Profile supports the change.",
    "observed_evidence": [], "analyzer_refs": [], "limitations": [],
}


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


def _source_candidates(root):
    sources = []
    for role, number in (("Compute", 1), ("Dataflow", 2), ("Schedule", 3)):
        workspace_id = f"worker_{number:03d}"
        manifest = bench_workspace.source_manifest(root / "workspaces" / workspace_id)
        sources.append({
            "candidate": CandidateRef("fixture-session", "fixture.case", workspace_id,
                                       manifest["content_sha256"]).to_dict(),
            "workspace": WorkspaceRef("fixture-session", "fixture.case", workspace_id,
                                      "worker_000", role, 0).to_dict(),
        })
    return sources


def _tuner_events(runner):
    return [event.to_dict() for event in runner.read_events()
            if event.action == "evaluate" and event.workspace_id in {"worker_001", "worker_002", "worker_003"}]


def _direct_decision(root, runner, role="Schedule"):
    sources = _source_candidates(root)
    selected = next(item for item in sources if item["workspace"]["owner"] == role)
    return {
        "selected_candidate_ref": selected["candidate"], "selected_workspace_ref": selected["workspace"],
        "source_candidates": [item["candidate"] for item in sources], "composition_attempted": False,
        "composition_workspace_ref": None, "composition_evaluate_ref": None,
        "decision_reason": "The selected Candidate has stronger compatibility evidence.",
        "evidence_refs": _tuner_events(runner), "next_parent_candidate_ref": selected["candidate"],
        "status": "pass",
    }


def test_assembler_can_select_an_existing_evaluated_candidate_without_host_ranking(tmp_path):
    data, root, records = _setup(tmp_path)
    runner = FakeRunner(data, root)
    roles = FakeRoles(data, root=root, tuner_handoffs={role: HANDOFF for role in ("Compute", "Dataflow", "Schedule")},
                      direct_actions={
                          "Compute": {"action": "evaluate", "latency_us": 10.0},
                          "Dataflow": {"action": "evaluate", "latency_us": 12.0},
                          "Schedule": {"action": "evaluate", "latency_us": 20.0},
                      },
                      assembler_output=lambda _role, _context, _workspace: _direct_decision(root, runner))

    Host(records, roles, runner_factory=lambda *_: runner).run_round()

    decision = records.read_assembler_decision(0)
    assert decision["selected_candidate_ref"]["workspace_id"] == "worker_003"
    assert decision["source_candidates"] == [item["candidate"] for item in _source_candidates(root)]
    assert records.read_run_state().current_candidate == CandidateRef.from_dict(decision["selected_candidate_ref"])


def test_assembler_cannot_hide_candidates_from_its_source_set(tmp_path):
    data, root, records = _setup(tmp_path)
    runner = FakeRunner(data, root)
    roles = FakeRoles(data, root=root, tuner_handoffs={role: HANDOFF for role in ("Compute", "Dataflow", "Schedule")},
                      direct_actions={role: "evaluate" for role in ("Compute", "Dataflow", "Schedule")})

    def incomplete_source_set(_role, _context, _workspace):
        decision = _direct_decision(root, runner, "Compute")
        decision["source_candidates"] = decision["source_candidates"][:2]
        decision["evidence_refs"] = [
            event for event in decision["evidence_refs"] if event["workspace_id"] == "worker_001"
        ]
        return decision

    roles.assembler_output = incomplete_source_set
    Host(records, roles, runner_factory=lambda *_: runner).run_round()

    decision = records.read_assembler_decision(0)
    assert decision["status"] == "incomplete"
    assert decision["next_parent_candidate_ref"] is None
    assert records.read_run_state().best_candidate is None


def test_unchanged_composition_cannot_become_next_parent(tmp_path):
    data, root, records = _setup(tmp_path)
    parent = records.read_run_state().current_candidate
    runner = FakeRunner(data, root)
    roles = FakeRoles(
        data, root=root, assembler_requests_composition=True,
        tuner_handoffs={role: HANDOFF for role in ("Compute", "Dataflow", "Schedule")},
        direct_actions={role: "evaluate" for role in ("Compute", "Dataflow", "Schedule")},
        assembler_action={"action": "evaluate"},
    )

    def unchanged(_role, _context, workspace):
        workspace = WorkspaceRef.from_dict(workspace)
        candidate = CandidateRef("fixture-session", "fixture.case", workspace.workspace_id,
                                 bench_workspace.source_manifest(root / "workspaces" / workspace.workspace_id)["content_sha256"])
        event = runner.read_events()[-1]
        return {
            "selected_candidate_ref": candidate.to_dict(), "selected_workspace_ref": workspace.to_dict(),
            "source_candidates": [item["candidate"] for item in _source_candidates(root)],
            "composition_attempted": True, "composition_workspace_ref": workspace.to_dict(),
            "composition_evaluate_ref": event.to_dict(),
            "decision_reason": "The unchanged Candidate was evaluated again.",
            "evidence_refs": _tuner_events(runner), "next_parent_candidate_ref": candidate.to_dict(),
            "status": "pass",
        }

    roles.assembler_output = unchanged
    Host(records, roles, runner_factory=lambda *_: runner).run_round()

    assert records.read_assembler_decision(0)["status"] == "incomplete"
    assert records.read_run_state().current_candidate == parent


def test_composition_candidate_is_parented_to_host_workspace_and_evaluated(tmp_path):
    data, root, records = _setup(tmp_path)
    runner = FakeRunner(data, root)
    roles = FakeRoles(
        data, root=root, assembler_requests_composition=True,
        tuner_handoffs={role: HANDOFF for role in ("Compute", "Dataflow", "Schedule")},
        direct_actions={role: "evaluate" for role in ("Compute", "Dataflow", "Schedule")},
        assembler_action={"action": "evaluate", "mutate": "combined = 1\n"},
    )

    def composed(_role, _context, workspace):
        workspace = WorkspaceRef.from_dict(workspace)
        candidate = CandidateRef("fixture-session", "fixture.case", workspace.workspace_id,
                                 bench_workspace.source_manifest(root / "workspaces" / workspace.workspace_id)["content_sha256"])
        event = runner.read_events()[-1]
        sources = [item["candidate"] for item in _source_candidates(root)]
        return {
            "selected_candidate_ref": candidate.to_dict(), "selected_workspace_ref": workspace.to_dict(),
            "source_candidates": sources, "composition_attempted": True,
            "composition_workspace_ref": workspace.to_dict(), "composition_evaluate_ref": event.to_dict(),
            "decision_reason": "The combined Candidate passed a fresh Evaluate.",
            "evidence_refs": _tuner_events(runner), "next_parent_candidate_ref": candidate.to_dict(),
            "status": "pass",
        }

    roles.assembler_output = composed
    Host(records, roles, runner_factory=lambda *_: runner).run_round()

    decision = records.read_assembler_decision(0)
    workspace = decision["composition_workspace_ref"]
    assert workspace["workspace_id"] == "worker_004"
    assert workspace["parent_workspace_id"] == "worker_000"
    assert decision["composition_evaluate_ref"]["candidate_sha256"] == decision["next_parent_candidate_ref"]["candidate_sha256"]
    assert records.read_run_state().current_candidate == CandidateRef.from_dict(decision["next_parent_candidate_ref"])


def test_failed_composition_does_not_replace_parent_candidate(tmp_path):
    data, root, records = _setup(tmp_path)
    parent = records.read_run_state().current_candidate
    runner = FakeRunner(data, root)
    roles = FakeRoles(
        data, root=root, assembler_requests_composition=True,
        tuner_handoffs={role: HANDOFF for role in ("Compute", "Dataflow", "Schedule")},
        direct_actions={role: "evaluate" for role in ("Compute", "Dataflow", "Schedule")},
        assembler_action={"action": "evaluate", "correctness_status": "fail", "mutate": "broken = 1\n"},
    )

    def failed(_role, _context, workspace):
        workspace = WorkspaceRef.from_dict(workspace)
        event = runner.read_events()[-1]
        return {
            "selected_candidate_ref": None, "selected_workspace_ref": None,
            "source_candidates": [item["candidate"] for item in _source_candidates(root)],
            "composition_attempted": True, "composition_workspace_ref": workspace.to_dict(),
            "composition_evaluate_ref": event.to_dict(),
            "decision_reason": "The combined Candidate failed Evaluate.", "evidence_refs": _tuner_events(runner),
            "next_parent_candidate_ref": None, "status": "fail",
        }

    roles.assembler_output = failed
    Host(records, roles, runner_factory=lambda *_: runner).run_round()

    decision = records.read_assembler_decision(0)
    assert decision["status"] == "fail"
    assert records.read_run_state().current_candidate == parent
    assert records.read_run_state().best_candidate is None
