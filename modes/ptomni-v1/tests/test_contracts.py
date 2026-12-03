import importlib
import copy
import json
from pathlib import Path

import pytest

_m_66839 = importlib.import_module("modes.ptomni-v1.contracts")
AssemblerDecision = _m_66839.AssemblerDecision
CandidateRef = _m_66839.CandidateRef
ContractError = _m_66839.ContractError
EventRef = _m_66839.EventRef
ExperimentResult = _m_66839.ExperimentResult
RoleOutput = _m_66839.RoleOutput
RoundPlan = _m_66839.RoundPlan
RunState = _m_66839.RunState
WorkspaceRef = _m_66839.WorkspaceRef


FIXTURE = Path(__file__).parent / "fixtures/contracts.json"


@pytest.fixture
def fixture():
    return json.loads(FIXTURE.read_text())


def identity(data):
    return data["identity"]


def active_run(data, plan):
    current = identity(data)
    return RunState.from_dict({
        "schema_version": 1,
        "run_id": current["run_id"],
        "session_id": current["session_id"],
        "case_ref": {"session_id": current["session_id"], "case_id": current["case_id"]},
        "current_candidate": plan["parent_candidate_ref"],
        "best_candidate": None,
        "round": plan["round_id"],
        "round_status": "planning",
        "stop_status": "continue",
    })


def test_round_plan_accepts_fixed_first_team_and_lead_selected_followup(fixture):
    plans = fixture["round_plans"]

    first = RoundPlan.from_dict(plans["first"], run_state=active_run(fixture, plans["first"]))
    single = RoundPlan.from_dict(plans["later_single"], run_state=active_run(fixture, plans["later_single"]))
    multiple = RoundPlan.from_dict(plans["later_multi"], run_state=active_run(fixture, plans["later_multi"]))

    assert first.selected_tuners == ("Compute", "Dataflow", "Schedule")
    assert single.selected_tuners == ("Schedule",)
    assert multiple.selected_tuners == ("Dataflow", "Compute")
    assert multiple.to_dict() == plans["later_multi"]
    assert RoundPlan.from_json(first.to_json(), run_state=active_run(fixture, plans["first"])).to_dict() == plans["first"]


@pytest.mark.parametrize(
    ("change", "code", "message"),
    [
        (lambda p: p.pop("session_id"), "missing_field", "missing required field: session_id"),
        (lambda p: p.update(case_id="other.case"), "identity_mismatch", "RoundPlan Case does not match the active Run"),
        (lambda p: p.update(selected_tuners=[]), "invalid_team", "selected_tuners must be a nonempty list of unique Tuner roles"),
        (lambda p: p.update(selected_tuners=["Compute"]), "invalid_team", "the first optimization Round requires all three Tuner roles"),
        (lambda p: p.update(selected_tuners=["Lead"]), "invalid_role", "invalid Tuner role: Lead"),
        (lambda p: p.update(unlisted=True), "unknown_field", "unknown field: unlisted"),
    ],
)
def test_round_plan_rejects_invalid_identity_team_and_unknown_fields(fixture, change, code, message):
    plan = copy.deepcopy(fixture["round_plans"]["first"])
    change(plan)

    with pytest.raises(ContractError) as error:
        RoundPlan.from_dict(plan, run_state=active_run(fixture, fixture["round_plans"]["first"]))

    assert error.value.code == code
    assert str(error.value) == message


def test_round_plan_checks_action_grants_against_role(fixture):
    source = fixture["round_plans"]["first"]
    plan = RoundPlan.from_dict(source, run_state=active_run(fixture, source))

    plan.authorize("tuner_evaluate", role="Compute")
    plan.authorize("tuner_profile", role="Compute")
    plan.authorize("assembler_evaluate", role="Assembler")
    with pytest.raises(ContractError, match="action is not authorized"):
        plan.authorize("assembler_profile", role="Assembler")
    with pytest.raises(ContractError, match="role cannot use this action"):
        plan.authorize("tuner_evaluate", role="Assembler")


def test_round_plan_requires_exact_profile_policy_types(fixture):
    source = copy.deepcopy(fixture["round_plans"]["first"])
    source["profile_policy"]["required"] = 1

    with pytest.raises(ContractError) as error:
        RoundPlan.from_dict(source, run_state=active_run(fixture, fixture["round_plans"]["first"]))
    assert error.value.code == "invalid_profile_policy"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("round_id", 1, "RoundPlan Round does not match the active Run"),
        ("parent_candidate_ref", {"session_id": "fixture-session", "case_id": "fixture.case", "workspace_id": "worker_000", "candidate_sha256": "d" * 64}, "RoundPlan Parent Candidate does not match the active Run"),
    ],
)
def test_round_plan_rejects_stale_round_or_parent(fixture, field, value, message):
    source = copy.deepcopy(fixture["round_plans"]["first"])
    source[field] = value

    with pytest.raises(ContractError, match=message):
        RoundPlan.from_dict(source, run_state=active_run(fixture, fixture["round_plans"]["first"]))


def test_cpu_workspace_and_event_refs_preserve_event_candidate_identity(fixture):
    workspace = WorkspaceRef.from_dict(fixture["workspaces"]["compute"])
    event = EventRef.from_dict(fixture["events"]["compute_evaluate"])
    candidate = fixture["candidates"]["compute"]

    assert workspace.workspace_id == event.workspace_id == candidate["workspace_id"]
    assert event.event_id == "fixture-session:2"
    event.require_candidate(candidate)

    wrong_candidate = copy.deepcopy(candidate)
    wrong_candidate["candidate_sha256"] = "d" * 64
    with pytest.raises(ContractError, match="Event Candidate does not match"):
        event.require_candidate(wrong_candidate)


def test_workspace_rejects_roles_without_candidate_workspaces(fixture):
    workspace = copy.deepcopy(fixture["workspaces"]["compute"])
    workspace["owner"] = "Lead"

    with pytest.raises(ContractError, match="invalid workspace owner: Lead"):
        WorkspaceRef.from_dict(workspace)


def test_experiment_result_rejects_evaluate_event_for_another_candidate(fixture):
    data = {
        "role": "Compute",
        "round_id": 0,
        "workspace_ref": fixture["workspaces"]["compute"],
        "candidate_ref": fixture["candidates"]["compute"],
        "hypothesis": "A mapping change may reduce idle cycles.",
        "changes": ["candidate/kernel.py"],
        "rationale": "The profile shows the relevant mapping fields.",
        "observed_evidence": [],
        "profile_refs": [fixture["events"]["parent_profile"]],
        "analyzer_refs": [],
        "evaluate_refs": [fixture["events"]["compute_evaluate"]],
        "limitations": [],
        "status": "pass",
    }
    data["evaluate_refs"][0]["candidate_sha256"] = "a" * 64

    with pytest.raises(ContractError, match="Event Candidate does not match"):
        ExperimentResult.from_dict(data)


def test_experiment_result_round_trips_with_shared_parent_profile(fixture):
    data = {
        "role": "Compute",
        "round_id": 0,
        "workspace_ref": fixture["workspaces"]["compute"],
        "candidate_ref": fixture["candidates"]["compute"],
        "hypothesis": "A mapping change may reduce idle cycles.",
        "changes": ["candidate/kernel.py"],
        "rationale": "The profile shows the relevant mapping fields.",
        "observed_evidence": [{"source": "fixture-session:1", "observation": "mapping is available"}],
        "profile_refs": [fixture["events"]["parent_profile"]],
        "analyzer_refs": [{"tool_call_id": "call-1", "profile_event_id": "fixture-session:1"}],
        "evaluate_refs": [fixture["events"]["compute_evaluate"]],
        "limitations": [],
        "status": "pass",
    }

    result = ExperimentResult.from_dict(data)
    assert ExperimentResult.from_json(result.to_json()).to_dict() == data


def test_assembler_decision_requires_matching_composition_evaluate_event(fixture):
    data = {
        "selected_candidate_ref": fixture["candidates"]["composed"],
        "selected_workspace_ref": fixture["workspaces"]["assembler"],
        "source_candidates": [fixture["candidates"]["compute"]],
        "composition_attempted": True,
        "composition_workspace_ref": fixture["workspaces"]["assembler"],
        "composition_evaluate_ref": fixture["events"]["composition_evaluate"],
        "decision_reason": "The changes appear compatible and were evaluated.",
        "evidence_refs": [fixture["events"]["compute_evaluate"]],
        "next_parent_candidate_ref": fixture["candidates"]["composed"],
        "status": "pass",
    }
    data["composition_evaluate_ref"]["workspace_id"] = "worker_001"

    with pytest.raises(ContractError, match="composition Evaluate does not match"):
        AssemblerDecision.from_dict(data)


def test_assembler_cannot_select_candidate_without_passing_evaluate(fixture):
    data = {
        "selected_candidate_ref": fixture["candidates"]["compute"],
        "selected_workspace_ref": fixture["workspaces"]["compute"],
        "source_candidates": [fixture["candidates"]["compute"]],
        "composition_attempted": False,
        "composition_workspace_ref": None,
        "composition_evaluate_ref": None,
        "decision_reason": "Selection requires an Evaluate result.",
        "evidence_refs": [dict(fixture["events"]["compute_evaluate"], state="rejected", integrity_passed=False)],
        "next_parent_candidate_ref": fixture["candidates"]["compute"],
        "status": "pass",
    }

    with pytest.raises(ContractError, match="selected Candidate has no passing Evaluate Event"):
        AssemblerDecision.from_dict(data)


def test_assembler_can_fall_back_after_failed_composition_evaluate(fixture):
    data = {
        "selected_candidate_ref": fixture["candidates"]["compute"],
        "selected_workspace_ref": fixture["workspaces"]["compute"],
        "source_candidates": [fixture["candidates"]["compute"]],
        "composition_attempted": True,
        "composition_workspace_ref": fixture["workspaces"]["assembler"],
        "composition_evaluate_ref": dict(fixture["events"]["composition_evaluate"], correctness_status="fail"),
        "decision_reason": "The composition failed Evaluate, so the existing Candidate was kept.",
        "evidence_refs": [fixture["events"]["compute_evaluate"]],
        "next_parent_candidate_ref": fixture["candidates"]["compute"],
        "status": "pass",
    }

    decision = AssemblerDecision.from_dict(data)
    assert decision.selected_candidate_ref == CandidateRef.from_dict(fixture["candidates"]["compute"])
    assert decision.composition_evaluate_ref.correctness_status == "fail"


@pytest.mark.parametrize("composition", [False, True])
def test_assembler_decision_round_trips_for_selection_and_composition(fixture, composition):
    candidate = fixture["candidates"]["composed"] if composition else fixture["candidates"]["compute"]
    workspace = fixture["workspaces"]["assembler"] if composition else fixture["workspaces"]["compute"]
    data = {
        "selected_candidate_ref": candidate,
        "selected_workspace_ref": workspace,
        "source_candidates": [fixture["candidates"]["compute"]],
        "composition_attempted": composition,
        "composition_workspace_ref": workspace if composition else None,
        "composition_evaluate_ref": fixture["events"]["composition_evaluate"] if composition else None,
        "decision_reason": "The chosen candidate has a matching Evaluate result.",
        "evidence_refs": [fixture["events"]["compute_evaluate"]],
        "next_parent_candidate_ref": candidate,
        "status": "pass",
    }

    decision = AssemblerDecision.from_dict(data)
    assert AssemblerDecision.from_json(decision.to_json()).to_dict() == data


def test_role_output_and_run_state_round_trip_without_private_action_counters(fixture):
    output = RoleOutput.from_dict({
        "role": "Compute",
        "status": "completed",
        "structured_output": {"hypothesis": "inspect mapping"},
        "stdout": "{}",
        "stderr": "",
        "session_ref": "round_000/tuner_compute/agent_session",
    })
    assert RoleOutput.from_dict(output.to_dict()).to_dict() == output.to_dict()

    state = RunState.from_dict({
        "schema_version": 1,
        "run_id": "fixture-run",
        "session_id": "fixture-session",
        "case_ref": {"session_id": "fixture-session", "case_id": "fixture.case"},
        "current_candidate": fixture["candidates"]["compute"],
        "best_candidate": fixture["candidates"]["parent"],
        "round": 1,
        "round_status": "executing",
        "stop_status": "continue",
    })
    encoded = state.to_json()
    assert RunState.from_json(encoded).to_dict() == state.to_dict()
    assert "hardware_actions" not in state.to_dict()


def test_workspace_runstate_and_event_reject_wrong_case(fixture):
    workspace = copy.deepcopy(fixture["workspaces"]["parent"])
    workspace["case_id"] = "other.case"
    with pytest.raises(ContractError, match="Candidate does not match Workspace identity"):
        WorkspaceRef.from_dict(workspace).require_candidate(CandidateRef.from_dict(fixture["candidates"]["parent"]))

    event = copy.deepcopy(fixture["events"]["parent_profile"])
    event["case_id"] = "other.case"
    with pytest.raises(ContractError, match="Event Candidate does not match"):
        EventRef.from_dict(event).require_candidate(fixture["candidates"]["parent"])

    state = {
        "schema_version": 1,
        "run_id": "fixture-run",
        "session_id": "fixture-session",
        "case_ref": {"session_id": "fixture-session", "case_id": "fixture.case"},
        "current_candidate": fixture["candidates"]["compute"],
        "best_candidate": None,
        "round": 1,
        "round_status": "executing",
        "stop_status": "continue",
    }
    state["current_candidate"]["case_id"] = "other.case"
    with pytest.raises(ContractError, match="Candidate Case does not match RunState"):
        RunState.from_dict(state)
