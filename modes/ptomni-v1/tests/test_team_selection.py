import importlib
import copy
import json
from pathlib import Path

import pytest

_m_66839 = importlib.import_module("modes.ptomni-v1.contracts")
RunState = _m_66839.RunState
_m_37572 = importlib.import_module("modes.ptomni-v1.host")
Host = _m_37572.Host
_m_3813 = importlib.import_module("modes.ptomni-v1.prompts")
role_prompt = _m_3813.role_prompt
_m_88347 = importlib.import_module("modes.ptomni-v1.records")
Records = _m_88347.Records
_m_20572 = importlib.import_module("modes.ptomni-v1.tests.test_host_round")
FakeRoles = _m_20572.FakeRoles
FakeRunner = _m_20572.FakeRunner
bind_candidate_fixture = _m_20572.bind_candidate_fixture


FIXTURE = Path(__file__).parent / "fixtures/round_inputs.json"


def _setup(tmp_path, *, round_id=0):
    data = json.loads(FIXTURE.read_text())
    root = tmp_path / "session"
    (root / "workspaces/worker_000/candidate").mkdir(parents=True)
    (root / "workspaces/worker_000/candidate/kernel.py").write_text("pass\n")
    (root / "events.jsonl").write_text("")
    bind_candidate_fixture(data, root)
    data["run_state"]["round"] = round_id
    data["round_plan"]["round_id"] = round_id
    (root / "session.json").write_text(json.dumps({
        "session_id": "fixture-session", "case_id": "fixture.case", "session_root": str(root),
        "workspaces": {"worker_000": {"path": "workspaces/worker_000", "parent": None}},
    }))
    records = Records(root)
    records.initialize(RunState.from_dict(data["run_state"]))
    return data, root, records


def _plan(data, roles, round_id):
    plan = copy.deepcopy(data["round_plan"])
    plan["round_id"] = round_id
    plan["selected_tuners"] = list(roles)
    plan["tuner_tasks"] = {role: plan["tuner_tasks"].get(role, plan["tuner_tasks"]["Compute"])
                            for role in roles}
    return plan


@pytest.mark.parametrize(
    ("roles", "error_code"),
    [
        ([], "invalid_team"),
        (["Compute", "Dataflow"], "invalid_team"),
        (["Compute", "Compute", "Schedule"], "invalid_team"),
        (["Compute", "Dataflow", "Profiler"], "invalid_role"),
    ],
)
def test_invalid_first_round_team_is_archived_and_rejected(tmp_path, roles, error_code):
    data, root, records = _setup(tmp_path)
    submitted = _plan(data, roles, 0)
    role_session = FakeRoles(data, lead_plan=submitted)
    runner = FakeRunner(data, root)

    result = Host(records, role_session, runner_factory=lambda *_: runner).run_round()

    submission = json.loads((root / "method/ptomni/rounds/round_000/lead/plan_submission.json").read_text())
    assert submission["raw_plan"] == submitted
    assert submission["validation"]["status"] == "rejected"
    assert submission["validation"]["error_code"] == error_code
    assert result["planning_status"] == "rejected"
    assert records.read_run_state().round_status == "closed"
    assert records.read_run_state().stop_status == "stop"
    assert role_session.calls == ["Lead", "Curator"]
    assert runner.calls == []
    assert not (root / "method/ptomni/rounds/round_000/round_plan.json").exists()


@pytest.mark.parametrize(
    "roles",
    [
        ["Compute"], ["Dataflow"], ["Schedule"],
        ["Compute", "Dataflow"], ["Compute", "Schedule"], ["Dataflow", "Schedule"],
        ["Schedule", "Compute", "Dataflow"],
    ],
)
def test_followup_round_executes_exact_lead_team_order(tmp_path, roles):
    data, root, records = _setup(tmp_path, round_id=1)
    submitted = _plan(data, roles, 1)
    role_session = FakeRoles(data, lead_plan=submitted)
    runner = FakeRunner(data, root)

    result = Host(records, role_session, runner_factory=lambda *_: runner).run_round()

    assert result["status"] == "closed"
    assert [role for role in role_session.calls if role in {"Compute", "Dataflow", "Schedule"}] == roles
    assert [owner for action, owner in runner.calls if action == "fork"] == roles
    assert records.read_round_plan(1)["selected_tuners"] == roles
    submission = json.loads((root / "method/ptomni/rounds/round_001/lead/plan_submission.json").read_text())
    assert submission["raw_plan"] == submitted
    assert submission["validation"]["status"] == "valid"


def test_lead_prompt_does_not_recommend_a_followup_team_size():
    prompt = role_prompt("Lead", {
        "round_id": 1,
        "run_state": {"current_candidate": {"workspace_id": "worker_000"}},
    })

    assert "no target team size" in prompt.lower()
    assert "parent_candidate_ref" in prompt
    assert "current_candidate" in prompt
    assert "do not add other top-level fields" in prompt.lower()
    assert "tuner_tasks must be an object" in prompt.lower()
    assert "challenger_trigger must be a string" in prompt.lower()
    assert "do not call tools" in prompt.lower()
    assert "exact role strings `Compute`, `Dataflow`, and `Schedule`" in prompt
    assert "primary_mechanism must exactly match the role" in prompt.lower()


def test_assembler_prompt_avoids_unbounded_session_scanning():
    prompt = role_prompt("Assembler", {"round_id": 0, "dossier_mount": ".ptomni_dossier"})

    assert "do not recursively scan the session" in prompt.lower()
    assert "use the supplied dossier" in prompt.lower()


def test_role_timeout_is_a_supported_stage_status():
    _m_6287 = importlib.import_module("modes.ptomni-v1.contracts")
    RoleOutput = _m_6287.RoleOutput

    assert RoleOutput.from_dict({"role": "Assembler", "status": "timed_out",
                                 "structured_output": None, "stdout": "", "stderr": "timeout",
                                 "session_ref": "role-1"}).status == "timed_out"


def test_lead_prompt_restricts_mechanism_values_to_contract_vocabulary():
    prompt = role_prompt("Lead", {"round_id": 0})

    assert "mechanism vocabulary is exactly `compute`, `dataflow`, and `schedule`" in prompt
    assert "secondary_mechanisms may contain only the other two values" in prompt


def test_lead_prompt_does_not_make_tuner_profile_plan_optional():
    prompt = role_prompt("Lead", {"round_id": 0})

    assert "Tuner Profile is a built-in capability and is not controlled by allowed_actions." in prompt


def test_tuner_prompt_allows_direct_profile_actions():
    prompt = role_prompt("Compute", {"round_plan": {"allowed_actions": ["tuner_evaluate"]}})

    assert "may call `ptobench profile`" in prompt.lower()
    assert "assigned candidate workspace" in prompt.lower()
    assert "ptobench evaluate" in prompt.lower()


def test_tuner_prompt_defines_handoff_field_item_types():
    prompt = role_prompt("Compute", {"round_plan": {"allowed_actions": ["tuner_evaluate"]}})

    assert "changes and limitations must be lists of strings" in prompt.lower()
    assert "observed_evidence and analyzer_refs must be lists of json objects" in prompt.lower()


@pytest.mark.parametrize(
    "context",
    [
        {"round_id": 0, "dossier_mount": ".ptomni_dossier"},
        {
            "round_id": 0,
            "dossier_mount": ".ptomni_dossier",
            "composition_workspace_ref": {"workspace_id": "worker_004"},
            "composition_candidate_ref": {"candidate_sha256": "a" * 64},
        },
    ],
)
def test_assembler_prompt_requires_the_host_decision_contract(context):
    prompt = role_prompt("Assembler", context)

    required_fields = (
        "selected_candidate_ref", "selected_workspace_ref", "source_candidates",
        "composition_attempted", "composition_workspace_ref", "composition_evaluate_ref",
        "decision_reason", "evidence_refs", "next_parent_candidate_ref", "status",
    )
    assert "final AssemblerDecision" in prompt
    assert all(field in prompt for field in required_fields)


@pytest.mark.parametrize("role", ["Compute", "Dataflow", "Schedule", "Assembler"])
def test_tuner_and_assembler_prompts_include_fullstack_toolchain_guidance(role):
    context = {"round_id": 0, "dossier_mount": ".ptomni_dossier"} if role == "Assembler" else {"round_plan": {"allowed_actions": ["tuner_evaluate"]}}
    prompt = role_prompt(role, context)
    for token in ("../../pto_stack_src/", "$PTOBENCH_STACK_SRC_ROOT", ".benchmark_context/TOOLCHAIN_GUIDE.md", "ptobench-toolchain", "candidate/toolchain/", "candidate/ir_override/"):
        assert token in prompt, f"{role} missing {token}"
    assert "/ptobench/" not in prompt
