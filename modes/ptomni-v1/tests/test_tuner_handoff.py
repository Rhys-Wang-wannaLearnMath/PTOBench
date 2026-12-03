import importlib
import json
from pathlib import Path

_m_26438 = importlib.import_module("modes.ptomni-v1.host")
Host = _m_26438.Host
_m_55860 = importlib.import_module("modes.ptomni-v1.tests.test_host_round")
FakeRoles = _m_55860.FakeRoles
FakeRunner = _m_55860.FakeRunner
host_setup = _m_55860.setup


HANDOFF = {
    "hypothesis": "The compute mapping can reduce idle cycles.",
    "changes": ["Updated candidate/kernel.py."],
    "rationale": "The shared Parent Profile showed a concrete mapping opportunity.",
    "observed_evidence": [{"observation": "Mapping fields are available."}],
    "analyzer_refs": [],
    "limitations": ["The fixture does not model device variance."],
}


def test_host_builds_experiment_facts_from_matching_evaluate_event(tmp_path):
    data, root, records = host_setup.__wrapped__(tmp_path)
    runner = FakeRunner(data, root)
    roles = FakeRoles(data, root=root, tuner_handoffs={"Compute": HANDOFF}, direct_actions={
        "Compute": {"action": "evaluate", "correctness_status": "pass", "latency_us": 12.5},
    })

    Host(records, roles, runner_factory=lambda *_: runner).run_round()

    experiment = records.read_experiment(0, "Compute")
    assert experiment["status"] == "pass"
    assert experiment["candidate_ref"]["candidate_sha256"] == experiment["evaluate_refs"][0]["candidate_sha256"]
    assert experiment["profile_refs"][0]["event_seq"] == 1
    assert any(item.get("latency_us") == 12.5 for item in experiment["observed_evidence"])
    dossier = json.loads((root / "method/ptomni/rounds/round_000/assembler/dossier/dossier.json").read_text())
    assert dossier["tuners"]["Compute"]["experiment"]["status"] == "pass"


def test_tuner_profile_is_allowed_on_its_own_workspace(tmp_path):
    data, root, records = host_setup.__wrapped__(tmp_path)
    initial_candidate = records.read_run_state().current_candidate
    runner = FakeRunner(data, root)
    roles = FakeRoles(data, root=root, direct_actions={"Compute": "profile"})

    Host(records, roles, runner_factory=lambda *_: runner).run_round()

    violation_path = root / "method/ptomni/rounds/round_000/policy_violations.jsonl"
    assert not violation_path.exists()
    assert roles.calls == ["Lead", "Compute", "Dataflow", "Schedule", "Assembler", "Challenger", "Curator"]
    assert [owner for action, owner in runner.calls if action == "fork"] == ["Compute", "Dataflow", "Schedule"]
    assert records.read_run_state().current_candidate == initial_candidate
    assert records.read_run_state().best_candidate is None

    experiment = records.read_experiment(0, "Compute")
    assert experiment["profile_refs"]
    assert experiment["profile_refs"][-1]["workspace_id"] == experiment["workspace_ref"]["workspace_id"]


def test_evaluate_on_another_workspace_is_violation_and_not_candidate_evidence(tmp_path):
    data, root, records = host_setup.__wrapped__(tmp_path)
    runner = FakeRunner(data, root)
    roles = FakeRoles(data, root=root, tuner_handoffs={"Compute": HANDOFF}, direct_actions={
        "Compute": {"action": "evaluate", "workspace_id": "worker_000"},
    })

    Host(records, roles, runner_factory=lambda *_: runner).run_round()

    experiment = records.read_experiment(0, "Compute")
    violations = [json.loads(line) for line in
                  (root / "method/ptomni/rounds/round_000/policy_violations.jsonl").read_text().splitlines()]
    assert experiment["status"] == "incomplete"
    assert experiment["evaluate_refs"] == []
    assert violations[0]["reason"] == "Tuner action used a different Candidate workspace."


def test_failed_evaluate_is_recorded_as_a_failed_experiment(tmp_path):
    data, root, records = host_setup.__wrapped__(tmp_path)
    runner = FakeRunner(data, root)
    roles = FakeRoles(data, root=root, tuner_handoffs={"Compute": HANDOFF}, direct_actions={
        "Compute": {"action": "evaluate", "correctness_status": "fail"},
    })

    Host(records, roles, runner_factory=lambda *_: runner).run_round()

    experiment = records.read_experiment(0, "Compute")
    assert experiment["status"] == "fail"
    assert experiment["evaluate_refs"][0]["correctness_status"] == "fail"


def test_invalid_handoff_cannot_pass_even_when_evaluate_succeeds(tmp_path):
    data, root, records = host_setup.__wrapped__(tmp_path)
    runner = FakeRunner(data, root)
    roles = FakeRoles(data, root=root, tuner_handoffs={"Compute": {"hypothesis": "unfinished"}},
                      direct_actions={"Compute": "evaluate"})

    Host(records, roles, runner_factory=lambda *_: runner).run_round()

    experiment = records.read_experiment(0, "Compute")
    assert experiment["status"] == "incomplete"
    assert experiment["evaluate_refs"]
    assert "required schema" in experiment["limitations"][0]


def test_malformed_handoff_lists_are_archived_as_incomplete_instead_of_crashing(tmp_path):
    data, root, records = host_setup.__wrapped__(tmp_path)
    runner = FakeRunner(data, root)
    malformed = {
        "hypothesis": "The selection kernel can avoid sorting.",
        "changes": [{"file": "candidate.py", "summary": "replaced the sort"}],
        "rationale": "A maximum reduction is sufficient for k=1.",
        "observed_evidence": ["The parent profile showed vector activity."],
        "analyzer_refs": [],
        "limitations": [],
    }
    roles = FakeRoles(data, root=root, tuner_handoffs={"Compute": malformed},
                      direct_actions={"Compute": "evaluate"})

    result = Host(records, roles, runner_factory=lambda *_: runner).run_round()

    experiment = records.read_experiment(0, "Compute")
    assert result["status"] == "closed"
    assert experiment["status"] == "incomplete"
    assert experiment["changes"] == []
    assert experiment["observed_evidence"]
    assert "required schema" in experiment["limitations"][0]


def test_evaluate_for_an_old_candidate_digest_does_not_verify_final_workspace(tmp_path):
    data, root, records = host_setup.__wrapped__(tmp_path)
    runner = FakeRunner(data, root)
    roles = FakeRoles(data, root=root, tuner_handoffs={"Compute": HANDOFF}, direct_actions={
        "Compute": {"action": "evaluate", "mutate_after": "compute = 2\n"},
    })

    Host(records, roles, runner_factory=lambda *_: runner).run_round()

    experiment = records.read_experiment(0, "Compute")
    assert experiment["status"] == "incomplete"
    assert experiment["evaluate_refs"] == []
    assert any("different Candidate digest" in item for item in experiment["limitations"])
