import importlib
import copy
import json
import pytest

_m_770 = importlib.import_module("modes.ptomni-v1.contracts")
RoleOutput = _m_770.RoleOutput
_m_28497 = importlib.import_module("modes.ptomni-v1.host")
Host = _m_28497.Host
_m_10209 = importlib.import_module("modes.ptomni-v1.tests.test_host_round")
FakeRoles = _m_10209.FakeRoles
FakeRunner = _m_10209.FakeRunner
curator_update = _m_10209.curator_update
round_setup = _m_10209.setup
_m_90978 = importlib.import_module("modes.ptomni-v1.tests.test_assembler")
HANDOFF = _m_90978.HANDOFF
_direct_decision = _m_90978._direct_decision


@pytest.fixture
def setup(tmp_path):
    return round_setup.__wrapped__(tmp_path)


class ReviewRoles(FakeRoles):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.curator_contexts = []
        self.challenger_contexts = []

    def invoke(self, role, context, workspace=None, **kwargs):
        if role == "Curator":
            self.curator_contexts.append(copy.deepcopy(context))
        if role == "Challenger":
            self.call_log.append(role)
            self.calls.append(role)
            self.contexts[role] = copy.deepcopy(context)
            self.invocations.append((role, context, workspace))
            self.challenger_contexts.append((copy.deepcopy(context), workspace))
            return RoleOutput(role, "completed", {
                "round_id": context["round_id"],
                "trigger_reasons": context["trigger_reasons"],
                "strongest_counterexample": "The measured gain may come from a different candidate.",
                "alternative_explanations": ["The changed kernel was not the evaluated kernel."],
                "missing_evidence": ["A matching Evaluate Event is needed."],
                "discriminating_check": "Evaluate the exact candidate digest.",
                "source_refs": context["source_refs"],
                "status": "completed",
            }, "", "", "fake")
        return super().invoke(role, context, workspace, **kwargs)


def test_curator_receives_read_only_round_evidence_and_prior_memory(setup):
    data, root, records = setup
    roles = ReviewRoles(data)
    result = Host(records, roles, runner_factory=lambda *_: FakeRunner(data, root)).run_round()

    assert result["status"] == "closed"
    context = roles.curator_contexts[0]
    assert context["round_id"] == 0
    assert "No rounds recorded." in context["case_memory"]
    assert context["round_records"]["round_plan"] == records.read_round_plan(0)
    assert context["round_records"]["assembler_decision"] == records.read_assembler_decision(0)
    assert context["round_records"]["experiments"]
    assert "workspace" not in context
    assert roles.invocations[-1][2] is None


def test_challenger_is_skipped_when_no_trigger_or_concrete_gap_exists(setup):
    data, root, records = setup
    runner = FakeRunner(data, root)
    roles = ReviewRoles(
        data, root=root,
        tuner_handoffs={role: HANDOFF for role in ("Compute", "Dataflow", "Schedule")},
        direct_actions={role: "evaluate" for role in ("Compute", "Dataflow", "Schedule")},
        assembler_output=lambda _role, _context, _workspace: _direct_decision(root, runner),
    )

    result = Host(records, roles, runner_factory=lambda *_: runner).run_round()

    assert result["status"] == "closed"
    assert roles.challenger_contexts == []
    assert "Challenger" not in roles.calls


def test_challenger_runs_for_lead_trigger_and_is_audited_without_workspace_or_actions(setup):
    data, root, records = setup
    plan = copy.deepcopy(data["round_plan"])
    plan["challenger_trigger"] = "A changed candidate has no matching passing Evaluate."
    roles = ReviewRoles(data, lead_plan=plan)
    runner = FakeRunner(data, root)

    result = Host(records, roles, runner_factory=lambda *_: runner).run_round()

    assert result["status"] == "closed"
    assert roles.calls[-2:] == ["Challenger", "Curator"]
    context, workspace = roles.challenger_contexts[0]
    assert workspace is None
    assert context["trigger_reasons"][0] == plan["challenger_trigger"]
    assert roles.invocations[-2][2] is None
    assert runner.calls == [
        ("profile", "parent_profile"), ("fork", "Compute"),
        ("fork", "Dataflow"), ("fork", "Schedule"),
    ]
    review_path = root / "method/ptomni/rounds/round_000/challenger/review.json"
    review = json.loads(review_path.read_text())
    assert review["status"] == "completed"
    assert review["discriminating_check"] == "Evaluate the exact candidate digest."
    assert roles.curator_contexts[0]["round_records"]["challenger_review"] == review
    assert records.read_run_state().round_status == "closed"


def test_host_detects_conflicting_tuner_evidence_without_lead_trigger(setup):
    data, root, records = setup
    dataflow = {
        "hypothesis": "Data movement is limiting latency.", "changes": ["change dataflow"],
        "rationale": "Compare transfer behavior.",
        "observed_evidence": [{"claim": "bottleneck", "value": "memory"}],
        "analyzer_refs": [], "limitations": [],
    }
    schedule = {
        "hypothesis": "Scheduling is limiting latency.", "changes": ["change schedule"],
        "rationale": "Compare scheduling behavior.",
        "observed_evidence": [{"claim": "bottleneck", "value": "compute"}],
        "analyzer_refs": [], "limitations": [],
    }
    roles = ReviewRoles(data, tuner_handoffs={"Dataflow": dataflow, "Schedule": schedule})

    Host(records, roles, runner_factory=lambda *_: FakeRunner(data, root)).run_round()

    context, workspace = roles.challenger_contexts[0]
    assert workspace is None
    assert any("bottleneck" in reason for reason in context["trigger_reasons"])
    assert roles.calls[-2:] == ["Challenger", "Curator"]


def test_curator_retry_does_not_repeat_challenger_or_hardware_actions(setup):
    data, root, records = setup
    plan = copy.deepcopy(data["round_plan"])
    plan["challenger_trigger"] = "Review the missing evaluation evidence."
    roles = ReviewRoles(data, lead_plan=plan, curator_failures=1)
    runner = FakeRunner(data, root)
    host = Host(records, roles, runner_factory=lambda *_: runner)

    assert host.run_round()["status"] == "curating"
    roles.curator_failures = 0
    assert host.run_round()["status"] == "closed"

    assert roles.calls.count("Challenger") == 1
    assert roles.calls.count("Curator") == 2
    assert len(runner.calls) == 4
    statuses = [json.loads(line) for line in
                (root / "method/ptomni/rounds/round_000/role_status.jsonl").read_text().splitlines()]
    assert [row["status"] for row in statuses if row["role"] == "Curator"] == ["failed", "completed"]


def test_invalid_curator_update_stays_recoverable_without_repeating_challenger(setup):
    data, root, records = setup
    plan = copy.deepcopy(data["round_plan"])
    plan["challenger_trigger"] = "Review this Round."

    class InvalidCurator(ReviewRoles):
        def invoke(self, role, context, workspace=None, **kwargs):
            if role == "Curator":
                self.calls.append(role)
                return RoleOutput(role, "completed", {"round_id": context["round_id"]}, "", "", "fake")
            return super().invoke(role, context, workspace, **kwargs)

    roles = InvalidCurator(data, lead_plan=plan)
    runner = FakeRunner(data, root)
    host = Host(records, roles, runner_factory=lambda *_: runner)

    assert host.run_round()["status"] == "curating"
    assert roles.calls.count("Challenger") == 1
    assert roles.calls.count("Curator") == 1
    assert host.run_round()["status"] == "curating"
    assert roles.calls.count("Challenger") == 1
    assert roles.calls.count("Curator") == 2
    assert len(runner.calls) == 4


def test_structured_curator_update_closes_round_without_retry(setup):
    data, root, records = setup

    class StructuredCuratorRoles(ReviewRoles):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.corrections = []

        def invoke(self, role, context, workspace=None, **kwargs):
            if role == "Curator":
                self.corrections.append(kwargs.get("correction"))
                update = curator_update(context["round_id"])
                update["updated_summary"] = {"best": "structured"}
                update["round_entry"] = {"summary": "structured"}
                return RoleOutput(role, "completed", update, "", "", "fake")
            return super().invoke(role, context, workspace, **kwargs)

    runner = FakeRunner(data, root)
    roles = StructuredCuratorRoles(data)
    result = Host(records, roles, runner_factory=lambda *_: runner).run_round()

    assert result["status"] == "closed"
    assert roles.corrections == [None]
    memory = records.read_case_memory()
    assert '"best": "structured"' in memory
    assert '"summary": "structured"' in memory
    assert runner.calls == [("profile", "parent_profile"), ("fork", "Compute"),
                            ("fork", "Dataflow"), ("fork", "Schedule")]
