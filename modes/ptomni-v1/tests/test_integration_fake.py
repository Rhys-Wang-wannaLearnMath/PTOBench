import importlib
import copy
import json
from pathlib import Path

_m_770 = importlib.import_module("modes.ptomni-v1.contracts")
EventRef = _m_770.EventRef
RoleOutput = _m_770.RoleOutput
_m_73876 = importlib.import_module("modes.ptomni-v1.runner_adapter")
RunnerOutcome = _m_73876.RunnerOutcome
_m_10209 = importlib.import_module("modes.ptomni-v1.tests.test_host_round")
FakeRoles = _m_10209.FakeRoles
FakeRunner = _m_10209.FakeRunner
_m_88216 = importlib.import_module("modes.ptomni-v1.tests.test_host_round")
round_setup = _m_88216.setup
method_runner = importlib.import_module("modes.ptomni-v1.runner")


def _round_plan(data, round_id, candidate):
    plan = copy.deepcopy(data["round_plan"])
    plan.update(round_id=round_id, parent_candidate_ref=candidate)
    if round_id > 0:
        plan["selected_tuners"] = ["Schedule"]
        plan["tuner_tasks"] = {"Schedule": plan["tuner_tasks"]["Schedule"]}
    return plan


def test_fake_run_replays_two_rounds_without_repeating_actions(tmp_path):
    data, root, records = round_setup.__wrapped__(tmp_path)
    call_log = []

    class TwoRoundRunner(FakeRunner):
        profile_count = 0
        active_round = 0
        followup_round = 1
        call_count = 0
        initial_candidate = "worker_000"

        def workspace_ref(self, candidate, *, owner="host"):
            self.call_count += 1
            ref = super().workspace_ref(candidate, owner=owner)
            round_id = self.active_round
            if candidate.workspace_id == "worker_001" and self.profile_count == 0:
                round_id = 1
            return ref.__class__(ref.session_id, ref.case_id, ref.workspace_id,
                                 ref.parent_workspace_id, ref.owner, round_id)

        def profile(self, workspace, authorization):
            self.initial_candidate = workspace.workspace_id
            self.active_round = workspace.round_id
            self.profile_count += 1
            if self.profile_count > 2:
                self.calls.append(("profile", authorization["action"]))
                return RunnerOutcome(
                    action="profile", status="REJECTED", error_code="budget_exceeded", exit_code=3,
                    event_seq=None, workspace_id=workspace.workspace_id,
                    candidate_sha256=self.candidate_manifest(workspace)["content_sha256"],
                    source_manifest=None, remaining_hardware_actions=0, event_ref=None,
                    correctness=None, latency_us=None, integrity_passed=None, message="budget",
                    raw=None, workspace_ref=workspace,
                )
            event_seq = len(self.read_event_ledger()) + 1
            event = copy.deepcopy(self.data["profile_event"])
            event["event_seq"] = event_seq
            event["workspace_id"] = workspace.workspace_id
            event["candidate_sha256"] = self.candidate_manifest(workspace)["content_sha256"]
            event_ref = EventRef.from_dict(event)
            self._append_event({
                "run_id": event_ref.session_id, "action": "profile", "mode": "combined",
                "workspace": workspace.workspace_id, "content_sha256": event_ref.candidate_sha256,
                "exit_code": 0, "error_code": None, "hardware_action": True,
                "action_started": True, "integrity_passed": True, "correctness_status": "not_run",
                "result": {}, "state": "completed",
            })
            self.calls.append(("profile", authorization["action"]))
            return RunnerOutcome(
                action="profile", status="PASS", error_code=None, exit_code=0,
                event_seq=event_seq, workspace_id=workspace.workspace_id,
                candidate_sha256=event_ref.candidate_sha256, source_manifest={},
                remaining_hardware_actions=1, event_ref=event_ref, correctness=None, latency_us=None,
                integrity_passed=True, message=None, raw={"status": "PASS"}, workspace_ref=workspace,
            )

    class TwoRoundRoles(FakeRoles):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.profile_tools = {}

        def invoke(self, role, context, workspace=None, **kwargs):
            tool = kwargs.get("profile_reader")
            if tool is not None:
                self.profile_tools.setdefault(role, []).append({
                    "names": [spec["name"] for spec in tool.specifications()],
                    "events": context.get("profile_events", []),
                })
            if role == "Lead":
                self.calls.append(role)
                self.contexts[role] = context
                self.invocations.append((role, context, workspace))
                state = records.read_run_state()
                fake_runner.active_round = state.round
                plan = _round_plan(data, state.round, state.current_candidate.to_dict())
                return RoleOutput(role, "completed", plan, "", "", "fake")
            return super().invoke(role, context, workspace, **kwargs)

    handoff = {
        "hypothesis": "A focused schedule change improves the candidate.",
        "changes": ["Updated candidate/kernel.py."],
        "rationale": "The change follows the shared evidence.",
        "observed_evidence": [], "analyzer_refs": [], "limitations": [],
    }

    def assembler_decision(_role, context, _workspace):
        round_id = context["round_id"]
        round_context = records.read_round_context(round_id)
        candidates, workspaces = [], []
        for role, experiment in round_context["experiments"].items():
            candidates.append(experiment["candidate_ref"])
            view = json.loads((records.round_dir(round_id) / f"tuner_{role.lower()}" / "workspace.json").read_text())
            workspaces.append(view["workspace_ref"])
        selected, selected_workspace = candidates[0], workspaces[0]
        evidence = [ref for ref in round_context["event_refs"] if ref["action"] == "evaluate"]
        return {
            "selected_candidate_ref": selected, "selected_workspace_ref": selected_workspace,
            "source_candidates": candidates, "composition_attempted": False,
            "composition_workspace_ref": None, "composition_evaluate_ref": None,
            "decision_reason": "The selected Candidate has a passing Evaluate Event.",
            "evidence_refs": evidence, "next_parent_candidate_ref": selected, "status": "pass",
        }

    fake_runner = TwoRoundRunner(data, root, call_log=call_log)
    roles = TwoRoundRoles(
        data, call_log=call_log, root=root,
        tuner_handoffs={role: handoff for role in ("Compute", "Dataflow", "Schedule")},
        direct_actions={role: "evaluate" for role in ("Compute", "Dataflow", "Schedule")},
        assembler_output=assembler_decision,
    )
    session_id, case_id = "fixture-session", "fixture.case"
    (records.root / "config.json").write_text(json.dumps({
        "schema_version": 1, "run_id": "fixture-run", "session_id": session_id,
        "case_id": case_id, "profile_sha256": "p" * 64,
    }))
    (records.root / "mode_manifest.json").write_text(json.dumps(method_runner._mode_manifest()))
    wiki = method_runner.freeze_wiki(
        method_runner.ROOT / "pto_wiki/pypto_wiki", root, root / "workspaces/worker_000")
    (records.root / "wiki_manifest.json").write_text(json.dumps(wiki))
    result = method_runner.run({
        "context": {"session_root": str(root), "session_id": session_id,
                    "workspace": str(root / "workspaces/worker_000"),
                    "case": {"case_id": case_id}, "budget": {"max_hardware_actions": 3}},
        "preflight": {"profile": {"backend": "pi", "sha256": "p" * 64}},
    }, role_session_factory=lambda *_: roles, runner_factory=lambda *_: fake_runner)

    assert result["status"] == "closed"
    assert result["stop_status"] == "budget_exhausted"
    assert result["rounds_completed"] == 3
    assert records.read_run_state().round == 2
    assert [call[0] for call in fake_runner.calls].count("profile") == 3
    assert len([call for call in fake_runner.calls if call[0] == "fork"]) == 4
    assert len([call for call in roles.invocations if call[0] == "Curator"]) == 3
    lead_contexts = [context for role, context, _ in roles.invocations if role == "Lead"]
    assert len(lead_contexts) == 3
    plans = [json.loads((records.round_dir(index) / "round_plan.json").read_text()) for index in (0, 1)]
    assert [plan["selected_tuners"] for plan in plans] == [
        ["Compute", "Dataflow", "Schedule"], ["Schedule"],
    ]
    assert roles.profile_tools["Compute"][0]["names"] == ["ptomni_profile_read"]
    assert roles.profile_tools["Compute"][0]["events"][0]["event_seq"] == 1
    assert roles.profile_tools["Lead"][0]["events"][0]["event_seq"] == 1
    assert "fake summary" in lead_contexts[1]["case_memory_summary"]
    assert lead_contexts[1]["previous_round_summary"]["round_plan"]["round_id"] == 0
    assert "fake summary" in records.read_case_memory()

    committed_events = {event["seq"]: event for event in fake_runner.read_event_ledger()}
    for round_id in (0, 1, 2):
        round_dir = records.round_dir(round_id)
        if round_id < 2:
            plan = json.loads((round_dir / "round_plan.json").read_text())
            assert plan["round_id"] == round_id
        assert (round_dir / "curator/update.json").is_file()
        for event in records.read_event_refs(round_id):
            committed = committed_events[event["event_seq"]]
            assert event["action"] == committed["action"]
            assert event["workspace_id"] == committed["workspace"]
            assert event["candidate_sha256"] == committed["content_sha256"]
            assert event["state"] == committed["state"]


def test_fake_replay_keeps_analyzer_fixture_identity_stable(tmp_path):
    _m_89689 = importlib.import_module("modes.ptomni-v1.pto_analyzer.tests.test_toolset")
    fixture_session = _m_89689.fixture_session
    _m_6332 = importlib.import_module("modes.ptomni-v1.pto_analyzer")
    ProfileRef = _m_6332.ProfileRef
    open_toolset = _m_6332.open_toolset
    _m_77400 = importlib.import_module("modes.ptomni-v1.profile_reader")
    ProfileReader = _m_77400.ProfileReader

    root = tmp_path / "profile"
    profile = fixture_session(root)
    events = root / "events.jsonl"
    row = json.loads(events.read_text().splitlines()[0])
    row.update(workspace="worker_000", correctness_status="not_run")
    events.write_text(json.dumps(row) + "\n")
    manifest = json.loads((root / "protection/manifest.json").read_text())
    import hashlib
    manifest["roots"]["events"]["entries"][""]["sha256"] = hashlib.sha256(events.read_bytes()).hexdigest()
    (root / "protection/manifest.json").write_text(json.dumps(manifest))
    ref = EventRef.from_dict({
        "session_id": "fixture-session", "case_id": "fixture.case", "event_seq": 1,
        "action": "profile", "state": "completed", "integrity_passed": True,
        "correctness_status": "not_run", "workspace_id": "worker_000",
        "candidate_sha256": "a" * 64, "mode": "combined",
    })
    result = ProfileReader(root, allowed_events=[ref]).read(ref, "perf_hints.log")
    assert result["profile"]["event_id"] == profile.event_id
    assert result["sha256"] == hashlib.sha256(
        (root / "staging/action_000001/artifacts/perf_hints.log").read_bytes()).hexdigest()
    tool_session = open_toolset("Compute", ProfileRef.from_event(root, 1))
    observation = tool_session.call("compute_mapping_check", {"limit": 1})
    assert observation["profile"]["event_id"] == profile.event_id
    replay = open_toolset("Compute", ProfileRef.from_event(root, 1)).call("compute_mapping_check", {"limit": 1})
    assert observation == replay
