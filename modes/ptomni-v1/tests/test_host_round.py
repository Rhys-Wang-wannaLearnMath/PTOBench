import importlib
import copy
import json
import shutil
import sys
from pathlib import Path

import pytest

_m_64780 = importlib.import_module("modes.ptomni-v1.contracts")
EventRef = _m_64780.EventRef
RoleOutput = _m_64780.RoleOutput
RunState = _m_64780.RunState
WorkspaceRef = _m_64780.WorkspaceRef
_m_64487 = importlib.import_module("modes.ptomni-v1.host")
Host = _m_64487.Host
_m_76147 = importlib.import_module("modes.ptomni-v1.records")
Records = _m_76147.Records
_m_35827 = importlib.import_module("modes.ptomni-v1.runner_adapter")
RunnerOutcome = _m_35827.RunnerOutcome


FIXTURE = Path(__file__).parent / "fixtures/round_inputs.json"
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "evaluator"))
import workspace as bench_workspace


def bind_candidate_fixture(data, root):
    digest = bench_workspace.source_manifest(root / "workspaces/worker_000")["content_sha256"]
    for item in (data["parent_candidate"], data["run_state"]["current_candidate"],
                 data["round_plan"]["parent_candidate_ref"], data["profile_event"]):
        item["candidate_sha256"] = digest
    if data["run_state"]["best_candidate"] is not None:
        data["run_state"]["best_candidate"]["candidate_sha256"] = digest


@pytest.fixture
def setup(tmp_path):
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


class FakeRunner:
    def __init__(self, data, root, *, profile="pass", fork_fail_owner=None, call_log=None):
        self.data, self.root, self.profile_mode = data, root, profile
        self.fork_fail_owner = fork_fail_owner
        self.call_log = call_log if call_log is not None else []
        self.calls = []

    def profile(self, workspace, authorization):
        self.call_log.append("Profile")
        self.calls.append(("profile", authorization["action"]))
        self.profile_workspace = workspace
        if self.profile_mode == "budget":
            return RunnerOutcome(
                action="profile", status="REJECTED", error_code="budget_exceeded", exit_code=3,
                event_seq=None, workspace_id=workspace.workspace_id,
                candidate_sha256=workspace_candidate(self.data), source_manifest=None,
                remaining_hardware_actions=0, event_ref=None, correctness=None, latency_us=None,
                integrity_passed=None, message="budget", raw=None, workspace_ref=workspace,
            )
        if self.profile_mode == "fail":
            return RunnerOutcome(
                action="profile", status="FAIL", error_code="action_failed", exit_code=1,
                event_seq=None, workspace_id=workspace.workspace_id,
                candidate_sha256=workspace_candidate(self.data),
                source_manifest=None, remaining_hardware_actions=1, event_ref=None,
                correctness=None, latency_us=None, integrity_passed=None, message="failed",
                raw=None, workspace_ref=workspace,
            )
        event = EventRef.from_dict(self.data["profile_event"])
        self._append_profile_event()
        return RunnerOutcome(
            action="profile", status="PASS", error_code=None, exit_code=0, event_seq=event.event_seq,
            workspace_id=workspace.workspace_id, candidate_sha256=workspace_candidate(self.data),
            source_manifest={}, remaining_hardware_actions=1, event_ref=event, correctness=None,
            latency_us=None, integrity_passed=True, message=None, raw={"status": "PASS"},
            workspace_ref=workspace,
        )

    def fork(self, parent_workspace, owner, round_id):
        self.call_log.append(f"Fork:{owner}")
        self.calls.append(("fork", owner))
        if owner == self.fork_fail_owner:
            return RunnerOutcome(
                action="fork", status="FAIL", error_code="action_failed", exit_code=1,
                event_seq=None, workspace_id=None, candidate_sha256=None, source_manifest=None,
                remaining_hardware_actions=1, event_ref=None, correctness=None, latency_us=None,
                integrity_passed=None, message="fork failed", raw=None, workspace_ref=None,
            )
        session_path = self.root / "session.json"
        session = json.loads(session_path.read_text())
        child_id = f"worker_{max(int(item[8:]) for item in session['workspaces']) + 1:03d}"
        parent_path = self.root / "workspaces" / parent_workspace.workspace_id
        child_path = self.root / "workspaces" / child_id
        shutil.copytree(parent_path, child_path)
        session["workspaces"][child_id] = {
            "path": f"workspaces/{child_id}", "parent": parent_workspace.workspace_id,
        }
        session_path.write_text(json.dumps(session))
        child = WorkspaceRef(parent_workspace.session_id, parent_workspace.case_id, child_id,
                             parent_workspace.workspace_id, owner, round_id)
        manifest = bench_workspace.source_manifest(child_path)
        event = self._append_event({
            "run_id": child.session_id, "action": "fork", "mode": None,
            "workspace": child_id, "content_sha256": None, "exit_code": 0,
            "error_code": None, "hardware_action": False, "action_started": False,
            "integrity_passed": True, "correctness_status": "not_run", "result": {},
            "state": "completed",
        })
        event_ref = EventRef.from_dict({
            "session_id": child.session_id, "case_id": child.case_id,
            "event_seq": event["seq"], "action": "fork", "state": "completed",
            "integrity_passed": True, "correctness_status": "not_run",
            "workspace_id": child_id, "candidate_sha256": None, "mode": None,
        })
        return RunnerOutcome(
            action="fork", status="PASS", error_code=None, exit_code=0,
            event_seq=event["seq"], workspace_id=child.workspace_id,
            candidate_sha256=manifest["content_sha256"], source_manifest=manifest,
            remaining_hardware_actions=1, event_ref=event_ref, correctness=None, latency_us=None,
            integrity_passed=True, message=None, raw={"status": "PASS"}, workspace_ref=child,
        )

    def workspace_ref(self, candidate, *, owner="host"):
        session = json.loads((self.root / "session.json").read_text())
        info = session["workspaces"][candidate.workspace_id]
        round_id = getattr(self, "active_round", getattr(self, "followup_round", self.data["run_state"]["round"]))
        return WorkspaceRef(candidate.session_id, candidate.case_id, candidate.workspace_id,
                            info["parent"], owner, round_id)

    def candidate_manifest(self, workspace):
        return bench_workspace.source_manifest(self.workspace_path(workspace))

    def read_event_ledger(self):
        return [json.loads(line) for line in (self.root / "events.jsonl").read_text().splitlines() if line.strip()]

    def read_events(self):
        refs = []
        for event in self.read_event_ledger():
            action = event.get("action")
            if action not in {"fork", "profile", "evaluate"}:
                continue
            refs.append(EventRef.from_dict({
                "session_id": event.get("run_id", "fixture-session"), "case_id": "fixture.case",
                "event_seq": event["seq"], "action": action, "state": event.get("state", "completed"),
                "integrity_passed": event.get("integrity_passed", False),
                "correctness_status": event.get("correctness_status"),
                "workspace_id": event.get("workspace"), "candidate_sha256": event.get("content_sha256"),
                "mode": event.get("mode", "combined" if action == "profile" else
                                   "clean" if action == "evaluate" else None),
            }))
        return refs

    def workspace_path(self, workspace):
        return self.root / "workspaces" / workspace.workspace_id

    def snapshot_candidate(self, workspace, destination):
        return bench_workspace.copy_candidate_tree(self.workspace_path(workspace), Path(destination))

    def _append_profile_event(self):
        event = self.data["profile_event"]
        self._append_event({
            "run_id": event["session_id"], "action": "profile",
            "mode": "combined", "workspace": event["workspace_id"],
            "content_sha256": event["candidate_sha256"], "exit_code": 0, "error_code": None,
            "hardware_action": True, "action_started": True, "integrity_passed": True,
            "correctness_status": "not_run", "result": {}, "state": "completed",
        })

    def _append_event(self, row):
        events_path = self.root / "events.jsonl"
        existing = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
        row["seq"] = len(existing) + 1
        with events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        return row


def workspace_candidate(data):
    return data["parent_candidate"]["candidate_sha256"]


class FakeRoles:
    def __init__(self, data, *, fail_role=None, curator_failures=0, assembler_invalid=False,
                 assembler_requests_composition=False, lead_plan=None, tuner_handoffs=None,
                 direct_actions=None, assembler_output=None, assembler_action=None,
                 call_log=None, root=None):
        self.data = data
        self.call_log = call_log if call_log is not None else []
        self.fail_role = fail_role
        self.curator_failures = curator_failures
        self.assembler_invalid = assembler_invalid
        self.assembler_requests_composition = assembler_requests_composition
        self.lead_plan = lead_plan
        self.tuner_handoffs = tuner_handoffs or {}
        self.direct_actions = direct_actions or {}
        self.assembler_output = assembler_output
        self.assembler_action = assembler_action
        self.assembler_invocations = 0
        self.root = root
        self.calls = []
        self.contexts = {}
        self.invocations = []
        self.assembler_workspace = None

    def invoke(self, role, context, workspace=None, **kwargs):
        self.call_log.append(role)
        self.calls.append(role)
        self.contexts[role] = context
        self.invocations.append((role, context, workspace))
        if role in {"Compute", "Dataflow", "Schedule"} and self.root is not None and workspace is not None:
            workspace_ref = WorkspaceRef.from_dict(workspace)
            source = self.root / "workspaces" / workspace_ref.workspace_id / "candidate/kernel.py"
            source.write_text(f"{role.lower()} = 1\n", encoding="utf-8")
            action = self.direct_actions.get(role)
            if action is not None:
                action = {"action": action} if isinstance(action, str) else action
                action_name = action["action"]
                target_workspace = action.get("workspace_id", workspace_ref.workspace_id)
                target_path = self.root / "workspaces" / target_workspace
                manifest = bench_workspace.source_manifest(target_path)
                events_path = self.root / "events.jsonl"
                existing = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
                hardware_action = action_name in {"profile", "evaluate"}
                event = {
                    "run_id": "fixture-session", "seq": len(existing) + 1, "action": action_name,
                    "mode": "combined" if action_name == "profile" else
                            "clean" if action_name == "evaluate" else None,
                    "workspace": target_workspace,
                    "content_sha256": manifest["content_sha256"] if hardware_action else None,
                    "exit_code": 0, "error_code": None, "hardware_action": hardware_action,
                    "action_started": hardware_action, "integrity_passed": True,
                    "correctness_status": action.get("correctness_status", "pass" if action_name == "evaluate"
                                                      else "not_run"),
                    "latency_us": action.get("latency_us", 12.0), "result": {}, "state": "completed",
                }
                with events_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(event) + "\n")
                if action.get("mutate_after") is not None:
                    source.write_text(action["mutate_after"], encoding="utf-8")
        if role == "Assembler":
            self.assembler_workspace = workspace
            if self.assembler_requests_composition and self.assembler_invocations == 0:
                self.assembler_invocations += 1
                return RoleOutput(role, "completed", {"request_composition": True}, "", "", "fake")
            self.assembler_invocations += 1
            if workspace is not None and self.root is not None and self.assembler_action is not None:
                workspace_ref = WorkspaceRef.from_dict(workspace)
                action = self.assembler_action
                source = self.root / "workspaces" / workspace_ref.workspace_id / "candidate/kernel.py"
                if action.get("mutate"):
                    source.write_text(action["mutate"], encoding="utf-8")
                event_action = action.get("action", "evaluate")
                manifest = bench_workspace.source_manifest(self.root / "workspaces" / workspace_ref.workspace_id)
                events_path = self.root / "events.jsonl"
                existing = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
                event = {
                    "run_id": "fixture-session", "seq": len(existing) + 1, "action": event_action,
                    "mode": "clean" if event_action == "evaluate" else "combined",
                    "workspace": workspace_ref.workspace_id, "content_sha256": manifest["content_sha256"],
                    "exit_code": 0, "error_code": None, "hardware_action": True,
                    "action_started": True, "integrity_passed": True,
                    "correctness_status": action.get("correctness_status", "pass"),
                    "latency_us": action.get("latency_us", 11.0), "result": {}, "state": "completed",
                }
                with events_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(event) + "\n")
            if self.assembler_output is not None:
                value = self.assembler_output(role, context, workspace)
                return RoleOutput(role, "completed", copy.deepcopy(value), "", "", "fake")
        if role == "Curator" and self.curator_failures:
            self.curator_failures -= 1
            return RoleOutput(role, "failed", None, "", "curator failed", "fake")
        if role == self.fail_role:
            return RoleOutput(role, "failed", None, "", "agent failed", "fake")
        if role == "Lead":
            plan = self.lead_plan if self.lead_plan is not None else self.data["round_plan"]
            return RoleOutput(role, "completed", copy.deepcopy(plan), "", "", "fake")
        if role == "Assembler":
            if self.assembler_invalid:
                return RoleOutput(role, "completed", {"invalid": True}, "", "", "fake")
            return RoleOutput(role, "completed", {
                "selected_candidate_ref": None,
                "selected_workspace_ref": None,
                "source_candidates": [self.data["parent_candidate"]],
                "composition_attempted": False,
                "composition_workspace_ref": None,
                "composition_evaluate_ref": None,
                "decision_reason": "no Candidate result is available in the Round skeleton",
                "evidence_refs": [],
                "next_parent_candidate_ref": None,
                "status": "incomplete",
            }, "", "", "fake")
        if role == "Curator":
            source_ref = (f"rounds/round_{context['round_id']:03d}/lead/plan_submission.json"
                          if context.get("lead_plan_submission") else None)
            return RoleOutput(role, "completed", curator_update(context["round_id"], source_ref=source_ref), "", "", "fake")
        if role in self.tuner_handoffs:
            return RoleOutput(role, "completed", copy.deepcopy(self.tuner_handoffs[role]), "", "", "fake")
        return RoleOutput(role, "failed" if self.fail_role == role else "completed",
                          {"role": role, "ok": True} if self.fail_role != role else None,
                          "", "", "fake")


def curator_update(round_id=0, source_ref=None):
    return {"round_id": round_id, "updated_summary": "fake summary", "round_entry": "fake entry",
            "source_refs": [source_ref or f"rounds/round_{round_id:03d}/round_plan.json"]}


def test_happy_path_is_sequential_and_archived(setup):
    data, root, records = setup
    call_log = []
    runner, roles = FakeRunner(data, root, call_log=call_log), FakeRoles(data, call_log=call_log)
    host = Host(records, roles, runner_factory=lambda *_: runner)

    result = host.run_round()

    assert result["status"] == "closed"
    assert roles.calls == ["Lead", "Compute", "Dataflow", "Schedule", "Assembler", "Challenger", "Curator"]
    assert runner.calls == [("profile", "parent_profile"), ("fork", "Compute"),
                            ("fork", "Dataflow"), ("fork", "Schedule")]
    assert runner.profile_workspace.parent_workspace_id is None
    assert call_log == ["Lead", "Profile", "Fork:Compute", "Compute", "Fork:Dataflow", "Dataflow",
                        "Fork:Schedule", "Schedule", "Assembler", "Challenger", "Curator"]
    assert records.read_run_state().round_status == "closed"
    round_dir = root / "method/ptomni/rounds/round_000"
    assert (round_dir / "round_plan.json").is_file()
    assert (round_dir / "shared_profile.json").is_file()
    assert (round_dir / "assembler/decision.json").is_file()
    assert (round_dir / "curator/update.json").is_file()
    assert [item["action"] for item in records.read_event_refs(0)] == [
        "profile", "fork", "fork", "fork",
    ]
    shared = json.loads((round_dir / "shared_profile.json").read_text())
    assert shared["profile_event_id"] == "fixture-session:1"
    assert shared["event_seq"] == 1
    assert shared["workspace_ref"]["workspace_id"] == "worker_000"


def test_parent_candidate_in_forked_workspace_keeps_registered_parent(setup):
    data, root, records = setup
    parent = root / "workspaces/worker_000"
    child = root / "workspaces/worker_001"
    shutil.copytree(parent, child)
    digest = bench_workspace.source_manifest(child)["content_sha256"]
    for item in (data["parent_candidate"], data["run_state"]["current_candidate"],
                 data["round_plan"]["parent_candidate_ref"], data["profile_event"]):
        item.update(workspace_id="worker_001", candidate_sha256=digest)
    state = RunState.from_dict(data["run_state"])
    records.state_path.write_text(json.dumps(state.to_dict()))
    session_path = root / "session.json"
    session = json.loads(session_path.read_text())
    session["workspaces"]["worker_001"] = {
        "path": "workspaces/worker_001", "parent": "worker_000",
    }
    session_path.write_text(json.dumps(session))
    runner = FakeRunner(data, root)

    Host(records, FakeRoles(data), runner_factory=lambda *_: runner).run_round()

    assert runner.profile_workspace.workspace_id == "worker_001"
    assert runner.profile_workspace.parent_workspace_id == "worker_000"


@pytest.mark.parametrize("mode", ["fail", "budget"])
def test_profile_failure_stops_tuners_and_is_structured(setup, mode):
    data, root, records = setup
    runner, roles = FakeRunner(data, root, profile=mode), FakeRoles(data)

    result = Host(records, roles, runner_factory=lambda *_: runner).run_round()

    assert result["status"] == "closed"
    assert roles.calls == ["Lead", "Challenger", "Curator"]
    shared = json.loads((root / "method/ptomni/rounds/round_000/shared_profile.json").read_text())
    assert shared["action_status"] != "PASS"
    statuses = [json.loads(line) for line in (root / "method/ptomni/rounds/round_000/role_status.jsonl").read_text().splitlines()]
    assert [row["role"] for row in statuses] == ["Lead", "Challenger", "Curator"]
    if mode == "budget":
        assert records.read_run_state().stop_status == "budget_exhausted"


def test_agent_failure_and_invalid_assembler_are_not_success(setup):
    data, root, records = setup
    call_log = []
    runner, roles = FakeRunner(data, root, call_log=call_log), FakeRoles(
        data, fail_role="Dataflow", assembler_invalid=True, call_log=call_log,
    )

    result = Host(records, roles, runner_factory=lambda *_: runner).run_round()

    assert result["status"] == "closed"
    assert result["role_statuses"]["Dataflow"] == "failed"
    assert result["role_statuses"]["Assembler"] == "completed"
    assert call_log == ["Lead", "Profile", "Fork:Compute", "Compute", "Fork:Dataflow", "Dataflow",
                        "Fork:Schedule", "Schedule", "Assembler", "Challenger", "Curator"]
    statuses = [json.loads(line) for line in (root / "method/ptomni/rounds/round_000/role_status.jsonl").read_text().splitlines()]
    assert next(row for row in statuses if row["role"] == "Dataflow")["status"] == "failed"
    decision = json.loads((root / "method/ptomni/rounds/round_000/assembler/decision.json").read_text())
    assert decision["status"] == "incomplete"
    assert records.read_run_state().current_candidate == RunState.from_dict(data["run_state"]).current_candidate


def test_assembler_timeout_is_recorded_and_round_still_reaches_curator(setup):
    data, root, records = setup
    runner = FakeRunner(data, root)

    class TimedOutAssembler(FakeRoles):
        def invoke(self, role, context, **kwargs):
            if role == "Assembler":
                self.calls.append(role)
                return RoleOutput(role, "timed_out", None, "", "role timeout", "fake")
            return super().invoke(role, context, **kwargs)

    roles = TimedOutAssembler(data)
    result = Host(records, roles, runner_factory=lambda *_: runner).run_round()

    assert result["status"] == "closed"
    assert result["role_statuses"]["Assembler"] == "timed_out"
    assert roles.calls[-1] == "Curator"
    assert records.read_run_state().round_status == "closed"
    decision = json.loads((root / "method/ptomni/rounds/round_000/assembler/decision.json").read_text())
    assert decision["status"] == "incomplete"


def test_curator_retry_does_not_repeat_profile_or_roles(setup):
    data, root, records = setup
    call_log = []
    runner, roles = FakeRunner(data, root, call_log=call_log), FakeRoles(
        data, curator_failures=1, call_log=call_log,
    )
    host = Host(records, roles, runner_factory=lambda *_: runner)

    first = host.run_round()
    assert first["status"] == "curating"
    assert records.read_run_state().round_status == "curating"
    first_calls, first_runner = list(roles.calls), list(runner.calls)

    roles.curator_failures = 0
    second = host.run_round()

    assert second["status"] == "closed"
    assert roles.calls == first_calls + ["Curator"]
    assert runner.calls == first_runner
    assert call_log == ["Lead", "Profile", "Fork:Compute", "Compute", "Fork:Dataflow", "Dataflow",
                        "Fork:Schedule", "Schedule", "Assembler", "Challenger", "Curator", "Curator"]
    statuses = [json.loads(line) for line in (root / "method/ptomni/rounds/round_000/role_status.jsonl").read_text().splitlines()]
    assert [row["status"] for row in statuses if row["role"] == "Curator"] == ["failed", "completed"]
