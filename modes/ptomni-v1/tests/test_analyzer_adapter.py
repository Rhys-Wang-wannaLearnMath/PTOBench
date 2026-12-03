import importlib
import json
import hashlib
from pathlib import Path

import pytest

_m_24733 = importlib.import_module("modes.ptomni-v1.pto_analyzer.tests.test_toolset")
fixture_session = _m_24733.fixture_session
_m_88216 = importlib.import_module("modes.ptomni-v1.tests.test_host_round")
FakeRoles = _m_88216.FakeRoles
FakeRunner = _m_88216.FakeRunner
round_setup = _m_88216.setup
_m_77685 = importlib.import_module("modes.ptomni-v1.tools")
tool_names_by_role = _m_77685.tool_names_by_role


def _add_profile_workspace(root):
    events_path = root / "events.jsonl"
    event = json.loads(events_path.read_text())
    event.update(run_id="fixture-session", workspace="worker_000", correctness_status="not_run")
    events_path.write_text(json.dumps(event) + "\n")
    path = root / "protection/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["roots"]["events"]["entries"][""]["sha256"] = hashlib.sha256(events_path.read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))


def test_analyzer_adapter_binds_explicit_profile_and_role_scope(tmp_path):
    _m_37318 = importlib.import_module("modes.ptomni-v1.analyzer_adapter")
    AnalyzerAdapter = _m_37318.AnalyzerAdapter

    root = fixture_session(tmp_path).session_root
    _add_profile_workspace(root)
    adapter = AnalyzerAdapter.open(root, "Compute", {
        "session_id": "fixture-session", "case_id": "fixture.case", "event_seq": 1,
        "action": "profile", "state": "completed", "integrity_passed": True,
        "correctness_status": "not_run",
        "workspace_id": "worker_000", "candidate_sha256": "a" * 64, "mode": "combined",
    })

    assert [item["name"] for item in adapter.specifications()] == list(tool_names_by_role()["Compute"])
    result = adapter.call("compute_mapping_check", {"limit": 1}, tool_call_id="call-1")
    assert result["profile"]["event_id"] == "fixture-session:1"
    assert result["profile"]["candidate_sha256"] == "a" * 64
    assert result["tool_call_id"] == "call-1"
    with pytest.raises(PermissionError):
        adapter.call("tile_access_check", {}, tool_call_id="call-2")


def test_analyzer_adapter_rejects_profile_identity_and_invalid_registration(tmp_path):
    _m_15768 = importlib.import_module("modes.ptomni-v1.analyzer_adapter")
    AnalyzerAdapter = _m_15768.AnalyzerAdapter

    root = fixture_session(tmp_path).session_root
    _add_profile_workspace(root)
    event = {"session_id": "fixture-session", "case_id": "fixture.case", "event_seq": 1,
             "action": "profile", "state": "completed", "integrity_passed": True,
             "correctness_status": "not_run",
             "workspace_id": "worker_000", "candidate_sha256": "a" * 64, "mode": "combined"}
    with pytest.raises(ValueError, match="Candidate"):
        AnalyzerAdapter.open(root, "Compute", {**event, "candidate_sha256": "b" * 64})
    adapter = AnalyzerAdapter.open(root, "Compute", event)
    names = [item["name"] for item in adapter.specifications()]
    assert adapter.validate_registered(names, names)
    with pytest.raises(ValueError, match="inactive"):
        adapter.validate_registered(names, names[:1])


def test_tuner_analyzer_refreshes_after_own_profile(tmp_path, monkeypatch):
    _m_99240 = importlib.import_module("modes.ptomni-v1.pto_analyzer")
    open_toolset = _m_99240.open_toolset
    _m_76574 = importlib.import_module("modes.ptomni-v1.tools")
    RefreshingAnalyzerToolAdapter = _m_76574.RefreshingAnalyzerToolAdapter

    initial_ref = fixture_session(tmp_path)
    root = initial_ref.session_root
    _add_profile_workspace(root)
    initial = open_toolset("Compute", initial_ref)
    events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
    events.append({**events[0], "seq": 2, "workspace": "worker_001", "content_sha256": "b" * 64})
    (root / "events.jsonl").write_text("\n".join(json.dumps(event) for event in events) + "\n")

    class Refreshed:
        profile = {"event_id": "fixture-session:2", "event_seq": 2}

        def call(self, name, args=None):
            return {"profile": self.profile, "name": name}

    monkeypatch.setattr(_m_76574.ProfileRef, "from_event", lambda *_: object())
    monkeypatch.setattr(_m_76574, "open_toolset", lambda *_: Refreshed())
    adapter = RefreshingAnalyzerToolAdapter(initial, root, "worker_001")

    result = adapter.call("compute_mapping_check", {})

    assert result["profile"]["event_id"] == "fixture-session:2"


def test_analyzer_manifest_records_mode_local_source_and_routes():
    manifest = json.loads((Path(__file__).parents[1] / "analyzer_manifest.json").read_text())
    assert manifest["source"] == "modes/ptomni-v1/pto_analyzer"
    assert set(manifest["roles"]) == {"Compute", "Dataflow", "Schedule"}
    assert sum(len(value) for value in manifest["roles"].values()) == 9


def test_host_gives_each_tuner_only_its_shared_profile_tool_scope(tmp_path):
    _m_96183 = importlib.import_module("modes.ptomni-v1.contracts")
    EventRef = _m_96183.EventRef
    _m_33084 = importlib.import_module("modes.ptomni-v1.host")
    Host = _m_33084.Host
    _m_65655 = importlib.import_module("modes.ptomni-v1.runner_adapter")
    RunnerOutcome = _m_65655.RunnerOutcome

    data, root, records = round_setup.__wrapped__(tmp_path)
    digest = data["run_state"]["current_candidate"]["candidate_sha256"]
    profile_ref = fixture_session(root, candidate_sha256=digest)
    session_path = root / "session.json"
    session_data = json.loads(session_path.read_text())
    session_data["workspaces"] = {"worker_000": {"path": "workspaces/worker_000", "parent": None}}
    session_path.write_text(json.dumps(session_data))
    protection_path = root / "protection/manifest.json"
    protection = json.loads(protection_path.read_text())
    protection["roots"]["session"]["entries"][""]["sha256"] = hashlib.sha256(session_path.read_bytes()).hexdigest()
    protection_path.write_text(json.dumps(protection))
    events_path = root / "events.jsonl"
    event = json.loads(events_path.read_text())
    event["run_id"] = "fixture-session"
    event["correctness_status"] = "not_run"
    event["workspace"] = "worker_000"
    events_path.write_text(json.dumps(event) + "\n")
    protection = json.loads(protection_path.read_text())
    protection["roots"]["events"]["entries"][""]["sha256"] = hashlib.sha256(events_path.read_bytes()).hexdigest()
    protection_path.write_text(json.dumps(protection))
    data["profile_event"].update({
        "session_id": "fixture-session", "case_id": "fixture.case", "event_seq": 1,
        "workspace_id": "worker_000", "candidate_sha256": digest,
    })

    class BoundRunner(FakeRunner):
        def _refresh_protection(self):
            path = root / "protection/manifest.json"
            manifest = json.loads(path.read_text())
            for name, filename in (("session", "session.json"), ("events", "events.jsonl")):
                manifest["roots"][name]["entries"][""]["sha256"] = hashlib.sha256(
                    (root / filename).read_bytes()).hexdigest()
            path.write_text(json.dumps(manifest))

        def profile(self, workspace, authorization):
            self.calls.append(("profile", authorization["action"]))
            event = EventRef.from_dict(data["profile_event"])
            return RunnerOutcome(
                action="profile", status="PASS", error_code=None, exit_code=0, event_seq=1,
                workspace_id=workspace.workspace_id, candidate_sha256=digest, source_manifest={},
                remaining_hardware_actions=1, event_ref=event, correctness=None, latency_us=None,
                integrity_passed=True, message=None, raw={"status": "PASS"}, workspace_ref=workspace,
            )

        def fork(self, *args, **kwargs):
            result = super().fork(*args, **kwargs)
            self._refresh_protection()
            return result

    class BoundRoles(FakeRoles):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.analyzer_scopes = {}

        def invoke(self, role, context, workspace=None, **kwargs):
            if role in tool_names_by_role():
                tool_session = kwargs.get("tool_session")
                self.analyzer_scopes[role] = {
                    "names": list(kwargs.get("tool_scope") or ()),
                    "profile": tool_session.profile if tool_session else None,
                    "status": context.get("analyzer_status"),
                }
                if tool_session:
                    tool_session.call(tool_names_by_role()[role][0], {})
            return super().invoke(role, context, workspace, **kwargs)

    runner = BoundRunner(data, root)
    roles = BoundRoles(data)
    result = Host(records, roles, runner_factory=lambda *_: runner).run_round()

    assert result["status"] == "closed"
    assert set(roles.analyzer_scopes) == set(tool_names_by_role())
    for role, scope in roles.analyzer_scopes.items():
        assert scope["names"] == list(tool_names_by_role()[role])
        assert scope["profile"]["event_id"] == profile_ref.event_id
        assert scope["profile"]["candidate_sha256"] == digest
        assert scope["status"] == "available"
