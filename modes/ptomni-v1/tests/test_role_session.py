import importlib
import json
import os
from pathlib import Path
import signal
import sys
import textwrap
import sys

import pytest

_m_63942 = importlib.import_module("modes.ptomni-v1.contracts")
WorkspaceRef = _m_63942.WorkspaceRef
_m_11496 = importlib.import_module("modes.ptomni-v1.tools")
open_tool_session = _m_11496.open_tool_session
static_tool_specs = _m_11496.static_tool_specs
tool_names_by_role = _m_11496.tool_names_by_role
verify_source_identity = _m_11496.verify_source_identity


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "evaluator"))


def fake_pi(tmp_path):
    script = tmp_path / "fake_pi.py"
    script.write_text(textwrap.dedent(r"""
        import json, os, re, signal, socket, sys, time
        from pathlib import Path

        args = sys.argv[1:]
        def option(name):
            return args[args.index(name) + 1] if name in args else None
        prompt = args[-1]
        session_dir = Path(option('--session-dir'))
        session_dir.mkdir(parents=True, exist_ok=True)
        (session_dir / (str(os.getpid()) + '.jsonl')).write_text(json.dumps({
            'id': str(os.getpid()), 'cwd': os.getcwd(), 'prompt': prompt,
        }) + '\n')
        print('fake-stderr', file=sys.stderr)

        report = os.environ.get('FAKE_PI_DOSSIER_REPORT')
        if report:
            dossier = Path.cwd() / '.ptomni_dossier'
            manifest = dossier / 'dossier.json'
            snapshot = dossier / 'snapshots/Compute/kernel.py'
            Path(report).write_text(json.dumps({
                'manifest_text': manifest.read_text(),
                'manifest_writable': bool(manifest.stat().st_mode & 0o222),
                'snapshot_writable': bool(snapshot.stat().st_mode & 0o222),
            }))

        mode = os.environ.get('FAKE_PI_MODE', 'valid')
        role = prompt.splitlines()[0].removeprefix('You are the ').split(' role ', 1)[0]
        context_capture = os.environ.get('FAKE_PI_CONTEXT_CAPTURE')
        if context_capture:
            context_file = re.search(r'"task_context_file":\s*"([^"]+)"', prompt).group(1)
            context_path = Path.cwd() / context_file
            context = json.loads(context_path.read_text())
            Path(context_capture).write_text(json.dumps({
                'context': context,
                'mode': context_path.stat().st_mode & 0o777,
                'prompt_bytes': len(prompt.encode()),
            }))
        counter = os.environ.get('FAKE_PI_COUNTER')
        count = 1
        if counter:
            path = Path(counter)
            count = int(path.read_text()) + 1 if path.exists() else 1
            path.write_text(str(count))

        socket_path = os.environ.get('PTOBENCH_PI_TOOL_SOCKET')
        if socket_path:
            extension = Path(option('--extension'))
            specs = json.loads(extension.with_name('pto-analyzer-specs.json').read_text())
            names = [spec['name'] for spec in specs]
            def exchange(value):
                with socket.socket(socket.AF_UNIX) as client:
                    client.connect(socket_path)
                    client.sendall(json.dumps(value).encode() + b'\n')
                    return json.loads(client.makefile('rb').readline())
        if mode == 'sleep':
            time.sleep(30)
        if mode == 'sigterm':
            os.kill(os.getpid(), signal.SIGTERM)
        if mode == 'sigterm_parent':
            os.kill(int(os.environ['FAKE_PI_PARENT']), signal.SIGTERM)
            time.sleep(30)
        if mode == 'bad_register':
            registered = exchange({'action': 'registered', 'names': names, 'active_names': []})
            if not registered['isError']:
                raise RuntimeError('incomplete registration was accepted')
        elif socket_path:
            registered = exchange({'action': 'registered', 'names': names, 'active_names': names})
            if registered['isError']:
                raise RuntimeError(registered['content'][0]['text'])
            if os.environ.get('FAKE_PI_CALL_TOOL') == '1':
                reply = exchange({'action': 'call', 'tool_call_id': 'fake-call',
                                  'name': names[0], 'arguments': {'limit': 1}})
                if reply['isError']:
                    raise RuntimeError(reply['content'][0]['text'])

        if mode == 'bad_always' or mode == 'bad_once' and count == 1:
            print('not a JSON handoff')
        else:
            handoff = json.dumps({'role': role, 'answer': 'ok'})
            print(json.dumps({'type': 'message_end', 'message': {
                'role': 'assistant', 'content': [{'type': 'text', 'text': handoff}],
            }}))
    """))
    return script


def environment(tmp_path, monkeypatch, mode="valid"):
    monkeypatch.setenv("FAKE_PI_MODE", mode)
    monkeypatch.setenv("FAKE_PI_COUNTER", str(tmp_path / "counter.txt"))
    monkeypatch.setenv("FAKE_PI_CALL_TOOL", "1")


def install_fake_launch(monkeypatch, launches):
    import isolation

    monkeypatch.setattr(isolation, "require_agent_isolation", lambda profile: None)

    def agent_command(argv, **kwargs):
        launches.append((list(argv), kwargs))
        command = list(argv)
        socket_path = kwargs.get("pi_tool_socket")
        extension = kwargs.get("pi_tool_extension")
        if extension:
            command[-1:-1] = ["--extension", str(extension)]
        env = dict(kwargs["environment"])
        if socket_path:
            env["PTOBENCH_PI_TOOL_SOCKET"] = str(socket_path)
        return command, env

    monkeypatch.setattr(isolation, "agent_command", agent_command)


def fixture_session(tmp_path):
    session_root = tmp_path / "session"
    (session_root / "workspaces" / "worker_000").mkdir(parents=True)
    (session_root / "workspaces" / "worker_001").mkdir()
    (session_root / "session.json").write_text(json.dumps({
        "session_id": "fixture-session", "case_id": "fixture.case",
    }))
    (session_root / "agent" / "native").mkdir(parents=True)
    return session_root


class FakeToolSession:
    tuner = "Compute"

    @property
    def profile(self):
        return {"session_id": "fixture-session", "event_seq": 1,
                "event_id": "fixture-session:1", "case_id": "fixture.case",
                "candidate_sha256": "a" * 64, "mode": "combined"}

    @property
    def tool_specs(self):
        return [{"name": spec["name"], "description": spec["description"],
                 "input_schema": spec["parameters"]} for spec in static_tool_specs(self.tuner)]

    def call(self, name, arguments):
        return {"profile": self.profile, "name": name, "arguments": arguments,
                "source_coverage": {"fixture.json": 1}, "limitations": []}


class FakeDataflowToolSession(FakeToolSession):
    tuner = "Dataflow"


PROFILE_EVENT = {
    "session_id": "fixture-session", "case_id": "fixture.case", "event_seq": 1,
    "action": "profile", "state": "completed", "integrity_passed": True,
    "workspace_id": "worker_000", "candidate_sha256": "a" * 64, "mode": "combined",
}


def make_role_session(tmp_path, monkeypatch, script, *, timeout=5):
    from modes._shared import recording
    _m_24896 = importlib.import_module("modes.ptomni-v1.role_session")
    RoleSession = _m_24896.RoleSession

    monkeypatch.setattr(recording, "host_settings", lambda profile: {})
    profile = recording.prepare_profile({
        "backend": "pi", "name": "fake", "argv": [sys.executable, str(script), "{prompt}"],
        "env": {}, "sha256": "b" * 64,
    })
    session_root = fixture_session(tmp_path)
    return RoleSession(profile, session_root,
                       session_root / "method" / "ptomni" / "rounds", timeout=timeout)


def test_all_roles_use_configured_timeout(tmp_path, monkeypatch):
    script = fake_pi(tmp_path)
    environment(tmp_path, monkeypatch)
    install_fake_launch(monkeypatch, [])
    role_session = make_role_session(tmp_path, monkeypatch, script, timeout=3600)

    assert role_session.timeout == 3600


def test_role_session_uses_independent_sessions_cwd_and_scoped_analyzer(tmp_path, monkeypatch):
    script = fake_pi(tmp_path)
    environment(tmp_path, monkeypatch)
    launches = []
    install_fake_launch(monkeypatch, launches)
    role_session = make_role_session(tmp_path, monkeypatch, script)
    tool_session = FakeToolSession()
    workspace = WorkspaceRef.from_dict({
        "session_id": "fixture-session", "case_id": "fixture.case",
        "workspace_id": "worker_001", "parent_workspace_id": "worker_000",
        "owner": "Compute", "round_id": 0,
    })

    result = role_session.invoke("Compute", {"round_id": 0, "task": "inspect mapping"},
                                 workspace=workspace, tool_scope=("compute_mapping_check",),
                                 tool_session=tool_session, profile_event=PROFILE_EVENT)

    assert result.status == "completed", result.stderr
    assert result.structured_output == {"role": "Compute", "answer": "ok"}
    assert result.session_ref
    assert len(launches) == 1
    argv, options = launches[0]
    assert options["cwd"] == role_session.session_root / "workspaces" / "worker_001"
    assert len(os.fsencode(options["pi_tool_socket"])) <= 107
    assert Path(options["pi_tool_extension"]).is_file()
    assert "--mode" in argv and argv[argv.index("--mode") + 1] == "json"
    assert "--session-dir" in argv
    assert Path(argv[argv.index("--session-dir") + 1]) == role_session.session_root / "agent/native"
    launch = json.loads(next((role_session.archive_root / "round_000" / "tuner_compute").glob("invocation_*/attempt_01/launch.json")).read_text())
    assert launch["argv"][-1] == "<prompt>"
    assert launch["tool_scope"] == ["compute_mapping_check"]
    assert launch["profile_event"]["event_id"] == "fixture-session:1"
    staged_specs = json.loads((role_session.session_root / "agent/pi-tools/pto-analyzer-specs.json").read_text())
    assert [spec["name"] for spec in staged_specs] == ["compute_mapping_check"]
    assert "profile" not in staged_specs[0]["parameters"]["properties"]
    native = list((role_session.archive_root / "round_000" / "tuner_compute").glob("invocation_*/attempt_01/native/*.jsonl"))
    assert len(native) == 1
    assert ".ptomni_task_context_" in native[0].read_text()
    call_records = list((native[0].parents[1] / "analyzer_calls").glob("*/result.json"))
    assert len(call_records) == 1
    call = json.loads(call_records[0].read_text())
    assert call["tool_call_id"] == "fake-call"
    assert call["status"] == "success"
    assert call["profile"]["event_id"] == "fixture-session:1"
    assert call["output"]["source_coverage"] == {"fixture.json": 1}
    assert not options["pi_tool_socket"].exists()


def test_non_candidate_roles_use_temporary_cwd_and_reject_candidate_workspace(tmp_path, monkeypatch):
    script = fake_pi(tmp_path)
    environment(tmp_path, monkeypatch, mode="valid")
    launches = []
    install_fake_launch(monkeypatch, launches)
    role_session = make_role_session(tmp_path, monkeypatch, script)
    result = role_session.invoke("Lead", {"round_id": 0, "task": "plan"})

    assert result.status == "completed"
    assert launches[0][1]["cwd"] != role_session.session_root / "workspaces" / "worker_000"
    role_cwd = json.loads(next((role_session.archive_root / "round_000" / "lead").glob("invocation_*/attempt_01/native/*.jsonl")).read_text())["cwd"]
    assert launches[0][1]["cwd"] == Path(role_cwd)
    assert not Path(role_cwd).exists()
    assert launches[0][1].get("pi_tool_extension") is None

    candidate = WorkspaceRef.from_dict({
        "session_id": "fixture-session", "case_id": "fixture.case",
        "workspace_id": "worker_000", "parent_workspace_id": None,
        "owner": "host", "round_id": 0,
    })
    with pytest.raises(ValueError, match="does not use a Candidate workspace"):
        role_session.invoke("Curator", {"round_id": 0}, workspace=candidate)


@pytest.mark.parametrize("role", ["Curator", "Lead"])
def test_roles_read_full_context_from_read_only_workspace_file(tmp_path, monkeypatch, role):
    script = fake_pi(tmp_path)
    environment(tmp_path, monkeypatch, mode="valid")
    capture = tmp_path / "context_capture.json"
    monkeypatch.setenv("FAKE_PI_CONTEXT_CAPTURE", str(capture))
    launches = []
    install_fake_launch(monkeypatch, launches)
    role_session = make_role_session(tmp_path, monkeypatch, script)
    context = {
        "round_id": 0,
        "case_memory": "prior memory",
        "round_records": {"tuner_handoff": "x" * 150_000, "source_refs": ["rounds/round_000/round_plan.json"]},
    }

    result = role_session.invoke(role, context)

    observed = json.loads(capture.read_text())
    assert result.status == "completed"
    assert observed["context"] == context
    assert observed["mode"] == 0o440
    assert observed["prompt_bytes"] < 4096
    role_directory = "curator" if role == "Curator" else "lead"
    native = json.loads(next((role_session.archive_root / f"round_000/{role_directory}").glob(
        "invocation_*/attempt_01/native/*.jsonl")).read_text())
    invocation = next((role_session.archive_root / f"round_000/{role_directory}").glob("invocation_*"))
    assert ".ptomni_task_context_" in native["prompt"]
    assert json.loads((invocation / "task_context.json").read_text()) == context
    assert not list((role_session.session_root / "workspaces").glob(".ptomni_task_context_*.json"))


def test_assembler_receives_read_only_dossier_with_or_without_candidate_workspace(tmp_path, monkeypatch):
    script = fake_pi(tmp_path)
    environment(tmp_path, monkeypatch, mode="valid")
    launches = []
    install_fake_launch(monkeypatch, launches)
    role_session = make_role_session(tmp_path, monkeypatch, script)
    dossier = role_session.archive_root / "round_000/assembler/dossier"
    (dossier / "snapshots/Compute").mkdir(parents=True)
    manifest = dossier / "dossier.json"
    manifest.write_text('{"round_id": 0}\n')
    snapshot = dossier / "snapshots/Compute/kernel.py"
    snapshot.write_text("compute = 1\n")
    report = tmp_path / "dossier-report.json"
    monkeypatch.setenv("FAKE_PI_DOSSIER_REPORT", str(report))
    context = {"round_id": 0, "dossier_mount": ".ptomni_dossier"}

    original_run = role_session._run_attempt

    def check_workspace_inventory(*args):
        assert {p.name for p in (role_session.session_root / "workspaces").iterdir()} == {
            "worker_000", "worker_001",
        }
        return original_run(*args)

    monkeypatch.setattr(role_session, "_run_attempt", check_workspace_inventory)

    without_composition = role_session.invoke("Assembler", context, dossier_path=dossier)
    first_report = json.loads(report.read_text())

    workspace = WorkspaceRef.from_dict({
        "session_id": "fixture-session", "case_id": "fixture.case",
        "workspace_id": "worker_001", "parent_workspace_id": "worker_000",
        "owner": "Assembler", "round_id": 0,
    })
    with_composition = role_session.invoke("Assembler", context, workspace=workspace,
                                          dossier_path=dossier)
    second_report = json.loads(report.read_text())

    assert without_composition.status == with_composition.status == "completed"
    assert launches[0][1]["cwd"] != role_session.session_root / "workspaces/worker_001"
    assert launches[1][1]["cwd"] == role_session.session_root / "workspaces/worker_001"
    assert first_report == second_report == {
        "manifest_text": '{"round_id": 0}\n',
        "manifest_writable": False,
        "snapshot_writable": False,
    }


def test_assembler_rejects_dossier_symlink(tmp_path, monkeypatch):
    script = fake_pi(tmp_path)
    environment(tmp_path, monkeypatch, mode="valid")
    install_fake_launch(monkeypatch, [])
    role_session = make_role_session(tmp_path, monkeypatch, script)
    outside = tmp_path / "outside"
    (outside / "snapshots").mkdir(parents=True)
    (outside / "dossier.json").write_text("{}\n")
    link = role_session.archive_root / "round_000/assembler/dossier"
    link.parent.mkdir(parents=True)
    link.symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="archived Session-local directory"):
        role_session.invoke("Assembler", {"round_id": 0, "dossier_mount": ".ptomni_dossier"},
                            dossier_path=link)


def test_invalid_handoff_gets_one_fresh_correction_call(tmp_path, monkeypatch):
    script = fake_pi(tmp_path)
    environment(tmp_path, monkeypatch, mode="bad_once")
    launches = []
    install_fake_launch(monkeypatch, launches)
    role_session = make_role_session(tmp_path, monkeypatch, script)

    result = role_session.invoke("Lead", {"round_id": 0, "task": "plan"})

    assert result.status == "completed"
    assert result.structured_output == {"role": "Lead", "answer": "ok"}
    assert len(launches) == 2
    attempts = list((role_session.archive_root / "round_000" / "lead").glob("invocation_*"))
    assert len(attempts) == 1
    first_prompt = attempts[0] / "attempt_01" / "prompt.txt"
    second_prompt = attempts[0] / "attempt_02" / "prompt.txt"
    assert first_prompt.is_file() and second_prompt.is_file()
    assert "could not be parsed" in second_prompt.read_text()
    assert "not a JSON handoff" in second_prompt.read_text()
    native = list((role_session.archive_root / "round_000" / "lead").glob("invocation_*/attempt_*/native/*.jsonl"))
    assert len(native) == 2


def test_invalid_handoff_after_correction_is_incomplete(tmp_path, monkeypatch):
    script = fake_pi(tmp_path)
    environment(tmp_path, monkeypatch, mode="bad_always")
    launches = []
    install_fake_launch(monkeypatch, launches)
    role_session = make_role_session(tmp_path, monkeypatch, script)

    result = role_session.invoke("Lead", {"round_id": 2, "task": "plan"})

    assert result.status == "incomplete"
    assert result.structured_output is None
    assert len(launches) == 2
    call_dir = next((role_session.archive_root / "round_002" / "lead").glob("invocation_*"))
    archive = json.loads((call_dir / "handoff.json").read_text())
    assert archive["status"] == "incomplete"
    assert len(archive["attempts"]) == 2


def test_assembler_receives_only_the_granted_scopes_from_same_profile(tmp_path, monkeypatch):
    script = fake_pi(tmp_path)
    environment(tmp_path, monkeypatch)
    launches = []
    install_fake_launch(monkeypatch, launches)
    role_session = make_role_session(tmp_path, monkeypatch, script)
    workspace = WorkspaceRef.from_dict({
        "session_id": "fixture-session", "case_id": "fixture.case",
        "workspace_id": "worker_001", "parent_workspace_id": "worker_000",
        "owner": "Assembler", "round_id": 0,
    })
    sessions = [FakeToolSession(), FakeDataflowToolSession()]

    result = role_session.invoke("Assembler", {"round_id": 0, "task": "compare"},
                                 workspace=workspace,
                                 tool_scope=("compute_mapping_check", "tile_access_check"),
                                 tool_session=sessions, profile_event=PROFILE_EVENT)

    assert result.status == "completed", result.stderr
    specs = json.loads((role_session.session_root / "agent/pi-tools/pto-analyzer-specs.json").read_text())
    assert [spec["name"] for spec in specs] == ["compute_mapping_check", "tile_access_check"]
    call_dir = next((role_session.archive_root / "round_000" / "assembler").glob("invocation_*"))
    call = json.loads(next((call_dir / "attempt_01" / "analyzer_calls").glob("*/result.json")).read_text())
    assert call["name"] == "compute_mapping_check"
    assert call["status"] == "success"


def test_sequential_role_sessions_replace_readonly_specs_safely(tmp_path, monkeypatch):
    script = fake_pi(tmp_path)
    environment(tmp_path, monkeypatch)
    launches = []
    install_fake_launch(monkeypatch, launches)
    role_session = make_role_session(tmp_path, monkeypatch, script)
    workspace_root = role_session.session_root / "workspaces"
    compute = WorkspaceRef.from_dict({
        "session_id": "fixture-session", "case_id": "fixture.case",
        "workspace_id": "worker_001", "parent_workspace_id": "worker_000",
        "owner": "Compute", "round_id": 0,
    })
    dataflow = WorkspaceRef.from_dict({
        "session_id": "fixture-session", "case_id": "fixture.case",
        "workspace_id": "worker_001", "parent_workspace_id": "worker_000",
        "owner": "Dataflow", "round_id": 0,
    })

    first = role_session.invoke("Compute", {"round_id": 0}, workspace=compute,
                                tool_scope=("compute_mapping_check",), tool_session=FakeToolSession(),
                                profile_event=PROFILE_EVENT)
    second = role_session.invoke("Dataflow", {"round_id": 0}, workspace=dataflow,
                                 tool_scope=("tile_access_check",), tool_session=FakeDataflowToolSession(),
                                 profile_event=PROFILE_EVENT)

    assert first.status == second.status == "completed"
    assert len(launches) == 2
    specs = json.loads((role_session.session_root / "agent/pi-tools/pto-analyzer-specs.json").read_text())
    assert [spec["name"] for spec in specs] == ["tile_access_check"]


def test_incomplete_registered_handshake_fails_role_and_is_audited(tmp_path, monkeypatch):
    script = fake_pi(tmp_path)
    environment(tmp_path, monkeypatch, mode="bad_register")
    launches = []
    install_fake_launch(monkeypatch, launches)
    role_session = make_role_session(tmp_path, monkeypatch, script)
    workspace = WorkspaceRef.from_dict({
        "session_id": "fixture-session", "case_id": "fixture.case",
        "workspace_id": "worker_001", "parent_workspace_id": "worker_000",
        "owner": "Compute", "round_id": 0,
    })

    result = role_session.invoke("Compute", {"round_id": 0}, workspace=workspace,
                                 tool_scope=("compute_mapping_check",), tool_session=FakeToolSession(),
                                 profile_event=PROFILE_EVENT)

    assert result.status == "failed"
    call_dir = next((role_session.archive_root / "round_000" / "tuner_compute").glob("invocation_*"))
    registration = json.loads((call_dir / "attempt_01" / "analyzer_registration.json").read_text())
    assert registration["complete"] is False
    assert registration["inactive"] == ["compute_mapping_check"]


@pytest.mark.parametrize(("mode", "expected"), [("sleep", "timed_out"), ("sigterm", "interrupted")])
def test_timeout_and_agent_sigterm_close_socket_and_archive_output(tmp_path, monkeypatch, mode, expected):
    script = fake_pi(tmp_path)
    environment(tmp_path, monkeypatch, mode=mode)
    launches = []
    install_fake_launch(monkeypatch, launches)
    role_session = make_role_session(tmp_path, monkeypatch, script, timeout=0.15)
    result = role_session.invoke("Compute", {"round_id": 0},
                                 workspace=WorkspaceRef.from_dict({
                                     "session_id": "fixture-session", "case_id": "fixture.case",
                                     "workspace_id": "worker_001", "parent_workspace_id": "worker_000",
                                     "owner": "Compute", "round_id": 0,
                                     }), tool_scope=("compute_mapping_check",), tool_session=FakeToolSession(),
                                 profile_event=PROFILE_EVENT)

    assert result.status == expected, result.stderr
    assert result.session_ref
    assert launches[0][1]["pi_tool_socket"].exists() is False
    call_dir = next((role_session.archive_root / "round_000" / "tuner_compute").glob("invocation_*/attempt_01"))
    assert (call_dir / "prompt.txt").is_file()
    assert (call_dir / "stdout.log").is_file()
    assert (call_dir / "stderr.log").is_file()


def test_host_sigterm_interrupts_agent_and_cleans_transport(tmp_path, monkeypatch):
    script = fake_pi(tmp_path)
    environment(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_PI_MODE", "sigterm_parent")
    monkeypatch.setenv("FAKE_PI_PARENT", str(os.getpid()))
    launches = []
    install_fake_launch(monkeypatch, launches)
    role_session = make_role_session(tmp_path, monkeypatch, script, timeout=5)
    workspace = WorkspaceRef.from_dict({
        "session_id": "fixture-session", "case_id": "fixture.case",
        "workspace_id": "worker_001", "parent_workspace_id": "worker_000",
        "owner": "Compute", "round_id": 0,
    })

    result = role_session.invoke("Compute", {"round_id": 0}, workspace=workspace,
                                 tool_scope=("compute_mapping_check",), tool_session=FakeToolSession(),
                                 profile_event=PROFILE_EVENT)

    assert result.status == "interrupted"
    assert "received signal" in result.stderr
    assert not launches[0][1]["pi_tool_socket"].exists()
    assert not any((role_session.session_root / "agent").rglob("*.sock"))


def test_failed_agent_launch_is_audited_and_socket_is_removed(tmp_path, monkeypatch):
    script = fake_pi(tmp_path)
    environment(tmp_path, monkeypatch)
    _m_55403 = importlib.import_module("modes.ptomni-v1.role_session")
    RoleSession = _m_55403.RoleSession
    from modes._shared import recording
    import isolation

    monkeypatch.setattr(recording, "host_settings", lambda profile: {})
    profile = recording.prepare_profile({"backend": "pi", "argv": [sys.executable, str(script), "{prompt}"],
                                         "env": {}, "sha256": "b" * 64})
    session_root = fixture_session(tmp_path)
    role_session = RoleSession(profile, session_root, session_root / "method/ptomni/rounds", timeout=2)
    monkeypatch.setattr(isolation, "require_agent_isolation", lambda profile: None)

    def fail_launch(argv, **kwargs):
        raise RuntimeError("simulated launcher failure")

    monkeypatch.setattr(isolation, "agent_command", fail_launch)
    workspace = WorkspaceRef.from_dict({"session_id": "fixture-session", "case_id": "fixture.case",
                                        "workspace_id": "worker_001", "parent_workspace_id": "worker_000",
                                        "owner": "Compute", "round_id": 0})
    result = role_session.invoke("Compute", {"round_id": 0}, workspace=workspace,
                                 tool_scope=("compute_mapping_check",), tool_session=FakeToolSession(),
                                 profile_event=PROFILE_EVENT)

    assert result.status == "failed"
    call_dir = next((session_root / "method/ptomni/rounds/round_000/tuner_compute").glob("invocation_*/attempt_01"))
    assert "simulated launcher failure" in (call_dir / "stderr.log").read_text()
    assert not any((session_root / "agent").rglob("*.sock"))


def test_static_analyzer_specs_are_available_without_a_profile():
    assert set(tool_names_by_role()) == {"Compute", "Dataflow", "Schedule"}
    all_specs = [spec for role in tool_names_by_role() for spec in static_tool_specs(role)]
    assert len(all_specs) == 9
    assert len({spec["name"] for spec in all_specs}) == 9
    assert all("profile" not in spec["parameters"]["properties"] for spec in all_specs)
    verify_source_identity()


def test_tool_session_is_opened_from_an_explicit_event(tmp_path):
    _m_14921 = importlib.import_module("modes.ptomni-v1.pto_analyzer.tests.test_toolset")
    fixture_session = _m_14921.fixture_session
    _m_34306 = importlib.import_module("modes.ptomni-v1.tools")
    AnalyzerToolAdapter = _m_34306.AnalyzerToolAdapter

    session_root = tmp_path / "session"
    fixture_session(session_root)
    session = open_tool_session(session_root, 1, "Compute")
    adapter = AnalyzerToolAdapter(session)

    assert session.profile["event_id"] == "fixture-session:1"
    assert len(adapter.specifications()) == 3
    assert adapter.call("compute_mapping_check", {})["profile"]["event_id"] == "fixture-session:1"
    with pytest.raises(ValueError):
        open_tool_session(session_root, 2, "Compute")


def test_role_session_rejects_profile_identity_mismatch():
    _m_69392 = importlib.import_module("modes.ptomni-v1.role_session")
    RoleSession = _m_69392.RoleSession

    other = dict(PROFILE_EVENT, event_seq=2)
    with pytest.raises(ValueError, match="does not match the Host-selected Event"):
        RoleSession._validate_profile_binding(FakeToolSession(), other)
