import hashlib
import importlib
import json
from pathlib import Path
import socket
import subprocess
import sys

import yaml

_m_56958 = importlib.import_module("modes.ptomni-v1.pto_analyzer")
ProfileRef = _m_56958.ProfileRef
open_toolset = _m_56958.open_toolset
_m_59148 = importlib.import_module("modes.ptomni-v1.pto_analyzer.tests.test_toolset")
fixture_session = _m_59148.fixture_session


ROOT = Path(__file__).resolve().parents[3]


def exchange(path, request):
    with socket.socket(socket.AF_UNIX) as client:
        client.connect(str(path))
        client.sendall(json.dumps(request).encode() + b"\n")
        return json.loads(client.makefile("rb").readline())


def test_generic_method_loader_accepts_ptomni_without_a_public_mode_branch(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "evaluator"))
    from launcher import methods

    modes = tmp_path / "modes"
    mode = modes / "ptomni"
    mode.mkdir(parents=True)
    (mode / "mode.yaml").write_text(
        "schema_version: 2\nid: ptomni\nimplemented: true\n"
        "description: PTOmni protocol fixture\nentrypoint: runner.py\n"
    )
    (mode / "runner.py").write_text(
        "import json, sys\n"
        "print(json.dumps({'schema_version': 1, 'operation': sys.argv[1]}))\n"
    )
    monkeypatch.setattr(methods.common, "BENCHMARK_ROOT", tmp_path)

    loaded = methods.load_method("ptomni")
    response = methods.call(loaded, "preflight", {"schema_version": 1})

    assert loaded["id"] == "ptomni"
    assert loaded["path"] == str(mode / "runner.py")
    assert response == {"schema_version": 1, "operation": "preflight"}


def test_role_session_and_analyzer_transport_resources_are_mode_local():
    mode = ROOT / "modes/ptomni-v1"
    for relative in ("role_session.py", "tools.py", "prompts.py", "analyzer_manifest.json",
                     "bridge/pi_analyzer.ts", "pto_analyzer/profile.py", "pto_analyzer/toolset.py"):
        assert (mode / relative).is_file()
    manifest = json.loads((mode / "analyzer_manifest.json").read_text())
    assert manifest["source"] == "modes/ptomni-v1/pto_analyzer"
    assert len(manifest["specifications"]) == 9


def test_importing_runner_does_not_shadow_basic_analyzer_adapter():
    code = f'''\
import sys
from pathlib import Path
root = Path({str(ROOT)!r})
sys.path[:0] = [str(root / "modes/basic_wiki-tool"), str(root),
                str(root / "evaluator"), str(root / "evaluator/tests")]
import importlib
importlib.import_module("modes.ptomni-v1.runner")
from analyzer_adapter import AnalyzerAdapter
assert Path(sys.modules["analyzer_adapter"].__file__).resolve() == (\
    root / "modes/basic_wiki-tool/analyzer_adapter.py").resolve()
'''
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)

    assert result.returncode == 0, result.stderr


def test_host_toolserver_reads_an_explicit_source_profile_event(tmp_path):
    root = tmp_path / "session"
    profile_ref = fixture_session(root)
    source = importlib.import_module("modes.ptomni-v1.pto_analyzer")
    assert Path(source.__file__).resolve().is_relative_to(ROOT / "modes/ptomni-v1/pto_analyzer")

    tools = importlib.import_module("modes.basic_wiki-tool.tools")

    class ProfileBoundAdapter:
        def __init__(self):
            self.session = open_toolset("Compute", profile_ref)

        def specifications(self):
            return self.session.tool_specs

        def call(self, name, arguments):
            return self.session.call(name, arguments)

    event_ledger = root / "events.jsonl"
    event_digest = hashlib.sha256(event_ledger.read_bytes()).hexdigest()
    socket_path = tmp_path / "analyzer.sock"
    log_root = root / "method/analyzer_calls"
    server = tools.ToolServer(ProfileBoundAdapter(), socket_path, log_root)
    try:
        specs = server.adapter.specifications()
        registered = exchange(socket_path, {
            "action": "registered",
            "names": [spec["name"] for spec in specs],
            "active_names": [spec["name"] for spec in specs],
        })
        assert not registered["isError"]

        response = exchange(socket_path, {
            "action": "call",
            "tool_call_id": "fixture-call-1",
            "name": "compute_mapping_check",
            "arguments": {},
        })
        result = response["details"]
        assert not response["isError"]
        assert result["profile"] == {
            "session_id": "fixture-session",
            "event_seq": 1,
            "event_id": "fixture-session:1",
            "case_id": "fixture.case",
            "candidate_sha256": "a" * 64,
            "mode": "combined",
        }
        audit = next(log_root.glob("*/result.json"))
        assert json.loads(audit.read_text())["status"] == "success"
        assert hashlib.sha256(event_ledger.read_bytes()).hexdigest() == event_digest
    finally:
        server.close()

    assert not socket_path.exists()
