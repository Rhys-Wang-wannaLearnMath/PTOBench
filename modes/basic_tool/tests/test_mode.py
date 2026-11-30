import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import pytest
import yaml

MODE = Path(__file__).resolve().parents[1]
ROOT = MODE.parents[1]


def runner_module():
    return importlib.import_module('modes.basic_tool.runner')


@pytest.fixture
def mode_request():
    with tempfile.TemporaryDirectory(prefix='basic_tool_') as temporary:
        root = Path(temporary) / 'session'
        workspace = root / 'workspaces/worker_000'
        (workspace / 'candidate').mkdir(parents=True)
        (workspace / '.benchmark_context').mkdir()
        (workspace / 'candidate/candidate.py').write_text('pass\n')
        (workspace / '.benchmark_context/README.md').write_text('original context')
        (root / 'session.json').write_text(json.dumps({'session_id': 'fake', 'case_id': 'fixture.case', 'session_root': str(root)}))
        (root / 'events.jsonl').write_text('')
        yield {'experiment': {'mode': 'basic_tool', 'case': 'fixture.case',
                             'optimizer': {'backend': 'pi', 'profile': 'default'}},
               'context': {'session_root': str(root), 'workspace': str(workspace),
                           'case': {'case_id': 'fixture.case', 'module': 'candidate.py', 'entry': 'entry'},
                           'budget': {'max_hardware_actions': 20, 'finish_actions': 1}},
               'started': '2026-11-30T00:00:00Z', 'close_reason': 'agent_exited'}


def materialize(root, response):
    for name, value in response['records'].items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value if isinstance(value, str) else json.dumps(value))


def test_load_method():
    from launcher.methods import load_method
    loaded = load_method('basic_tool')
    assert loaded['id'] == 'basic_tool'
    assert loaded['profile_strategy'] == 'combined'
    assert Path(loaded['path']).resolve() == (MODE / 'runner.py').resolve()


def test_mode_wires_analyzer_tools_without_wiki(mode_request, tree_hashes, monkeypatch):
    runner = runner_module()
    import agent_launch
    request = mode_request
    root = Path(request['context']['session_root'])
    workspace = Path(request['context']['workspace'])
    monkeypatch.setattr(runner, 'get_adapter', lambda backend: SimpleNamespace(
        preflight=lambda p: SimpleNamespace(version='fake-version', to_dict=lambda: {'backend': 'pi'})))
    with pytest.raises(runner.ConfigError, match='Pi'):
        runner.preflight({'experiment': {'optimizer': {'backend': 'codex', 'profile': 'default'}}})
    request['preflight'] = runner.preflight(request)
    monkeypatch.setattr(runner.provider, 'prepare', lambda p, *a, **k: p)
    monkeypatch.setattr(runner.provenance, 'freeze_agent', lambda *a: {'fixture': True})
    monkeypatch.setattr(runner.provider, 'credentials', lambda p: {})
    monkeypatch.setattr(runner, 'render', lambda p, w, r, prompt: (['fake-agent', prompt], {}))
    before = tree_hashes(workspace)
    prepared = runner.prepare(request)
    assert yaml.safe_load((MODE / 'mode.yaml').read_text())['profile_strategy'] == 'combined'
    assert yaml.safe_load((MODE / 'mode.yaml').read_text())['schema_version'] == 2
    assert (MODE / 'instructions.md').read_bytes() == (ROOT / 'modes/basic/instructions.md').read_bytes()
    prompt = prepared['records']['prompt.txt']
    from modes.basic.prompt import make_prompt as basic_make_prompt
    base_prompt = basic_make_prompt(
        request['experiment'], request['context'], request['context']['case'],
        (MODE / 'instructions.md').read_text())
    assert prompt.startswith(base_prompt + '\nNine read-only PTOAnalyzer tools')
    assert 'INDEX.md' not in prompt and 'pypto_wiki' not in prompt and 'Read-only optimization reference' not in prompt
    assert not (workspace / '.mode_resources').exists()
    assert not (root / 'method/resources').exists()
    assert 'method/wiki.json' not in prepared['records']
    assert 'wiki_resources' not in prepared['archives']
    assert set(prepared['archives']) == {'agent_configuration', 'analyzer_extension', 'analyzer_specifications'}
    assert all(not p.startswith('workspaces/') for p in prepared['archives'].values())
    assert 'method/analyzer_calls' not in prepared['archives'].values()
    assert {p: tree_hashes(workspace)[p] for p in before} == before
    materialize(root, prepared)

    captured = []
    def command(argv, **kwargs):
        assert kwargs['backend'] == 'pi'
        assert kwargs['pi_tool_extension'] == root / 'agent/pi-tools/pi_analyzer.ts'
        assert kwargs['pi_tool_socket'] == root / 'agent/analyzer.sock'
        assert kwargs['pi_tool_socket'].is_socket()
        assert len(json.loads((root / 'agent/pi-tools/pto-analyzer-specs.json').read_text())) == 9
        captured.append(kwargs)
        return argv, kwargs['environment']
    monkeypatch.setattr(runner.isolation, 'agent_command', command)
    monkeypatch.setattr(runner.isolation, 'require_agent_isolation', lambda p: None)
    monkeypatch.setattr(agent_launch, 'run_process', lambda *a, **k: 0)
    assert runner.run(request) == 0
    assert not (root / 'agent/analyzer.sock').exists()

    def failed(*a, **k):
        raise RuntimeError('fake agent startup failed')
    monkeypatch.setattr(agent_launch, 'run_process', failed)
    with pytest.raises(RuntimeError, match='startup failed'):
        runner.run(request)
    assert not (root / 'agent/analyzer.sock').exists() and len(captured) == 2

    pending = root / 'method/analyzer_calls/pending'
    pending.mkdir(parents=True)
    (pending / 'request.json').write_text(json.dumps({
        'tool_call_id': 'lost', 'name': 'tile_access_check', 'arguments': {}, 'started_at': 'test'}))
    (root / 'method/analyzer_registration.json').write_text(json.dumps({'complete': True}))
    monkeypatch.setattr(runner.recording, 'collect', lambda *a, **k: {'status': 'recorded'})
    collected = runner.collect(request)
    assert collected['recording']['status'] == 'recorded'
    assert json.loads((pending / 'result.json').read_text())['status'] == 'interrupted'
    assert 'method/wiki_verification.json' not in collected['records']
    assert set(collected['records']) == {'agent/session.json'}
    assert 'method/analyzer_calls' in collected['archives'].values()
    assert 'method/analyzer_registration.json' in collected['archives'].values()
    assert not set(prepared['archives']) & set(collected['archives'])
    assert (root / 'method/analyzer_calls').stat().st_mode & 0o222 == 0
    assert (root / 'method/analyzer_registration.json').stat().st_mode & 0o222 == 0
    # Restore write bit on temp directories for clean TemporaryDirectory teardown.
    for path in (root / 'method/analyzer_calls', pending):
        path.chmod(0o750)


def test_sigterm_closes_socket(mode_request, tmp_path):
    runner_module()
    request = mode_request
    root = Path(request['context']['session_root'])
    request['preflight'] = {'profile': {'backend': 'pi'}}
    (root / 'prompt.txt').write_text('fake')
    request_path = root / 'request.json'
    request_path.write_text(json.dumps(request))
    script = tmp_path / 'signal_driver.py'
    script.write_text(f'''
import importlib, json, pathlib, signal
runner = importlib.import_module('modes.basic_tool.runner')
import agent_launch
runner.isolation.require_agent_isolation = lambda p: None
runner.provider.credentials = lambda p: {{}}
runner.render = lambda *a: (['fake-agent'], {{}})
runner.isolation.agent_command = lambda argv, **kw: (argv, kw['environment'])
def wait(*a, **kw):
    pathlib.Path({str(root / 'ready')!r}).write_text('ready')
    signal.pause()
agent_launch.run_process = wait
runner.run(json.loads(pathlib.Path({str(request_path)!r}).read_text()))
''')
    process = subprocess.Popen(
        [sys.executable, str(script)], cwd=ROOT,
        env={**os.environ, 'PYTHONPATH': f'{ROOT}:{ROOT / "evaluator"}:{MODE}'},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        deadline = time.monotonic() + 5
        while not (root / 'ready').exists() and time.monotonic() < deadline and process.poll() is None:
            time.sleep(.01)
        assert (root / 'ready').exists(), process.communicate(timeout=2)
        assert (root / 'agent/analyzer.sock').is_socket()
        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=5)
        assert process.returncode == 128 + signal.SIGTERM, stdout + stderr
        assert not (root / 'agent/analyzer.sock').exists()
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
