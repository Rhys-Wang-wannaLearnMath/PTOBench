import hashlib
import importlib
import json
import os
from pathlib import Path
import pwd
import shutil
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

MODE = Path(__file__).resolve().parents[1]
ROOT = MODE.parents[1]


def hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file() and p.name != '.session.lock'}


def runner_module():
    return importlib.import_module('modes.basic_wiki.runner')


@pytest.fixture
def mode_request():
    with tempfile.TemporaryDirectory(prefix='basic_wiki_') as temporary:
        root = Path(temporary) / 'session'
        workspace = root / 'workspaces/worker_000'
        (workspace / 'candidate').mkdir(parents=True)
        (workspace / '.benchmark_context').mkdir()
        (workspace / 'candidate/candidate.py').write_text('pass\n')
        (workspace / '.benchmark_context/README.md').write_text('original context')
        (root / 'session.json').write_text(json.dumps({'session_id': 'fake', 'case_id': 'fixture.case', 'session_root': str(root)}))
        (root / 'events.jsonl').write_text('')
        yield {'experiment': {'mode': 'basic_wiki', 'case': 'fixture.case',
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


def test_load_method_and_byte_alignment():
    from launcher.methods import load_method
    loaded = load_method('basic_wiki')
    assert loaded['id'] == 'basic_wiki'
    assert loaded['profile_strategy'] == 'combined'
    assert Path(loaded['path']).resolve() == (MODE / 'runner.py').resolve()
    for name in ('resources.py', 'instructions.md', '.env.example', '.gitignore'):
        assert (MODE / name).read_bytes() == (ROOT / 'modes/basic_wiki-tool' / name).read_bytes()


def test_mode_lifecycle_wiki_only_without_tools(mode_request, monkeypatch):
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
    before = hashes(workspace)
    prepared = runner.prepare(request)
    assert yaml.safe_load((MODE / 'mode.yaml').read_text())['profile_strategy'] == 'combined'
    assert yaml.safe_load((MODE / 'mode.yaml').read_text())['schema_version'] == 2
    from modes.basic.prompt import make_prompt as basic_make_prompt
    base_prompt = basic_make_prompt(
        request['experiment'], request['context'], request['context']['case'],
        (MODE / 'instructions.md').read_text())
    wiki_index = Path(prepared['records']['method/wiki.json']['visible_path']) / 'INDEX.md'
    expected_prompt = (
        base_prompt + '\n'
        + f'Read-only optimization reference: `{wiki_index}`. Read or search it as needed.\n'
    )
    prompt = prepared['records']['prompt.txt']
    assert prompt == expected_prompt
    for forbidden in ('PTOAnalyzer', 'compute_mapping_check', 'perfetto_query', 'render_swimlane'):
        assert forbidden not in prompt
    assert not (root / 'agent/pi-tools').exists()
    assert set(prepared['archives']) == {'agent_configuration', 'wiki_resources'}
    assert prepared['archives']['wiki_resources'] == 'method/resources'
    assert all(not p.startswith('workspaces/') for p in prepared['archives'].values())
    assert {p: hashes(workspace)[p] for p in before} == before
    materialize(root, prepared)

    captured = []
    def command(argv, **kwargs):
        assert kwargs['backend'] == 'pi'
        assert 'pi_tool_extension' not in kwargs
        assert 'pi_tool_socket' not in kwargs
        captured.append(kwargs)
        return argv, kwargs['environment']
    monkeypatch.setattr(runner.isolation, 'agent_command', command)
    monkeypatch.setattr(runner.isolation, 'require_agent_isolation', lambda p: None)
    monkeypatch.setattr(agent_launch, 'run_process', lambda *a, **k: 0)
    assert runner.run(request) == 0
    assert len(captured) == 1
    assert not (root / 'agent/analyzer.sock').exists()
    assert not (root / 'agent/perfetto.sock').exists()

    (root / 'agent/native').mkdir(parents=True)
    (root / 'agent/native/session.jsonl').write_text('{}\n')
    (root / 'agent/events.jsonl').write_text('{}\n')
    monkeypatch.setattr(runner.recording, 'collect', lambda *a, **k: {'status': 'recorded'})
    collected = runner.collect(request)
    assert collected['recording']['status'] == 'recorded'
    assert collected['records']['method/wiki_verification.json']['unchanged'] is True
    assert set(collected['archives']) == {'agent_native_archive', 'agent_events_archive'}
    assert not set(prepared['archives']) & set(collected['archives'])
    assert (root / 'agent/native').stat().st_mode & 0o222 == 0
    assert (root / 'agent/events.jsonl').stat().st_mode & 0o222 == 0

    # Tampering the visible wiki copy must be detected by collect.
    (workspace / '.mode_resources/pypto_wiki/INDEX.md').write_text('tampered\n')
    (root / 'agent/native').chmod(0o750)
    (root / 'agent/native/session.jsonl').chmod(0o640)
    (root / 'agent/events.jsonl').chmod(0o640)
    tampered = runner.collect(request)
    assert tampered['recording']['status'] == 'missing'
    assert tampered['records']['method/wiki_verification.json']['unchanged'] is False
    assert 'visible_path' in tampered['records']['method/wiki_verification.json']['mismatches']
    (root / 'agent/native').chmod(0o750)


def test_wiki_visible_readonly_in_initial_and_fork_workspaces():
    runner = runner_module()
    import agent_launch
    import common
    import integrity
    import isolation
    import sandbox_supervisor
    import session
    from session_test_support import SessionTestBase
    helper = SessionTestBase('runTest')
    helper.setUp()
    endpoints = []
    transport_directory = None
    try:
        handle = helper.create(optimizer='pi', profile_strategy='combined')
        root, workspace = handle.session_root, handle.initial_workspace
        before_candidate = hashes(workspace / 'candidate')
        before_context = hashes(workspace / '.benchmark_context')
        before_manifest = (root / 'protection/manifest.json').read_bytes()
        root_mode = workspace.stat().st_mode
        wiki = runner.resources.freeze_wiki(ROOT / 'pto_wiki/pypto_wiki', root, workspace)
        assert wiki['snapshot_path'] == str(root / 'method/resources/pypto_wiki')
        assert wiki['visible_path'] == str(workspace / '.mode_resources/pypto_wiki')
        assert workspace.stat().st_mode == root_mode
        assert (root / 'protection/manifest.json').read_bytes() == before_manifest
        assert integrity.check_only(root / 'protection').passed
        fork_id = session.fork_workspace(root, workspace)
        fork = root / 'workspaces' / fork_id
        with patch.object(common, 'BENCHMARK_ROOT', ROOT):
            transport_directory, transport = sandbox_supervisor._copy_cli_transport(root)
        for name in ('rpc', 'api'):
            endpoint = socket.socket(socket.AF_UNIX)
            endpoint.bind(str(root / (name + '.sock')))
            endpoints.append(endpoint)
        environment = {'PATH': os.environ['PATH'], 'PTOBENCH_RPC_SOCKET': str(root / 'rpc.sock'),
                       'PTOBENCH_API_PROXY_SOCKET': str(root / 'api.sock'), 'PTOBENCH_CLIENT_PATH': str(transport)}
        visible = Path(wiki['visible_path'])
        code = f'''
import os, pathlib, pwd
assert os.getuid() == {pwd.getpwnam('ptobench-agent').pw_uid}
p = pathlib.Path({str(visible / 'INDEX.md')!r})
assert p.read_text()
for operation in (lambda: p.write_text('bad'), lambda: p.unlink(),
                  lambda: p.rename(p.with_name('replaced')),
                  lambda: p.parent.rename(p.parent.with_name('replaced'))):
    try:
        operation()
    except PermissionError:
        pass
    else:
        raise AssertionError('Wiki was mutable')
print('WIKI_READONLY_OK')
'''
        for target_ws in (workspace, fork):
            with patch.object(common, 'REPO_ROOT', ROOT.parents[1]), patch.object(common, 'BENCHMARK_ROOT', ROOT):
                argv, env = isolation.agent_command([sys.executable, '-c', code], cwd=target_ws,
                                                    environment=environment, workspace=target_ws, session_root=root)
                result = subprocess.run(argv, cwd=target_ws, env=env, capture_output=True, text=True, timeout=30)
                agent_launch.cleanup_request(env)
            assert result.returncode == 0, result.stdout + result.stderr
            assert 'WIKI_READONLY_OK' in result.stdout
        assert hashes(workspace / 'candidate') == before_candidate
        assert hashes(workspace / '.benchmark_context') == before_context
        assert integrity.check_only(root / 'protection').passed
        assert runner.resources.verify_wiki(wiki)['unchanged']
    finally:
        for endpoint in endpoints:
            endpoint.close()
        if transport_directory:
            shutil.rmtree(transport_directory, ignore_errors=True)
        helper.doCleanups()


def test_wiki_rejects_links_and_special_nodes(tmp_path):
    runner = runner_module()
    for kind in ('symlink', 'fifo'):
        source = tmp_path / kind
        source.mkdir()
        (source / 'INDEX.md').write_text('index')
        if kind == 'symlink':
            (source / 'bad').symlink_to(source / 'INDEX.md')
        else:
            os.mkfifo(source / 'bad')
        with pytest.raises(ValueError, match='link|special'):
            runner.resources.freeze_wiki(source, tmp_path / ('run_' + kind), tmp_path / ('workspace_' + kind))
