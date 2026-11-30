import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
import yaml

MODE = Path(__file__).resolve().parents[1]
ROOT = MODE.parents[1]


def runner_module():
    return importlib.import_module('modes.basic_perfetto.runner')


def test_load_method():
    from launcher.methods import load_method
    loaded = load_method('basic_perfetto')
    assert loaded['id'] == 'basic_perfetto'
    assert loaded['profile_strategy'] == 'combined'
    assert Path(loaded['path']).resolve() == (MODE / 'runner.py').resolve()


def test_preflight_rejects_non_pi_optimizer():
    runner = runner_module()
    with pytest.raises(runner.ConfigError, match='Pi'):
        runner.preflight({'experiment': {'optimizer': {'backend': 'codex', 'profile': 'default'}}})


def test_prepare_disables_pi_image_autoresize_when_provider_config_is_present(tmp_path):
    runner = runner_module()
    config = tmp_path / 'settings.json'
    config.write_text('{"defaultProvider": "provider-default"}\n')
    config.chmod(0o440)

    runner.configure_image_read(config.parent)

    settings = json.loads(config.read_text())
    assert settings['images']['autoResize'] is False
    assert config.stat().st_mode & 0o777 == 0o440


def test_prepare_run_and_collect_preserve_perfetto_without_wiki(tmp_path, monkeypatch):
    runner = runner_module()
    root = tmp_path / 'session'
    workspace = root / 'workspaces/worker_000'
    (workspace / 'candidate').mkdir(parents=True)
    (workspace / 'candidate/fixture.py').write_text('unchanged\n')
    (workspace / '.benchmark_context').mkdir()
    (workspace / '.benchmark_context/README.md').write_text('context\n')
    (root / 'agent/pi-config').mkdir(parents=True)
    (root / 'agent/pi-config/settings.json').write_text('{"defaultProvider": "provider-default"}\n')
    (root / 'agent/pi-config/settings.json').chmod(0o440)

    request = {
        'experiment': {'mode': 'basic_perfetto', 'case': 'fixture.case',
                       'optimizer': {'backend': 'pi', 'profile': 'default'}},
        'context': {'session_root': str(root), 'workspace': str(workspace),
                    'case': {'case_id': 'fixture.case', 'module': 'fixture.py', 'entry': 'run'},
                    'budget': {'max_hardware_actions': 4}},
        'started': '2026-11-30T00:00:00Z', 'close_reason': 'agent_exited',
    }
    selected = {'backend': 'pi', 'argv': ['pi'], 'sha256': 'profile-hash'}
    monkeypatch.setattr(runner, 'load_profile', lambda backend, name: {'backend': 'pi', 'name': 'default'})
    monkeypatch.setattr(runner.provider, 'configure', lambda profile, directory: profile)
    monkeypatch.setattr(runner.recording, 'prepare_profile', lambda profile: selected)
    monkeypatch.setattr(runner, 'get_adapter', lambda backend: SimpleNamespace(
        preflight=lambda profile: SimpleNamespace(version='pi-test', to_dict=lambda: {'backend': backend})))
    request['preflight'] = runner.preflight(request)

    frozen_profile = {}
    monkeypatch.setattr(runner.provider, 'prepare', lambda profile, *a, **k: profile)
    monkeypatch.setattr(runner.isolation, 'enabled', lambda: False)
    monkeypatch.setattr(runner.provenance, 'freeze_agent',
                        lambda r, profile, *a: frozen_profile.update(profile=profile) or {'frozen': True})
    monkeypatch.setattr(runner, 'render', lambda profile, work, r, prompt: (['pi', prompt], {}))
    monkeypatch.setattr(runner.resources.grp, 'getgrnam', lambda name: SimpleNamespace(gr_gid=0))
    monkeypatch.setattr(runner.grp, 'getgrnam', lambda name: SimpleNamespace(gr_gid=0))
    monkeypatch.setattr(runner.resources.os, 'chown', lambda *args: None)
    monkeypatch.setattr(runner.os, 'chown', lambda *args: None)

    prepared = runner.prepare(request)
    expected_skill = str(workspace / '.mode_resources/perfetto/SKILL.md')
    assert frozen_profile['profile']['argv'][-3:-1] == ['--skill', expected_skill]
    assert prepared['records']['backend.json']['argv'][-3:-1] == ['--skill', expected_skill]
    assert json.loads((root / 'agent/pi-config/settings.json').read_text())['images']['autoResize'] is False

    mode = yaml.safe_load((MODE / 'mode.yaml').read_text())
    assert mode['id'] == 'basic_perfetto'
    assert mode['profile_strategy'] == 'combined'
    assert mode['schema_version'] == 2

    assert (workspace / '.mode_resources/perfetto/SKILL.md').is_file()
    assert not (workspace / '.mode_resources/pypto_wiki').exists()
    assert not (root / 'method/resources/pypto_wiki').exists()
    assert 'method/wiki.json' not in prepared['records']
    assert 'wiki_resources' not in prepared['archives']
    assert set(prepared['archives']) == {
        'agent_configuration', 'perfetto_guidance', 'perfetto_extension', 'perfetto_specifications'}
    assert 'method/perfetto_guidance.json' in prepared['records']

    specs = json.loads((root / 'agent/pi-tools/perfetto_specs.json').read_text())
    assert [spec['name'] for spec in specs] == ['render_swimlane', 'perfetto_query']
    assert 'pto_analyzer' not in json.dumps(prepared).lower()

    # Prompt must match basic_wiki-perfetto minus the single Wiki reference line.
    wiki_perfetto_prompt = importlib.import_module('modes.basic_wiki-perfetto.prompt').make_prompt(
        request['experiment'], request['context'], request['context']['case'],
        (MODE / 'instructions.md').read_text(), '/fake/INDEX.md', expected_skill,
    )
    wiki_line = 'Read-only optimization reference: `/fake/INDEX.md`. Read or search it as needed.\n'
    assert prepared['records']['prompt.txt'] == wiki_perfetto_prompt.replace(wiki_line, '', 1)
    assert 'INDEX.md' not in prepared['records']['prompt.txt']
    assert 'pypto_wiki' not in prepared['records']['prompt.txt']

    # Materialize records for run & collect.
    for name, value in prepared['records'].items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value if isinstance(value, str) else json.dumps(value))

    seen = {}
    monkeypatch.setattr(runner.isolation, 'require_agent_isolation', lambda p: None)
    monkeypatch.setattr(runner.provider, 'credentials', lambda p: {})
    def command(argv, **kwargs):
        seen.update(kwargs)
        seen['argv'] = argv
        assert kwargs['backend'] == 'pi'
        assert kwargs['pi_tool_extension'] == root / 'agent/pi-tools/pi_perfetto.ts'
        assert kwargs['pi_tool_socket'] == root / 'agent/perfetto.sock'
        assert kwargs['pi_tool_socket'].is_socket()
        return argv, kwargs['environment']
    monkeypatch.setattr(runner.isolation, 'agent_command', command)
    monkeypatch.setitem(sys.modules, 'agent_launch', SimpleNamespace(run_process=lambda *a, **k: 0))
    assert runner.run(request) == 0
    assert seen['argv'] == ['pi', '--skill', expected_skill, prepared['records']['prompt.txt']]
    assert not (root / 'agent/perfetto.sock').exists()

    monkeypatch.setitem(sys.modules, 'agent_launch', SimpleNamespace(
        run_process=lambda *a, **k: (_ for _ in ()).throw(RuntimeError('boom'))))
    with pytest.raises(RuntimeError, match='boom'):
        runner.run(request)
    assert not (root / 'agent/perfetto.sock').exists()

    pending = root / 'method/perfetto_calls/pending'
    pending.mkdir(parents=True)
    (pending / 'request.json').write_text(json.dumps({
        'tool_call_id': 'lost', 'name': 'perfetto_query', 'arguments': {}, 'started_at': 'test'}))
    (root / 'method/perfetto_registration.json').write_text(json.dumps({'complete': True}))
    (root / 'agent/native').mkdir(parents=True)
    (root / 'agent/native/session.jsonl').write_text('{}\n')
    (root / 'agent/events.jsonl').write_text('{}\n')
    monkeypatch.setattr(runner.recording, 'collect', lambda *a, **k: {'status': 'recorded'})

    collected = runner.collect(request)
    assert collected['recording']['status'] == 'recorded'
    assert json.loads((pending / 'result.json').read_text())['status'] == 'interrupted'
    assert 'method/wiki_verification.json' not in collected['records']
    assert collected['records']['method/perfetto_guidance_verification.json']['unchanged'] is True
    assert set(collected['archives']) == {
        'agent_native_archive', 'agent_events_archive', 'perfetto_calls', 'perfetto_registration'}
    assert not set(prepared['archives']) & set(collected['archives'])
    assert (root / 'method/perfetto_calls').stat().st_mode & 0o222 == 0
    assert (root / 'method/perfetto_registration.json').stat().st_mode & 0o222 == 0
    # Restore write bit for clean tmp_path teardown.
    for path in (root / 'method/resources/perfetto/references', root / 'method/resources/perfetto',
                 root / 'method/resources', root / 'method/perfetto_calls', pending, root / 'agent/native'):
        if path.exists():
            path.chmod(0o750)


def test_sigterm_closes_socket(tmp_path):
    root = tmp_path / 'session'
    workspace = root / 'workspaces/worker_000'
    workspace.mkdir(parents=True)
    (root / 'prompt.txt').write_text('fake')
    request = {
        'context': {'session_root': str(root), 'workspace': str(workspace)},
        'preflight': {'profile': {'backend': 'pi'}},
    }
    request_path = root / 'request.json'
    request_path.write_text(json.dumps(request))
    script = tmp_path / 'signal_driver.py'
    script.write_text(f'''
import importlib, json, pathlib, signal
runner = importlib.import_module('modes.basic_perfetto.runner')
import agent_launch
runner.isolation.require_agent_isolation = lambda p: None
runner.provider.credentials = lambda p: {{}}
runner.render = lambda *a: (['pi', 'fake'], {{}})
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
        assert (root / 'agent/perfetto.sock').is_socket()
        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=5)
        assert process.returncode == 128 + signal.SIGTERM, stdout + stderr
        assert not (root / 'agent/perfetto.sock').exists()
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
