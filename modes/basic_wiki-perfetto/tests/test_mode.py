import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import yaml

MODE = Path(__file__).resolve().parents[1]
ROOT = MODE.parents[1]


def runner_module():
    return importlib.import_module('modes.basic_wiki-perfetto.runner')


def test_mode_preflights_pi_and_prepares_an_independent_wiki_snapshot(tmp_path, monkeypatch):
    runner = runner_module()
    request = {
        'experiment': {'mode': 'basic_wiki-perfetto', 'case': 'fixture.case',
                       'optimizer': {'backend': 'pi', 'profile': 'default'}},
        'context': {'session_root': str(tmp_path / 'session'),
                    'workspace': str(tmp_path / 'workspace'),
                    'case': {'case_id': 'fixture.case', 'module': 'fixture.py', 'entry': 'run'},
                    'budget': {'max_hardware_actions': 4}},
    }
    run_root, workspace = Path(request['context']['session_root']), Path(request['context']['workspace'])
    wiki_source = tmp_path / 'repo/pto_wiki/pypto_wiki'
    (wiki_source / 'guide').mkdir(parents=True)
    (wiki_source / 'INDEX.md').write_text('# Index\n')
    (wiki_source / 'guide/topic.md').write_text('Topic\n')
    monkeypatch.setattr(runner, 'ROOT', tmp_path / 'repo')
    selected = {'backend': 'pi', 'argv': ['pi'], 'sha256': 'profile-hash'}
    selected_profile = {'backend': 'pi', 'name': 'default'}
    profile_calls = []
    monkeypatch.setattr(runner, 'load_profile', lambda backend, name: selected_profile)
    monkeypatch.setattr(runner.provider, 'configure', lambda profile, directory: profile_calls.append(
        (profile, directory)) or profile)
    monkeypatch.setattr(runner.recording, 'prepare_profile', lambda profile: selected)
    monkeypatch.setattr(runner, 'get_adapter', lambda backend: SimpleNamespace(
        preflight=lambda profile: SimpleNamespace(version='pi-test', to_dict=lambda: {'backend': backend})))

    preflight = runner.preflight(request)
    assert preflight['profile'] is selected
    assert preflight['backend'] == {'backend': 'pi'}
    assert preflight['optimizer_metadata']['command'] == ['pi']
    assert profile_calls == [(selected_profile, MODE)]

    candidate = workspace / 'candidate/fixture.py'
    candidate.parent.mkdir(parents=True)
    candidate.write_text('unchanged\n')
    (workspace / '.benchmark_context').mkdir()
    (workspace / '.benchmark_context/README.md').write_text('context\n')
    candidate_before = candidate.read_bytes()
    monkeypatch.setattr(runner.provider, 'prepare', lambda profile, *args, **kwargs: profile)
    monkeypatch.setattr(runner.isolation, 'enabled', lambda: False)
    frozen_profile = {}
    monkeypatch.setattr(runner.provenance, 'freeze_agent', lambda root, profile, *args:
                        frozen_profile.update(profile=profile) or {'frozen': True})
    monkeypatch.setattr(runner, 'render', lambda profile, work, root, prompt: (['pi', prompt], {}))
    monkeypatch.setattr(runner.resources.grp, 'getgrnam', lambda name: SimpleNamespace(gr_gid=0))
    monkeypatch.setattr(runner.os, 'chown', lambda *args: None)
    request['preflight'] = preflight

    prepared = runner.prepare(request)
    expected_skill = str(workspace / '.mode_resources/perfetto/SKILL.md')
    assert frozen_profile['profile']['argv'][-3:-1] == ['--skill', expected_skill]
    assert prepared['records']['backend.json']['argv'][-3:-1] == ['--skill', expected_skill]
    mode = yaml.safe_load((MODE / 'mode.yaml').read_text())
    assert mode['id'] == 'basic_wiki-perfetto'
    assert mode['profile_strategy'] == 'combined'
    assert mode['schema_version'] == 2
    assert prepared['records']['method/wiki.json']['visible_path'] == str(
        workspace / '.mode_resources/pypto_wiki')
    assert prepared['records']['method/wiki.json']['snapshot_path'] == str(
        run_root / 'method/resources/pypto_wiki')
    assert (run_root / 'method/resources/pypto_wiki/INDEX.md').read_text() == '# Index\n'
    assert (workspace / '.mode_resources/pypto_wiki/guide/topic.md').read_text() == 'Topic\n'
    assert candidate.read_bytes() == candidate_before
    assert prepared['records']['agent/configuration.json'] == {'frozen': True}
    assert 'method/resources/pypto_wiki' in prepared['archives'].values()
    assert 'method/resources/perfetto' in prepared['archives'].values()
    assert prepared['records']['method/perfetto_guidance.json']['visible_path'] == str(
        workspace / '.mode_resources/perfetto')
    assert (workspace / '.mode_resources/perfetto/SKILL.md').is_file()
    assert 'agent/pi-tools/pi_perfetto.ts' in prepared['archives'].values()
    assert 'agent/pi-tools/perfetto_specs.json' in prepared['archives'].values()
    assert all(not path.startswith('workspaces/') for path in prepared['archives'].values())
    prompt = prepared['records']['prompt.txt']
    assert 'ptobench evaluate .' in prompt
    assert 'Read-only optimization reference:' in prompt
    assert 'exactly two read-only tools' in prompt
    assert 'render_swimlane' in prompt and 'perfetto_query' in prompt
    assert 'Before your first Candidate edit' in prompt
    assert prompt.index('perfetto_query') < prompt.index('render_swimlane') < prompt.index("Pi's native `read`")
    assert 'You may skip either tool' not in prompt
    assert 'observation' in prompt and 'hypothesis' in prompt and 'test' in prompt
    assert 'scope_required' in prompt
    assert '.mode_resources/perfetto/SKILL.md' in prompt
    assert 'pto_analyzer' not in prompt
    assert prepared['records']['mode.json']['id'] == 'basic_wiki-perfetto'
    instructions = (MODE / 'instructions.md').read_text()
    assert 'Before your first Candidate edit' in instructions
    assert 'render_swimlane' in instructions and 'perfetto_query' in instructions
    assert '.mode_resources/perfetto/SKILL.md' in instructions
    assert 'observation' in instructions and 'hypothesis' in instructions
    assert 'scope_required' in instructions
    assert runner.resources.verify_wiki(prepared['records']['method/wiki.json'])['unchanged']
    assert (run_root / 'method/resources/pypto_wiki/INDEX.md').stat().st_mode & 0o222 == 0
    assert all('pto_analyzer' not in path.read_text(errors='ignore')
               for path in (MODE / 'runner.py', MODE / 'resources.py', MODE / 'prompt.py'))


def test_prepare_disables_pi_image_autoresize_when_provider_config_is_present(tmp_path):
    runner = runner_module()
    config = tmp_path / 'settings.json'
    config.write_text('{"defaultProvider": "provider-default"}\n')
    config.chmod(0o440)

    runner.configure_image_read(config.parent)

    settings = json.loads(config.read_text())
    assert settings['images']['autoResize'] is False
    assert config.stat().st_mode & 0o777 == 0o440


def test_preflight_rejects_non_pi_optimizer():
    runner = runner_module()
    with pytest.raises(runner.ConfigError, match='Pi'):
        runner.preflight({'experiment': {'optimizer': {'backend': 'codex', 'profile': 'default'}}})


def test_stage3_agent_uptake_config_resolves_to_repository_output_roots():
    sys.path.insert(0, str(ROOT / 'evaluator'))
    from launcher.config import load_experiment

    experiment = load_experiment(MODE / 'experiments/stage3/agent_uptake_pilot.yaml')

    assert Path(experiment.output['runs_root']) == ROOT / 'runs'
    assert Path(experiment.output['snapshots_root']) == ROOT / 'snapshots'
    assert experiment.budget['max_hardware_actions'] == 2


def test_stage3_multiscope_uptake_config_is_heldout_and_action_bounded():
    sys.path.insert(0, str(ROOT / 'evaluator'))
    from launcher.config import load_experiment

    experiment = load_experiment(MODE / 'experiments/stage3/heldout_multiscope_uptake.yaml')

    assert experiment.case == 'deepseek_v4.moe_ep_ep4_flash'
    assert experiment.budget == {'max_hardware_actions': 2, 'finish_actions': 1}
    assert experiment.method_options['stage3_multiscope_uptake'] is True
    assert Path(experiment.output['runs_root']) == ROOT / 'runs'
    assert Path(experiment.output['snapshots_root']) == ROOT / 'snapshots'


def test_stage3_image_read_smoke_config_reserves_budget_for_read_only_analysis():
    sys.path.insert(0, str(ROOT / 'evaluator'))
    from launcher.config import load_experiment

    experiment = load_experiment(MODE / 'experiments/stage3/image_read_uptake.yaml')

    assert experiment.case == 'deepseek_v4.sparse_attn_flash'
    assert experiment.budget == {'max_hardware_actions': 2, 'finish_actions': 1}
    assert experiment.method_options['image_read_smoke_test'] is True
    assert Path(experiment.output['runs_root']) == ROOT / 'runs'
    assert Path(experiment.output['snapshots_root']) == ROOT / 'snapshots'


def test_stage3_image_read_finish_config_allows_one_unchanged_evaluate_for_finish():
    sys.path.insert(0, str(ROOT / 'evaluator'))
    from launcher.config import load_experiment

    experiment = load_experiment(MODE / 'experiments/stage3/image_read_finish_uptake.yaml')

    assert experiment.case == 'deepseek_v4.sparse_attn_flash'
    assert experiment.budget == {'max_hardware_actions': 2, 'finish_actions': 1}
    assert experiment.method_options['image_read_finish_smoke'] is True


def test_image_read_finish_prompt_requires_read_only_evaluate_before_finish():
    prompt = importlib.import_module('modes.basic_wiki-perfetto.prompt').make_prompt(
        {'case': 'fixture.case', 'method_options': {'image_read_finish_smoke': True}},
        {'budget': {'max_hardware_actions': 2}},
        {'module': 'fixture.py', 'entry': 'run'},
        'instructions',
        '/workspace/.mode_resources/pypto_wiki/INDEX.md',
    )
    assert 'IMAGE-READ FINISH SMOKE' in prompt
    assert 'ptobench profile .' in prompt
    assert 'ptobench evaluate .' in prompt
    assert 'unchanged Candidate' in prompt
    assert 'Do not edit Candidate' in prompt
    assert "Pi's native `read`" in prompt


def test_prompt_requires_existing_profile_analysis_before_candidate_edits():
    prompt = importlib.import_module('modes.basic_wiki-perfetto.prompt').make_prompt(
        {'case': 'fixture.case'},
        {'budget': {'max_hardware_actions': 4}},
        {'module': 'fixture.py', 'entry': 'run'},
        'instructions',
        '/workspace/.mode_resources/pypto_wiki/INDEX.md',
    )
    assert 'ptobench evaluate .' in prompt
    assert 'ptobench profile .' in prompt
    assert 'render_swimlane' in prompt and 'perfetto_query' in prompt
    assert 'Before your first Candidate edit' in prompt
    assert "Pi's native `read`" in prompt
    assert 'may skip either' not in prompt
    assert 'observation' in prompt and 'hypothesis' in prompt


def test_prompt_uses_perfetto_when_runtime_evidence_can_help_and_skips_mechanical_passes():
    prompt = importlib.import_module('modes.basic_wiki-perfetto.prompt').make_prompt(
        {'case': 'fixture.case'}, {'budget': {'max_hardware_actions': 0}},
        {'module': 'fixture.py', 'entry': 'run'},
        'instructions', '/workspace/.mode_resources/pypto_wiki/INDEX.md')

    assert 'Runtime timing can distinguish the task' in prompt
    assert 'skip Perfetto and use the relevant original artifacts' in prompt
    assert 'Profile action is permitted by the Session budget' in prompt
    assert 'successful overview or broad query' in prompt
    instructions = (MODE / 'instructions.md').read_text()
    assert 'skip Perfetto and use those original artifacts' in instructions
    assert 'successful overview or broad query' in instructions
    assert '`view_kind` and `displayed_window` metadata to distinguish overview' in instructions


def test_prompt_bounded_image_read_failure_degrades_without_claiming_pixels():
    instructions = (MODE / 'instructions.md').read_text()
    prompt = importlib.import_module('modes.basic_wiki-perfetto.prompt').make_prompt(
        {'case': 'fixture.case'}, {'budget': {'max_hardware_actions': 0}},
        {'module': 'fixture.py', 'entry': 'run'},
        instructions, '/workspace/.mode_resources/pypto_wiki/INDEX.md')

    assert 'inline-image size-limit error' in prompt
    assert 'do not retry or render the same view again' in prompt
    assert 'For another transient read error, retry\nthe exact PNG path once only.' in prompt
    assert 'do not describe pixels it did not receive' in prompt


def test_perfetto_guide_uses_small_track_selected_focuses_for_readable_labels():
    instructions = (MODE / 'instructions.md').read_text()
    prompt = importlib.import_module('modes.basic_wiki-perfetto.prompt').make_prompt(
        {'case': 'fixture.case'}, {'budget': {'max_hardware_actions': 0}},
        {'module': 'fixture.py', 'entry': 'run'},
        instructions, '/workspace/.mode_resources/pypto_wiki/INDEX.md')
    skill = (MODE / 'knowledge/perfetto/SKILL.md').read_text()

    for text in (instructions, prompt, skill):
        normalized = ' '.join(text.split())
        assert 'prefer at most five target slices' in normalized
        assert 'include `track_id` and pass its decimal ID through `track_ids`' in normalized
        assert 'tight time window' in normalized
        assert '`viewport_width: 1920` and `viewport_height: 1080`' in normalized


def test_image_read_smoke_prompt_profiles_and_reports_pixels_without_candidate_edits():
    prompt = importlib.import_module('modes.basic_wiki-perfetto.prompt').make_prompt(
        {'case': 'fixture.case', 'method_options': {'image_read_smoke_test': True}},
        {'budget': {'max_hardware_actions': 2}},
        {'module': 'fixture.py', 'entry': 'run'},
        'instructions',
        '/workspace/.mode_resources/pypto_wiki/INDEX.md',
    )
    assert 'IMAGE-READ SMOKE TEST' in prompt
    assert 'first and only hardware action must be `ptobench profile .`' in prompt
    assert 'two-action ceiling keeps the Session alive' in prompt
    assert 'Do not use the second hardware-action slot' in prompt
    assert 'Do not edit Candidate' in prompt
    assert 'Do not run `ptobench evaluate .`' in prompt
    assert 'report what is visibly present in the image' in prompt


def test_multiscope_uptake_prompt_exercises_catalog_and_budget_boundary():
    prompt = importlib.import_module('modes.basic_wiki-perfetto.prompt').make_prompt(
        {'case': 'fixture.case', 'method_options': {'stage3_multiscope_uptake': True}},
        {'budget': {'max_hardware_actions': 2}},
        {'module': 'fixture.py', 'entry': 'run'},
        'instructions',
        '/workspace/.mode_resources/pypto_wiki/INDEX.md',
    )

    assert 'four independent scopes' in prompt
    assert 'call `perfetto_query` without a `trace_scope`' in prompt
    assert 'Do not combine traces' in prompt
    assert 'one `render_swimlane` overview' in prompt
    assert 'Pi native `read`' in prompt
    assert 'one `ptobench profile .`' in prompt
    assert 'one evidence-based Candidate edit' in prompt
    assert 'one `ptobench evaluate .`' in prompt
    assert 'after the final Evaluate' in prompt


def test_eight_scope_read_smoke_prompt_keeps_all_scope_evidence_separate():
    sys.path.insert(0, str(ROOT / 'evaluator'))
    from launcher.config import load_experiment

    experiment = load_experiment(MODE / 'experiments/stage3/deepseek_eight_scope_read_smoke.yaml')
    assert experiment.case == 'deepseek_v4.prefill_moe_ep8_demo'
    assert experiment.optimizer['backend'] == 'pi'
    assert experiment.method_options['stage3_eight_scope_read_smoke'] is True
    assert experiment.budget == {'max_hardware_actions': 2, 'finish_actions': 1}

    prompt = importlib.import_module('modes.basic_wiki-perfetto.prompt').make_prompt(
        {'case': 'fixture.case', 'method_options': {'stage3_eight_scope_read_smoke': True}},
        {'budget': {'max_hardware_actions': 2}},
        {'module': 'fixture.py', 'entry': 'run'},
        'instructions',
        '/workspace/.mode_resources/pypto_wiki/INDEX.md',
    )

    assert 'exactly eight independent scopes' in prompt
    assert 'call `perfetto_query` without a `trace_scope`' in prompt
    assert 'one bounded query and one overview render for each scope' in prompt
    assert 'read each exact PNG with Pi native `read`' in prompt
    assert 'Never merge scopes or timelines' in prompt
    assert 'one `ptobench profile .`' in prompt
    assert 'Do not edit Candidate' in prompt
    assert 'Do not run `ptobench evaluate .`' in prompt


def test_perfetto_skill_has_pi_frontmatter():
    skill = (MODE / 'knowledge/perfetto/SKILL.md').read_text()
    assert skill.startswith('---\n')
    assert 'name: pypto-perfetto' in skill
    assert 'description:' in skill
    assert 'inline-image size-limit error' in skill
    assert 'do not retry or render the same view again' in skill


def test_perfetto_guide_is_frozen_in_session_and_workspace(tmp_path, monkeypatch):
    resources = importlib.import_module('modes.basic_wiki-perfetto.resources')
    source = tmp_path / 'guide'
    (source / 'references').mkdir(parents=True)
    (source / 'SKILL.md').write_text('# Guide\n')
    (source / 'references/query.md').write_text('query notes\n')
    monkeypatch.setattr(resources.grp, 'getgrnam', lambda name: SimpleNamespace(gr_gid=0))
    monkeypatch.setattr(resources.os, 'chown', lambda *args: None)
    manifest = resources.freeze_resources(source, tmp_path / 'session', tmp_path / 'workspace',
                                          'perfetto', 'SKILL.md')
    assert manifest['visible_path'] == str(tmp_path / 'workspace/.mode_resources/perfetto')
    assert (tmp_path / 'session/method/resources/perfetto/references/query.md').read_text() == 'query notes\n'
    assert (tmp_path / 'workspace/.mode_resources/perfetto/SKILL.md').read_text() == '# Guide\n'
    assert (tmp_path / 'session/method/resources/perfetto/SKILL.md').stat().st_mode & 0o222 == 0
    assert resources.verify_resources(manifest)['unchanged']


def test_run_uses_pi_isolation_with_mode_tool_overrides(tmp_path, monkeypatch):
    runner = runner_module()
    root = tmp_path / 'session'
    workspace = root / 'workspaces/worker_000'
    workspace.mkdir(parents=True)
    (root / 'prompt.txt').write_text('frozen prompt')
    profile = {'backend': 'pi', 'argv': ['pi', '{prompt}']}
    request = {'context': {'session_root': str(root), 'workspace': str(workspace)},
               'preflight': {'profile': profile}}
    seen = {}
    monkeypatch.setattr(runner.isolation, 'require_agent_isolation', lambda selected: seen.update(profile=selected))
    monkeypatch.setattr(runner, 'render', lambda p, w, r, prompt: (['pi', prompt], {'PI_SETTING': 'value'}))
    monkeypatch.setattr(runner.provider, 'credentials', lambda p: {})
    def agent_command(argv, **kwargs):
        seen.update(argv=argv, command=kwargs)
        assert kwargs['pi_tool_socket'].is_socket()
        return argv, kwargs['environment']
    monkeypatch.setattr(runner.isolation, 'agent_command', agent_command)
    monkeypatch.setitem(sys.modules, 'agent_launch', SimpleNamespace(
        run_process=lambda argv, **kwargs: seen.update(run=(argv, kwargs)) or 0))

    assert runner.run(request) == 0
    assert seen['profile'] is profile
    assert seen['argv'] == [
        'pi', '--skill', str(workspace / '.mode_resources/perfetto/SKILL.md'), 'frozen prompt']
    assert seen['command']['backend'] == 'pi'
    assert seen['command']['pi_tool_extension'] == root / 'agent/pi-tools/pi_perfetto.ts'
    assert seen['run'][1]['environment']['PI_SETTING'] == 'value'


def test_collect_verifies_the_frozen_wiki_and_archives_native_history(tmp_path, monkeypatch):
    runner = runner_module()
    root, workspace = tmp_path / 'session', tmp_path / 'workspace'
    source = tmp_path / 'wiki'
    source.mkdir()
    (source / 'INDEX.md').write_text('index\n')
    workspace.mkdir()
    monkeypatch.setattr(runner.resources.grp, 'getgrnam', lambda name: SimpleNamespace(gr_gid=0))
    monkeypatch.setattr(runner.os, 'chown', lambda *args: None)
    wiki = runner.resources.freeze_wiki(source, root, workspace)
    (root / 'method/wiki.json').write_text(json.dumps(wiki))
    (root / 'agent/native').mkdir(parents=True)
    (root / 'agent/native/session.jsonl').write_text('{}\n')
    (root / 'agent/events.jsonl').write_text('{}\n')
    monkeypatch.setattr(runner.recording, 'collect', lambda *args, **kwargs: {'status': 'recorded'})
    request = {'context': {'session_root': str(root), 'workspace': str(workspace)},
               'preflight': {'profile': {'backend': 'pi'}},
               'started': 'start', 'close_reason': 'agent_exited'}

    collected = runner.collect(request)
    assert collected['recording'] == {'status': 'recorded'}
    assert collected['records']['method/wiki_verification.json']['unchanged']
    assert set(collected['archives'].values()) == {'agent/native', 'agent/events.jsonl'}
    assert (root / 'agent/native').stat().st_mode & 0o222 == 0
    assert (root / 'agent/events.jsonl').stat().st_mode & 0o222 == 0


def test_prepare_and_run_install_only_the_two_perfetto_tools(tmp_path, monkeypatch):
    runner = runner_module()
    root = tmp_path / 'session'
    workspace = root / 'workspaces/worker_000'
    workspace.mkdir(parents=True)
    profile = {'backend': 'pi', 'argv': ['pi', '{prompt}'], 'sha256': 'profile'}
    request = {'experiment': {'mode': 'basic_wiki-perfetto', 'case': 'fixture.case'},
               'context': {'session_root': str(root), 'workspace': str(workspace),
                           'case': {'module': 'fixture.py', 'entry': 'run'},
                           'budget': {'max_hardware_actions': 4}},
               'preflight': {'profile': profile, 'backend': {'backend': 'pi'}}}
    wiki = {'visible_path': str(workspace / '.mode_resources/pypto_wiki'),
            'snapshot_path': str(root / 'method/resources/pypto_wiki'),
            'files': [], 'directories': [''], 'content_sha256': 'wiki'}
    monkeypatch.setattr(runner.resources, 'freeze_wiki', lambda *args: wiki)
    monkeypatch.setattr(runner.resources, 'readonly', lambda *args: None)
    monkeypatch.setattr(runner.provider, 'prepare', lambda p, *args, **kwargs: p)
    monkeypatch.setattr(runner.isolation, 'enabled', lambda: False)
    monkeypatch.setattr(runner.provenance, 'freeze_agent', lambda *args: {'frozen': True})
    monkeypatch.setattr(runner, 'render', lambda p, w, r, prompt: (['pi', prompt], {}))
    monkeypatch.setattr(runner.grp, 'getgrnam', lambda name: SimpleNamespace(gr_gid=0))
    monkeypatch.setattr(runner.os, 'chown', lambda *args: None)
    prepared = runner.prepare(request)
    assert (root / 'agent/pi-tools/pi_perfetto.ts').is_file()
    specs = json.loads((root / 'agent/pi-tools/perfetto_specs.json').read_text())
    assert [spec['name'] for spec in specs] == ['render_swimlane', 'perfetto_query']
    assert 'agent/pi-tools/pi_perfetto.ts' in prepared['archives'].values()
    (root / 'method').mkdir(exist_ok=True)
    (root / 'method/wiki.json').write_text(json.dumps(wiki))
    (root / 'prompt.txt').write_text(prepared['records']['prompt.txt'])
    seen = {}
    monkeypatch.setattr(runner.isolation, 'require_agent_isolation', lambda p: None)
    monkeypatch.setattr(runner.provider, 'credentials', lambda p: {})
    def command(argv, **kwargs):
        seen.update(kwargs)
        seen['argv'] = argv
        assert kwargs['pi_tool_extension'] == root / 'agent/pi-tools/pi_perfetto.ts'
        assert kwargs['pi_tool_socket'].is_socket()
        return argv, kwargs['environment']
    monkeypatch.setattr(runner.isolation, 'agent_command', command)
    monkeypatch.setitem(sys.modules, 'agent_launch', SimpleNamespace(run_process=lambda *args, **kwargs: 0))
    assert runner.run(request) == 0
    assert seen['argv'] == [
        'pi', '--skill', str(workspace / '.mode_resources/perfetto/SKILL.md'), prepared['records']['prompt.txt']]
    assert not (root / 'agent/perfetto.sock').exists()
    monkeypatch.setattr(runner.recording, 'collect', lambda *args, **kwargs: {'status': 'recorded'})
    monkeypatch.setattr(runner.resources, 'verify_wiki', lambda *args: {'unchanged': True})
    collected = runner.collect({**request, 'started': 'start', 'close_reason': 'agent_exited'})
    assert 'method/perfetto_calls' in collected['archives'].values()
