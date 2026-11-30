"""Cross-mode alignment locks for the 2x3 Basic ablation matrix."""
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
MODES_DIR = ROOT / 'modes'
SIX_MODES = (
    'basic',
    'basic_wiki',
    'basic_tool',
    'basic_wiki-tool',
    'basic_perfetto',
    'basic_wiki-perfetto',
)
CORE_FOUR = ('basic', 'basic_wiki', 'basic_tool', 'basic_wiki-tool')
WIKI_MODES = ('basic_wiki', 'basic_wiki-tool', 'basic_wiki-perfetto')
NO_WIKI_MODES = ('basic', 'basic_tool', 'basic_perfetto')
BASE_PREPARE_RECORDS = {
    'prompt.txt', 'profile.json', 'mode.json', 'backend.json', 'agent/configuration.json',
}


def _import_runner(mode_id: str):
    saved_path = list(sys.path)
    saved_local = {k: v for k, v in sys.modules.items()
                   if k == 'analyzer_adapter' or k == 'pto_analyzer' or k.startswith('pto_analyzer.')}
    try:
        return importlib.import_module(f'modes.{mode_id}.runner')
    finally:
        sys.path[:] = saved_path
        for key in [k for k in sys.modules
                    if k == 'analyzer_adapter' or k == 'pto_analyzer' or k.startswith('pto_analyzer.')]:
            if key not in saved_local:
                sys.modules.pop(key, None)
        sys.modules.update(saved_local)


def _sanitized_provider_config(profile: dict) -> dict:
    """Extract only non-sensitive provider settings; never expose keys."""
    mp = profile.get('mode_provider') or {}
    return {
        'backend': profile.get('backend'),
        'provider': mp.get('provider'),
        'base_url': mp.get('base_url'),
        'api': mp.get('api'),
        'model': mp.get('model'),
        'reasoning': mp.get('reasoning'),
        'has_api_key': bool(mp.get('api_key')),
    }


def _make_writable(root: Path):
    if not root.exists():
        return
    for parent, dirs, files in os.walk(root):
        Path(parent).chmod(0o750)
        for d in dirs:
            p = Path(parent) / d
            if not p.is_symlink():
                p.chmod(0o750)
        for f in files:
            p = Path(parent) / f
            if not p.is_symlink():
                p.chmod(0o640)


def test_six_modes_common_baseline_metadata_and_preflight():
    from launcher.methods import load_method
    from modes._shared import config as shared_config
    from modes._shared import provider as shared_provider

    assert not (MODES_DIR / 'basic/knowledge').exists()

    env_example = (MODES_DIR / 'basic/.env.example').read_bytes()
    gitignore = (MODES_DIR / 'basic/.gitignore').read_bytes()
    baseline_provider = None

    for mode_id in SIX_MODES:
        mode_dir = MODES_DIR / mode_id
        loaded = load_method(mode_id)
        assert loaded['id'] == mode_id
        assert loaded['profile_strategy'] == 'combined'

        meta = yaml.safe_load((mode_dir / 'mode.yaml').read_text())
        assert meta['schema_version'] == 2
        assert meta['id'] == mode_id
        assert meta['implemented'] is True
        assert meta['entrypoint'] == 'runner.py'
        assert meta['profile_strategy'] == 'combined'

        assert (mode_dir / '.env.example').read_bytes() == env_example, mode_id
        assert (mode_dir / '.gitignore').read_bytes() == gitignore, mode_id

        runner = _import_runner(mode_id)
        with pytest.raises(runner.ConfigError, match='Pi') as exc_info:
            runner.preflight({'experiment': {'mode': mode_id, 'optimizer': {'backend': 'codex', 'profile': 'default'}}})
        assert getattr(exc_info.value, 'error_code', None) == 'invalid_request'

        configured = shared_provider.configure(shared_config.load_profile('pi', 'default'), mode_dir)
        sanitized = _sanitized_provider_config(configured)
        if baseline_provider is None:
            baseline_provider = sanitized
        else:
            assert sanitized == baseline_provider, f'provider mismatch in {mode_id}'


def test_core_2x2_instructions_prompts_and_component_bytes():
    instructions_bytes = (MODES_DIR / 'basic/instructions.md').read_bytes()
    for mode_id in CORE_FOUR:
        assert (MODES_DIR / mode_id / 'instructions.md').read_bytes() == instructions_bytes

    instructions = instructions_bytes.decode()
    experiment = {'case': 'fixture.case'}
    record = {'budget': {'max_hardware_actions': 12}}
    case = {'module': 'candidate.py', 'entry': 'entry'}
    wiki_index = '/session/workspaces/worker_000/.mode_resources/pypto_wiki/INDEX.md'

    p_basic = importlib.import_module('modes.basic.prompt').make_prompt(experiment, record, case, instructions)
    p_wiki = importlib.import_module('modes.basic_wiki.prompt').make_prompt(experiment, record, case, instructions, wiki_index)
    p_tool = importlib.import_module('modes.basic_tool.prompt').make_prompt(experiment, record, case, instructions)
    p_wiki_tool = importlib.import_module('modes.basic_wiki-tool.prompt').make_prompt(experiment, record, case, instructions, wiki_index)

    w_block = f'Read-only optimization reference: `{wiki_index}`. Read or search it as needed.\n'
    assert p_wiki == p_basic + '\n' + w_block
    assert p_tool.startswith(p_basic + '\n')
    t_block = p_tool[len(p_basic) + 1:]
    assert t_block.startswith('Nine read-only PTOAnalyzer tools are available as needed:')
    assert len(t_block.splitlines()) == 9
    assert p_tool == p_basic + '\n' + t_block
    assert p_wiki_tool == p_basic + '\n' + w_block + t_block

    assert (MODES_DIR / 'basic_wiki/resources.py').read_bytes() == (MODES_DIR / 'basic_wiki-tool/resources.py').read_bytes()

    tool_dir = MODES_DIR / 'basic_tool'
    wiki_tool_dir = MODES_DIR / 'basic_wiki-tool'
    for rel in ('analyzer_manifest.json', 'analyzer_adapter.py', 'tools.py', 'bridge/pi_analyzer.ts'):
        assert (tool_dir / rel).read_bytes() == (wiki_tool_dir / rel).read_bytes(), rel
    manifest = json.loads((wiki_tool_dir / 'analyzer_manifest.json').read_text())
    tool_py = sorted(str(p.relative_to(tool_dir / 'pto_analyzer'))
                     for p in (tool_dir / 'pto_analyzer').rglob('*.py'))
    wiki_tool_py = sorted(str(p.relative_to(wiki_tool_dir / 'pto_analyzer'))
                          for p in (wiki_tool_dir / 'pto_analyzer').rglob('*.py'))
    assert tool_py == wiki_tool_py == sorted(manifest['files'])
    for rel in tool_py:
        assert (tool_dir / 'pto_analyzer' / rel).read_bytes() == (wiki_tool_dir / 'pto_analyzer' / rel).read_bytes(), rel


def test_perfetto_column_alignment_and_prompt_difference():
    p_dir = MODES_DIR / 'basic_perfetto'
    wp_dir = MODES_DIR / 'basic_wiki-perfetto'

    byte_identical = (
        'instructions.md',
        'profile.py',
        'trace_service.py',
        'ui_runner.cjs',
        'perfetto_manifest.json',
        'perfetto_specs.json',
        'bridge/pi_perfetto.ts',
    )
    for rel in byte_identical:
        assert (p_dir / rel).read_bytes() == (wp_dir / rel).read_bytes(), rel

    p_skill_files = sorted(str(p.relative_to(p_dir / 'knowledge/perfetto'))
                           for p in (p_dir / 'knowledge/perfetto').rglob('*') if p.is_file())
    wp_skill_files = sorted(str(p.relative_to(wp_dir / 'knowledge/perfetto'))
                            for p in (wp_dir / 'knowledge/perfetto').rglob('*') if p.is_file())
    assert p_skill_files == wp_skill_files
    for rel in p_skill_files:
        assert (p_dir / 'knowledge/perfetto' / rel).read_bytes() == (wp_dir / 'knowledge/perfetto' / rel).read_bytes(), rel

    for rel in ('tools.py', 'perfetto_query.py', 'ui_runtime.py', 'renderer.py'):
        expected = (wp_dir / rel).read_text(encoding='utf-8').replace(
            'modes.basic_wiki-perfetto.', 'modes.basic_perfetto.')
        actual = (p_dir / rel).read_text(encoding='utf-8')
        assert actual == expected, rel

    instructions = (p_dir / 'instructions.md').read_text(encoding='utf-8')
    experiment = {'case': 'fixture.case'}
    record = {'budget': {'max_hardware_actions': 12}}
    case = {'module': 'candidate.py', 'entry': 'entry'}
    wiki_index = '/session/workspaces/worker_000/.mode_resources/pypto_wiki/INDEX.md'
    guide = '/session/workspaces/worker_000/.mode_resources/perfetto/SKILL.md'
    w_block = f'Read-only optimization reference: `{wiki_index}`. Read or search it as needed.\n'

    p_perfetto = importlib.import_module('modes.basic_perfetto.prompt').make_prompt(
        experiment, record, case, instructions, guide)
    p_wiki_perfetto = importlib.import_module('modes.basic_wiki-perfetto.prompt').make_prompt(
        experiment, record, case, instructions, wiki_index, guide)
    assert w_block in p_wiki_perfetto
    assert w_block not in p_perfetto
    assert p_wiki_perfetto.replace(w_block, '', 1) == p_perfetto

    forbidden = ('pto_analyzer', 'freeze_wiki', 'verify_wiki', 'pto_wiki', 'basic_wiki-perfetto')
    for path in p_dir.rglob('*'):
        if not path.is_file() or '__pycache__' in path.parts or 'tests' in path.parts:
            continue
        text = path.read_text(encoding='utf-8', errors='ignore')
        for token in forbidden:
            assert token not in text, f'{token} found in {path}'


def test_six_modes_prepare_collect_matrix_and_wiki_hash_identity(tmp_path, monkeypatch):
    wiki_repo = tmp_path / 'fake_repo'
    wiki_src = wiki_repo / 'pto_wiki/pypto_wiki'
    (wiki_src / 'topics').mkdir(parents=True)
    (wiki_src / 'INDEX.md').write_text('# PyPTO Wiki\n')
    (wiki_src / 'topics/tile.md').write_text('Tile notes\n')

    expected_matrix = {
        'basic': {
            'prepare_records': BASE_PREPARE_RECORDS,
            'prepare_archives': {'agent_configuration'},
            'collect_records': {'agent/session.json'},
            'collect_archives': {'agent_native_archive', 'agent_events_archive'},
            'has_wiki': False,
            'has_perfetto_skill': False,
            'extra_files': (),
        },
        'basic_wiki': {
            'prepare_records': BASE_PREPARE_RECORDS | {'method/wiki.json'},
            'prepare_archives': {'agent_configuration', 'wiki_resources'},
            'collect_records': {'agent/session.json', 'method/wiki_verification.json'},
            'collect_archives': {'agent_native_archive', 'agent_events_archive'},
            'has_wiki': True,
            'has_perfetto_skill': False,
            'extra_files': (),
        },
        'basic_tool': {
            'prepare_records': BASE_PREPARE_RECORDS | {'method/analyzer_identity.json'},
            'prepare_archives': {'agent_configuration', 'analyzer_extension', 'analyzer_specifications'},
            'collect_records': {'agent/session.json'},
            'collect_archives': {'agent_native_archive', 'agent_events_archive',
                                 'analyzer_calls', 'analyzer_registration'},
            'has_wiki': False,
            'has_perfetto_skill': False,
            'extra_files': ('method/analyzer_calls/c1/request.json', 'method/analyzer_registration.json'),
        },
        'basic_wiki-tool': {
            'prepare_records': BASE_PREPARE_RECORDS | {'method/wiki.json', 'method/analyzer_identity.json'},
            'prepare_archives': {'agent_configuration', 'wiki_resources',
                                 'analyzer_extension', 'analyzer_specifications'},
            'collect_records': {'agent/session.json', 'method/wiki_verification.json'},
            'collect_archives': {'agent_native_archive', 'agent_events_archive',
                                 'analyzer_calls', 'analyzer_registration'},
            'has_wiki': True,
            'has_perfetto_skill': False,
            'extra_files': ('method/analyzer_calls/c1/request.json', 'method/analyzer_registration.json'),
        },
        'basic_perfetto': {
            'prepare_records': BASE_PREPARE_RECORDS | {'method/perfetto_guidance.json'},
            'prepare_archives': {'agent_configuration', 'perfetto_guidance',
                                 'perfetto_extension', 'perfetto_specifications'},
            'collect_records': {'agent/session.json', 'method/perfetto_guidance_verification.json'},
            'collect_archives': {'agent_native_archive', 'agent_events_archive',
                                 'perfetto_calls', 'perfetto_registration'},
            'has_wiki': False,
            'has_perfetto_skill': True,
            'extra_files': ('method/perfetto_calls/c1/request.json', 'method/perfetto_registration.json'),
        },
        'basic_wiki-perfetto': {
            'prepare_records': BASE_PREPARE_RECORDS | {'method/wiki.json', 'method/perfetto_guidance.json'},
            'prepare_archives': {'agent_configuration', 'wiki_resources', 'perfetto_guidance',
                                 'perfetto_extension', 'perfetto_specifications'},
            'collect_records': {'agent/session.json', 'method/wiki_verification.json',
                                'method/perfetto_guidance_verification.json'},
            'collect_archives': {'agent_native_archive', 'agent_events_archive',
                                 'perfetto_calls', 'perfetto_registration', 'perfetto_guidance'},
            'has_wiki': True,
            'has_perfetto_skill': True,
            'extra_files': ('method/perfetto_calls/c1/request.json', 'method/perfetto_registration.json'),
        },
    }

    wiki_digests = {}
    try:
        for mode_id, spec in expected_matrix.items():
            runner = _import_runner(mode_id)
            run_root = tmp_path / mode_id / 'session'
            workspace = run_root / 'workspaces/worker_000'
            (workspace / 'candidate').mkdir(parents=True)
            (workspace / '.benchmark_context').mkdir()
            profile = {'backend': 'pi', 'argv': ['pi', '{prompt}'], 'sha256': 'profile-hash'}
            request = {
                'experiment': {'mode': mode_id, 'case': 'fixture.case',
                               'optimizer': {'backend': 'pi', 'profile': 'default'}},
                'context': {'session_root': str(run_root), 'workspace': str(workspace),
                            'case': {'case_id': 'fixture.case', 'module': 'candidate.py', 'entry': 'entry'},
                            'budget': {'max_hardware_actions': 10}},
                'preflight': {'profile': profile, 'backend': {'backend': 'pi'}},
                'started': '2026-11-30T00:00:00Z', 'close_reason': 'agent_exited',
            }

            if hasattr(runner, 'ROOT'):
                monkeypatch.setattr(runner, 'ROOT', wiki_repo)
            monkeypatch.setattr(runner.provider, 'prepare', lambda p, *a, **k: p)
            monkeypatch.setattr(runner.isolation, 'enabled', lambda: False)
            monkeypatch.setattr(runner.provenance, 'freeze_agent', lambda *a, **k: {'frozen': True})
            monkeypatch.setattr(runner, 'render', lambda p, w, r, prompt: (['pi', prompt], {}))
            if hasattr(runner, 'grp'):
                monkeypatch.setattr(runner.grp, 'getgrnam', lambda name: SimpleNamespace(gr_gid=0))
            monkeypatch.setattr(runner.os, 'chown', lambda *a: None)
            if hasattr(runner, 'resources'):
                monkeypatch.setattr(runner.resources.grp, 'getgrnam', lambda name: SimpleNamespace(gr_gid=0))
                monkeypatch.setattr(runner.resources.os, 'chown', lambda *a: None)

            prepared = runner.prepare(request)
            assert set(prepared['records']) == spec['prepare_records'], mode_id
            assert set(prepared['archives']) == spec['prepare_archives'], mode_id

            assert (workspace / '.mode_resources/pypto_wiki/INDEX.md').is_file() is spec['has_wiki'], mode_id
            assert (workspace / '.mode_resources/perfetto/SKILL.md').is_file() is spec['has_perfetto_skill'], mode_id
            if not spec['has_wiki']:
                assert not (workspace / '.mode_resources/pypto_wiki').exists()
                assert not (run_root / 'method/resources/pypto_wiki').exists()
                assert 'method/wiki.json' not in prepared['records']
            else:
                wiki_digests[mode_id] = prepared['records']['method/wiki.json']['content_sha256']

            for name, value in prepared['records'].items():
                path = run_root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(value if isinstance(value, str) else json.dumps(value))
            (run_root / 'agent/native').mkdir(parents=True, exist_ok=True)
            (run_root / 'agent/native/s.jsonl').write_text('{}\n')
            (run_root / 'agent/events.jsonl').write_text('{}\n')
            for rel in spec['extra_files']:
                path = run_root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({'tool_call_id': 'c1', 'name': 'test', 'arguments': {}}))

            monkeypatch.setattr(runner.recording, 'collect', lambda *a, **k: {'status': 'recorded'})
            collected = runner.collect(request)
            assert set(collected['records']) == spec['collect_records'], mode_id
            assert set(collected['archives']) == spec['collect_archives'], mode_id
            assert collected['recording']['status'] == 'recorded', mode_id
            if mode_id != 'basic_wiki-perfetto':
                assert not (set(prepared['archives']) & set(collected['archives'])), mode_id

        assert set(wiki_digests) == set(WIKI_MODES)
        assert len(set(wiki_digests.values())) == 1
    finally:
        for mode_id in SIX_MODES:
            _make_writable(tmp_path / mode_id)
