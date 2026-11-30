import copy
import hashlib
import json
import threading
from pathlib import Path

import pytest
import session

MODE = Path(__file__).resolve().parents[1]
ROOT = MODE.parents[1]


def adapter_type():
    assert (MODE / 'analyzer_adapter.py').is_file()
    import analyzer_adapter
    assert Path(analyzer_adapter.__file__).resolve().parent == MODE.resolve()
    return analyzer_adapter.AnalyzerAdapter


def test_copy_and_specs_match_source(profile_root):
    Adapter = adapter_type()
    from modes.ptomni.pto_analyzer import ProfileRef, open_toolset
    manifest = json.loads((MODE / 'analyzer_manifest.json').read_text())
    expected_paths = ['__init__.py', 'profile.py', 'toolset.py'] + [
        str(p.relative_to(ROOT / 'modes/ptomni/pto_analyzer'))
        for p in (ROOT / 'modes/ptomni/pto_analyzer/diagnostics').glob('*.py')
    ]
    assert set(manifest['files']) == set(expected_paths)
    for relative, identity in manifest['files'].items():
        source = (ROOT / 'modes/ptomni/pto_analyzer' / relative).read_bytes()
        assert (MODE / 'pto_analyzer' / relative).read_bytes() == source
        assert (MODE / 'pto_analyzer' / relative).read_bytes() == (ROOT / 'modes/basic_wiki-tool/pto_analyzer' / relative).read_bytes()
        assert identity['source_sha256'] == identity['copy_sha256'] == hashlib.sha256(source).hexdigest()
    expected = []
    ref = ProfileRef.from_event(profile_root, 1)
    for role in ('Compute', 'Dataflow', 'Schedule'):
        for spec in open_toolset(role, ref).tool_specs:
            schema = copy.deepcopy(spec['input_schema'])
            schema['properties']['profile'] = {
                'type': 'string',
                'description': 'Session profile event ID (session_id:event_seq). Required with cursor.',
            }
            expected.append(dict(name=spec['name'], label=spec['name'], description=spec['description'], parameters=schema))
    assert Adapter(profile_root).specifications() == expected == manifest['specifications']
    import pto_analyzer
    assert Path(pto_analyzer.__file__).resolve().parent == (MODE / 'pto_analyzer').resolve()


def test_profile_selection_lifecycle(profile_root, publish_event):
    Adapter = adapter_type()
    root = profile_root
    data = (root / 'events.jsonl').read_bytes()
    (root / 'events.jsonl').write_text('')
    adapter = Adapter(root)
    assert len(adapter.specifications()) == 9
    with pytest.raises(ValueError, match='ptobench profile'):
        adapter.call('tile_access_check', {})
    (root / 'events.jsonl').write_bytes(data)
    result = adapter.call('tile_access_check', {'limit': 1})
    assert result['profile']['candidate_sha256'] == 'a' * 64
    cursor = result['details']['next_cursor']
    assert cursor
    publish_event(root, 2)
    assert adapter.call('tile_access_check', {})['profile']['event_id'] == 'fixture-session:2'
    assert adapter.call('tile_access_check', {'profile': 'fixture-session:1', 'cursor': cursor})['profile']['candidate_sha256'] == 'a' * 64
    assert adapter.call('tile_access_check', {'profile': 'fixture-session:1'})['profile']['event_seq'] == 1
    for bad in ['other-session:1', 'fixture-session:99', str(root), '../session', 1, None]:
        with pytest.raises(ValueError):
            adapter.call('tile_access_check', {'profile': bad})
    with pytest.raises(ValueError, match='profile'):
        adapter.call('tile_access_check', {'cursor': cursor})
    with pytest.raises(ValueError):
        adapter.call('tile_access_check', {'profile': 'fixture-session:2', 'cursor': cursor})
    publish_event(root, 3, case_id='another.case')
    with pytest.raises(ValueError):
        adapter.call('tile_access_check', {'profile': 'fixture-session:3'})
    assert adapter.call('tile_access_check', {})['profile']['event_seq'] == 2
    with pytest.raises(KeyError):
        adapter.call('unknown', {})


def test_profile_open_uses_consistent_session_snapshot(profile_root, publish_event, monkeypatch):
    Adapter = adapter_type()
    import analyzer_adapter as module
    adapter = Adapter(profile_root)
    original = module.open_toolset
    opened = threading.Event()
    finished = threading.Event()
    results = []

    def checked_open(*args):
        assert getattr(session._LOCKS, 'session', False)
        tool = original(*args)
        class Checked:
            def call(self, *args):
                assert not getattr(session._LOCKS, 'session', False)
                return tool.call(*args)
        opened.set()
        return Checked()

    monkeypatch.setattr(module, 'open_toolset', checked_open)
    def invoke():
        try:
            results.append(adapter.call('compute_mapping_check', {}))
        finally:
            finished.set()
    with session._session_lock(profile_root):
        thread = threading.Thread(target=invoke)
        thread.start()
        assert not opened.wait(.1)
        publish_event(profile_root, 2)
    assert finished.wait(5)
    thread.join()
    assert results[0]['profile']['event_seq'] == 2


def test_cached_profile_revalidates_authority(profile_root):
    Adapter = adapter_type()
    root = profile_root
    adapter = Adapter(root)
    args = {'profile': 'fixture-session:1'}
    assert adapter.call('tile_access_check', args)['profile']['event_id'] == args['profile']
    paths = [root / 'events.jsonl', root / 'protection/manifest.json', root / 'staging/action_000001/artifacts/index.json']
    original = {p: p.read_bytes() for p in paths}
    for failure in ('index_escape', 'artifact_escape', 'index_protection', 'events_protection'):
        for p, data in original.items():
            p.write_bytes(data)
        event = json.loads(paths[0].read_text())
        manifest = json.loads(paths[1].read_text())
        if failure == 'index_escape':
            event['artifact_index'] = '/tmp/another-session/index.json'
        elif failure == 'artifact_escape':
            event['profile_artifacts_path'] = '/tmp/another-session/artifacts'
        elif failure == 'index_protection':
            manifest['roots']['action_artifacts_1']['entries']['index.json']['sha256'] = '0' * 64
        paths[0].write_text(json.dumps(event) + '\n')
        manifest['roots']['events']['entries']['']['sha256'] = (
            '0' * 64 if failure == 'events_protection' else hashlib.sha256(paths[0].read_bytes()).hexdigest())
        paths[1].write_text(json.dumps(manifest))
        with pytest.raises(ValueError):
            adapter.call('tile_access_check', args)
    for p, data in original.items():
        p.write_bytes(data)
    assert adapter.call('tile_access_check', args)['profile']['event_id'] == args['profile']


def test_profile_protection_root_uses_event_sequence_not_attempt_id(profile_root):
    Adapter = adapter_type()
    root = profile_root
    events_path = root / 'events.jsonl'
    manifest_path = root / 'protection/manifest.json'
    event = json.loads(events_path.read_text())
    event['attempt_id'] = 8
    events_path.write_text(json.dumps(event) + '\n')
    manifest = json.loads(manifest_path.read_text())
    manifest['roots']['events']['entries']['']['sha256'] = hashlib.sha256(events_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))

    result = Adapter(root).call('tile_access_check', {'profile': 'fixture-session:1'})

    assert result['profile']['event_seq'] == 1


def test_dispatch_gap_pages_reuse_merged_trace_counts_through_mode_adapter(tmp_path, monkeypatch):
    from modes.ptomni.pto_analyzer.tests.test_toolset import REAL_FIXTURES, fixture_session
    import pto_analyzer.diagnostics.schedule as schedule_module
    from analyzer_adapter import AnalyzerAdapter

    root = tmp_path / 'session'
    fixture_session(
        root,
        fixture_dir=REAL_FIXTURES,
        extra_artifacts={'build/dfx_outputs/merged_swimlane_fixture.json': b'{"traceEvents":[{},{}]}'},
    )
    adapter = AnalyzerAdapter(root)
    original = schedule_module.json_array_count
    calls = []

    def count_array(*args, **kwargs):
        calls.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(schedule_module, 'json_array_count', count_array)
    first = adapter.call('dispatch_gap_check', {'limit': 1})
    second = adapter.call('dispatch_gap_check', {
        'profile': first['profile']['event_id'],
        'cursor': first['details']['next_cursor'],
        'limit': 1,
    })

    assert len(calls) == 1
    assert first['profile'] == second['profile']
    assert first['source_coverage'] == second['source_coverage']
    assert first['observations'] == second['observations']
    assert first['limitations'] == second['limitations']
    assert first['details']['total_records'] == second['details']['total_records']
