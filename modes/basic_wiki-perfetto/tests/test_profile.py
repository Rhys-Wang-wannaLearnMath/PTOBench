import hashlib
import importlib
import json
from pathlib import Path

import pytest


def profile_module():
    return importlib.import_module('modes.basic_wiki-perfetto.profile')


def make_session(root, *, session_id='session-1', case_id='fixture.case', events=None):
    root.mkdir(parents=True)
    events = events or [
        {'seq': 1, 'action': 'profile', 'mode': 'combined', 'state': 'completed',
         'integrity_passed': True, 'case_id': case_id, 'content_sha256': 'a' * 64},
        {'seq': 2, 'action': 'profile', 'mode': 'combined', 'state': 'completed',
         'integrity_passed': True, 'case_id': case_id, 'content_sha256': 'b' * 64},
    ]
    protected = {}
    for event in events:
        seq = event['seq']
        archive = root / f'staging/action_{seq:06d}/artifacts'
        archive.mkdir(parents=True)
        payload = f'payload-{seq}'.encode()
        (archive / 'payload.bin').write_bytes(payload)
        payload_hash = hashlib.sha256(payload).hexdigest()
        index = {'event_seq': seq, 'files': [{'kind': 'file', 'path': 'payload.bin', 'sha256': payload_hash}]}
        index_data = json.dumps(index, sort_keys=True).encode()
        (archive / 'index.json').write_bytes(index_data)
        protected[f'action_artifacts_{seq}'] = {'entries': {
            'index.json': {'kind': 'file', 'sha256': hashlib.sha256(index_data).hexdigest()},
            'payload.bin': {'kind': 'file', 'sha256': payload_hash},
        }}
        event.update(artifact_index=f'staging/action_{seq:06d}/artifacts/index.json',
                     profile_artifacts_path=f'staging/action_{seq:06d}/artifacts')
    session_data = json.dumps({'session_id': session_id, 'case_id': case_id,
                               'session_root': str(root)}).encode()
    event_data = ('\n'.join(json.dumps(event, sort_keys=True) for event in events) + '\n').encode()
    (root / 'session.json').write_bytes(session_data)
    (root / 'events.jsonl').write_bytes(event_data)
    manifest = {'roots': {
        'session': {'entries': {'': {'kind': 'file', 'sha256': hashlib.sha256(session_data).hexdigest()}}},
        'events': {'entries': {'': {'kind': 'file', 'sha256': hashlib.sha256(event_data).hexdigest()}}},
    }}
    manifest['roots'].update(protected)
    (root / 'protection').mkdir()
    (root / 'protection/manifest.json').write_text(json.dumps(manifest))
    return root


def test_latest_and_explicit_profile_selection_are_bound_to_the_session(tmp_path):
    module = profile_module()
    root = make_session(tmp_path / 'session')
    latest = module.resolve_profile(root)
    assert latest.identity['event_id'] == 'session-1:2'
    assert latest.read('payload.bin').data == b'payload-2'
    explicit = module.resolve_profile(root, 'session-1:1')
    assert explicit.identity['event_id'] == 'session-1:1'
    assert explicit.read('payload.bin').data == b'payload-1'


def test_profile_selection_rejects_cross_session_case_and_malformed_ids(tmp_path):
    module = profile_module()
    root = make_session(tmp_path / 'session')
    for value in ('other:1', 'session-1:9', 'session-1:x', '../session-1:1', 1):
        with pytest.raises(module.ProfileRefError):
            module.resolve_profile(root, value)
    with pytest.raises(module.ProfileRefError):
        module.resolve_profile(root, 'session-1:1', case_id='other.case')


def test_latest_skips_incomplete_or_wrong_mode_events_but_explicit_fails(tmp_path):
    module = profile_module()
    events = [
        {'seq': 1, 'action': 'profile', 'mode': 'combined', 'state': 'completed',
         'integrity_passed': True, 'case_id': 'fixture.case', 'content_sha256': 'a' * 64},
        {'seq': 2, 'action': 'profile', 'mode': 'combined', 'state': 'failed',
         'integrity_passed': False, 'case_id': 'fixture.case', 'content_sha256': 'b' * 64},
    ]
    root = make_session(tmp_path / 'session', events=events)
    assert module.resolve_profile(root).identity['event_id'] == 'session-1:1'
    with pytest.raises(module.ProfileRefError):
        module.resolve_profile(root, 'session-1:2')


def test_archive_read_rechecks_hashes_and_never_accepts_agent_paths(tmp_path):
    module = profile_module()
    root = make_session(tmp_path / 'session')
    archive = module.resolve_profile(root, 'session-1:1')
    before = (root / 'staging/action_000001/artifacts/payload.bin').read_bytes()
    (root / 'staging/action_000001/artifacts/payload.bin').write_bytes(b'tampered')
    result = archive.read('payload.bin')
    assert result.status == 'invalid_data'
    assert (root / 'staging/action_000001/artifacts/payload.bin').read_bytes() != before
    with pytest.raises(module.ProfileRefError):
        archive.read('/etc/passwd')

    events = json.loads((root / 'events.jsonl').read_text().splitlines()[0])
    events['artifact_index'] = '/tmp/index.json'
    event_data = (json.dumps(events, sort_keys=True) + '\n' + (root / 'events.jsonl').read_text().splitlines()[1] + '\n').encode()
    (root / 'events.jsonl').write_bytes(event_data)
    manifest = json.loads((root / 'protection/manifest.json').read_text())
    manifest['roots']['events']['entries']['']['sha256'] = hashlib.sha256(event_data).hexdigest()
    (root / 'protection/manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(module.ProfileRefError):
        module.resolve_profile(root, 'session-1:1')


def test_tool_adapter_binds_profile_before_dispatch_and_echoes_identity(tmp_path):
    module = profile_module()
    tools = importlib.import_module('modes.basic_wiki-perfetto.tools')
    root = make_session(tmp_path / 'session')

    class Dispatcher:
        def __init__(self):
            self.calls = []

        def call(self, name, arguments, archive):
            self.calls.append((name, arguments, archive.identity['event_id']))
            return {'value': 1}

    dispatcher = Dispatcher()
    adapter = tools.PerfettoToolAdapter(root, dispatcher)
    result = adapter.call('perfetto_query', {'profile': 'session-1:1', 'sql': 'select 1'})
    assert result['profile']['event_id'] == 'session-1:1'
    assert dispatcher.calls == [('perfetto_query', {'sql': 'select 1'}, 'session-1:1')]
    with pytest.raises(ValueError, match='unsupported'):
        adapter.call('perfetto_query', {'profile': 'session-1:1', 'sql': 'select 1',
                                        'path': '/etc/passwd'})
    with pytest.raises(module.ProfileRefError):
        adapter.call('perfetto_query', {'profile': 'other:1', 'sql': 'select 1'})
