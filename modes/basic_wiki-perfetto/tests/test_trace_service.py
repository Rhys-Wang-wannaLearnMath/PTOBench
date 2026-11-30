import hashlib
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
MODE = ROOT / 'modes/basic_wiki-perfetto'
ARCHIVED_SESSION = ROOT / 'runs/stage5_profile_fill/stage5_profile_fill/deepseek_v4.sparse_attn_flash/20261114T191810Z_011b69486b5f'
TRACE_PROCESSOR = Path('/data1/home/ziruiwang/.cache/ptobench-perfetto/v59.1/trace_processor_shell')
CONVERTER_PYTHON = Path('/data1/home/ziruiwang/pypto-lib/.venv-official/bin/python')


def artifact_read(status, data=None, error=None):
    digest = hashlib.sha256(data).hexdigest() if data is not None else None
    return SimpleNamespace(status=status, data=data, sha256=digest, error=error)


def test_archived_profile_conversion_reuses_one_isolated_trace_processor(tmp_path):
    if not ARCHIVED_SESSION.is_dir():
        pytest.skip('the verified archived Profile is unavailable')
    profile_module = importlib.import_module('modes.basic_wiki-perfetto.profile')
    service_module = importlib.import_module('modes.basic_wiki-perfetto.trace_service')
    profile = profile_module.resolve_profile(ARCHIVED_SESSION)
    inputs = [path for pattern in ('chip_swimlane_records.json', 'deps.json', 'name_map*.json')
              for path in profile.artifact_paths(pattern)]
    original_hashes = {path: profile.read(path).sha256 for path in inputs}

    service = service_module.TraceService(
        binary=TRACE_PROCESSOR,
        converter_python=CONVERTER_PYTHON,
        scratch_parent=tmp_path,
    )
    try:
        trace = service.open(profile)
        assert trace.scope_id
        assert trace.input_hashes
        assert service.open(profile) is trace
        assert service.conversion_count == 1
        assert service.server_start_count == 1

        rows = service.query(trace, 'SELECT COUNT(*) AS slice_count FROM slice;')
        assert int(rows.rows[0][0]) > 0
        bounded = service.query(trace, 'SELECT * FROM slice;', max_rows=1001, max_bytes=2000)
        assert len(bounded.rows) < 946
        assert bounded.transport_truncated is True
        assert trace.server_process.poll() is None
        assert '--unshare-net' in trace.sandbox_argv
    finally:
        process = service.active.server_process if service.active else None
        service.close()

    assert trace.closed
    assert process is not None and process.poll() is not None
    assert not trace.scratch_path.exists()
    assert {path: profile.read(path).sha256 for path in inputs} == original_hashes


def test_switching_profile_closes_the_old_scope_and_reloads_trace(tmp_path):
    if not ARCHIVED_SESSION.is_dir():
        pytest.skip('the verified archived Profile is unavailable')
    profile_module = importlib.import_module('modes.basic_wiki-perfetto.profile')
    service_module = importlib.import_module('modes.basic_wiki-perfetto.trace_service')
    profile = profile_module.resolve_profile(ARCHIVED_SESSION)
    other_profile = type('ProfileView', (), {
        'identity': {**profile.identity, 'event_id': 'other-session:1'},
        'artifact_paths': profile.artifact_paths,
        'read': profile.read,
    })()
    service = service_module.TraceService(binary=TRACE_PROCESSOR,
                                          converter_python=CONVERTER_PYTHON,
                                          scratch_parent=tmp_path)
    try:
        first = service.open(profile)
        second = service.open(other_profile)
        assert first is not second
        assert first.closed and not first.scratch_path.exists()
        assert service.conversion_count == 2
        assert service.server_start_count == 2
        with pytest.raises(service_module.TraceScopeError):
            service.open(other_profile, 'not-a-profile-scope')
    finally:
        service.close()


def test_catalog_exposes_each_scope_with_provenance_and_unknown_labels(tmp_path):
    service_module = importlib.import_module('modes.basic_wiki-perfetto.trace_service')

    class Profile:
        identity = {'event_id': 'session:3', 'case_id': 'case',
                    'candidate_sha256': 'a' * 64}

        def artifact_paths(self, pattern):
            if pattern == 'chip_swimlane_records.json':
                return ['artifacts/rank0/chip_swimlane_records.json',
                        'artifacts/rank1/d1/chip_swimlane_records.json']
            if pattern == 'name_map*.json':
                return []
            return []

        def read(self, path):
            if path.endswith('/deps.json'):
                return artifact_read('missing')
            return artifact_read('present', b'{}')

    entries = service_module.TraceService(scratch_parent=tmp_path).catalog(Profile())
    assert [entry['scope_id'] for entry in entries] == [
        'trace-' + __import__('hashlib').sha256(
            b'artifacts/rank0/chip_swimlane_records.json').hexdigest()[:16],
        'trace-' + __import__('hashlib').sha256(
            b'artifacts/rank1/d1/chip_swimlane_records.json').hexdigest()[:16],
    ]
    assert entries[0]['profile_event_id'] == 'session:3'
    assert entries[0]['candidate_sha256'] == 'a' * 64
    assert entries[0]['labels'] == {
        'rank': {'value': '0', 'source': 'indexed_artifact_path'},
        'device': {'value': 'unknown', 'source': 'profile_metadata_unavailable'},
        'dispatch': {'value': 'unknown', 'source': 'profile_metadata_unavailable'},
        'capture': {'value': 'unknown', 'source': 'profile_metadata_unavailable'},
    }
    assert entries[0]['input_paths'] == ['artifacts/rank0/chip_swimlane_records.json']
    assert entries[0]['input_sha256']
    assert entries[1]['labels']['rank'] == {
        'value': '1', 'source': 'indexed_artifact_path'}
    assert entries[1]['labels']['device'] == {
        'value': '1', 'source': 'indexed_artifact_path'}


def test_multi_scope_open_error_carries_catalog_for_recovery(tmp_path):
    service_module = importlib.import_module('modes.basic_wiki-perfetto.trace_service')

    class Profile:
        identity = {'event_id': 'session:4', 'case_id': 'case',
                    'candidate_sha256': 'b' * 64}

        def artifact_paths(self, pattern):
            return ['one/chip_swimlane_records.json',
                    'two/chip_swimlane_records.json'] if pattern == 'chip_swimlane_records.json' else []

        def read(self, path):
            return artifact_read('present', b'{}')

    service = service_module.TraceService(scratch_parent=tmp_path)
    with pytest.raises(service_module.TraceScopeError) as caught:
        service.open(Profile())
    assert caught.value.catalog[0]['scope_id'].startswith('trace-')
    assert 'available scopes' in str(caught.value)


def test_catalog_keeps_a_broken_scope_visible_without_hiding_usable_scopes(tmp_path):
    service_module = importlib.import_module('modes.basic_wiki-perfetto.trace_service')

    class Profile:
        identity = {'event_id': 'session:5', 'case_id': 'case',
                    'candidate_sha256': 'c' * 64}

        def artifact_paths(self, pattern):
            return ['rank0/d0/chip_swimlane_records.json',
                    'rank1/d1/chip_swimlane_records.json'] if pattern == 'chip_swimlane_records.json' else []

        def read(self, path):
            if 'rank1' in path:
                return artifact_read('invalid_data', error='fixture hash mismatch')
            if path.endswith('/deps.json'):
                return artifact_read('missing')
            return artifact_read('present', b'{}')

    service = service_module.TraceService(scratch_parent=tmp_path)
    entries = service.catalog(Profile())
    assert [entry['conversion_status'] for entry in entries] == ['indexed', 'input_error']
    assert entries[0]['labels']['rank']['value'] == '0'
    assert entries[1]['labels']['rank']['value'] == '1'
    assert entries[1]['conversion_error']
    with pytest.raises(service_module.TraceScopeError) as caught:
        service.open(Profile(), entries[1]['scope_id'])
    assert len(caught.value.catalog) == 2
    assert caught.value.catalog[0]['conversion_status'] == 'indexed'


def test_catalog_reports_hash_and_size_for_an_oversized_input(tmp_path, monkeypatch):
    service_module = importlib.import_module('modes.basic_wiki-perfetto.trace_service')
    monkeypatch.setattr(service_module, 'MAX_INPUT_BYTES', 1)

    class Profile:
        identity = {'event_id': 'session:6', 'case_id': 'case',
                    'candidate_sha256': 'd' * 64}

        def artifact_paths(self, pattern):
            return ['rank0/d0/chip_swimlane_records.json'] if pattern == 'chip_swimlane_records.json' else []

        def read(self, path):
            data = b'oversized'
            return type('Read', (), {'status': 'present', 'data': data,
                                     'sha256': __import__('hashlib').sha256(data).hexdigest()})()

    entry = service_module.TraceService(scratch_parent=tmp_path).catalog(Profile())[0]
    path = 'rank0/d0/chip_swimlane_records.json'
    assert entry['conversion_status'] == 'input_error'
    assert entry['input_sizes_bytes'][path] == len(b'oversized')
    assert entry['input_sha256'][path] == __import__('hashlib').sha256(b'oversized').hexdigest()
    assert entry['input_bytes'] == len(b'oversized')


def test_catalog_pages_are_stable_and_cursor_continues_without_overlap(tmp_path):
    service_module = importlib.import_module('modes.basic_wiki-perfetto.trace_service')

    class Profile:
        identity = {'event_id': 'session:page', 'case_id': 'case',
                    'candidate_sha256': 'e' * 64}

        def artifact_paths(self, pattern):
            if pattern == 'chip_swimlane_records.json':
                return [f'rank{rank}/chip_swimlane_records.json' for rank in range(10)]
            return []

        def read(self, path):
            return artifact_read('present', path.encode())

    service = service_module.TraceService(scratch_parent=tmp_path)
    first = service.catalog_page(Profile())
    repeated = service.catalog_page(Profile())
    second = service.catalog_page(Profile(), first['catalog_cursor'])

    assert first == repeated
    assert len(first['scopes']) == first['catalog_page_size'] == 8
    assert first['catalog_offset'] == 0
    assert first['catalog_total'] == 10
    assert first['catalog_cursor_valid'] is True
    assert first['catalog_cursor']
    assert len(second['scopes']) == 2
    assert second['catalog_offset'] == 8
    assert second['catalog_total'] == 10
    assert second['catalog_cursor'] is None
    assert second['catalog_cursor_valid'] is True
    assert not ({entry['scope_id'] for entry in first['scopes']} &
                {entry['scope_id'] for entry in second['scopes']})


def test_catalog_cursor_is_bound_to_profile_candidate_and_catalog_content(tmp_path):
    service_module = importlib.import_module('modes.basic_wiki-perfetto.trace_service')

    class Profile:
        def __init__(self, event_id='session:page', candidate='f' * 64, content=b'input'):
            self.identity = {'event_id': event_id, 'case_id': 'case',
                             'candidate_sha256': candidate}
            self.content = content

        def artifact_paths(self, pattern):
            if pattern == 'chip_swimlane_records.json':
                return [f'rank{rank}/chip_swimlane_records.json' for rank in range(10)]
            return []

        def read(self, path):
            return artifact_read('present', self.content)

    service = service_module.TraceService(scratch_parent=tmp_path)
    first_profile = Profile()
    cursor = service.catalog_page(first_profile)['catalog_cursor']
    for changed_profile in (Profile(event_id='session:other'),
                            Profile(candidate='0' * 64),
                            Profile(content=b'changed')):
        result = service.catalog_page(changed_profile, cursor)
        assert result['catalog_cursor_valid'] is False
        assert result['catalog_offset'] == 0
        assert len(result['scopes']) == 8
        assert result['catalog_cursor_error']


def test_malformed_catalog_cursor_restarts_at_the_first_page(tmp_path):
    service_module = importlib.import_module('modes.basic_wiki-perfetto.trace_service')

    class Profile:
        identity = {'event_id': 'session:bad-cursor', 'case_id': 'case',
                    'candidate_sha256': '1' * 64}

        def artifact_paths(self, pattern):
            if pattern == 'chip_swimlane_records.json':
                return [f'rank{rank}/chip_swimlane_records.json' for rank in range(9)]
            return []

        def read(self, path):
            return artifact_read('present', path.encode())

    page = service_module.TraceService(scratch_parent=tmp_path).catalog_page(
        Profile(), 'not-a-cursor')
    assert page['catalog_cursor_valid'] is False
    assert page['catalog_offset'] == 0
    assert len(page['scopes']) == 8
    assert page['catalog_cursor']
    assert 'restart discovery' in page['catalog_cursor_error']


def test_query_timeout_discards_the_server_session(tmp_path):
    if not ARCHIVED_SESSION.is_dir():
        pytest.skip('the verified archived Profile is unavailable')
    profile = importlib.import_module('modes.basic_wiki-perfetto.profile').resolve_profile(
        ARCHIVED_SESSION)
    service_module = importlib.import_module('modes.basic_wiki-perfetto.trace_service')
    service = service_module.TraceService(binary=TRACE_PROCESSOR,
                                          converter_python=CONVERTER_PYTHON,
                                          scratch_parent=tmp_path,
                                          query_timeout=.05)
    trace = service.open(profile)
    process = trace.server_process
    with pytest.raises(service_module.TraceTimeoutError, match='timed out'):
        service.query(trace, '''WITH RECURSIVE count_rows(x) AS (
            VALUES(0) UNION ALL SELECT x + 1 FROM count_rows WHERE x < 100000000
        ) SELECT max(x) FROM count_rows;''')
    assert service.active is None
    assert trace.closed
    assert process.poll() is not None
    assert not trace.scratch_path.exists()


def test_query_schema_error_includes_processor_diagnostic_and_allows_recovery(tmp_path):
    if not ARCHIVED_SESSION.is_dir():
        pytest.skip('the verified archived Profile is unavailable')
    profile = importlib.import_module('modes.basic_wiki-perfetto.profile').resolve_profile(
        ARCHIVED_SESSION)
    service_module = importlib.import_module('modes.basic_wiki-perfetto.trace_service')
    service = service_module.TraceService(binary=TRACE_PROCESSOR,
                                          converter_python=CONVERTER_PYTHON,
                                          scratch_parent=tmp_path)
    try:
        trace = service.open(profile)
        missing_column = 'pypto_stage3_column_that_does_not_exist'
        with pytest.raises(service_module.TraceProcessorError) as caught:
            service.query(trace, f'SELECT {missing_column} FROM slice;')
        assert missing_column in str(caught.value)
        assert service.active is trace
        result = service.query(trace, 'SELECT COUNT(*) AS n FROM slice;')
        assert result.rows == [['946']]
    finally:
        service.close()


def test_repeated_schema_errors_do_not_discard_or_loop_the_warm_session(tmp_path):
    if not ARCHIVED_SESSION.is_dir():
        pytest.skip('the verified archived Profile is unavailable')
    profile = importlib.import_module('modes.basic_wiki-perfetto.profile').resolve_profile(
        ARCHIVED_SESSION)
    service_module = importlib.import_module('modes.basic_wiki-perfetto.trace_service')
    service = service_module.TraceService(binary=TRACE_PROCESSOR,
                                          converter_python=CONVERTER_PYTHON,
                                          scratch_parent=tmp_path)
    try:
        trace = service.open(profile)
        process = trace.server_process
        for index in range(3):
            with pytest.raises(service_module.TraceProcessorError,
                               match='pypto_stage3_missing_column'):
                service.query(trace, f'SELECT pypto_stage3_missing_column_{index} FROM slice;')
            assert service.active is trace
            assert trace.server_process is process
        result = service.query(trace, 'SELECT COUNT(*) AS n FROM slice;')
        assert result.rows == [['946']]
        assert service.server_start_count == 1
        assert process.poll() is None
    finally:
        service.close()


def test_broker_shutdown_closes_the_adapter_owned_trace_processor(tmp_path):
    if not ARCHIVED_SESSION.is_dir():
        pytest.skip('the verified archived Profile is unavailable')
    modules = importlib.import_module('modes.basic_wiki-perfetto.tools')
    service_module = importlib.import_module('modes.basic_wiki-perfetto.trace_service')
    service = service_module.TraceService(binary=TRACE_PROCESSOR,
                                          converter_python=CONVERTER_PYTHON,
                                          scratch_parent=tmp_path)
    adapter = modules.PerfettoToolAdapter(ARCHIVED_SESSION, trace_service=service)
    broker = modules.ToolServer(adapter, tmp_path / 'agent.sock', tmp_path / 'method/perfetto_calls')
    try:
        result = adapter.call('perfetto_query', {'sql': 'SELECT COUNT(*) AS n FROM slice'})
        assert result['profile']['event_id'].endswith(':1')
        assert result['rows'] == [['946']]
        trace = service.active
        assert trace is not None
    finally:
        broker.close()
    assert service.active is None
    assert trace.closed and trace.server_process.poll() is not None
    assert not trace.scratch_path.exists()
