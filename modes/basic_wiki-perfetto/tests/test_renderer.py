"""The renderer publishes the official UI capture with trace identity metadata."""
import hashlib
import importlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'evaluator'))


def renderer_module():
    return importlib.import_module('modes.basic_wiki-perfetto.renderer')


def test_sql_integer_parser_rejects_fractional_and_out_of_range_csv_values():
    module = renderer_module()

    assert module._sql_int('42.000000') == 42
    assert module._sql_int('9223372036854775807') == (1 << 63) - 1
    assert module._sql_int('-9223372036854775808') == -(1 << 63)
    assert module._sql_int('42.5') is None
    assert module._sql_int('9.223372036854776e+18') is None
    assert module._sql_int('9223372036854775808') is None
    assert module._sql_int('-9223372036854775809') is None
    assert module._sql_int('Infinity') is None
    assert module._sql_int('NaN') is None


def test_renderer_output_capacity_refuses_new_artifacts_without_removing_existing_files(
        tmp_path, monkeypatch):
    module = renderer_module()
    output_dir = tmp_path / 'perfetto_rendered'
    output_dir.mkdir()
    existing = output_dir / 'swimlane_existing.png'
    existing.write_bytes(b'keep this image')
    monkeypatch.setattr(module, 'MAX_RENDER_FILES', 1)

    with pytest.raises(ValueError, match='output limit'):
        module._check_render_capacity(output_dir, add_files=2)

    monkeypatch.setattr(module, 'MAX_RENDER_FILES', 2)
    monkeypatch.setattr(module, 'MAX_RENDER_BYTES', len(b'keep this image'))
    with pytest.raises(ValueError, match='output limit'):
        module._check_render_capacity(output_dir, add_bytes=1)

    assert existing.read_bytes() == b'keep this image'


def test_renderer_capacity_counts_atomic_write_temporary_files(tmp_path, monkeypatch):
    module = renderer_module()
    output_dir = tmp_path / 'perfetto_rendered'
    output_dir.mkdir()
    temporary = output_dir / '.swimlane_interrupted.png.write_abcd'
    temporary.write_bytes(b'partial image')
    monkeypatch.setattr(module, 'MAX_RENDER_FILES', 2)

    with pytest.raises(ValueError, match='1 files, 13 bytes'):
        module._check_render_capacity(output_dir, add_files=2)

    monkeypatch.setattr(module, 'MAX_RENDER_FILES', 10)
    monkeypatch.setattr(module, 'MAX_RENDER_BYTES', 13)
    with pytest.raises(ValueError, match='1 files, 13 bytes'):
        module._check_render_capacity(output_dir, add_bytes=1)

    assert temporary.read_bytes() == b'partial image'


def test_renderer_refuses_at_output_limit_before_capture_and_preserves_old_image(
        tmp_path, monkeypatch):
    module = renderer_module()
    trace_path = tmp_path / 'trace.json'
    trace_path.write_bytes(b'{"traceEvents":[]}')
    workspace = tmp_path / 'workspace'
    output_dir = workspace / '.mode_resources' / 'perfetto_rendered'
    output_dir.mkdir(parents=True)
    existing = output_dir / 'swimlane_old.png'
    existing.write_bytes(b'old image')
    monkeypatch.setattr(module, 'MAX_RENDER_FILES', 1)
    monkeypatch.setattr(module.ui_runtime, 'capture_screenshot',
                        lambda *args, **kwargs: pytest.fail('capacity must fail before capture'))

    with pytest.raises(ValueError, match='output limit'):
        module.SwimlaneRenderer(TraceService(trace_path), workspace).call({}, profile())

    assert existing.read_bytes() == b'old image'


def track_row(track_id, name, name_count=1, *, source='track.name', track_type='track',
              parent_id=None, utid=None, tid=None, thread_name=None, upid=None, pid=None,
              process_name=None):
    return [str(track_id), name, source, track_type, parent_id, utid, tid, thread_name,
            upid, pid, process_name, str(name_count)]


class TraceService:
    def __init__(self, trace_path):
        self.trace = type('Trace', (), {'scope_id': 'trace-a', 'trace_path': trace_path})()
        self.queries = []

    def open(self, profile, scope_id=None):
        assert profile.identity['event_id'] == 'session-a:1'
        assert scope_id in (None, 'trace-a')
        return self.trace

    def query(self, trace, sql, **limits):
        self.queries.append(sql)
        if 'MIN(s.ts)' in sql:
            return type('Result', (), {
                'columns': ['trace_start_ns', 'trace_end_ns'],
                'rows': [['1000000000', '2000000000']],
            })()
        if 'SELECT * FROM (' in sql:
            return type('Result', (), {'columns': ['ts', 'dur', 'name'], 'rows': [],
                                       'transport_truncated': False})()
        assert 'AS track_name' in sql
        return type('Result', (), {
            'columns': ['track_id', 'track_name', 'name_source', 'type', 'parent_track_id',
                        'utid', 'tid', 'thread_name', 'upid', 'pid', 'process_name',
                        'same_name_count'],
            'rows': [track_row('1', 'synthetic lane')],
        })()


def profile():
    return type('Profile', (), {'identity': {
        'event_id': 'session-a:1', 'case_id': 'sample.case',
        'candidate_sha256': 'a' * 64,
    }})()


def test_official_capture_uses_absolute_sql_nanoseconds_and_publishes_identity(tmp_path, monkeypatch):
    trace_path = tmp_path / 'trace.json'
    trace_bytes = b'{"traceEvents":[]}'
    trace_path.write_bytes(trace_bytes)
    service = TraceService(trace_path)
    module = renderer_module()
    calls = []
    png = b'\x89PNG\r\n\x1a\nsynthetic-perfetto-ui-image'

    def capture(path, **arguments):
        calls.append((path, arguments))
        return png, {
            'trace_loaded': True, 'ui_build': 'v59.1-1e9c61e98',
            'ui_window_request': {'start_ns': 1_250_000_000, 'end_ns': 1_750_000_000,
                                  'start_seconds': 1.25, 'end_seconds': 1.75},
            'ui_window_api_request': {'timeStart': 1.25, 'timeEnd': 1.75,
                                      'viewPercentage': 1},
            'displayed_window': {'start_ns': 1_250_000_000,
                                 'end_ns': 1_750_000_000},
            'displayed_window_status': 'read_back_from_perfetto_ui',
            'selected_tracks': [], 'selected_track_ids': ['1'],
            'track_ui_mapping': {'status': 'available',
                                 'requested_track_ids': ['1'], 'tracks': []},
            'highlight_sql_sha256': 'c' * 64,
            'viewport_dimensions': {'width': 1920, 'height': 1080},
        }

    monkeypatch.setattr(module.ui_runtime, 'capture_screenshot', capture)
    workspace = tmp_path / 'workspace'
    workspace.mkdir()

    query_dispatcher = importlib.import_module(
        'modes.basic_wiki-perfetto.perfetto_query').PerfettoQueryDispatcher(service)
    result = module.SwimlaneRenderer(service, workspace, query_dispatcher).call({
        'start_ns': 1_250_000_000, 'end_ns': 1_750_000_000,
        'trace_scope': 'trace-a', 'tracks': ['synthetic lane'],
        'highlight_sql': 'SELECT ts, dur, name FROM slice LIMIT 1',
        'viewport_width': 1920, 'viewport_height': 1080,
    }, profile())

    image = Path(result['image_path'])
    metadata = json.loads(Path(result['metadata_path']).read_text())
    assert calls == [(trace_path, {
        'start_ns': 1_250_000_000, 'end_ns': 1_750_000_000,
        'track_ids': ['1'],
        'highlight_sql': 'SELECT ts, dur, name FROM slice LIMIT 1',
        'viewport_width': 1920, 'viewport_height': 1080,
    })]
    assert image.is_relative_to(workspace)
    assert image.read_bytes() == png
    assert result['trace_sha256'] == hashlib.sha256(trace_bytes).hexdigest()
    assert result['profile_event_id'] == metadata['profile_event_id'] == 'session-a:1'
    assert result['case_id'] == metadata['case_id'] == 'sample.case'
    assert result['candidate_sha256_prefix'] == metadata['candidate_sha256_prefix'] == 'a' * 16
    assert result['candidate_sha256'] == metadata['candidate_sha256'] == 'a' * 64
    assert result['trace_scope'] == metadata['trace_scope'] == 'trace-a'
    assert result['ui_build'] == metadata['ui_build'] == 'v59.1-1e9c61e98'
    assert result['screenshot_sha256'] == hashlib.sha256(png).hexdigest()
    assert result['viewport_dimensions'] == metadata['viewport_dimensions'] == {
        'width': 1920, 'height': 1080,
    }
    assert result['requested_window_ns'] == {'start_ns': 1_250_000_000, 'end_ns': 1_750_000_000}
    assert result['ui_window_request'] == {
        'start_ns': 1_250_000_000, 'end_ns': 1_750_000_000,
        'start_seconds': 1.25, 'end_seconds': 1.75,
    }
    assert result['ui_window_api_request'] == {
        'timeStart': 1.25, 'timeEnd': 1.75, 'viewPercentage': 1,
    }
    assert result['displayed_window'] == {
        'start_ns': 1_250_000_000, 'end_ns': 1_750_000_000,
    }
    assert result['displayed_window_status'] == 'read_back_from_perfetto_ui'
    assert result['highlight_sql_sha256'] == hashlib.sha256(
        b'SELECT ts, dur, name FROM slice LIMIT 1').hexdigest()
    assert result['highlight_row_count'] == 0
    assert result['highlight_truncated'] is False
    assert metadata['ui_window_request'] == result['ui_window_request']
    assert metadata['displayed_window'] == result['displayed_window']
    assert metadata['displayed_window_status'] == result['displayed_window_status']
    assert result['missing_tracks'] == []


def test_renderer_labels_focus_view_and_warns_when_default_viewport_may_clip_labels(
        tmp_path, monkeypatch):
    trace_path = tmp_path / 'trace.json'
    trace_path.write_bytes(b'{"traceEvents":[]}')
    service = TraceService(trace_path)
    module = renderer_module()
    monkeypatch.setattr(module.ui_runtime, 'capture_screenshot',
                        lambda *args, **kwargs: (b'png', {
                            'ui_build': 'test',
                            'displayed_window': {'start_ns': 1_250_000_000,
                                                 'end_ns': 1_750_000_000},
                            'displayed_window_status': 'read_back_from_perfetto_ui',
                        }))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()

    result = module.SwimlaneRenderer(service, workspace).call({
        'trace_scope': 'trace-a',
        'start_ns': 1_250_000_000,
        'end_ns': 1_750_000_000,
    }, profile())

    assert result['view_kind'] == 'focus'
    assert result['readability_hint'] == 'request 1920x1080 for denser labels'
    metadata = json.loads(Path(result['metadata_path']).read_text())
    assert metadata['view_kind'] == 'focus'
    assert metadata['readability_hint'] == result['readability_hint']


def test_renderer_labels_overview_without_focus_hint(tmp_path, monkeypatch):
    trace_path = tmp_path / 'trace.json'
    trace_path.write_bytes(b'{"traceEvents":[]}')
    service = TraceService(trace_path)
    module = renderer_module()
    monkeypatch.setattr(module.ui_runtime, 'capture_screenshot',
                        lambda *args, **kwargs: (b'png', {'ui_build': 'test'}))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()

    result = module.SwimlaneRenderer(service, workspace).call(
        {'trace_scope': 'trace-a'}, profile())

    assert result['view_kind'] == 'overview'
    assert result['readability_hint'] is None


@pytest.mark.parametrize('arguments', [
    {'viewport_width': 1279}, {'viewport_width': 1921},
    {'viewport_height': 719}, {'viewport_height': 1081},
    {'viewport_width': True}, {'viewport_height': 720.0},
])
def test_renderer_rejects_viewports_outside_the_pixel_bounds(arguments):
    with pytest.raises(ValueError, match='viewport must be between 1280x720 and 1920x1080'):
        renderer_module().SwimlaneRenderer._validate(arguments)


def test_renderer_returns_shared_scope_catalog_before_opening_a_multi_scope_profile(tmp_path):
    module = renderer_module()

    class Service:
        def catalog(self, selected_profile):
            return [{'scope_id': 'scope-a'}, {'scope_id': 'scope-b'}]

        def open(self, *args):
            error = importlib.import_module(
                'modes.basic_wiki-perfetto.trace_service').TraceScopeError(
                    'Profile contains multiple traces; choose an explicit trace_scope',
                    catalog=self.catalog(args[0]))
            raise error

    result = module.SwimlaneRenderer(Service(), tmp_path).call({}, profile())
    assert result['status'] == 'scope_required'
    assert result['scopes'] == [{'scope_id': 'scope-a'}, {'scope_id': 'scope-b'}]
    assert result['profile_event_id'] == 'session-a:1'


def test_renderer_returns_the_same_catalog_page_contract_for_a_cursor(tmp_path):
    module = renderer_module()
    page = {'scopes': [{'scope_id': 'scope-a'}], 'catalog_offset': 8,
            'catalog_page_size': 8, 'catalog_total': 10,
            'catalog_cursor': 'next', 'catalog_cursor_valid': True,
            'catalog_cursor_error': None}

    class Service:
        def catalog_page(self, selected_profile, cursor=None):
            assert cursor == 'cursor'
            return page

        def open(self, profile, scope_id=None, catalog_cursor=None):
            pytest.fail('cursor paging must not open a trace')
            raise importlib.import_module(
                'modes.basic_wiki-perfetto.trace_service').TraceScopeError(
                    'Profile contains multiple traces; choose an explicit trace_scope',
                    catalog=page['scopes'], catalog_page=page)

    result = module.SwimlaneRenderer(Service(), tmp_path).call(
        {'catalog_cursor': 'cursor'}, profile())
    assert {key: result[key] for key in page} == page


def test_png_dimensions_are_reported_only_for_png_content():
    module = renderer_module()
    header = (b'\x89PNG\r\n\x1a\n' + (13).to_bytes(4, 'big') + b'IHDR'
              + (640).to_bytes(4, 'big') + (480).to_bytes(4, 'big'))
    assert module._png_dimensions(header) == {'width': 640, 'height': 480}
    assert module._png_dimensions(b'not png') is None


def test_renderer_reports_exact_approximate_ambiguous_and_missing_tracks(tmp_path, monkeypatch):
    trace_path = tmp_path / 'trace.json'
    trace_path.write_bytes(b'{"traceEvents":[]}')

    class Service:
        def open(self, selected_profile, scope_id=None):
            return type('Trace', (), {'scope_id': 'scope', 'trace_path': trace_path,
                                      'trace_sha256': hashlib.sha256(trace_path.read_bytes()).hexdigest()})()

        def query(self, trace, sql, **limits):
            if 'MIN(s.ts)' in sql:
                return type('Result', (), {'rows': [['1', '10']]})()
            return type('Result', (), {'rows': [
                track_row('1', 'exact'), track_row('2', 'approximate lane'),
                track_row('3', 'ambiguous lane a', 2),
                track_row('4', 'ambiguous lane a', 2),
                track_row('5', 'ambiguous lane b'),
            ]})()

    module = renderer_module()
    monkeypatch.setattr(module.ui_runtime, 'capture_screenshot',
                        lambda *args, **kwargs: (b'png', {'ui_build': 'test'}))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    result = module.SwimlaneRenderer(Service(), workspace).call({
        'trace_scope': 'scope',
        'tracks': ['exact', 'approximate', 'ambiguous lane', 'missing'],
    }, profile())
    assert result['resolved_tracks'] == ['exact']
    assert result['approximate_tracks'] == {'approximate': 'approximate lane'}
    assert result['ambiguous_tracks'] == {
        'ambiguous lane': [
            {'name': 'ambiguous lane a', 'count': 2, 'track_ids': ['3', '4']},
            {'name': 'ambiguous lane b', 'count': 1, 'track_ids': ['5']},
        ]}
    assert result['missing_tracks'] == ['missing']


def test_renderer_marks_duplicate_exact_track_names_ambiguous(tmp_path, monkeypatch):
    trace_path = tmp_path / 'trace.json'
    trace_path.write_bytes(b'{"traceEvents":[]}')

    class Service:
        def open(self, selected_profile, scope_id=None):
            return type('Trace', (), {'scope_id': 'scope', 'trace_path': trace_path,
                                      'trace_sha256': hashlib.sha256(trace_path.read_bytes()).hexdigest()})()

        def query(self, trace, sql, **limits):
            if 'MIN(s.ts)' in sql:
                return type('Result', (), {'rows': [['1', '10']]})()
            return type('Result', (), {'rows': [
                track_row('8', 'same name', 2), track_row('9', 'same name', 2),
            ]})()

    module = renderer_module()
    monkeypatch.setattr(module.ui_runtime, 'capture_screenshot',
                        lambda *args, **kwargs: (b'png', {'ui_build': 'test'}))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    result = module.SwimlaneRenderer(Service(), workspace).call(
        {'trace_scope': 'scope', 'tracks': ['same name']}, profile())
    assert result['resolved_tracks'] == []
    assert result['ambiguous_tracks'] == {
        'same name': [{'name': 'same name', 'count': 2, 'track_ids': ['8', '9']}]
    }


def test_renderer_resolves_exact_name_by_id_despite_a_substring_neighbor(
        tmp_path, monkeypatch):
    trace_path = tmp_path / 'trace.json'
    trace_path.write_bytes(b'{"traceEvents":[]}')

    class Service:
        def open(self, selected_profile, scope_id=None):
            return type('Trace', (), {'scope_id': 'scope', 'trace_path': trace_path,
                                      'trace_sha256': hashlib.sha256(trace_path.read_bytes()).hexdigest()})()

        def query(self, trace, sql, **limits):
            if 'MIN(s.ts)' in sql:
                return type('Result', (), {'rows': [['1', '10']]})()
            return type('Result', (), {'rows': [
                track_row('1', 'exact lane'), track_row('2', 'exact lane worker'),
            ]})()

    module = renderer_module()
    capture_arguments = []

    def capture(*args, **kwargs):
        capture_arguments.append(kwargs)
        return b'png', {'ui_build': 'test', 'track_ui_mapping': {
            'status': 'available', 'requested_track_ids': ['1'], 'tracks': [{
                'track_id': '1', 'status': 'resolved', 'ui_tracks': [{
                    'ui_track_id': '17', 'name': 'exact lane', 'uri': '/slice_0',
                    'full_path': ['Process', 'exact lane'], 'sql_track_ids': ['1'],
                    'expanded': True, 'visible': True,
                }],
            }],
        }}

    monkeypatch.setattr(module.ui_runtime, 'capture_screenshot', capture)
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    result = module.SwimlaneRenderer(Service(), workspace).call(
        {'trace_scope': 'scope', 'tracks': ['exact lane']}, profile())

    assert result['resolved_tracks'] == ['exact lane']
    assert result['resolved_track_ids'] == {'exact lane': '1'}
    assert result['ambiguous_tracks'] == {}
    assert capture_arguments[0]['track_ids'] == ['1']


def test_renderer_returns_bounded_track_identity_inventory(tmp_path, monkeypatch):
    trace_path = tmp_path / 'trace.json'
    trace_path.write_bytes(b'{"traceEvents":[]}')

    class Service:
        def open(self, selected_profile, scope_id=None):
            return type('Trace', (), {'scope_id': 'scope', 'trace_path': trace_path,
                                      'trace_sha256': hashlib.sha256(trace_path.read_bytes()).hexdigest()})()

        def query(self, trace, sql, **limits):
            if 'MIN(s.ts)' in sql:
                return type('Result', (), {'rows': [['1', '10']]})()
            return type('Result', (), {
                'rows': [track_row(
                    '11', 'Scheduler View', source='thread.name', track_type='thread_execution',
                    parent_id='2', utid='4', tid='13', thread_name='AICPU Orchestrator',
                    upid='7', pid='2', process_name='Python')],
                'transport_truncated': False,
            })()

    module = renderer_module()
    monkeypatch.setattr(module.ui_runtime, 'capture_screenshot',
                        lambda *args, **kwargs: (b'png', {'ui_build': 'test'}))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    result = module.SwimlaneRenderer(Service(), workspace).call(
        {'trace_scope': 'scope', 'tracks': ['Scheduler View']}, profile())

    assert result['track_inventory'] == [{
        'track_id': '11',
        'name': 'Scheduler View',
        'name_source': 'thread.name',
        'type': 'thread_execution',
        'parent_track_id': '2',
        'same_name_count': 1,
        'thread': {'utid': '4', 'tid': '13', 'name': 'AICPU Orchestrator'},
        'process': {'upid': '7', 'pid': '2', 'name': 'Python'},
    }]
    assert result['resolved_track_ids'] == {'Scheduler View': '11'}
    assert result['track_inventory_status'] == 'complete'


def test_renderer_expands_an_exact_track_id_and_records_ui_mapping(tmp_path, monkeypatch):
    trace_path = tmp_path / 'trace.json'
    trace_path.write_bytes(b'{"traceEvents":[]}')

    class Service:
        def open(self, selected_profile, scope_id=None):
            return type('Trace', (), {'scope_id': 'scope', 'trace_path': trace_path,
                                      'trace_sha256': hashlib.sha256(trace_path.read_bytes()).hexdigest()})()

        def query(self, trace, sql, **limits):
            if 'MIN(s.ts)' in sql:
                return type('Result', (), {'rows': [['1', '10']]})()
            return type('Result', (), {'rows': [track_row('42', 'exact lane')]})()

    module = renderer_module()
    capture_arguments = []
    mapping = {'status': 'available', 'requested_track_ids': ['42'], 'tracks': [{
        'track_id': '42', 'status': 'resolved', 'ui_tracks': [{
            'ui_track_id': '17', 'name': 'exact lane', 'uri': '/slice_0',
            'full_path': ['Process', 'exact lane'], 'sql_track_ids': ['42'],
            'expanded': True, 'visible': True,
        }],
    }]}

    def capture(*args, **kwargs):
        capture_arguments.append(kwargs)
        return b'png', {'ui_build': 'test', 'track_ui_mapping': mapping}

    monkeypatch.setattr(module.ui_runtime, 'capture_screenshot', capture)
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    result = module.SwimlaneRenderer(Service(), workspace).call(
        {'trace_scope': 'scope', 'tracks': ['exact lane']}, profile())

    assert capture_arguments[0]['track_ids'] == ['42']
    assert 'tracks' not in capture_arguments[0]
    assert result['track_ui_mapping'] == mapping
    metadata = json.loads(Path(result['metadata_path']).read_text())
    assert metadata['track_ui_mapping'] == mapping


def test_renderer_track_id_disambiguates_duplicate_track_names(tmp_path, monkeypatch):
    trace_path = tmp_path / 'trace.json'
    trace_path.write_bytes(b'{"traceEvents":[]}')

    class Service:
        def open(self, selected_profile, scope_id=None):
            return type('Trace', (), {'scope_id': 'scope', 'trace_path': trace_path,
                                      'trace_sha256': hashlib.sha256(trace_path.read_bytes()).hexdigest()})()

        def query(self, trace, sql, **limits):
            if 'MIN(s.ts)' in sql:
                return type('Result', (), {'rows': [['1', '10']]})()
            return type('Result', (), {'rows': [
                track_row('8', 'same lane', 2), track_row('9', 'same lane', 2),
            ]})()

    module = renderer_module()
    capture_arguments = []
    mapping = {'status': 'available', 'requested_track_ids': ['9'], 'tracks': [{
        'track_id': '9', 'status': 'resolved', 'ui_tracks': [{
            'ui_track_id': '18', 'name': 'same lane', 'uri': '/slice_1',
            'full_path': ['Process 2', 'same lane'], 'sql_track_ids': ['9'],
            'expanded': True, 'visible': True,
        }],
    }]}

    def capture(*args, **kwargs):
        capture_arguments.append(kwargs)
        return b'png', {'ui_build': 'test', 'track_ui_mapping': mapping}

    monkeypatch.setattr(module.ui_runtime, 'capture_screenshot', capture)
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    result = module.SwimlaneRenderer(Service(), workspace).call(
        {'trace_scope': 'scope', 'track_ids': ['9']}, profile())

    assert capture_arguments[0]['track_ids'] == ['9']
    assert result['track_ui_mapping'] == mapping
    assert result['track_inventory'][0]['same_name_count'] == 2


def test_renderer_maps_track_ids_returned_by_highlight_sql(tmp_path, monkeypatch):
    trace_path = tmp_path / 'trace.json'
    trace_path.write_bytes(b'{"traceEvents":[]}')

    class Service:
        def open(self, selected_profile, scope_id=None):
            return type('Trace', (), {'scope_id': 'scope', 'trace_path': trace_path,
                                      'trace_sha256': hashlib.sha256(trace_path.read_bytes()).hexdigest()})()

        def query(self, trace, sql, **limits):
            if 'MIN(s.ts)' in sql:
                return type('Result', (), {'rows': [['1', '10']]})()
            return type('Result', (), {'rows': [track_row('42', 'selected lane')]})()

    class QueryDispatcher:
        def call(self, arguments, selected_profile):
            return {'profile_event_id': 'session-a:1', 'trace_scope': 'scope',
                    'trace_sha256': hashlib.sha256(trace_path.read_bytes()).hexdigest(),
                    'columns': ['ts', 'dur', 'name', 'track_id'],
                    'rows': [['2', '3', 'event', '42'], ['5', '1', 'event2', '42']],
                    'row_count': 2, 'truncated': False, 'query_sha256': 'd' * 64}

    mapping = {'status': 'available', 'requested_track_ids': ['42'], 'tracks': [{
        'track_id': '42', 'status': 'resolved', 'ui_tracks': [{
            'ui_track_id': '19', 'name': 'selected lane', 'uri': '/slice_0',
            'full_path': ['Process', 'selected lane'], 'sql_track_ids': ['42'],
            'expanded': True, 'visible': True,
        }],
    }]}
    module = renderer_module()
    capture_arguments = []

    def capture(*args, **kwargs):
        capture_arguments.append(kwargs)
        return b'png', {'ui_build': 'test', 'track_ui_mapping': mapping}

    monkeypatch.setattr(module.ui_runtime, 'capture_screenshot', capture)
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    sql = 'SELECT ts, dur, name, track_id FROM slice ORDER BY ts LIMIT 2'
    result = module.SwimlaneRenderer(Service(), workspace, QueryDispatcher()).call(
        {'trace_scope': 'scope', 'highlight_sql': sql}, profile())

    assert capture_arguments[0]['track_ids'] == ['42']
    assert result['highlight_track_ids'] == ['42']
    assert result['track_ui_mapping'] == mapping
    metadata = json.loads(Path(result['metadata_path']).read_text())
    assert metadata['highlight_track_ids'] == ['42']
    assert metadata['track_ui_mapping'] == mapping


def test_ui_mapping_resolves_track_id_outside_a_truncated_inventory(tmp_path, monkeypatch):
    trace_path = tmp_path / 'trace.json'
    trace_path.write_bytes(b'{"traceEvents":[]}')

    class Service:
        def open(self, selected_profile, scope_id=None):
            return type('Trace', (), {'scope_id': 'scope', 'trace_path': trace_path,
                                      'trace_sha256': hashlib.sha256(trace_path.read_bytes()).hexdigest()})()

        def query(self, trace, sql, **limits):
            if 'MIN(s.ts)' in sql:
                return type('Result', (), {'rows': [['1', '10']]})()
            return type('Result', (), {
                'rows': [track_row(index, f'lane {index}') for index in range(1001)],
                'transport_truncated': False,
            })()

    mapping = {'status': 'available', 'requested_track_ids': ['1000'], 'tracks': [{
        'track_id': '1000', 'status': 'resolved', 'ui_tracks': [{
            'ui_track_id': '18', 'name': 'lane 1000', 'uri': '/slice_1000',
            'full_path': ['Process', 'lane 1000'], 'sql_track_ids': ['1000'],
            'expanded': True, 'visible': True,
        }],
    }]}
    module = renderer_module()
    monkeypatch.setattr(module.ui_runtime, 'capture_screenshot',
                        lambda *args, **kwargs: (b'png', {'ui_build': 'test',
                                                          'track_ui_mapping': mapping}))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    result = module.SwimlaneRenderer(Service(), workspace).call(
        {'trace_scope': 'scope', 'track_ids': ['1000']}, profile())

    assert result['track_inventory_truncated'] is True
    assert result['unverified_track_ids'] == []
    assert result['missing_track_ids'] == []
    assert result['track_ui_mapping'] == mapping


def test_truncated_track_inventory_does_not_claim_unseen_track_is_missing(tmp_path, monkeypatch):
    trace_path = tmp_path / 'trace.json'
    trace_path.write_bytes(b'{"traceEvents":[]}')

    class Service:
        def open(self, selected_profile, scope_id=None):
            return type('Trace', (), {'scope_id': 'scope', 'trace_path': trace_path,
                                      'trace_sha256': hashlib.sha256(trace_path.read_bytes()).hexdigest()})()

        def query(self, trace, sql, **limits):
            if 'MIN(s.ts)' in sql:
                return type('Result', (), {'rows': [['1', '10']]})()
            return type('Result', (), {
                'rows': ([track_row(index, f'lane {index}') for index in range(999)]
                         + [track_row('dup-visible', 'duplicate lane', 2),
                            track_row('dup-truncated', 'duplicate lane', 2)]),
                'transport_truncated': False,
            })()

    module = renderer_module()
    monkeypatch.setattr(module.ui_runtime, 'capture_screenshot',
                        lambda *args, **kwargs: (b'png', {'ui_build': 'test'}))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    result = module.SwimlaneRenderer(Service(), workspace).call(
        {'trace_scope': 'scope', 'tracks': [
            'lane 0', 'not in first 1000', 'duplicate lane']}, profile())

    assert result['track_inventory_truncated'] is True
    assert result['track_inventory_status'] == 'truncated'
    assert result['resolved_tracks'] == ['lane 0']
    assert result['resolved_track_ids'] == {'lane 0': '0'}
    assert result['missing_tracks'] == []
    assert result['unverified_tracks'] == ['not in first 1000']
    assert result['ambiguous_tracks'] == {
        'duplicate lane': [{'name': 'duplicate lane', 'count': 2,
                            'track_ids': ['dup-visible']}],
    }


@pytest.mark.parametrize('arguments', [
    {'start_ns': 10}, {'end_ns': 20}, {'start_ns': 20, 'end_ns': 10},
    {'start_ns': True, 'end_ns': 20},
])
def test_invalid_time_window_is_rejected_before_opening_trace(tmp_path, arguments):
    trace_path = tmp_path / 'trace.json'
    trace_path.write_bytes(b'{"traceEvents":[]}')

    class Service:
        def open(self, *args):
            raise AssertionError('invalid input must fail before selecting a trace')

    with pytest.raises(ValueError, match='start_ns|end_ns|time window'):
        renderer_module().SwimlaneRenderer(Service(), tmp_path).call(arguments, profile())


def test_nonzero_trace_origin_clips_ui_request_and_reports_missing_tracks(tmp_path, monkeypatch):
    trace_path = tmp_path / 'trace.json'
    trace_path.write_bytes(b'{"traceEvents":[]}')
    service = TraceService(trace_path)
    capture_calls = []
    module = renderer_module()

    def capture(path, **arguments):
        capture_calls.append(arguments)
        return b'png', {'ui_build': 'v59.1-1e9c61e98',
                         'ui_window_request': {'start_ns': 1_000_000_000,
                                               'end_ns': 1_750_000_000,
                                               'start_seconds': 1.0,
                                               'end_seconds': 1.75},
                         'ui_window_api_request': {'timeStart': 1.0, 'timeEnd': 1.75,
                                                   'viewPercentage': 1},
                         'displayed_window': {'start_ns': 1_000_000_000,
                                              'end_ns': 1_750_000_000},
                         'displayed_window_status': 'read_back_from_perfetto_ui'}

    monkeypatch.setattr(module.ui_runtime, 'capture_screenshot', capture)
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    result = module.SwimlaneRenderer(service, workspace).call({
        'start_ns': 500_000_000, 'end_ns': 1_750_000_000,
        'trace_scope': 'trace-a', 'tracks': ['synthetic lane', 'unavailable lane'],
    }, profile())

    assert capture_calls[0]['start_ns'] == 1_000_000_000
    assert capture_calls[0]['end_ns'] == 1_750_000_000
    assert result['requested_window_ns'] == {
        'start_ns': 500_000_000, 'end_ns': 1_750_000_000,
    }
    assert result['ui_window_request'] == {
        'start_ns': 1_000_000_000, 'end_ns': 1_750_000_000,
        'start_seconds': 1.0, 'end_seconds': 1.75,
    }
    assert result['ui_window_api_request'] == {
        'timeStart': 1.0, 'timeEnd': 1.75, 'viewPercentage': 1,
    }
    assert result['displayed_window'] == {
        'start_ns': 1_000_000_000, 'end_ns': 1_750_000_000,
    }
    assert result['displayed_window_status'] == 'read_back_from_perfetto_ui'
    assert result['missing_tracks'] == ['unavailable lane']


def test_window_outside_trace_fails_before_browser_capture(tmp_path, monkeypatch):
    trace_path = tmp_path / 'trace.json'
    trace_path.write_bytes(b'{"traceEvents":[]}')
    module = renderer_module()
    monkeypatch.setattr(module.ui_runtime, 'capture_screenshot',
                        lambda *args, **kwargs: pytest.fail('must reject non-overlapping time range'))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()

    with pytest.raises(ValueError, match='does not overlap'):
        module.SwimlaneRenderer(TraceService(trace_path), workspace).call({
            'start_ns': 2_000_000_001, 'end_ns': 3_000_000_000,
            'trace_scope': 'trace-a',
        }, profile())


def test_each_scope_uses_its_own_trace_origin_and_content_hash(tmp_path, monkeypatch):
    first_path, second_path = tmp_path / 'first.json', tmp_path / 'second.json'
    first_path.write_bytes(b'{"traceEvents":[{"scope":"first"}]}')
    second_path.write_bytes(b'{"traceEvents":[{"scope":"second"}]}')

    class ScopedService:
        traces = {
            'trace-a': type('Trace', (), {'scope_id': 'trace-a', 'trace_path': first_path})(),
            'trace-b': type('Trace', (), {'scope_id': 'trace-b', 'trace_path': second_path})(),
        }

        def open(self, selected_profile, scope_id=None):
            return self.traces[scope_id]

        def query(self, trace, sql, **limits):
            if 'MIN(s.ts)' in sql:
                origin = 1_000_000_000 if trace.scope_id == 'trace-a' else 5_000_000_000
                return type('Result', (), {'rows': [[str(origin), str(origin + 1_000_000_000)]]})()
            return type('Result', (), {'rows': [track_row('1', 'synthetic lane')]})()

    calls = []
    module = renderer_module()
    monkeypatch.setattr(module.ui_runtime, 'capture_screenshot',
                        lambda path, **arguments: (calls.append((path, arguments)) or b'png',
                                                   {'ui_build': 'v59.1-1e9c61e98'}))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    renderer = module.SwimlaneRenderer(ScopedService(), workspace)
    results = [renderer.call({'trace_scope': scope}, profile())
               for scope in ('trace-a', 'trace-b')]

    assert [result['trace_scope'] for result in results] == ['trace-a', 'trace-b']
    assert [call[1]['start_ns'] for call in calls] == [1_000_000_000, 5_000_000_000]
    assert [result['trace_sha256'] for result in results] == [
        hashlib.sha256(first_path.read_bytes()).hexdigest(),
        hashlib.sha256(second_path.read_bytes()).hexdigest(),
    ]


def test_debug_track_requires_the_documented_slice_columns(tmp_path, monkeypatch):
    trace_path = tmp_path / 'trace.json'
    trace_path.write_bytes(b'{"traceEvents":[]}')
    module = renderer_module()
    monkeypatch.setattr(module.ui_runtime, 'capture_screenshot',
                        lambda *args, **kwargs: pytest.fail('invalid SQL must not reach the UI'))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()

    class BadTraceService(TraceService):
        def query(self, trace, sql, **limits):
            if 'SELECT * FROM (' in sql:
                return type('Result', (), {'columns': ['ts'], 'rows': [],
                                           'transport_truncated': False})()
            return super().query(trace, sql, **limits)

    query_dispatcher = importlib.import_module(
        'modes.basic_wiki-perfetto.perfetto_query').PerfettoQueryDispatcher(
            BadTraceService(trace_path))

    with pytest.raises(ValueError, match='ts, dur, and name'):
        module.SwimlaneRenderer(query_dispatcher.trace_service, workspace,
                                query_dispatcher).call({
            'trace_scope': 'trace-a', 'highlight_sql': 'SELECT ts FROM slice LIMIT 10',
        }, profile())


@pytest.mark.parametrize('sql', [
    'SELECT ts, dur, name FROM slice',
    'SELECT ts, dur, name FROM slice LIMIT 1001',
    'DROP TABLE slice',
])
def test_debug_track_requires_a_bounded_read_only_select(tmp_path, monkeypatch, sql):
    trace_path = tmp_path / 'trace.json'
    trace_path.write_bytes(b'{"traceEvents":[]}')
    module = renderer_module()
    monkeypatch.setattr(module.ui_runtime, 'capture_screenshot',
                        lambda *args, **kwargs: pytest.fail('unsafe SQL must not reach the UI'))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    service = TraceService(trace_path)
    query = importlib.import_module(
        'modes.basic_wiki-perfetto.perfetto_query').PerfettoQueryDispatcher(service)

    with pytest.raises((ValueError, importlib.import_module(
            'modes.basic_wiki-perfetto.perfetto_query').SQLValidationError)):
        module.SwimlaneRenderer(service, workspace, query).call({
            'trace_scope': 'trace-a', 'highlight_sql': sql,
        }, profile())


def test_renderer_rejects_a_trace_hash_that_differs_from_the_query_session(tmp_path, monkeypatch):
    trace_path = tmp_path / 'trace.json'
    trace_path.write_bytes(b'{"traceEvents":[]}')
    service = TraceService(trace_path)
    service.trace.trace_sha256 = 'f' * 64
    module = renderer_module()
    monkeypatch.setattr(module.ui_runtime, 'capture_screenshot',
                        lambda *args, **kwargs: pytest.fail('mismatched traces must not render'))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()

    with pytest.raises(RuntimeError, match='hash does not match'):
        module.SwimlaneRenderer(service, workspace).call({'trace_scope': 'trace-a'}, profile())
