"""End-to-end smoke tests for the pinned, offline Perfetto UI runtime."""
import hashlib
import importlib
import json
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'evaluator'))


@pytest.mark.parametrize(('copied_window', 'expected'), [
    ('ts >= 100 and ts < 200', {'start_ns': 100, 'end_ns': 200}),
    ('', None),
    ('ts >= 200 and ts < 100', None),
    ('ts >= 0 and ts < 9223372036854775808', None),
])
def test_parses_only_ordered_signed_64_bit_ui_window_readbacks(copied_window, expected):
    runtime = importlib.import_module('modes.basic_wiki-perfetto.ui_runtime')

    assert runtime._parse_displayed_window(copied_window) == expected


def synthetic_trace(tmp_path):
    trace = {
        'traceEvents': [
            {'ph': 'M', 'pid': 1, 'name': 'process_name',
             'args': {'name': 'Synthetic Process'}},
            {'ph': 'M', 'pid': 1, 'tid': 11, 'name': 'thread_name',
             'args': {'name': 'synthetic lane'}},
            {'ph': 'M', 'pid': 2, 'tid': 21, 'name': 'process_name',
             'args': {'name': 'synthetic range'}},
            {'ph': 'M', 'pid': 2, 'tid': 21, 'name': 'thread_name',
             'args': {'name': 'synthetic range'}},
            {'ph': 'X', 'pid': 2, 'tid': 21, 'name': 'FixtureRange',
             'cat': 'test', 'ts': 2_000_000, 'dur': 2_000_000},
            {'ph': 'X', 'pid': 1, 'tid': 11, 'name': 'SyntheticEvent',
             'cat': 'test', 'ts': 3_000_000, 'dur': 250_000,
             'args': {'taskId': 7}},
        ],
    }
    path = tmp_path / 'synthetic_trace.json'
    path.write_text(json.dumps(trace))
    return path, path.read_bytes()


def test_official_perfetto_ui_loads_a_synthetic_trace_and_captures_offline(tmp_path):
    runtime = importlib.import_module('modes.basic_wiki-perfetto.ui_runtime')
    if not runtime.runtime_available():
        pytest.skip('the pinned local Perfetto UI and Playwright runtime are not provisioned')

    trace_path, trace_bytes = synthetic_trace(tmp_path)
    png, result = runtime.capture_screenshot(
        trace_path,
        start_ns=2_500_000_000,
        end_ns=3_500_000_000,
        tracks=['synthetic lane', 'missing synthetic lane'],
        highlight_sql="SELECT ts, dur, name FROM slice WHERE name = 'SyntheticEvent'",
    )

    assert png[:8] == b'\x89PNG\r\n\x1a\n'
    assert struct.unpack('!II', png[16:24]) == (1280, 720)
    assert len(png) > 10_000
    assert result['trace_loaded'] is True
    assert result['ui_build'] == 'v59.1-1e9c61e98'
    assert result['ui_archive_sha256'] == 'df4433f5d8d98d2c490249870944c819ff85206f61e55e5983bbcc2338c83904'
    assert result['browser_version'] == '159.0.8154.6'
    assert result['playwright_version'] == '1.65.1'
    assert result['node_version'] == 'v22.23.1'
    assert result['trace_sha256'] == hashlib.sha256(trace_bytes).hexdigest()
    assert result['ui_window_request'] == {
        'start_ns': 2_500_000_000,
        'end_ns': 3_500_000_000,
        'start_seconds': 2.5,
        'end_seconds': 3.5,
    }
    assert result['ui_window_api_request'] == {
        'timeStart': 2.5, 'timeEnd': 3.5, 'viewPercentage': 1,
    }
    assert result['displayed_window'] == {
        'start_ns': 2_500_000_000,
        'end_ns': 3_500_000_000,
    }
    assert result['displayed_window_status'] == 'read_back_from_perfetto_ui'
    assert result['selected_tracks'] == ['synthetic lane', 'missing synthetic lane']
    assert result['network_isolated'] is True
    assert result['external_network_probe'] == 'ENETUNREACH'
    assert result['blocked_external_requests'] >= 1
    assert result['browser_closed'] is True
    assert result['local_server_closed'] is True


def test_official_ui_expands_and_maps_sql_track_ids(tmp_path):
    runtime = importlib.import_module('modes.basic_wiki-perfetto.ui_runtime')
    if not runtime.runtime_available():
        pytest.skip('the pinned local Perfetto UI and Playwright runtime are not provisioned')

    trace_path, _ = synthetic_trace(tmp_path)
    _, result = runtime.capture_screenshot(trace_path, track_ids=['0', '1'])

    mapping = result['track_ui_mapping']
    assert mapping['status'] == 'available'
    assert mapping['requested_track_ids'] == ['0', '1']
    assert [item['track_id'] for item in mapping['tracks']] == ['0', '1']
    assert all(item['status'] == 'resolved' and len(item['ui_tracks']) == 1
               for item in mapping['tracks'])
    ui_tracks = [item['ui_tracks'][0] for item in mapping['tracks']]
    assert all(track['ui_track_id'] and track['uri']
               and track['full_path'][-1] == track['name']
               and track['sql_track_ids'] == [track_id]
               and track['expanded'] is True and track['visible'] is True
               for track_id, track in zip(['0', '1'], ui_tracks))
    assert ui_tracks[0]['uri'] != ui_tracks[1]['uri']


@pytest.mark.parametrize('track_ids', [
    [1], ['-1'], ['not-an-id'], ['9223372036854775808'], [str(value) for value in range(33)],
])
def test_official_ui_rejects_invalid_track_ids_before_startup(tmp_path, track_ids):
    runtime = importlib.import_module('modes.basic_wiki-perfetto.ui_runtime')
    trace_path, _ = synthetic_trace(tmp_path)

    with pytest.raises(ValueError, match='track_ids must contain at most 32'):
        runtime.capture_screenshot(trace_path, track_ids=track_ids)


def test_official_ui_reports_the_clamped_displayed_window(tmp_path):
    runtime = importlib.import_module('modes.basic_wiki-perfetto.ui_runtime')
    if not runtime.runtime_available():
        pytest.skip('the pinned local Perfetto UI and Playwright runtime are not provisioned')

    trace_path, _ = synthetic_trace(tmp_path)
    _, result = runtime.capture_screenshot(
        trace_path, start_ns=1_000_000_000, end_ns=5_000_000_000)

    assert result['displayed_window'] == {
        'start_ns': 1_980_000_000,
        'end_ns': 4_020_000_000,
    }
    assert result['displayed_window_status'] == 'read_back_from_perfetto_ui'


def test_official_ui_renders_an_optional_larger_viewport(tmp_path):
    runtime = importlib.import_module('modes.basic_wiki-perfetto.ui_runtime')
    if not runtime.runtime_available():
        pytest.skip('the pinned local Perfetto UI and Playwright runtime are not provisioned')

    trace_path, _ = synthetic_trace(tmp_path)
    png, _ = runtime.capture_screenshot(
        trace_path, viewport_width=1920, viewport_height=1080)

    assert struct.unpack('!II', png[16:24]) == (1920, 1080)


@pytest.mark.parametrize(('width', 'height'), [(1279, 720), (1280, 719), (1921, 1080),
                                               (1280, 1081), (True, 720)])
def test_official_ui_rejects_out_of_range_viewports_before_startup(tmp_path, width, height):
    runtime = importlib.import_module('modes.basic_wiki-perfetto.ui_runtime')
    trace_path, _ = synthetic_trace(tmp_path)

    with pytest.raises(ValueError, match='viewport must be between 1280x720 and 1920x1080'):
        runtime.capture_screenshot(trace_path, viewport_width=width, viewport_height=height)


def test_renderer_publishes_a_real_official_ui_screenshot_and_sidecar(tmp_path):
    runtime = importlib.import_module('modes.basic_wiki-perfetto.ui_runtime')
    if not runtime.runtime_available():
        pytest.skip('the pinned local Perfetto UI and Playwright runtime are not provisioned')
    renderer_module = importlib.import_module('modes.basic_wiki-perfetto.renderer')
    trace_path, trace_bytes = synthetic_trace(tmp_path)

    class TraceService:
        trace = type('Trace', (), {'scope_id': 'synthetic-scope', 'trace_path': trace_path})()

        def open(self, profile, scope_id=None):
            return self.trace

        def query(self, trace, sql, **limits):
            if 'MIN(s.ts)' in sql:
                return type('Result', (), {'columns': ['trace_start_ns', 'trace_end_ns'],
                                           'rows': [['2000000000', '4000000000']]})()
            assert 'AS track_name' in sql
            return type('Result', (), {
                'columns': ['track_id', 'track_name', 'name_source', 'type',
                            'parent_track_id', 'utid', 'tid', 'thread_name', 'upid',
                            'pid', 'process_name', 'same_name_count'],
                'rows': [['1', 'synthetic lane', 'thread.name', 'thread_execution',
                          None, '1', '11', 'synthetic lane', '1', '1',
                          'Synthetic Process', '1']],
            })()

    selected = type('Profile', (), {'identity': {
        'event_id': 'synthetic-session:1', 'case_id': 'synthetic.case',
        'candidate_sha256': 'a' * 64,
    }})()
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    result = renderer_module.SwimlaneRenderer(TraceService(), workspace).call({}, selected)

    image_path = Path(result['image_path'])
    metadata = json.loads(Path(result['metadata_path']).read_text())
    image = image_path.read_bytes()
    assert image.startswith(b'\x89PNG\r\n\x1a\n')
    assert struct.unpack('!II', image[16:24]) == (1280, 720)
    assert image_path.is_relative_to(workspace)
    assert result['trace_sha256'] == hashlib.sha256(trace_bytes).hexdigest()
    assert result['screenshot_sha256'] == hashlib.sha256(image).hexdigest()
    assert metadata['profile_event_id'] == 'synthetic-session:1'
    assert metadata['trace_scope'] == 'synthetic-scope'
    assert metadata['trace_sha256'] == result['trace_sha256']
    assert metadata['ui_build'] == 'v59.1-1e9c61e98'
    assert result['ui_window_request'] == {
        'start_ns': 2_000_000_000, 'end_ns': 4_000_000_000,
        'start_seconds': 2.0, 'end_seconds': 4.0,
    }
    assert result['ui_window_api_request'] == {
        'timeStart': 2.0, 'timeEnd': 4.0, 'viewPercentage': 1,
    }
    assert result['displayed_window'] == {
        'start_ns': 2_000_000_000,
        'end_ns': 4_000_000_000,
    }
    assert result['displayed_window_status'] == 'read_back_from_perfetto_ui'
    assert metadata['ui_window_request'] == result['ui_window_request']
    assert metadata['ui_window_api_request'] == result['ui_window_api_request']
