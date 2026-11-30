import importlib
import json
import socket
import threading
import time
from pathlib import Path
import sys

import pytest

MODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODE.parents[1] / 'evaluator'))


def tools_module():
    return importlib.import_module('modes.basic_wiki-perfetto.tools')


def exchange(path, request):
    with socket.socket(socket.AF_UNIX) as client:
        client.connect(str(path))
        client.sendall(json.dumps(request).encode() + b'\n')
        return json.loads(client.makefile('rb').readline())


def records(root):
    return [json.loads(path.read_text()) for path in sorted(Path(root).glob('*/result.json'))]


def test_manifest_has_exactly_two_read_only_tools():
    manifest = json.loads((MODE / 'perfetto_manifest.json').read_text())
    pi_specs = json.loads((MODE / 'perfetto_specs.json').read_text())
    render_parameters = manifest['specifications'][0]['parameters']['properties']
    assert manifest['specifications']
    assert [spec['name'] for spec in manifest['specifications']] == [
        'render_swimlane', 'perfetto_query']
    assert pi_specs == manifest['specifications']
    for specification in manifest['specifications']:
        cursor = specification['parameters']['properties']['catalog_cursor']
        assert cursor['type'] == 'string'
        assert cursor['minLength'] == 1
        assert cursor['maxLength'] == 1024
        assert 'next page' in cursor['description']
        assert 'catalog_offset' in specification['description']
    assert '128 files and 64 MiB' in manifest['specifications'][0]['description']
    assert 'observed_window_warnings' in manifest['specifications'][1]['description']
    assert render_parameters['track_ids']['maxItems'] == 32
    assert render_parameters['track_ids']['items']['pattern'] == '^[0-9]{1,19}$'
    assert 'UI track mapping' in manifest['specifications'][0]['description']
    assert render_parameters['viewport_width']['default'] == 1280
    assert render_parameters['viewport_width']['maximum'] == 1920
    assert render_parameters['viewport_height']['default'] == 720
    assert render_parameters['viewport_height']['maximum'] == 1080
    for name in ('start_ns', 'end_ns'):
        assert 'minimum' not in render_parameters[name]
        assert 'maximum' not in render_parameters[name]
    assert manifest['routing'] == {
        'render_swimlane': 'render_swimlane',
        'perfetto_query': 'perfetto_query',
    }
    assert 'pto_analyzer' not in json.dumps(manifest).lower()


def test_legacy_inspect_slice_name_is_rejected_as_unknown(tmp_path):
    adapter = tools_module().PerfettoToolAdapter(tmp_path)
    with pytest.raises(KeyError, match='unknown Perfetto tool: inspect_slice'):
        adapter.call('inspect_slice', {'slice_id': 1})


def test_broker_round_trip_and_durable_terminal_records(tmp_path):
    module = tools_module()
    class Adapter:
        def specifications(self):
            return json.loads((MODE / 'perfetto_manifest.json').read_text())['specifications']

        def call(self, name, arguments):
            if name == 'bad':
                raise ValueError('unsupported tool')
            return {'profile': {'event_id': 'fixture:1'}, 'name': name, 'arguments': arguments}

    socket_path = tmp_path / 'agent.sock'
    log = tmp_path / 'method/perfetto_calls'
    server = module.ToolServer(Adapter(), socket_path, log)
    try:
        registration = exchange(socket_path, {'action': 'registered',
                                              'names': ['render_swimlane', 'perfetto_query'],
                                              'active_names': ['render_swimlane', 'perfetto_query']})
        assert not registration['isError']
        saved_registration = json.loads((tmp_path / 'method/perfetto_registration.json').read_text())
        assert saved_registration['complete'] is True
        success = exchange(socket_path, {'action': 'call', 'tool_call_id': 'ok',
                                         'name': 'perfetto_query', 'arguments': {'sql': 'select 1'}})
        assert not success['isError']
        assert success['details']['profile']['event_id'] == 'fixture:1'
        duplicate = exchange(socket_path, {'action': 'call', 'tool_call_id': 'ok',
                                           'name': 'perfetto_query', 'arguments': {}})
        assert duplicate['isError'] and 'DuplicateCallError' in duplicate['content'][0]['text']
        invalid = exchange(socket_path, {'action': 'call', 'tool_call_id': 'bad',
                                         'name': 'bad', 'arguments': {}})
        assert invalid['isError'] and 'ValueError' in invalid['content'][0]['text']
        rows = records(log)
        ok_rows = [row for row in rows if row['tool_call_id'] == 'ok']
        assert {row['status'] for row in ok_rows} == {'success', 'error'}
        assert next(row for row in ok_rows if row['status'] == 'success')['profile'] == {'event_id': 'fixture:1'}
        assert next(row for row in rows if row['tool_call_id'] == 'bad')['status'] == 'error'
    finally:
        server.close()
    assert not socket_path.exists()


def test_perfetto_adapter_renders_png_into_the_session_workspace(tmp_path):
    module = tools_module()
    root = (Path(__file__).resolve().parents[3]
            / 'runs/stage5_profile_fill/stage5_profile_fill/deepseek_v4.sparse_attn_flash/20261114T191810Z_011b69486b5f')
    if not root.is_dir():
        pytest.skip('the verified archived Profile is unavailable')
    workspace = tmp_path / 'workspace'
    workspace.mkdir(parents=True)
    class Service:
        def close(self):
            pass
    adapter = module.PerfettoToolAdapter(root, workspace=workspace, trace_service=Service())
    output = {'image_path': str(workspace / '.mode_resources/perfetto_rendered/test.png')}

    class Renderer:
        def call(self, arguments, archive):
            assert archive.identity['event_id'].endswith(':1')
            assert arguments == {}
            return output

    adapter.renderer = Renderer()
    result = adapter.call('render_swimlane', {'profile': '20261114T191810Z_011b69486b5f:1'})
    assert result['image_path'] == output['image_path']
    assert result['profile']['event_id'].endswith(':1')
    adapter.close()


def test_cancellation_disconnect_and_shutdown_are_terminal(tmp_path):
    module = tools_module()
    started, release = threading.Event(), threading.Event()

    class Slow:
        def specifications(self):
            return json.loads((MODE / 'perfetto_manifest.json').read_text())['specifications']

        def call(self, name, arguments):
            started.set()
            assert release.wait(5)
            return {'profile': {'event_id': 'slow:1'}, 'name': name}

    socket_path = tmp_path / 'agent.sock'
    log = tmp_path / 'method/perfetto_calls'
    server = module.ToolServer(Slow(), socket_path, log)
    try:
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(str(socket_path))
            client.sendall(json.dumps({'action': 'call', 'tool_call_id': 'cancelled',
                                       'name': 'perfetto_query', 'arguments': {}}).encode() + b'\n')
            assert started.wait(3)
            cancel = exchange(socket_path, {'action': 'cancel', 'tool_call_id': 'cancelled'})
            assert not cancel['isError']
            release.set()
            client.makefile('rb').readline()
        rows = {row['tool_call_id']: row for row in records(log)}
        assert rows['cancelled']['status'] == 'cancelled'

        started.clear(); release.clear()
        client = socket.socket(socket.AF_UNIX)
        client.connect(str(socket_path))
        client.sendall(json.dumps({'action': 'call', 'tool_call_id': 'disconnected',
                                   'name': 'perfetto_query', 'arguments': {}}).encode() + b'\n')
        assert started.wait(3)
        client.close(); release.set()
        deadline = time.monotonic() + 3
        while len(records(log)) < 2 and time.monotonic() < deadline:
            time.sleep(.01)
        assert next(row for row in records(log) if row['tool_call_id'] == 'disconnected')['status'] == 'interrupted'

        started.clear(); release.clear()
        client = socket.socket(socket.AF_UNIX)
        client.connect(str(socket_path))
        client.sendall(json.dumps({'action': 'call', 'tool_call_id': 'closing',
                                   'name': 'perfetto_query', 'arguments': {}}).encode() + b'\n')
        assert started.wait(3)
        closer = threading.Thread(target=server.close)
        closer.start(); release.set(); closer.join(3); client.close()
        assert not closer.is_alive()
        assert next(row for row in records(log) if row['tool_call_id'] == 'closing')['status'] == 'interrupted'
    finally:
        release.set()
        server.close()
    assert not socket_path.exists()


def test_interrupted_requests_are_finalized(tmp_path):
    module = tools_module()
    log = tmp_path / 'method/perfetto_calls/pending'
    log.mkdir(parents=True)
    (log / 'request.json').write_text(json.dumps({'tool_call_id': 'lost', 'name': 'perfetto_query'}))
    module.interrupt_unfinished(tmp_path / 'method/perfetto_calls')
    result = json.loads((log / 'result.json').read_text())
    assert result['status'] == 'interrupted'
