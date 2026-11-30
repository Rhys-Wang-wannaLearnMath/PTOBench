import importlib
import json
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

MODE = Path(__file__).resolve().parents[1]
if str(MODE.parents[1] / 'evaluator') not in sys.path:
    sys.path.insert(0, str(MODE.parents[1] / 'evaluator'))


def tools_module():
    return importlib.import_module('modes.basic_perfetto.tools')


def exchange(path, request):
    with socket.socket(socket.AF_UNIX) as client:
        client.connect(str(path))
        client.sendall(json.dumps(request).encode() + b'\n')
        return json.loads(client.makefile('rb').readline())


def records(root):
    return [json.loads(path.read_text()) for path in sorted(Path(root).glob('*/result.json'))]


def test_adapter_binds_local_basic_perfetto_modules(tmp_path):
    module = tools_module()
    adapter = module.PerfettoToolAdapter(tmp_path)
    try:
        assert Path(adapter.profile_module.__file__).resolve().parent == MODE.resolve()
        assert Path(type(adapter.trace_service).__module__.replace('.', '/') + '.py').parts[:2] == ('modes', 'basic_perfetto')
        assert type(adapter.query_dispatcher).__module__ == 'modes.basic_perfetto.perfetto_query'
        assert type(adapter.renderer).__module__ == 'modes.basic_perfetto.renderer'
        renderer_mod = importlib.import_module('modes.basic_perfetto.renderer')
        assert renderer_mod.ui_runtime.__name__ == 'modes.basic_perfetto.ui_runtime'
        assert renderer_mod.catalog_contract.__name__ == 'modes.basic_perfetto.trace_service'
        assert renderer_mod.parse_statement.__module__ == 'modes.basic_perfetto.perfetto_query'
        ui_mod = importlib.import_module('modes.basic_perfetto.ui_runtime')
        assert ui_mod.parse_statement.__module__ == 'modes.basic_perfetto.perfetto_query'
    finally:
        adapter.close()


def test_manifest_has_exactly_two_read_only_tools():
    manifest = json.loads((MODE / 'perfetto_manifest.json').read_text())
    pi_specs = json.loads((MODE / 'perfetto_specs.json').read_text())
    assert [spec['name'] for spec in manifest['specifications']] == [
        'render_swimlane', 'perfetto_query']
    assert pi_specs == manifest['specifications']
    assert manifest['routing'] == {
        'render_swimlane': 'render_swimlane',
        'perfetto_query': 'perfetto_query',
    }
    assert 'pto_analyzer' not in json.dumps(manifest).lower()


def test_no_pto_analyzer_or_wiki_references_in_mode_files():
    forbidden = ('pto_analyzer', 'freeze_wiki', 'verify_wiki', 'pto_wiki', 'basic_wiki-perfetto')
    for path in MODE.rglob('*'):
        if not path.is_file() or '__pycache__' in path.parts or 'tests' in path.parts:
            continue
        text = path.read_text(encoding='utf-8', errors='ignore')
        for token in forbidden:
            assert token not in text, f'{token} found in {path}'


def test_legacy_inspect_slice_name_is_rejected_as_unknown(tmp_path):
    adapter = tools_module().PerfettoToolAdapter(tmp_path)
    try:
        with pytest.raises(KeyError, match='unknown Perfetto tool: inspect_slice'):
            adapter.call('inspect_slice', {'slice_id': 1})
    finally:
        adapter.close()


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
        registration = exchange(socket_path, {
            'action': 'registered',
            'names': ['render_swimlane', 'perfetto_query'],
            'active_names': ['render_swimlane', 'perfetto_query'],
        })
        assert not registration['isError']
        saved_registration = json.loads((tmp_path / 'method/perfetto_registration.json').read_text())
        assert saved_registration['complete'] is True
        success = exchange(socket_path, {
            'action': 'call', 'tool_call_id': 'ok',
            'name': 'perfetto_query', 'arguments': {'sql': 'select 1'},
        })
        assert not success['isError']
        assert success['details']['profile']['event_id'] == 'fixture:1'
        duplicate = exchange(socket_path, {
            'action': 'call', 'tool_call_id': 'ok',
            'name': 'perfetto_query', 'arguments': {},
        })
        assert duplicate['isError'] and 'DuplicateCallError' in duplicate['content'][0]['text']
        invalid = exchange(socket_path, {
            'action': 'call', 'tool_call_id': 'bad',
            'name': 'bad', 'arguments': {},
        })
        assert invalid['isError'] and 'ValueError' in invalid['content'][0]['text']
        rows = records(log)
        ok_rows = [row for row in rows if row['tool_call_id'] == 'ok']
        assert {row['status'] for row in ok_rows} == {'success', 'error'}
        assert next(row for row in rows if row['tool_call_id'] == 'bad')['status'] == 'error'
    finally:
        server.close()
    assert not socket_path.exists()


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
            client.sendall(json.dumps({
                'action': 'call', 'tool_call_id': 'cancelled',
                'name': 'perfetto_query', 'arguments': {},
            }).encode() + b'\n')
            assert started.wait(3)
            cancel = exchange(socket_path, {'action': 'cancel', 'tool_call_id': 'cancelled'})
            assert not cancel['isError']
            release.set()
            client.makefile('rb').readline()
        rows = {row['tool_call_id']: row for row in records(log)}
        assert rows['cancelled']['status'] == 'cancelled'

        started.clear()
        release.clear()
        client = socket.socket(socket.AF_UNIX)
        client.connect(str(socket_path))
        client.sendall(json.dumps({
            'action': 'call', 'tool_call_id': 'disconnected',
            'name': 'perfetto_query', 'arguments': {},
        }).encode() + b'\n')
        assert started.wait(3)
        client.close()
        release.set()
        deadline = time.monotonic() + 3
        while len(records(log)) < 2 and time.monotonic() < deadline:
            time.sleep(.01)
        assert next(row for row in records(log) if row['tool_call_id'] == 'disconnected')['status'] == 'interrupted'

        started.clear()
        release.clear()
        client = socket.socket(socket.AF_UNIX)
        client.connect(str(socket_path))
        client.sendall(json.dumps({
            'action': 'call', 'tool_call_id': 'closing',
            'name': 'perfetto_query', 'arguments': {},
        }).encode() + b'\n')
        assert started.wait(3)
        closer = threading.Thread(target=server.close)
        closer.start()
        release.set()
        closer.join(3)
        client.close()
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
