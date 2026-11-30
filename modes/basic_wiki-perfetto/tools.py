"""Bounded local Perfetto transport, serial read-only analysis and durable call auditing."""
from datetime import datetime, timezone
import json
import importlib
import os
from pathlib import Path
import select
import socket
import socketserver
import tempfile
import threading
import uuid

REQUEST_LIMIT = 1024 * 1024
SPECIFICATIONS = json.loads((Path(__file__).with_name('perfetto_manifest.json')).read_text())['specifications']


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    temporary.replace(path)


def reply(value=None, error=None):
    return {'content': [{'type': 'text', 'text': error if error is not None else json.dumps(value, ensure_ascii=False, allow_nan=False)}],
            'isError': error is not None, **({'details': value} if error is None else {})}


def interrupt_unfinished(log_root):
    for request in Path(log_root).glob('*/request.json'):
        result = request.with_name('result.json')
        if not result.exists():
            record = json.loads(request.read_text())
            save(result, {**record, 'status': 'interrupted', 'ended_at': now(), 'profile': None,
                          'error': {'type': 'InterruptedError', 'message': 'Broker ended before a terminal result was saved'}})


class PerfettoToolAdapter:
    """Mode-owned Profile resolver and shared Perfetto analysis dispatcher."""

    def __init__(self, session_root, dispatcher=None, trace_service=None, workspace=None):
        self.session_root = Path(session_root).resolve()
        self.workspace = Path(workspace) if workspace is not None else self.session_root / 'workspaces/worker_000'
        self.dispatcher = dispatcher
        self.profile_module = importlib.import_module('modes.basic_wiki-perfetto.profile')
        trace_service_module = importlib.import_module('modes.basic_wiki-perfetto.trace_service')
        self.trace_service = trace_service or trace_service_module.TraceService()
        query = importlib.import_module('modes.basic_wiki-perfetto.perfetto_query')
        self.query_dispatcher = query.PerfettoQueryDispatcher(self.trace_service)
        renderer = importlib.import_module('modes.basic_wiki-perfetto.renderer')
        self.renderer = renderer.SwimlaneRenderer(
            self.trace_service, self.workspace, self.query_dispatcher)

    def specifications(self):
        return json.loads(json.dumps(SPECIFICATIONS))

    def call(self, name, arguments):
        specification = next((spec for spec in SPECIFICATIONS if spec['name'] == name), None)
        if specification is None:
            raise KeyError(f'unknown Perfetto tool: {name}')
        if not isinstance(arguments, dict):
            raise ValueError('tool arguments must be an object')
        fields = specification['parameters'].get('properties', {})
        unknown = set(arguments) - set(fields)
        missing = set(specification['parameters'].get('required', ())) - set(arguments)
        if unknown:
            raise ValueError(f'unsupported tool argument: {sorted(unknown)[0]}')
        if missing:
            raise ValueError(f"missing required tool argument: {sorted(missing)[0]}")
        selected_id = arguments.get('profile')
        if 'profile' in arguments and not isinstance(selected_id, str):
            raise ValueError('profile must be a current Session event ID')
        profile = self.profile_module.resolve_profile(self.session_root, selected_id)
        clean_arguments = {key: value for key, value in arguments.items() if key != 'profile'}
        try:
            if self.dispatcher is not None:
                result = self.dispatcher.call(name, clean_arguments, profile)
            elif name == 'perfetto_query':
                result = self.query_dispatcher.call(clean_arguments, profile)
            elif name == 'render_swimlane':
                result = self.renderer.call(clean_arguments, profile)
            else:
                raise RuntimeError('Perfetto tool dispatcher is unavailable')
            if not isinstance(result, dict):
                raise ValueError('Perfetto tool backend must return an object')
            return {**result, 'profile': profile.identity}
        except Exception as error:
            error.profile = profile.identity
            raise

    def close(self):
        close = getattr(self.dispatcher, 'close', None)
        if callable(close):
            close()
        else:
            self.query_dispatcher.close()


class ToolServer:
    def __init__(self, adapter, socket_path: Path, log_root: Path):
        self.adapter = adapter
        self.path = Path(socket_path)
        self.endpoint = self.path
        self._socket_alias_root = None
        self.log_root = Path(log_root)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.log_root.mkdir(parents=True, exist_ok=True)
        self._guard = threading.Lock()
        self._serial = threading.Lock()
        self._states = {}
        self._precancelled = set()
        self._closing = threading.Event()
        self._close_lock = threading.Lock()
        owner = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.connection.settimeout(1)
                try:
                    line = self.rfile.readline(REQUEST_LIMIT + 1)
                    if len(line) > REQUEST_LIMIT or not line.endswith(b'\n'):
                        raise ValueError('request exceeds 1 MiB or is incomplete')
                    request = json.loads(line)
                    if not isinstance(request, dict):
                        raise ValueError('request must be an object')
                    if request.get('action') == 'call':
                        result = owner._call(request, self.connection)
                    elif request.get('action') == 'cancel':
                        result = owner._cancel(request)
                    elif request.get('action') == 'registered':
                        result = owner._registered(request)
                    else:
                        raise ValueError('unknown transport action')
                except Exception as error:
                    result = reply(error=f'{type(error).__name__}: {error}')
                try:
                    self.wfile.write(json.dumps(result, ensure_ascii=False, allow_nan=False).encode() + b'\n')
                except OSError:
                    pass

        self._server = None
        try:
            if len(os.fsencode(self.path)) > 107:
                self._socket_alias_root = Path(tempfile.mkdtemp(prefix='ptobench-', dir='/tmp'))
                alias_dir = self._socket_alias_root / 'session'
                alias_dir.symlink_to(self.path.parent, target_is_directory=True)
                self.endpoint = alias_dir / self.path.name
                if len(os.fsencode(self.endpoint)) > 107:
                    raise OSError('short Unix socket alias exceeds the platform pathname limit')
            self._server = socketserver.ThreadingUnixStreamServer(str(self.endpoint), Handler)
            self._thread = threading.Thread(target=self._server.serve_forever, kwargs={'poll_interval': .02}, daemon=True)
            self._thread.start()
        except BaseException:
            if self._server is not None:
                self._server.server_close()
            self.path.unlink(missing_ok=True)
            self._remove_socket_alias()
            raise

    def _remove_socket_alias(self):
        if self._socket_alias_root is not None:
            (self._socket_alias_root / 'session').unlink(missing_ok=True)
            self._socket_alias_root.rmdir()
            self._socket_alias_root = None

    def _registered(self, request):
        expected = {s['name'] for s in self.adapter.specifications()}
        names, active = request.get('names', []), request.get('active_names', [])
        missing = sorted(expected - set(names))
        inactive = sorted(expected - set(active))
        record = {**request, 'recorded_at': now(), 'missing': missing, 'inactive': inactive,
                  'complete': not missing and not inactive}
        save(self.log_root.parent / 'perfetto_registration.json', record)
        if not record['complete']:
            return reply(error=f'Perfetto tool integration error: missing={missing}, inactive={inactive}')
        return reply(record)

    def _cancel(self, request):
        identity = request.get('tool_call_id')
        if not isinstance(identity, str):
            raise ValueError('tool_call_id must be a string')
        with self._guard:
            state = self._states.get(identity)
            if state is None:
                self._precancelled.add(identity)
            elif not state['done'].is_set():
                state['cancel'].set()
                save(state['directory'] / 'cancel.json', {**request, 'requested_at': now()})
        return reply({'cancel_requested': identity})

    def _call(self, request, connection):
        directory = self.log_root / uuid.uuid4().hex
        record = {**request, 'broker_id': directory.name, 'started_at': now()}
        save(directory / 'request.json', record)
        identity = request.get('tool_call_id')
        state = {'directory': directory, 'cancel': threading.Event(), 'done': threading.Event(),
                 'disconnected': threading.Event()}
        with self._guard:
            duplicate = isinstance(identity, str) and identity in self._states
            if isinstance(identity, str) and not duplicate:
                self._states[identity] = state
                if identity in self._precancelled:
                    self._precancelled.remove(identity)
                    state['cancel'].set()
            if request.get('cancelled') is True:
                state['cancel'].set()
        if duplicate:
            message = 'DuplicateCallError: tool_call_id was already received; not executed again'
            save(directory / 'result.json', {**record, 'status': 'error', 'ended_at': now(), 'profile': None,
                                            'error': {'type': 'DuplicateCallError', 'message': message}})
            return reply(error=message)

        def disconnected():
            try:
                if select.select([connection], [], [], 0)[0] and connection.recv(1, socket.MSG_PEEK) == b'':
                    state['disconnected'].set()
            except (OSError, ValueError):
                state['disconnected'].set()

        def monitor():
            while not state['done'].wait(.01):
                disconnected()
                if state['disconnected'].is_set():
                    break

        watcher = threading.Thread(target=monitor, daemon=True)
        watcher.start()
        output, error, profile = None, None, None
        try:
            with self._serial:
                if not self._closing.is_set() and not state['cancel'].is_set() and not state['disconnected'].is_set():
                    if not isinstance(identity, str) or not identity:
                        raise ValueError('tool_call_id must be a nonempty string')
                    output = self.adapter.call(request.get('name'), request.get('arguments'))
                    profile = output.get('profile') if isinstance(output, dict) else None
                    # JSON transport failures are typed call errors, with the selected Profile retained.
                    json.dumps(output, ensure_ascii=False, allow_nan=False)
        except Exception as caught:
            error = {'type': type(caught).__name__, 'message': str(caught)}
            profile = getattr(caught, 'profile', profile)
        finally:
            disconnected()
            with self._guard:
                if self._closing.is_set() or state['disconnected'].is_set():
                    status = 'interrupted'
                elif state['cancel'].is_set():
                    status = 'cancelled'
                else:
                    status = 'error' if error else 'success'
                result = {**record, 'status': status, 'ended_at': now(), 'profile': profile}
                if status == 'success':
                    result['output'] = output
                elif status in ('cancelled', 'interrupted'):
                    result['error'] = {'type': 'CancelledError' if status == 'cancelled' else 'InterruptedError',
                                       'message': 'Synchronous analysis, if started, finished; response discarded'}
                else:
                    result['error'] = error
                try:
                    save(directory / 'result.json', result)
                finally:
                    state['done'].set()
                    watcher.join()
        return reply(output) if status == 'success' else reply(error=f"{result['error']['type']}: {result['error']['message']}")

    def close(self) -> None:
        with self._close_lock:
            if self._closing.is_set():
                return
            self._closing.set()
            self._server.shutdown()
            self._server.server_close()
            self._thread.join()
            close = getattr(self.adapter, 'close', None)
            if callable(close):
                close()
            self.path.unlink(missing_ok=True)
            self._remove_socket_alias()
