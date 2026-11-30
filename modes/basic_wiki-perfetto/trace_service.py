"""Convert protected PyPTO artifacts and keep one confined Trace Processor warm."""
from dataclasses import dataclass, field
import base64
import binascii
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import resource
import signal
import subprocess
import tempfile
import time


PINNED_TRACE_PROCESSOR = Path('/data1/home/ziruiwang/.cache/ptobench-perfetto/v59.1/trace_processor_shell')
PINNED_TRACE_PROCESSOR_SHA256 = 'a08e4836171c87be3ba5834eef3489aa8803476d35f292ed7feaccae252747d0'
PINNED_TRACE_PROCESSOR_VERSION = 'Perfetto v59.1-1e9c61e98 (1e9c61e9844affd7dccd3d42d9ea9f3a3d10cf6d)'
PINNED_CONVERTER_PYTHON = Path('/data1/home/ziruiwang/pypto-lib/.venv-official/bin/python')
PINNED_CONVERTER_SHA256 = '96677998e7787158283d986ab9374c130da56e0369632592b56b249618d193f1'
PINNED_BWRAP = Path('/usr/bin/bwrap')
MAX_INPUT_BYTES = 128 * 1024 * 1024
MAX_TRACE_BYTES = 256 * 1024 * 1024
MEMORY_LIMIT_BYTES = 8 * 1024 * 1024 * 1024
CATALOG_PAGE_SIZE = 8


class TraceServiceError(RuntimeError):
    """Base class for typed converter and Trace Processor failures."""


class TraceConversionError(TraceServiceError):
    pass


class TraceProcessorError(TraceServiceError):
    pass


class TraceTimeoutError(TraceProcessorError):
    pass


class TraceConversionTimeoutError(TraceConversionError):
    pass


class TraceScopeError(TraceServiceError):
    def __init__(self, message, *, catalog=None):
        super().__init__(message)
        self.catalog = catalog or []


def catalog_page_for(service, profile, cursor=None, fallback=None):
    """Return the shared catalog page shape, including compatibility for test services."""
    page_method = getattr(service, 'catalog_page', None)
    if callable(page_method):
        return page_method(profile, cursor)
    entries = fallback if fallback is not None else service.catalog(profile)
    valid = cursor is None
    return {
        'scopes': entries[:CATALOG_PAGE_SIZE],
        'catalog_offset': 0,
        'catalog_total': len(entries),
        'catalog_page_size': CATALOG_PAGE_SIZE,
        'catalog_cursor': None,
        'catalog_cursor_valid': valid,
        'catalog_cursor_error': None if valid else 'Catalog cursor is unavailable; restart discovery',
    }


def scope_catalog_response(profile, page, status, message):
    identity = profile.identity
    return {
        'status': status,
        'message': message,
        'profile_event_id': identity['event_id'],
        'case_id': identity.get('case_id'),
        'candidate_sha256': identity.get('candidate_sha256'),
        **page,
    }


@dataclass(frozen=True)
class QueryResult:
    columns: list[str]
    rows: list[list[str]]
    transport_truncated: bool = False


@dataclass
class TraceSession:
    profile: dict
    scope_id: str
    cache_key: str
    input_hashes: dict[str, str]
    trace_path: Path
    trace_sha256: str
    scratch_path: Path
    socket_path: Path
    server_process: subprocess.Popen
    sandbox_argv: list[str]
    _temporary: tempfile.TemporaryDirectory = field(repr=False)
    _server_log: object = field(repr=False)
    catalog_entry: dict | None = None
    closed: bool = False


def _digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _limit_address_space():
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))


class TraceService:
    """A one-entry Profile/scope cache; switching closes the previous process."""

    def __init__(self, *, binary=None, converter_python=None, bwrap=None,
                 scratch_parent=None, startup_timeout=20, query_timeout=30,
                 converter_timeout=120):
        self.binary = Path(binary or PINNED_TRACE_PROCESSOR)
        self.converter_python = Path(converter_python or PINNED_CONVERTER_PYTHON)
        self.bwrap = Path(bwrap or PINNED_BWRAP)
        self.scratch_parent = Path(scratch_parent) if scratch_parent else None
        self.startup_timeout = startup_timeout
        self.query_timeout = query_timeout
        self.converter_timeout = converter_timeout
        self.active: TraceSession | None = None
        self.conversion_count = 0
        self.server_start_count = 0

    def _validate_tools(self):
        if not self.bwrap.is_file() or not os.access(self.bwrap, os.X_OK):
            raise TraceProcessorError('Bubblewrap is unavailable; refusing an unsandboxed Trace Processor')
        try:
            binary_hash = _digest_file(self.binary)
            version = subprocess.run([str(self.binary), '--version'], check=True, text=True,
                                     capture_output=True, timeout=5).stdout.splitlines()[0]
        except (OSError, subprocess.SubprocessError, IndexError) as error:
            raise TraceProcessorError('pinned Trace Processor is unavailable') from error
        if binary_hash != PINNED_TRACE_PROCESSOR_SHA256 or version != PINNED_TRACE_PROCESSOR_VERSION:
            raise TraceProcessorError('Trace Processor does not match the pinned v59.1 binary')
        try:
            command = [str(self.converter_python), '-c',
                       'import hashlib, importlib.metadata as m, importlib.util, json; '
                       's=importlib.util.find_spec("simpler_setup.tools.swimlane_converter"); '
                       'print(json.dumps([m.version("simpler"), m.version("pypto"), '
                       'hashlib.sha256(open(s.origin,"rb").read()).hexdigest()]))']
            converter = json.loads(subprocess.run(command, check=True, text=True,
                                                  capture_output=True, timeout=10).stdout)
        except (OSError, subprocess.SubprocessError, ValueError, TypeError, AttributeError) as error:
            raise TraceConversionError('official PyPTO swimlane converter is unavailable') from error
        if converter != ['0.1.0', '0.1.0', PINNED_CONVERTER_SHA256]:
            raise TraceConversionError('PyPTO converter does not match the audited Chip-schema build')

    def _indexed_inputs(self, profile):
        records = profile.artifact_paths('chip_swimlane_records.json')
        if not records:
            raise TraceConversionError('Profile has no indexed chip_swimlane_records.json')
        scopes = {}
        all_names = profile.artifact_paths('name_map*.json')
        for relative in records:
            parent = PurePosixPath(relative).parent
            candidates = [relative, *(f'{parent}/{name}' for name in ('deps.json',))]
            name_maps = [name for name in all_names if PurePosixPath(name).parent == parent]
            candidates.extend(name_maps)
            inputs = {}
            input_metadata = {}
            digest = hashlib.sha256(relative.encode()).hexdigest()[:16]
            scope_id = f'trace-{digest}'
            error = None
            try:
                if len(name_maps) > 1:
                    raise TraceConversionError(
                        'Profile has ambiguous indexed name_map files for one swimlane input')
                for path in candidates:
                    item = profile.read(path)
                    if item.status == 'missing' and path != relative:
                        continue
                    input_metadata[path] = {
                        'status': item.status,
                        'sha256': item.sha256,
                        'bytes': len(item.data) if item.data is not None else None,
                    }
                    if item.status != 'present' or item.data is None:
                        raise TraceConversionError(
                            f'indexed converter input is unavailable: {PurePosixPath(path).name}')
                    if len(item.data) > MAX_INPUT_BYTES:
                        raise TraceConversionError('indexed converter input exceeds the size limit')
                    inputs[path] = item.data
                if sum(map(len, inputs.values())) > MAX_INPUT_BYTES:
                    raise TraceConversionError('combined converter inputs exceed the size limit')
            except TraceConversionError as caught:
                error = str(caught)
            scopes[scope_id] = {'inputs': inputs, 'input_metadata': input_metadata,
                                'error': error,
                                'source_path': relative}
        return scopes

    @staticmethod
    def _catalog_entry(profile, scope_id, inputs, conversion_error=None, source_path=None,
                       input_metadata=None):
        identity = profile.identity
        input_metadata = dict(input_metadata or {})
        for path, data in inputs.items():
            input_metadata.setdefault(path, {'status': 'present',
                                             'sha256': hashlib.sha256(data).hexdigest(),
                                             'bytes': len(data)})
        input_hashes = {path: item['sha256'] for path, item in input_metadata.items()
                        if item.get('sha256')}
        input_sizes = {path: item['bytes'] for path, item in input_metadata.items()
                       if item.get('bytes') is not None}
        unknown = {'value': 'unknown', 'source': 'profile_metadata_unavailable'}
        paths = sorted({*input_metadata, *inputs, *([source_path] if source_path else [])})
        joined_path = '/' + '/'.join(paths) + '/'

        def path_label(pattern):
            match = re.search(pattern, joined_path, re.IGNORECASE)
            return ({'value': match.group(1), 'source': 'indexed_artifact_path'}
                    if match else dict(unknown))

        rank = path_label(r'(?:^|/)rank([0-9]+)(?:/|$)')
        device = path_label(r'(?:^|/)d([0-9]+)(?:/|$)')
        dispatch = path_label(r'(?:^|/)dispatch[_-]?([0-9]+)(?:/|$)')
        capture = path_label(r'(?:^|/)capture[_-]?([0-9]+)(?:/|$)')
        return {
            'scope_id': scope_id,
            'profile_event_id': identity['event_id'],
            'case_id': identity['case_id'],
            'candidate_sha256': identity['candidate_sha256'],
            'input_paths': paths,
            'input_sha256': input_hashes,
            'input_sizes_bytes': input_sizes,
            'input_bytes': sum(input_sizes.values()),
            'input_status': {path: item['status'] for path, item in input_metadata.items()},
            'labels': {'rank': rank, 'device': device,
                       'dispatch': dispatch, 'capture': capture},
            'label_source': 'indexed_artifact_path' if any(
                label['source'] == 'indexed_artifact_path'
                for label in (rank, device, dispatch, capture))
                else 'profile_metadata_unavailable',
            'trace_sha256': None,
            'trace_time_range_ns': None,
            'conversion_status': 'input_error' if conversion_error else 'indexed',
            **({'conversion_error': conversion_error} if conversion_error else {}),
        }

    def catalog(self, profile):
        scopes = self._indexed_inputs(profile)
        entries = []
        for scope_id, scope in sorted(
                scopes.items(), key=lambda item: (sorted(item[1]['inputs']) or [item[0]])[0]):
            entry = self._catalog_entry(profile, scope_id, scope['inputs'],
                                        scope['error'], scope['source_path'],
                                        scope['input_metadata'])
            active = self.active
            if (not scope['error'] and active is not None and not active.closed
                    and active.profile['event_id'] == profile.identity['event_id']
                    and active.scope_id == scope_id and active.input_hashes == entry['input_sha256']
                    and active.server_process.poll() is None):
                entry.update(conversion_status='converted', trace_sha256=active.trace_sha256)
            entries.append(entry)
        return entries

    @staticmethod
    def _catalog_fingerprint(entries):
        identity_fields = (
            'scope_id', 'input_paths', 'input_sha256', 'input_sizes_bytes',
            'input_status', 'labels', 'conversion_error',
        )
        stable_entries = [{key: entry[key] for key in identity_fields if key in entry}
                          for entry in entries]
        encoded = json.dumps(stable_entries, sort_keys=True, ensure_ascii=False,
                             separators=(',', ':')).encode()
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _encode_catalog_cursor(profile, fingerprint, offset):
        payload = {
            'version': 1,
            'profile_event_id': profile.identity['event_id'],
            'case_id': profile.identity.get('case_id'),
            'candidate_sha256': profile.identity.get('candidate_sha256'),
            'catalog_sha256': fingerprint,
            'offset': offset,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()
        return base64.urlsafe_b64encode(encoded).decode().rstrip('=')

    @staticmethod
    def _decode_catalog_cursor(cursor, profile, fingerprint, total):
        if cursor is None:
            return 0, True, None
        try:
            if not isinstance(cursor, str) or not 1 <= len(cursor) <= 1024:
                raise ValueError
            padding = '=' * (-len(cursor) % 4)
            raw = base64.b64decode(cursor + padding, altchars=b'-_', validate=True)
            payload = json.loads(raw.decode('utf-8'))
            if not isinstance(payload, dict) or set(payload) != {
                    'version', 'profile_event_id', 'case_id', 'candidate_sha256',
                    'catalog_sha256', 'offset'}:
                raise ValueError
            offset = payload['offset']
            if (type(payload['version']) is not int or payload['version'] != 1 or
                    type(offset) is not int or offset <= 0 or
                    offset >= total or
                    payload['profile_event_id'] != profile.identity['event_id'] or
                    payload['case_id'] != profile.identity.get('case_id') or
                    payload['candidate_sha256'] != profile.identity.get('candidate_sha256') or
                    payload['catalog_sha256'] != fingerprint):
                raise ValueError
            return offset, True, None
        except (binascii.Error, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
            return (0, False,
                    'Catalog cursor is invalid or no longer matches this Profile; restart discovery')

    def catalog_page(self, profile, cursor=None):
        entries = self.catalog(profile)
        fingerprint = self._catalog_fingerprint(entries)
        offset, valid, error = self._decode_catalog_cursor(
            cursor, profile, fingerprint, len(entries))
        page = entries[offset:offset + CATALOG_PAGE_SIZE]
        next_offset = offset + len(page)
        next_cursor = (self._encode_catalog_cursor(profile, fingerprint, next_offset)
                       if next_offset < len(entries) else None)
        return {
            'scopes': page,
            'catalog_offset': offset,
            'catalog_total': len(entries),
            'catalog_page_size': CATALOG_PAGE_SIZE,
            'catalog_cursor': next_cursor,
            'catalog_cursor_valid': valid,
            'catalog_cursor_error': error,
        }

    def open(self, profile, scope_id=None) -> TraceSession:
        scopes = self._indexed_inputs(profile)
        if scope_id is None:
            if len(scopes) != 1:
                catalog = self.catalog(profile)
                raise TraceScopeError(
                    'Profile contains multiple traces; choose one of the available scopes',
                    catalog=catalog)
            scope_id = next(iter(scopes))
        if scope_id not in scopes:
            catalog = self.catalog(profile)
            raise TraceScopeError(
                'trace_scope does not belong to the selected Profile', catalog=catalog)
        scope = scopes[scope_id]
        if scope['error']:
            raise TraceScopeError(scope['error'], catalog=self.catalog(profile))
        inputs = scope['inputs']
        identity = profile.identity
        hashes = {path: hashlib.sha256(data).hexdigest() for path, data in sorted(inputs.items())}
        key_data = {'event_id': identity['event_id'], 'candidate_sha256': identity['candidate_sha256'],
                    'scope_id': scope_id, 'inputs': hashes}
        cache_key = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()
        if self.active and self.active.cache_key == cache_key and self.active.server_process.poll() is None:
            return self.active
        self.close()

        self._validate_tools()
        temporary = tempfile.TemporaryDirectory(prefix='ptobench-perfetto-', dir=self.scratch_parent)
        root = Path(temporary.name)
        conversion = root / 'conversion'
        conversion.mkdir()
        scratch = root / 'scratch'
        scratch.mkdir()
        trace_path = conversion / 'trace.json'
        try:
            staged = {}
            for relative, data in inputs.items():
                name = PurePosixPath(relative).name
                target = conversion / name
                if target.exists():
                    raise TraceConversionError('converter input filenames collide')
                target.write_bytes(data)
                staged[relative] = target
            command = [str(self.converter_python), '-m', 'simpler_setup.tools.swimlane_converter',
                       str(staged[next(path for path in inputs if PurePosixPath(path).name == 'chip_swimlane_records.json')]),
                       '--output', str(trace_path)]
            dep = next((path for path in staged.values() if path.name == 'deps.json'), None)
            name_map = next((path for path in staged.values() if path.name.startswith('name_map')), None)
            if dep:
                command.extend(['--deps-json', str(dep)])
            if name_map:
                command.extend(['--func-names', str(name_map)])
            environment = {'HOME': str(root), 'TMPDIR': str(root), 'PATH': '/usr/bin:/bin',
                           'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
            try:
                subprocess.run(command, check=True, capture_output=True, text=True,
                               timeout=self.converter_timeout, env=environment)
            except subprocess.TimeoutExpired as error:
                raise TraceConversionTimeoutError('PyPTO swimlane conversion timed out') from error
            except (OSError, subprocess.CalledProcessError) as error:
                raise TraceConversionError('official PyPTO swimlane conversion failed') from error
            if not trace_path.is_file() or trace_path.stat().st_size > MAX_TRACE_BYTES:
                raise TraceConversionError('converter output is missing or exceeds the trace size limit')
            try:
                trace_document = json.loads(trace_path.read_text(encoding='utf-8'))
            except (OSError, UnicodeError, json.JSONDecodeError) as error:
                raise TraceConversionError('converter output is not valid JSON') from error
            if not isinstance(trace_document, dict) or not isinstance(trace_document.get('traceEvents'), list):
                raise TraceConversionError('converter output is not Chrome Trace JSON')
            trace_path.chmod(0o440)
            process, argv, server_log, socket_path = self._start_server(trace_path, scratch)
            session = TraceSession(identity, scope_id, cache_key, hashes, trace_path,
                                   _digest_file(trace_path), scratch,
                                   socket_path, process, argv, temporary, server_log)
            session.catalog_entry = self._catalog_entry(profile, scope_id, inputs)
            session.catalog_entry.update(conversion_status='converted',
                                        trace_sha256=session.trace_sha256)
            self.active = session
            self.conversion_count += 1
            self.server_start_count += 1
            self._wait_ready(session)
            return session
        except BaseException:
            temporary.cleanup()
            raise

    def _base_sandbox(self, scratch: Path):
        command = [str(self.bwrap), '--die-with-parent', '--unshare-user', '--unshare-pid',
                   '--unshare-ipc', '--unshare-uts', '--unshare-net', '--cap-drop', 'ALL',
                   ]
        for path in ('/usr/lib', '/usr/lib64', '/lib', '/lib64'):
            if Path(path).exists():
                command.extend(['--ro-bind', path, path])
        command.extend(['--ro-bind', str(self.binary), '/trace_processor_shell',
                        '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp',
                        '--bind', str(scratch), '/scratch', '--chdir', '/scratch',
                        '--setenv', 'HOME', '/tmp', '--setenv', 'TMPDIR', '/tmp',
                        '--setenv', 'PATH', '/sandbox-empty', '--'])
        return command

    def _start_server(self, trace_path, scratch):
        socket_path = scratch / 'trace_processor.sock'
        argv = self._base_sandbox(scratch) + ['/trace_processor_shell', '--quiet',
                                                'server', 'unix', '--path',
                                                '/scratch/trace_processor.sock', '/trace.json']
        # The trace is the only Profile file visible inside the Trace Processor mount namespace.
        argv[argv.index('--bind'):argv.index('--bind')] = ['--ro-bind', str(trace_path), '/trace.json']
        server_log = (scratch / 'server.log').open('wb')
        try:
            process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=server_log,
                                       stderr=subprocess.STDOUT, start_new_session=True,
                                       preexec_fn=_limit_address_space)
        except OSError as error:
            server_log.close()
            raise TraceProcessorError('could not start confined Trace Processor') from error
        return process, argv, server_log, socket_path

    def _wait_ready(self, session):
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if session.server_process.poll() is not None:
                self.close()
                raise TraceProcessorError('Trace Processor exited during startup')
            if session.socket_path.exists():
                try:
                    self.query(session, 'SELECT 1 AS ready;', timeout=self.startup_timeout)
                    return
                except TraceProcessorError:
                    if session.server_process.poll() is not None:
                        self.close()
                        raise TraceProcessorError('Trace Processor exited during startup')
            time.sleep(.02)
        self.close()
        raise TraceTimeoutError('Trace Processor did not become ready before the startup deadline')

    def query(self, session: TraceSession, sql: str, *, max_rows=1001,
              max_bytes=65536, timeout=None) -> QueryResult:
        if session is not self.active or session.closed:
            raise TraceProcessorError('Trace Processor session is not active')
        if session.server_process.poll() is not None:
            self.close()
            raise TraceProcessorError('Trace Processor session exited unexpectedly')
        query_path = session.scratch_path / f'query-{time.monotonic_ns()}.sql'
        query_path.write_text(sql, encoding='utf-8')
        try:
            argv = self._base_sandbox(session.scratch_path) + [
                '/trace_processor_shell', '--quiet', 'query', '--remote',
                '/scratch/trace_processor.sock', '--format', 'csv', '-f',
                f'/scratch/{query_path.name}', '--max-rows', str(max_rows),
                '--max-bytes', str(max_bytes), '--max-cell-width', '4096']
            result = subprocess.run(argv, text=True, capture_output=True,
                                     timeout=self.query_timeout if timeout is None else timeout,
                                     preexec_fn=_limit_address_space)
        except subprocess.TimeoutExpired as error:
            self.close()
            raise TraceTimeoutError('Perfetto query timed out; the cached session was discarded') from error
        except OSError as error:
            self.close()
            raise TraceProcessorError('could not execute confined Perfetto query') from error
        finally:
            query_path.unlink(missing_ok=True)
        if session.server_process.poll() is not None:
            self.close()
            raise TraceProcessorError('Trace Processor exited while executing the query')
        if result.returncode:
            diagnostic = (result.stderr or result.stdout).strip()[-1000:]
            message = 'Perfetto query failed'
            if diagnostic:
                message = f'{message}: {diagnostic}'
            raise TraceProcessorError(message)
        try:
            reader = csv.reader(io.StringIO(result.stdout))
            rows = list(reader)
        except csv.Error as error:
            raise TraceProcessorError('Perfetto returned malformed CSV') from error
        if not rows:
            return QueryResult([], [])
        truncated = 'truncated' in result.stderr.lower() or bool(
            re.search(r'\bof\s+\d+\s+rows?\b', result.stderr, re.IGNORECASE))
        return QueryResult(rows[0], rows[1:], truncated)

    def close(self):
        session, self.active = self.active, None
        if session is None or session.closed:
            return
        session.closed = True
        process = session.server_process
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=3)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=3)
        session._server_log.close()
        session._temporary.cleanup()


PerfettoError = TraceServiceError
