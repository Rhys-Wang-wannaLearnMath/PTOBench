"""Run the pinned official Perfetto UI in an offline, read-only browser sandbox."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile
from zipfile import ZipFile

parse_statement = importlib.import_module(
    'modes.basic_wiki-perfetto.perfetto_query').parse_statement


CACHE = Path('/data1/home/ziruiwang/.cache/ptobench-perfetto')
UI_BUILD = 'v59.1-1e9c61e98'
UI_ARCHIVE = CACHE / 'v59.1/perfetto-ui.zip'
UI_ARCHIVE_SHA256 = 'df4433f5d8d98d2c490249870944c819ff85206f61e55e5983bbcc2338c83904'
UI_ROOT = CACHE / 'v59.1/perfetto-ui'
PLAYWRIGHT_ROOT = CACHE / 'playwright-1.65.1'
PLAYWRIGHT_VERSION = '1.65.1'
PLAYWRIGHT_PACKAGE_SHA256 = '66a5c412c28b7fe15902da5cb5d7dd503d1c8604d0afe46797fe31aa7dc1a6e0'
PLAYWRIGHT_CORE_PACKAGE_SHA256 = '8243ae9fe675146825391eba8e2b06db88ea5ec94b8291a7394525965f3e7a32'
PLAYWRIGHT_LOCK_SHA256 = '2f3fa11bbdfe8cae0f2fa323310dd02a9c866fa949bb6ca8a7f3d6131eedb495'
PLAYWRIGHT_TREE_HASHES = {
    'playwright': '08c606972ca1897ccfe7b8867fb3a4fcb84163b2eb01274180e487cba702902a',
    'playwright-core': 'c85c48099d1473788385479feb141221d9fe7c718960772936bd55d42b853659',
}
BROWSER_VERSION = '159.0.8154.6'
BROWSER = (PLAYWRIGHT_ROOT / 'browsers/chromium_headless_shell-1255/'
           'chrome-headless-shell-linux-arm64/chrome-headless-shell')
BROWSER_SHA256 = '3e818d32e2fe5749b54c65179d282d14d0af39010ed0fbdd24122af1aca22046'
NODE_ROOT = Path('/data1/home/ziruiwang/.local/node/node-v22.23.1-linux-arm64')
NODE = NODE_ROOT / 'bin/node'
NODE_VERSION = 'v22.23.1'
NODE_SHA256 = 'd8fa08f79c8198c5a5ccc9faa5a69803052703fc9513f99e7200e0ab42e1d799'
BWRAP = Path('/usr/bin/bwrap')
MAX_TRACE_BYTES = 256 * 1024 * 1024
MAX_TRACKS = 32
MIN_VIEWPORT = {'width': 1280, 'height': 720}
MAX_VIEWPORT = {'width': 1920, 'height': 1080}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _directory_sha256(root):
    digest = hashlib.sha256()
    files = sorted(path for path in Path(root).rglob('*')
                   if path.is_file() and not path.is_symlink())
    for path in files:
        relative = path.relative_to(root).as_posix().encode()
        digest.update(len(relative).to_bytes(4, 'big'))
        digest.update(relative)
        digest.update(bytes.fromhex(_sha256(path)))
    return digest.hexdigest()


def _ui_tree_matches_archive():
    with ZipFile(UI_ARCHIVE) as archive:
        names = set()
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            relative = Path(entry.filename)
            if relative.is_absolute() or '..' in relative.parts:
                return False
            path = UI_ROOT / relative
            if path.is_symlink() or not path.is_file():
                return False
            if path.stat().st_size != entry.file_size:
                return False
            names.add(relative.as_posix())
            if hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(archive.read(entry)).digest():
                return False
    actual = {path.relative_to(UI_ROOT).as_posix() for path in UI_ROOT.rglob('*')
              if path.is_file()}
    return actual == names


def _verified_runtime():
    try:
        package_file = PLAYWRIGHT_ROOT / 'node_modules/playwright/package.json'
        core_package_file = PLAYWRIGHT_ROOT / 'node_modules/playwright-core/package.json'
        lock_file = PLAYWRIGHT_ROOT / 'package-lock.json'
        package = json.loads(package_file.read_text())
        core_package = json.loads(core_package_file.read_text())
        node_version = subprocess.run([str(NODE), '--version'], check=True, text=True,
                                      capture_output=True, timeout=5,
                                      env={'PATH': '/usr/bin:/bin'}).stdout.strip()
        return (
            UI_ROOT.joinpath(UI_BUILD, 'index.html').is_file()
            and _sha256(UI_ARCHIVE) == UI_ARCHIVE_SHA256
            and _ui_tree_matches_archive()
            and package.get('version') == PLAYWRIGHT_VERSION
            and _sha256(package_file) == PLAYWRIGHT_PACKAGE_SHA256
            and core_package.get('version') == PLAYWRIGHT_VERSION
            and _sha256(core_package_file) == PLAYWRIGHT_CORE_PACKAGE_SHA256
            and _sha256(lock_file) == PLAYWRIGHT_LOCK_SHA256
            and all(_directory_sha256(PLAYWRIGHT_ROOT / 'node_modules' / name) == value
                    for name, value in PLAYWRIGHT_TREE_HASHES.items())
            and _sha256(BROWSER) == BROWSER_SHA256
            and _sha256(NODE) == NODE_SHA256
            and node_version == NODE_VERSION
            and NODE.is_file()
            and BWRAP.is_file()
        )
    except (OSError, ValueError):
        return False


def runtime_available():
    """Return true only when all pinned local assets match their recorded hashes."""
    return _verified_runtime()


def _validate_track_ids(track_ids):
    if (not isinstance(track_ids, list) or len(track_ids) > MAX_TRACKS
            or any(not isinstance(track_id, str)
                   or not re.fullmatch(r'[0-9]{1,19}', track_id)
                   or int(track_id) >= (1 << 63)
                   for track_id in track_ids)):
        raise ValueError('track_ids must contain at most 32 non-negative decimal SQL track IDs')
    return list(dict.fromkeys(str(int(track_id)) for track_id in track_ids))


def _validate_options(trace_path, start_ns, end_ns, tracks, track_ids, highlight_sql,
                      viewport_width, viewport_height):
    path = Path(trace_path)
    if path.is_symlink() or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError('trace_path must be a regular, non-symlink file')
    if path.stat().st_size > MAX_TRACE_BYTES:
        raise ValueError('trace exceeds the 256 MiB limit')
    if (start_ns is None) != (end_ns is None):
        raise ValueError('start_ns and end_ns must be provided together')
    if start_ns is not None:
        if (type(start_ns) is not int or type(end_ns) is not int
                or not -(1 << 63) <= start_ns < end_ns < (1 << 63)):
            raise ValueError('time range must be ordered signed 64-bit nanoseconds')
    if (not isinstance(tracks, list) or len(tracks) > MAX_TRACKS
            or any(not isinstance(name, str) or not name.strip() or len(name) > 200
                   for name in tracks)):
        raise ValueError('tracks must contain at most 32 nonempty track names')
    if len(_validate_track_ids(track_ids)) + len({name.strip() for name in tracks}) > MAX_TRACKS:
        raise ValueError('at most 32 distinct tracks may be selected')
    if (type(viewport_width) is not int or type(viewport_height) is not int
            or not MIN_VIEWPORT['width'] <= viewport_width <= MAX_VIEWPORT['width']
            or not MIN_VIEWPORT['height'] <= viewport_height <= MAX_VIEWPORT['height']):
        raise ValueError('viewport must be between 1280x720 and 1920x1080')
    if highlight_sql is not None:
        parsed = parse_statement(highlight_sql)
        if parsed.kind != 'query':
            raise ValueError('highlight_sql must be a read-only SELECT or WITH query')
    return path.resolve()


def _startup_commands(tracks, highlight_sql):
    commands = []
    if tracks:
        pattern = '.*(?:' + '|'.join(re.escape(name.strip()) for name in tracks) + ').*'
        commands.append({'id': 'dev.perfetto.ExpandTracksByRegex', 'args': [pattern]})
    if highlight_sql is not None:
        commands.append({'id': 'dev.perfetto.AddDebugSliceTrack',
                         'args': [highlight_sql, 'SQL highlight']})
    return commands


def _parse_displayed_window(copied_window):
    match = re.fullmatch(r'ts >= (-?\d+) and ts < (-?\d+)', copied_window or '')
    if not match:
        return None
    start_ns, end_ns = map(int, match.groups())
    if not -(1 << 63) <= start_ns < end_ns < (1 << 63):
        return None
    return {'start_ns': start_ns, 'end_ns': end_ns}


def capture_screenshot(trace_path, *, start_ns=None, end_ns=None, tracks=None, track_ids=None,
                       highlight_sql=None, viewport_width=1280, viewport_height=720):
    """Load one Chrome Trace into Perfetto UI and return a PNG plus pin metadata."""
    track_ids = _validate_track_ids([] if track_ids is None else track_ids)
    trace = _validate_options(trace_path, start_ns, end_ns,
                              [] if tracks is None else tracks, track_ids, highlight_sql,
                              viewport_width, viewport_height)
    if not runtime_available():
        raise RuntimeError('pinned Perfetto UI, Playwright, Chromium, or bubblewrap is unavailable')

    start_seconds = start_ns / 1_000_000_000 if start_ns is not None else None
    end_seconds = end_ns / 1_000_000_000 if end_ns is not None else None
    with tempfile.TemporaryDirectory(prefix='perfetto-ui-') as temporary:
        scratch = Path(temporary)
        (scratch / 'home').mkdir()
        (scratch / '.cache').mkdir()
        config = {
            'ui_build': UI_BUILD,
            'trace': '/runtime/trace.json',
            'trace_name': trace.name,
            'output': '/scratch/screenshot.png',
            'start_ns': str(start_ns) if start_ns is not None else None,
            'end_ns': str(end_ns) if end_ns is not None else None,
            'viewport_width': viewport_width,
            'viewport_height': viewport_height,
            'commands': _startup_commands([] if tracks is None else tracks, highlight_sql),
            'tracks': [] if tracks is None else tracks,
            'track_ids': track_ids,
            'playwright': '/runtime/playwright/node_modules/playwright',
            'browser': '/runtime/playwright/browsers/chromium_headless_shell-1255/'
                       'chrome-headless-shell-linux-arm64/chrome-headless-shell',
        }
        (scratch / 'config.json').write_text(json.dumps(config, ensure_ascii=True))
        runner = Path(__file__).with_name('ui_runner.cjs')
        argv = [
            str(BWRAP), '--die-with-parent', '--unshare-net',
            '--ro-bind', '/usr', '/usr',
            '--ro-bind', '/bin', '/bin',
            '--ro-bind', '/lib', '/lib',
            '--ro-bind', '/lib64', '/lib64',
            '--ro-bind', '/etc/ld.so.cache', '/etc/ld.so.cache',
            '--ro-bind', '/etc/fonts', '/etc/fonts',
            '--ro-bind', '/usr/share/fonts', '/usr/share/fonts',
            '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp',
            '--dir', '/runtime',
            '--ro-bind', str(UI_ROOT), '/runtime/ui',
            '--ro-bind', str(PLAYWRIGHT_ROOT), '/runtime/playwright',
            '--ro-bind', str(NODE), '/runtime/node',
            '--ro-bind', str(runner), '/runtime/ui_runner.cjs',
            '--ro-bind', str(trace), '/runtime/trace.json',
            '--bind', str(scratch), '/scratch',
            '--setenv', 'HOME', '/scratch/home',
            '--setenv', 'TMPDIR', '/scratch',
            '--setenv', 'XDG_CACHE_HOME', '/scratch/.cache',
            '--setenv', 'PLAYWRIGHT_BROWSERS_PATH', '/runtime/playwright/browsers',
            '--setenv', 'PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD', '1',
            '--setenv', 'LD_LIBRARY_PATH', '/runtime/playwright/browser-deps-static',
            '--chdir', '/scratch',
            '/runtime/node', '/runtime/ui_runner.cjs', '/scratch/config.json',
        ]
        try:
            completed = subprocess.run(argv, check=True, capture_output=True, text=True,
                                       timeout=120,
                                       env={'PATH': '/usr/bin:/bin'})
        except subprocess.TimeoutExpired as error:
            raise RuntimeError('offline Perfetto UI screenshot timed out') from error
        except (OSError, subprocess.CalledProcessError) as error:
            message = error.stderr[-2000:] if isinstance(error, subprocess.CalledProcessError) else ''
            raise RuntimeError('offline Perfetto UI screenshot failed: ' + message) from error
        result = json.loads(completed.stdout)
        screenshot_path = scratch / 'screenshot.png'
        if not screenshot_path.is_file():
            raise RuntimeError('Perfetto UI runner returned without a screenshot: '
                               + completed.stdout[-2000:])
        png = screenshot_path.read_bytes()
        expected_api_request = (None if start_ns is None else {
            'timeStart': start_seconds, 'timeEnd': end_seconds,
            'viewPercentage': 1,
        })
        if result.get('ui_window_api_request') != expected_api_request:
            raise RuntimeError('Perfetto UI did not receive the expected timeStart/timeEnd request')
        displayed_window = _parse_displayed_window(result.get('copied_window'))

    result.update({
        'trace_sha256': _sha256(trace),
        'ui_archive_sha256': UI_ARCHIVE_SHA256,
        'playwright_version': PLAYWRIGHT_VERSION,
        'node_version': result['node_version'],
        'node_sha256': NODE_SHA256,
        'browser_binary_sha256': BROWSER_SHA256,
        'ui_window_request': None if start_ns is None else {
            'start_ns': start_ns, 'end_ns': end_ns,
            'start_seconds': start_seconds, 'end_seconds': end_seconds,
        },
        'ui_window_api_request': result['ui_window_api_request'],
        'displayed_window': displayed_window,
        'displayed_window_status': ('read_back_from_perfetto_ui'
                                    if displayed_window is not None
                                    else 'unavailable_from_perfetto_ui'),
        'selected_tracks': [] if tracks is None else [name.strip() for name in tracks],
        'selected_track_ids': track_ids,
        'track_ui_mapping': result.get('track_ui_mapping', {
            'status': 'unavailable', 'requested_track_ids': track_ids, 'tracks': [],
        }),
        'viewport_dimensions': {'width': viewport_width, 'height': viewport_height},
        'highlight_sql_sha256': (hashlib.sha256(highlight_sql.encode()).hexdigest()
                                 if highlight_sql is not None else None),
        'network_isolated': True,
    })
    return png, result
