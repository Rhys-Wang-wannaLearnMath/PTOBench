"""Official Perfetto UI capture for one verified converted Profile trace."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import uuid
import grp
from decimal import Decimal, InvalidOperation

import file_tree

ui_runtime = importlib.import_module('modes.basic_wiki-perfetto.ui_runtime')
MAX_TRACKS = 32
MAX_HIGHLIGHT_ROWS = 1000
MAX_WINDOW_NS = (1 << 63) - 1
MAX_RENDER_FILES = 128
MAX_RENDER_BYTES = 64 * 1024 * 1024
parse_statement = importlib.import_module(
    'modes.basic_wiki-perfetto.perfetto_query').parse_statement
catalog_contract = importlib.import_module('modes.basic_wiki-perfetto.trace_service')


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _sql_int(value):
    if value in (None, '', '[NULL]'):
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    if (not number.is_finite() or number != number.to_integral_value()
            or number < -(1 << 63) or number > MAX_WINDOW_NS):
        return None
    return int(number)


def _track_inventory(rows):
    inventory = []
    for row in rows:
        item = {
            'track_id': row[0],
            'name': row[1],
            'name_source': row[2],
            'type': row[3],
            'parent_track_id': None if row[4] in (None, '', '[NULL]') else row[4],
            'same_name_count': int(row[11]),
        }
        if any(value not in (None, '', '[NULL]') for value in row[5:8]):
            item['thread'] = {
                'utid': None if row[5] in (None, '', '[NULL]') else row[5],
                'tid': None if row[6] in (None, '', '[NULL]') else row[6],
                'name': None if row[7] in (None, '', '[NULL]') else row[7],
            }
        if any(value not in (None, '', '[NULL]') for value in row[8:11]):
            item['process'] = {
                'upid': None if row[8] in (None, '', '[NULL]') else row[8],
                'pid': None if row[9] in (None, '', '[NULL]') else row[9],
                'name': None if row[10] in (None, '', '[NULL]') else row[10],
            }
        inventory.append(item)
    return inventory


def _png_dimensions(data):
    if len(data) < 24 or data[:8] != b'\x89PNG\r\n\x1a\n':
        return None
    width, height = struct.unpack('>II', data[16:24])
    return {'width': width, 'height': height} if width and height else None


def _check_render_capacity(output_dir, *, add_files=0, add_bytes=0):
    with file_tree.open_directory(output_dir, create=True) as descriptor:
        os.fchown(descriptor, -1, grp.getgrnam('ptobench-share').gr_gid)
        os.fchmod(descriptor, 0o750)
        files, current_bytes = 0, 0
        for name in os.listdir(descriptor):
            final_artifact = (name.startswith('swimlane_')
                              and name.endswith(('.png', '.json')))
            temporary_artifact = (name.startswith('.swimlane_')
                                  and '.write_' in name
                                  and name.rsplit('.write_', 1)[0].endswith(('.png', '.json')))
            if not final_artifact and not temporary_artifact:
                continue
            try:
                info = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
            except FileNotFoundError:
                continue
            files += 1
            if stat.S_ISREG(info.st_mode):
                current_bytes += info.st_size
        if (files + add_files > MAX_RENDER_FILES
                or current_bytes + add_bytes > MAX_RENDER_BYTES):
            raise ValueError(
                f'render output limit reached ({files} files, {current_bytes} bytes); '
                'remove old Mode-generated PNG/sidecar files before rendering again')


def _publish(path, data):
    with file_tree.open_parent(path) as (parent, name):
        temporary = f'.{name}.write_{uuid.uuid4().hex}'
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=parent)
        try:
            with os.fdopen(os.dup(descriptor), 'wb') as stream:
                stream.write(data)
                stream.flush()
            os.fchown(descriptor, -1, grp.getgrnam('ptobench-share').gr_gid)
            os.fchmod(descriptor, 0o640)
            os.fsync(descriptor)
            os.replace(temporary, name, src_dir_fd=parent, dst_dir_fd=parent)
            os.fsync(parent)
        finally:
            os.close(descriptor)
            try:
                os.unlink(temporary, dir_fd=parent)
            except FileNotFoundError:
                pass


class SwimlaneRenderer:
    def __init__(self, trace_service, workspace, query_dispatcher=None):
        self.trace_service = trace_service
        self.workspace = Path(workspace)
        self.query_dispatcher = query_dispatcher

    @staticmethod
    def _validate(arguments):
        start_ns, end_ns = arguments.get('start_ns'), arguments.get('end_ns')
        viewport_width = arguments.get('viewport_width', 1280)
        viewport_height = arguments.get('viewport_height', 720)
        if (start_ns is None) != (end_ns is None):
            raise ValueError('start_ns and end_ns must be provided together')
        if start_ns is not None and (
                type(start_ns) is not int or type(end_ns) is not int
                or not -(1 << 63) <= start_ns < end_ns <= MAX_WINDOW_NS):
            raise ValueError('time window must be ordered signed 64-bit nanoseconds')
        tracks = arguments.get('tracks', [])
        if (not isinstance(tracks, list) or len(tracks) > MAX_TRACKS
                or any(not isinstance(name, str) or not name.strip() or len(name) > 200
                       or any(ord(char) < 32 or ord(char) == 127 for char in name)
                       for name in tracks)):
            raise ValueError('tracks must contain at most 32 nonempty track names')
        track_ids = arguments.get('track_ids', [])
        if (not isinstance(track_ids, list) or len(track_ids) > MAX_TRACKS
                or any(not isinstance(track_id, str)
                       or not re.fullmatch(r'[0-9]{1,19}', track_id)
                       or int(track_id) >= (1 << 63)
                       for track_id in track_ids)):
            raise ValueError('track_ids must contain at most 32 non-negative decimal SQL track IDs')
        if (type(viewport_width) is not int or type(viewport_height) is not int
                or not 1280 <= viewport_width <= 1920
                or not 720 <= viewport_height <= 1080):
            raise ValueError('viewport must be between 1280x720 and 1920x1080')
        tracks = list(dict.fromkeys(name.strip() for name in tracks))
        track_ids = list(dict.fromkeys(str(int(track_id)) for track_id in track_ids))
        if len(track_ids) + len(tracks) > MAX_TRACKS:
            raise ValueError('at most 32 distinct tracks may be selected')
        return start_ns, end_ns, tracks, track_ids, viewport_width, viewport_height

    def call(self, arguments, profile):
        (requested_start, requested_end, tracks, requested_track_ids,
         viewport_width, viewport_height) = self._validate(arguments)
        view_kind = 'focus' if requested_start is not None else 'overview'
        readability_hint = (
            'request 1920x1080 for denser labels'
            if view_kind == 'focus' and (viewport_width, viewport_height) == (1280, 720)
            else None)
        scope_id = arguments.get('trace_scope')
        if scope_id is not None and (not isinstance(scope_id, str) or not scope_id):
            raise ValueError('trace_scope must be nonempty text')
        catalog_cursor = arguments.get('catalog_cursor')
        if catalog_cursor is not None and (
                not isinstance(catalog_cursor, str) or not 1 <= len(catalog_cursor) <= 1024):
            raise ValueError('catalog_cursor must be nonempty text up to 1024 characters')
        if scope_id is not None and catalog_cursor is not None:
            raise ValueError('trace_scope and catalog_cursor cannot be used together')
        if catalog_cursor is not None:
            page = catalog_contract.catalog_page_for(
                self.trace_service, profile, catalog_cursor)
            status = 'scope_required' if page['catalog_cursor_valid'] else 'scope_catalog_invalid'
            message = (page['catalog_cursor_error'] or
                       'Choose an explicit trace_scope from the catalog page')
            return catalog_contract.scope_catalog_response(profile, page, status, message)
        try:
            trace = self.trace_service.open(profile, scope_id)
        except Exception as error:
            catalog = getattr(error, 'catalog', None)
            if catalog:
                status = 'scope_required' if scope_id is None else 'scope_invalid'
                page = catalog_contract.catalog_page_for(
                    self.trace_service, profile, fallback=catalog)
                return catalog_contract.scope_catalog_response(
                    profile, page, status, str(error))
            raise
        highlight_sql = arguments.get('highlight_sql')
        highlight_result = None
        highlight_track_ids = None
        highlight_track_id_unmapped_rows = 0
        if highlight_sql is not None:
            parsed = parse_statement(highlight_sql)
            limit = re.search(r'\bLIMIT\s+([0-9]+)\s*;?\s*$', parsed.sql, re.IGNORECASE)
            if parsed.kind != 'query' or limit is None or not 1 <= int(limit.group(1)) <= MAX_HIGHLIGHT_ROWS:
                raise ValueError('highlight_sql must be one SELECT with a final LIMIT from 1 to 1000')
            if self.query_dispatcher is None:
                raise ValueError('bounded SQL highlighting requires the Trace Processor query dispatcher')
            checked = self.query_dispatcher.call(
                {'sql': parsed.sql, 'row_limit': MAX_HIGHLIGHT_ROWS, 'trace_scope': trace.scope_id},
                profile)
            highlight_result = checked
            if (checked['profile_event_id'] != profile.identity['event_id']
                    or checked['trace_scope'] != trace.scope_id
                    or checked['trace_sha256'] != getattr(trace, 'trace_sha256', None)):
                raise ValueError('highlight SQL result does not match the selected Profile trace')
            highlight_columns = [column.lower() for column in checked['columns']]
            if not {'ts', 'dur', 'name'}.issubset(set(highlight_columns)):
                raise ValueError('highlight_sql must return ts, dur, and name columns')
            if 'track_id' in highlight_columns:
                track_id_column = highlight_columns.index('track_id')
                highlight_track_ids = []
                for row in checked['rows']:
                    try:
                        track_id = _sql_int(row[track_id_column])
                    except (IndexError, TypeError, ValueError):
                        track_id = None
                    if track_id is None or track_id < 0 or track_id >= (1 << 63):
                        highlight_track_id_unmapped_rows += 1
                        continue
                    highlight_track_ids.append(str(track_id))
                highlight_track_ids = list(dict.fromkeys(highlight_track_ids))
                if len(highlight_track_ids) > MAX_TRACKS:
                    raise ValueError(
                        'highlight_sql returned more than 32 distinct track IDs; narrow its rows')
        bounds = self.trace_service.query(
            trace, 'SELECT MIN(s.ts) AS trace_start_ns, MAX(s.ts + s.dur) AS trace_end_ns '
            'FROM slice s WHERE s.dur > 0;', max_rows=2, max_bytes=1024)
        trace_start = _sql_int(bounds.rows[0][0]) if bounds.rows else None
        trace_end = _sql_int(bounds.rows[0][1]) if bounds.rows else None
        track_result = self.trace_service.query(
            trace,
            "SELECT t.id AS track_id, "
            "COALESCE(NULLIF(t.name, ''), NULLIF(th.name, ''), NULLIF(p.name, ''), "
            "t.type, 'track') AS track_name, "
            "CASE WHEN NULLIF(t.name, '') IS NOT NULL THEN 'track.name' "
            "WHEN NULLIF(th.name, '') IS NOT NULL THEN 'thread.name' "
            "WHEN NULLIF(p.name, '') IS NOT NULL THEN 'process.name' ELSE 'track.type' END "
            'AS name_source, t.type, t.parent_id, tt.utid, th.tid, th.name AS thread_name, '
            'COALESCE(th.upid, pt.upid) AS upid, p.pid, p.name AS process_name, '
            'COUNT(*) OVER (PARTITION BY COALESCE(NULLIF(t.name, \'\'), '
            'NULLIF(th.name, \'\'), NULLIF(p.name, \'\'), t.type, \'track\')) '
            'AS same_name_count '
            'FROM track t LEFT JOIN thread_track tt ON t.id = tt.id '
            'LEFT JOIN thread th ON tt.utid = th.utid '
            'LEFT JOIN process_track pt ON t.id = pt.id '
            'LEFT JOIN process p ON p.upid = COALESCE(th.upid, pt.upid) '
            'ORDER BY track_name, track_id LIMIT 1001;',
            max_rows=1001, max_bytes=131072)
        track_rows = track_result.rows
        track_inventory_truncated = (getattr(track_result, 'transport_truncated', False)
                                     or len(track_rows) > 1000)
        track_rows = track_rows[:1000]
        track_inventory = _track_inventory(track_rows)
        available_tracks = {}
        for item in track_inventory:
            available_tracks.setdefault(item['name'], []).append(item)

        def summarize_tracks(name, items):
            return {'name': name,
                    'count': max(item['same_name_count'] for item in items),
                    'track_ids': list(dict.fromkeys(item['track_id'] for item in items))}

        resolved_tracks = []
        resolved_track_ids = {}
        approximate_tracks = {}
        approximate_track_ids = {}
        ambiguous_tracks = {}
        missing_tracks = []
        unverified_tracks = []
        selected_track_ids = [*requested_track_ids, *(highlight_track_ids or [])]
        available_track_ids = {item['track_id']: item for item in track_inventory}
        missing_requested_track_ids = []
        unverified_track_ids = []
        for track_id in requested_track_ids:
            if track_id in available_track_ids:
                continue
            if track_inventory_truncated:
                unverified_track_ids.append(track_id)
            else:
                missing_requested_track_ids.append(track_id)
        for name in tracks:
            exact = available_tracks.get(name, [])
            matches = [(track_name, items) for track_name, items in available_tracks.items()
                       if name in track_name]
            has_duplicate_names = any(
                max(item['same_name_count'] for item in items) > 1
                for _, items in matches)
            if exact and max(item['same_name_count'] for item in exact) == 1:
                resolved_tracks.append(name)
                resolved_track_ids[name] = exact[0]['track_id']
                selected_track_ids.append(exact[0]['track_id'])
            elif len(matches) > 1 or has_duplicate_names or exact:
                ambiguous_tracks[name] = [summarize_tracks(track_name, items)
                                          for track_name, items in matches]
            elif track_inventory_truncated:
                unverified_tracks.append(name)
            elif matches:
                track_name, items = matches[0]
                approximate_tracks[name] = track_name
                approximate_track_ids[name] = items[0]['track_id']
                selected_track_ids.append(items[0]['track_id'])
            else:
                missing_tracks.append(name)

        selected_track_ids = list(dict.fromkeys(selected_track_ids))
        if len(selected_track_ids) > MAX_TRACKS:
            raise ValueError('at most 32 distinct tracks may be selected')

        if requested_start is None:
            start_ns, end_ns = trace_start, trace_end
            if start_ns is None or end_ns is None or start_ns >= end_ns:
                start_ns, end_ns = 0, 1_000_000
        else:
            start_ns, end_ns = requested_start, requested_end
            if trace_start is not None and trace_end is not None:
                start_ns = max(start_ns, trace_start)
                end_ns = min(end_ns, trace_end)
                if start_ns >= end_ns:
                    raise ValueError('requested time window does not overlap the selected trace')

        trace_path = Path(trace.trace_path)
        if trace_path.is_symlink() or not stat.S_ISREG(trace_path.stat().st_mode):
            raise ValueError('converted trace must be a regular, non-symlink file')
        trace_hash = _digest(trace_path)
        if getattr(trace, 'trace_sha256', trace_hash) != trace_hash:
            raise RuntimeError('converted trace hash does not match the Trace Processor session')
        output_dir = self.workspace / '.mode_resources' / 'perfetto_rendered'
        _check_render_capacity(output_dir, add_files=2)
        capture_arguments = {
            'start_ns': start_ns, 'end_ns': end_ns,
            'track_ids': selected_track_ids,
            'highlight_sql': highlight_sql,
        }
        if (viewport_width, viewport_height) != (1280, 720):
            capture_arguments.update(viewport_width=viewport_width,
                                     viewport_height=viewport_height)
        png, capture = ui_runtime.capture_screenshot(trace_path, **capture_arguments)
        track_ui_mapping = capture.get('track_ui_mapping', {
            'status': 'unavailable', 'requested_track_ids': selected_track_ids, 'tracks': [],
        })
        if track_ui_mapping.get('status') == 'available':
            mapped_track_statuses = {item['track_id']: item['status']
                                     for item in track_ui_mapping.get('tracks', [])}
            unverified_track_ids = [track_id for track_id in unverified_track_ids
                                    if mapped_track_statuses.get(track_id)
                                    not in ('resolved', 'not_visible')]
        missing_tracks = list(dict.fromkeys(
            [*missing_tracks, *capture.get('missing_tracks', [])]))
        if _digest(trace_path) != trace_hash:
            raise RuntimeError('converted trace changed during UI rendering')
        screenshot_hash = hashlib.sha256(png).hexdigest()
        screenshot_dimensions = _png_dimensions(png)
        event_id = profile.identity['event_id']
        render_id = uuid.uuid4().hex
        catalog_entry = getattr(trace, 'catalog_entry', None)
        filename = f'swimlane_{render_id}'
        image_path = output_dir / f'{filename}.png'
        metadata_path = output_dir / f'{filename}.json'
        metadata = {
            'render_id': render_id,
            'profile_event_id': event_id,
            'case_id': profile.identity['case_id'],
            'candidate_sha256': profile.identity.get('candidate_sha256'),
            'candidate_sha256_prefix': profile.identity['candidate_sha256'][:16],
            'trace_scope': trace.scope_id,
            'trace_sha256': trace_hash,
            'conversion_status': (catalog_entry.get('conversion_status')
                                  if isinstance(catalog_entry, dict) else 'converted'),
            'scope_labels': (catalog_entry.get('labels', {})
                             if isinstance(catalog_entry, dict) else {}),
            'scope_input_paths': (catalog_entry.get('input_paths', [])
                                  if isinstance(catalog_entry, dict) else []),
            'scope_label_source': (catalog_entry.get('label_source')
                                   if isinstance(catalog_entry, dict) else None),
            'ui_build': capture['ui_build'],
            'view_kind': view_kind,
            'readability_hint': readability_hint,
            'viewport_dimensions': capture.get(
                'viewport_dimensions', {'width': viewport_width, 'height': viewport_height}),
            'requested_window_ns': ({'start_ns': requested_start, 'end_ns': requested_end}
                                    if requested_start is not None else None),
            'ui_window_request': capture.get('ui_window_request'),
            'ui_window_api_request': capture.get('ui_window_api_request'),
            'displayed_window': capture.get('displayed_window'),
            'displayed_window_status': capture.get(
                'displayed_window_status', 'unavailable_from_perfetto_ui'),
            'tracks': tracks,
            'requested_track_ids': requested_track_ids,
            'selected_track_ids': selected_track_ids,
            'missing_track_ids': missing_requested_track_ids,
            'unverified_track_ids': unverified_track_ids,
            'track_ui_mapping': track_ui_mapping,
            'track_inventory': track_inventory,
            'track_inventory_status': ('truncated' if track_inventory_truncated else 'complete'),
            'track_inventory_truncated': track_inventory_truncated,
            'track_inventory_row_count': len(track_inventory),
            'resolved_tracks': resolved_tracks,
            'resolved_track_ids': resolved_track_ids,
            'approximate_tracks': approximate_tracks,
            'approximate_track_ids': approximate_track_ids,
            'ambiguous_tracks': ambiguous_tracks,
            'missing_tracks': missing_tracks,
            'unverified_tracks': unverified_tracks,
            'highlight_sql_sha256': (highlight_result.get('query_sha256')
                                     if highlight_result is not None
                                     else capture.get('highlight_sql_sha256')),
            'highlight_track_ids': highlight_track_ids,
            'highlight_track_id_unmapped_rows': highlight_track_id_unmapped_rows,
            'highlight_row_count': (highlight_result.get('row_count')
                                    if highlight_result is not None else None),
            'highlight_truncated': (highlight_result.get('truncated')
                                    if highlight_result is not None else None),
            'screenshot_dimensions': screenshot_dimensions,
            'screenshot_sha256': screenshot_hash,
            'image_path': str(image_path),
        }
        metadata_bytes = (json.dumps(metadata, ensure_ascii=False,
                                     allow_nan=False, indent=2) + '\n').encode()
        _check_render_capacity(output_dir, add_files=2,
                               add_bytes=len(png) + len(metadata_bytes))
        _publish(image_path, png)
        _publish(metadata_path, metadata_bytes)
        return {
            **metadata,
            'image_path': str(image_path),
            'metadata_path': str(metadata_path),
            'message': f'Perfetto UI PNG ready at {image_path}; use Pi read on this path.',
            'image_format': 'PNG',
        }
