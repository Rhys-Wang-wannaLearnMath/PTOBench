"""Validate and bound the one-statement PerfettoSQL tool contract."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import importlib
import json
import re
import time


MAX_SQL_BYTES = 65536
MAX_ROWS = 1000
MAX_RESULT_BYTES = 32768
MAX_ANALYSIS_ROWS = 100000
MAX_SIGNED_NS = (1 << 63) - 1
_FORBIDDEN = {
    'ALTER', 'ANALYZE', 'ATTACH', 'BEGIN', 'COMMIT', 'DELETE', 'DETACH', 'DROP',
    'EXPORT', 'IMPORT', 'INSERT', 'INTO', 'PRAGMA', 'REINDEX', 'REPLACE',
    'ROLLBACK', 'SAVEPOINT', 'UPDATE', 'VACUUM', 'WRITEFILE', 'LOAD_EXTENSION',
}
_catalog = importlib.import_module('modes.basic_wiki-perfetto.trace_service')


class SQLValidationError(ValueError):
    """SQL is outside the supported read-only PerfettoSQL subset."""


@dataclass(frozen=True)
class ParsedStatement:
    kind: str
    sql: str
    query: str | None = None
    table_name: str | None = None


def _tokens(sql):
    tokens, index, depth = [], 0, 0
    while index < len(sql):
        char = sql[index]
        if char.isspace():
            index += 1
        elif sql.startswith('--', index):
            newline = sql.find('\n', index + 2)
            index = len(sql) if newline < 0 else newline + 1
        elif sql.startswith('/*', index):
            end = sql.find('*/', index + 2)
            if end < 0:
                raise SQLValidationError('unterminated SQL comment')
            index = end + 2
        elif char in "'\"`[":
            closing = ']' if char == '[' else char
            start = index
            index += 1
            while index < len(sql):
                if sql[index] == closing:
                    if index + 1 < len(sql) and sql[index + 1] == closing and closing != ']':
                        index += 2
                        continue
                    index += 1
                    break
                index += 1
            else:
                raise SQLValidationError('unterminated SQL quoted value')
            tokens.append((sql[start:index], 'quoted', depth, start, index))
        elif char.isalpha() or char == '_':
            start = index
            index += 1
            while index < len(sql) and (sql[index].isalnum() or sql[index] in '_$'):
                index += 1
            tokens.append((sql[start:index].upper(), 'word', depth, start, index))
        else:
            start = index
            if char == '(':
                tokens.append((char, 'symbol', depth, start, start + 1))
                depth += 1
            elif char == ')':
                depth -= 1
                if depth < 0:
                    raise SQLValidationError('unbalanced SQL parentheses')
                tokens.append((char, 'symbol', depth, start, start + 1))
            else:
                tokens.append((char, 'symbol', depth, start, start + 1))
            index += 1
    if depth != 0:
        raise SQLValidationError('unbalanced SQL parentheses')
    return tokens


def parse_statement(sql):
    if not isinstance(sql, str) or not sql.strip():
        raise SQLValidationError('sql must be nonempty text')
    if len(sql.encode('utf-8')) > MAX_SQL_BYTES:
        raise SQLValidationError('sql exceeds the 64 KiB limit')
    tokens = _tokens(sql)
    semicolons = [i for i, token in enumerate(tokens) if token[:2] == (';', 'symbol')]
    if len(semicolons) > 1 or (semicolons and semicolons[0] != len(tokens) - 1):
        raise SQLValidationError('exactly one SQL statement is allowed per call')
    if not tokens:
        raise SQLValidationError('sql must contain a statement')
    end = tokens[semicolons[0]][3] if semicolons else len(sql)
    statement = sql[:end].strip()
    tokens = tokens[:semicolons[0]] if semicolons else tokens
    words = [token[0] for token in tokens if token[1] == 'word']
    if _FORBIDDEN.intersection(words):
        raise SQLValidationError('SQL contains an unsupported or mutating operation')

    first = tokens[0][0] if tokens[0][1] == 'word' else ''
    if first == 'SELECT':
        return ParsedStatement('query', statement, statement)
    if first == 'WITH':
        if not any(token[0] == 'SELECT' and token[1] == 'word' and token[2] == 0
                   for token in tokens[1:]):
            raise SQLValidationError('WITH statements must end in a read-only SELECT')
        return ParsedStatement('query', statement, statement)
    if first == 'INCLUDE':
        values = [(token[0], token[1]) for token in tokens]
        if (len(values) < 5 or values[:3] != [('INCLUDE', 'word'), ('PERFETTO', 'word'),
                                              ('MODULE', 'word')]):
            raise SQLValidationError('only packaged INCLUDE PERFETTO MODULE statements are allowed')
        module_parts, expect_name = [], True
        for value, kind in values[3:]:
            if expect_name:
                if kind != 'word':
                    raise SQLValidationError('invalid Perfetto module name')
                module_parts.append(value)
            elif (value, kind) != ('.', 'symbol'):
                raise SQLValidationError('invalid Perfetto module name')
            expect_name = not expect_name
        if expect_name or not module_parts:
            raise SQLValidationError('invalid Perfetto module name')
        return ParsedStatement('module', statement)
    if first == 'CREATE':
        if (len(tokens) < 6 or [token[0] for token in tokens[:3]] !=
                ['CREATE', 'PERFETTO', 'TABLE'] or tokens[3][1] not in ('word', 'quoted') or
                tokens[4][0] != 'AS' or tokens[4][1] != 'word'):
            raise SQLValidationError('only CREATE PERFETTO TABLE name AS SELECT is allowed')
        query_tokens = tokens[5:]
        query_start = query_tokens[0]
        if query_start[0] not in ('SELECT', 'WITH') or query_start[1] != 'word':
            raise SQLValidationError('Perfetto analysis tables must be created from a SELECT')
        if query_start[0] == 'WITH' and not any(token[0] == 'SELECT' and token[1] == 'word'
                                                 and token[2] == 0 for token in query_tokens[1:]):
            raise SQLValidationError('analysis-table WITH query must end in a SELECT')
        query = sql[query_start[3]:end].strip()
        table_name = sql[tokens[3][3]:tokens[3][4]].strip('`"[]')
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_$]*', table_name):
            raise SQLValidationError('analysis-table name must be a simple identifier')
        return ParsedStatement('table', statement, query, table_name)
    raise SQLValidationError('only SELECT, WITH SELECT, INCLUDE PERFETTO MODULE, and CREATE PERFETTO TABLE are supported')


class PerfettoQueryDispatcher:
    def __init__(self, trace_service, *, max_result_bytes=MAX_RESULT_BYTES,
                 max_analysis_rows=MAX_ANALYSIS_ROWS):
        self.trace_service = trace_service
        self.max_result_bytes = max_result_bytes
        self.max_analysis_rows = max_analysis_rows

    def call(self, arguments, profile):
        parsed = parse_statement(arguments.get('sql'))
        row_limit = arguments.get('row_limit', 100)
        if type(row_limit) is not int or not 1 <= row_limit <= MAX_ROWS:
            raise SQLValidationError('row_limit must be an integer from 1 through 1000')
        scope_id = arguments.get('trace_scope')
        if scope_id is not None and (not isinstance(scope_id, str) or not scope_id):
            raise SQLValidationError('trace_scope must be nonempty text')
        catalog_cursor = arguments.get('catalog_cursor')
        if catalog_cursor is not None and (
                not isinstance(catalog_cursor, str) or not 1 <= len(catalog_cursor) <= 1024):
            raise SQLValidationError('catalog_cursor must be nonempty text up to 1024 characters')
        if scope_id is not None and catalog_cursor is not None:
            raise SQLValidationError('trace_scope and catalog_cursor cannot be used together')
        if catalog_cursor is not None:
            page = _catalog.catalog_page_for(self.trace_service, profile, catalog_cursor)
            status = 'scope_required' if page['catalog_cursor_valid'] else 'scope_catalog_invalid'
            message = (page['catalog_cursor_error'] or
                       'Choose an explicit trace_scope from the catalog page')
            return _catalog.scope_catalog_response(profile, page, status, message)
        try:
            trace = self.trace_service.open(profile, scope_id)
        except Exception as error:
            catalog = getattr(error, 'catalog', None)
            if catalog:
                status = 'scope_required' if scope_id is None else 'scope_invalid'
                page = _catalog.catalog_page_for(self.trace_service, profile, fallback=catalog)
                return _catalog.scope_catalog_response(profile, page, status, str(error))
            raise
        query_started = time.perf_counter()
        if parsed.kind == 'query':
            sql = f'SELECT * FROM (\n{parsed.query}\n) LIMIT {row_limit + 1};'
            result = self.trace_service.query(trace, sql, max_rows=row_limit + 1,
                                              max_bytes=self.max_result_bytes * 2)
            rows = result.rows[:row_limit]
            truncated = result.transport_truncated or len(result.rows) > row_limit
            truncation_reasons = []
            if result.transport_truncated:
                truncation_reasons.append('transport_limit')
            if len(result.rows) > row_limit:
                truncation_reasons.append('row_limit')
        elif parsed.kind == 'table':
            sql = (f'CREATE PERFETTO TABLE {parsed.table_name} AS '
                   f'SELECT * FROM (\n{parsed.query}\n) LIMIT {self.max_analysis_rows + 1};')
            self.trace_service.query(trace, sql, max_rows=1, max_bytes=1024)
            result = self.trace_service.query(
                trace, f'SELECT COUNT(*) AS analysis_rows FROM "{parsed.table_name}";',
                max_rows=1, max_bytes=1024)
            rows = result.rows
            truncated = bool(rows and int(rows[0][0]) > self.max_analysis_rows)
            truncation_reasons = ['analysis_row_limit'] if truncated else []
        else:
            result = self.trace_service.query(trace, parsed.sql, max_rows=1, max_bytes=1024)
            rows, truncated = result.rows, result.transport_truncated
            truncation_reasons = ['transport_limit'] if result.transport_truncated else []
        payload = {
            'profile_event_id': profile.identity['event_id'],
            'candidate_sha256': profile.identity.get('candidate_sha256'),
            'trace_scope': trace.scope_id,
            'trace_sha256': getattr(trace, 'trace_sha256', None),
            'query_sha256': hashlib.sha256(parsed.sql.encode()).hexdigest(),
            'columns': result.columns,
            'rows': [],
            'row_count': 0,
            'truncated': truncated,
            'truncation_reasons': truncation_reasons,
            'result_status': 'empty' if not rows else 'ok',
            'observed_window_ns': None,
            'observed_window_warnings': [],
            'query_elapsed_ms': 0,
            'response_bytes': 0,
        }
        catalog_entry = getattr(trace, 'catalog_entry', None)
        if isinstance(catalog_entry, dict):
            payload['scope_labels'] = catalog_entry.get('labels', {})
            payload['scope_input_paths'] = catalog_entry.get('input_paths', [])
            payload['scope_label_source'] = catalog_entry.get('label_source')
            payload['conversion_status'] = catalog_entry.get('conversion_status')
        if parsed.kind == 'table':
            payload['analysis_table'] = parsed.table_name
            payload['columns'] = ['analysis_rows']
        payload['query_elapsed_ms'] = max(
            0, int((time.perf_counter() - query_started) * 1000))
        if len(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()) > self.max_result_bytes:
            payload['rows'] = []
            payload['row_count'] = 0
            payload['truncated'] = True
            payload['truncation_reasons'] = ['result_bytes']
            payload['result_status'] = 'truncated'
            _set_response_bytes(payload)
            if payload['response_bytes'] > self.max_result_bytes:
                raise SQLValidationError(
                    'max_result_bytes is too small for response metadata '
                    f'({payload["response_bytes"]} bytes required)')
            return payload
        for row in rows:
            candidate = {**payload, 'rows': [*payload['rows'], row],
                         'row_count': len(payload['rows']) + 1}
            if len(json.dumps(candidate, ensure_ascii=False, allow_nan=False).encode()) > self.max_result_bytes:
                payload['truncated'] = True
                if 'result_bytes' not in payload['truncation_reasons']:
                    payload['truncation_reasons'].append('result_bytes')
                break
            payload = candidate
        (payload['observed_window_ns'],
         payload['observed_window_warnings']) = _observed_window(
             result.columns, payload['rows'])
        if payload['truncated']:
            payload['result_status'] = 'truncated'
        _set_response_bytes(payload)
        while payload['response_bytes'] > self.max_result_bytes and payload['rows']:
            payload['rows'].pop()
            payload['row_count'] = len(payload['rows'])
            payload['truncated'] = True
            payload['result_status'] = 'truncated'
            if 'result_bytes' not in payload['truncation_reasons']:
                payload['truncation_reasons'].append('result_bytes')
            (payload['observed_window_ns'],
             payload['observed_window_warnings']) = _observed_window(
                result.columns, payload['rows'])
            _set_response_bytes(payload)
        if payload['response_bytes'] > self.max_result_bytes:
            raise SQLValidationError(
                'max_result_bytes is too small for response metadata '
                f'({payload["response_bytes"]} bytes required)')
        return payload

    def close(self):
        self.trace_service.close()


def _set_response_bytes(payload):
    """Record the encoded size, including the response_bytes field itself."""
    for _ in range(3):
        size = len(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode())
        if payload['response_bytes'] == size:
            return
        payload['response_bytes'] = size


def _observed_window(columns, rows):
    names = {str(column).lower(): index for index, column in enumerate(columns)}
    if 'ts' not in names or 'dur' not in names:
        return None, []
    intervals = []
    warnings = {}
    for row in rows:
        try:
            ts = _integer_nanoseconds(row[names['ts']])
            if ts is None:
                raise ValueError
        except (IndexError, TypeError, ValueError):
            warnings['invalid_timestamp'] = warnings.get('invalid_timestamp', 0) + 1
            continue
        raw_dur = row[names['dur']] if len(row) > names['dur'] else None
        if raw_dur is None or raw_dur == '':
            warnings['missing_duration'] = warnings.get('missing_duration', 0) + 1
            dur = 0
        else:
            dur = _integer_nanoseconds(raw_dur)
            if dur is None:
                warnings['invalid_duration'] = warnings.get('invalid_duration', 0) + 1
                dur = 0
            if dur < 0:
                warnings['negative_duration'] = warnings.get('negative_duration', 0) + 1
                dur = 0
        end = ts + dur
        if end > MAX_SIGNED_NS:
            warnings['window_overflow'] = warnings.get('window_overflow', 0) + 1
            end = ts
        intervals.append((ts, end))
    warning_rows = [{'kind': kind, 'rows': warnings[kind]} for kind in sorted(warnings)]
    if not intervals:
        return None, warning_rows
    return ({'start_ns': min(start for start, _ in intervals),
             'end_ns': max(end for _, end in intervals)},
            warning_rows)


def _integer_nanoseconds(value):
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    if (not number.is_finite() or number != number.to_integral_value()
            or not -(1 << 63) <= number <= MAX_SIGNED_NS):
        return None
    return int(number)
