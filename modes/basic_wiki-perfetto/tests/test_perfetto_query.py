import importlib
import json
from pathlib import Path
import re

import pytest


def query_module():
    return importlib.import_module('modes.basic_wiki-perfetto.perfetto_query')


@pytest.mark.parametrize('sql', [
    '', 'SELECT 1; SELECT 2', 'SELECT 1; -- second statement\nSELECT 2',
    'UPDATE slice SET name = "x"', 'SELECT 1 INTO output',
    'ATTACH DATABASE "/tmp/x" AS x', 'DROP TABLE slice',
    'INCLUDE PERFETTO MODULE /tmp/evil.sql',
    'CREATE TABLE x AS SELECT 1',
])
def test_rejects_multiple_statements_mutations_and_external_module_paths(sql):
    module = query_module()
    with pytest.raises(module.SQLValidationError):
        module.parse_statement(sql)


def test_accepts_one_select_and_packaged_module_statement():
    module = query_module()
    assert module.parse_statement("SELECT 'semi;colon' AS label /* ; */;").query == "SELECT 'semi;colon' AS label /* ; */"
    module_name = module.parse_statement('INCLUDE PERFETTO MODULE intervals.intersect;')
    assert module_name.kind == 'module'
    assert module.parse_statement('WITH q AS (SELECT 1 AS x) SELECT x FROM q;').kind == 'query'


def test_dispatcher_bounds_rows_and_echoes_profile_scope():
    module = query_module()

    class Service:
        def open(self, profile, scope_id=None):
            return type('Trace', (), {'scope_id': scope_id or 'trace-one',
                                      'trace_sha256': 'f' * 64,
                                      'catalog_entry': {
                                          'labels': {'rank': {'value': 'unknown'}},
                                          'input_paths': ['trace.json']}})()

        def query(self, trace, sql, **limits):
            assert 'LIMIT 3' in sql
            assert limits['max_rows'] == 3
            return type('Result', (), {
                'columns': ['name'],
                'rows': [['a'], ['b'], ['c']],
                'transport_truncated': False,
            })()

    profile = type('Profile', (), {'identity': {'event_id': 'session:7'}})()
    result = module.PerfettoQueryDispatcher(Service()).call(
        {'sql': 'SELECT name FROM slice', 'row_limit': 2, 'trace_scope': 'trace-one'}, profile)
    assert result['profile_event_id'] == 'session:7'
    assert result['candidate_sha256'] is None
    assert result['trace_scope'] == 'trace-one'
    assert result['trace_sha256'] == 'f' * 64
    assert result['scope_labels'] == {'rank': {'value': 'unknown'}}
    assert result['scope_input_paths'] == ['trace.json']
    assert result['rows'] == [['a'], ['b']]
    assert result['row_count'] == 2
    assert result['truncated'] is True
    assert result['result_status'] == 'truncated'
    assert result['truncation_reasons'] == ['row_limit']


def test_dispatcher_returns_scope_catalog_before_querying_multi_scope_profile():
    module = query_module()
    calls = []

    class Service:
        def catalog(self, profile):
            return [{'scope_id': 'scope-a', 'labels': {'rank': {'value': 'unknown'}}},
                    {'scope_id': 'scope-b', 'labels': {'rank': {'value': 'unknown'}}}]

        def open(self, profile, scope_id=None):
            calls.append(scope_id)
            error = importlib.import_module(
                'modes.basic_wiki-perfetto.trace_service').TraceScopeError(
                    'Profile contains multiple traces; choose an explicit trace_scope',
                    catalog=self.catalog(profile))
            raise error

    profile = type('Profile', (), {'identity': {
        'event_id': 'session:8', 'case_id': 'case', 'candidate_sha256': 'c' * 64}})()
    result = module.PerfettoQueryDispatcher(Service()).call(
        {'sql': 'SELECT 1'}, profile)
    assert result['status'] == 'scope_required'
    assert result['scopes'][0]['scope_id'] == 'scope-a'
    assert result['profile_event_id'] == 'session:8'
    assert calls == [None]


def test_dispatcher_returns_catalog_when_an_explicit_scope_is_stale():
    module = query_module()
    catalog = [{'scope_id': 'scope-a'}, {'scope_id': 'scope-b'}]

    class Service:
        def catalog(self, profile):
            return catalog

        def open(self, profile, scope_id=None):
            error = importlib.import_module(
                'modes.basic_wiki-perfetto.trace_service').TraceScopeError(
                    'trace_scope does not belong to the selected Profile', catalog=catalog)
            raise error

    profile = type('Profile', (), {'identity': {
        'event_id': 'session:10', 'case_id': 'case', 'candidate_sha256': 'f' * 64}})()
    result = module.PerfettoQueryDispatcher(Service()).call(
        {'sql': 'SELECT 1', 'trace_scope': 'stale'}, profile)
    assert result['status'] == 'scope_invalid'
    assert result['scopes'] == catalog


def test_dispatcher_returns_the_same_catalog_page_contract_for_a_cursor():
    module = query_module()
    page = {'scopes': [{'scope_id': 'scope-a'}], 'catalog_offset': 8,
            'catalog_page_size': 8, 'catalog_total': 10,
            'catalog_cursor': 'next', 'catalog_cursor_valid': True,
            'catalog_cursor_error': None}

    class Service:
        def catalog_page(self, profile, cursor=None):
            assert cursor == 'cursor'
            return page

        def open(self, profile, scope_id=None, catalog_cursor=None):
            pytest.fail('cursor paging must not open a trace')
            raise importlib.import_module(
                'modes.basic_wiki-perfetto.trace_service').TraceScopeError(
                    'Profile contains multiple traces; choose an explicit trace_scope',
                    catalog=page['scopes'], catalog_page=page)

    profile = type('Profile', (), {'identity': {
        'event_id': 'session:page', 'case_id': 'case',
        'candidate_sha256': 'a' * 64}})()
    result = module.PerfettoQueryDispatcher(Service()).call(
        {'sql': 'SELECT 1', 'catalog_cursor': 'cursor'}, profile)
    assert {key: result[key] for key in page} == page


def test_dispatcher_creates_session_local_bounded_analysis_table():
    module = query_module()
    observed = []

    class Service:
        def open(self, profile, scope_id=None):
            return type('Trace', (), {'scope_id': 'scope'})()

        def query(self, trace, sql, **limits):
            observed.append(sql)
            return type('Result', (), {'columns': [], 'rows': [], 'transport_truncated': False})()

    profile = type('Profile', (), {'identity': {'event_id': 'session:2'}})()
    module.PerfettoQueryDispatcher(Service()).call(
        {'sql': 'CREATE PERFETTO TABLE selected_slices AS SELECT ts, dur FROM slice'}, profile)
    assert 'CREATE PERFETTO TABLE selected_slices AS' in observed[0]
    assert 'LIMIT 100001' in observed[0]


def test_result_byte_limit_marks_truncation():
    module = query_module()

    class Service:
        def open(self, profile, scope_id=None):
            return type('Trace', (), {'scope_id': 'scope'})()

        def query(self, trace, sql, **limits):
            return type('Result', (), {
                'columns': ['value'],
                'rows': [['x' * 200], ['y' * 200]],
                'transport_truncated': False,
            })()

    profile = type('Profile', (), {'identity': {'event_id': 'session:2'}})()
    result = module.PerfettoQueryDispatcher(Service(), max_result_bytes=500).call(
        {'sql': 'SELECT 1', 'row_limit': 100}, profile)
    assert result['rows'] == []
    assert result['truncated'] is True
    assert result['result_status'] == 'truncated'
    assert result['truncation_reasons'] == ['result_bytes']
    assert result['response_bytes'] <= 500


def test_final_response_size_stays_within_the_byte_limit():
    module = query_module()

    class Service:
        def open(self, profile, scope_id=None):
            return type('Trace', (), {'scope_id': 'scope'})()

        def query(self, trace, sql, **limits):
            return type('Result', (), {
                'columns': ['value'], 'rows': [['one bounded row' * 2]],
                'transport_truncated': False,
            })()

    profile = type('Profile', (), {'identity': {'event_id': 'session:2'}})()
    args = {'sql': 'SELECT 1', 'row_limit': 1}
    baseline = module.PerfettoQueryDispatcher(Service()).call(args, profile)
    byte_limit = baseline['response_bytes'] - 1

    result = module.PerfettoQueryDispatcher(
        Service(), max_result_bytes=byte_limit).call(args, profile)

    serialized = json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
    assert len(serialized) <= byte_limit
    assert result['truncated'] is True
    assert result['truncation_reasons'] == ['result_bytes']
    assert result['response_bytes'] <= byte_limit
    assert len(serialized) == result['response_bytes']


def test_rejects_byte_limit_smaller_than_minimum_receipt():
    module = query_module()

    class Service:
        def open(self, profile, scope_id=None):
            return type('Trace', (), {'scope_id': 'scope'})()

        def query(self, trace, sql, **limits):
            return type('Result', (), {
                'columns': ['value'], 'rows': [['x']],
                'transport_truncated': False,
            })()

    profile = type('Profile', (), {'identity': {'event_id': 'session:2'}})()
    with pytest.raises(module.SQLValidationError, match='too small for response metadata'):
        module.PerfettoQueryDispatcher(Service(), max_result_bytes=100).call(
            {'sql': 'SELECT 1', 'trace_scope': 'scope'}, profile)


def test_rejects_cap_when_truncation_metadata_makes_empty_receipt_too_large():
    module = query_module()

    class Service:
        def open(self, profile, scope_id=None):
            return type('Trace', (), {'scope_id': 'scope'})()

        def query(self, trace, sql, **limits):
            return type('Result', (), {
                'columns': ['value'], 'rows': [['x' * 600]],
                'transport_truncated': False,
            })()

    profile = type('Profile', (), {'identity': {'event_id': 'session:2'}})()
    with pytest.raises(module.SQLValidationError, match='too small for response metadata'):
        module.PerfettoQueryDispatcher(Service(), max_result_bytes=420).call(
            {'sql': 'SELECT 1', 'trace_scope': 'scope'}, profile)


def test_dispatcher_reports_empty_status_elapsed_time_and_observed_window():
    module = query_module()

    class Service:
        def open(self, profile, scope_id=None):
            return type('Trace', (), {'scope_id': 'scope', 'trace_sha256': 'd' * 64})()

        def query(self, trace, sql, **limits):
            return type('Result', (), {
                'columns': ['ts', 'dur', 'name'],
                'rows': [['100', '5', 'a'], ['250', '10', 'b']],
                'transport_truncated': False,
            })()

    profile = type('Profile', (), {'identity': {
        'event_id': 'session:9', 'case_id': 'case', 'candidate_sha256': 'e' * 64}})()
    result = module.PerfettoQueryDispatcher(Service()).call(
        {'sql': 'SELECT ts, dur, name FROM slice', 'trace_scope': 'scope'}, profile)
    assert result['result_status'] == 'ok'
    assert result['observed_window_ns'] == {'start_ns': 100, 'end_ns': 260}
    assert isinstance(result['query_elapsed_ms'], int)
    assert result['response_bytes'] == len(
        json.dumps(result, ensure_ascii=False, allow_nan=False).encode())
    assert result['truncation_reasons'] == []


def test_observed_window_bounds_unknown_durations_at_their_start_and_reports_them():
    module = query_module()

    class Service:
        def open(self, profile, scope_id=None):
            return type('Trace', (), {'scope_id': 'scope', 'trace_sha256': 'a' * 64})()

        def query(self, trace, sql, **limits):
            return type('Result', (), {
                'columns': ['ts', 'dur', 'name'],
                'rows': [['100', '-1', 'open'], ['200', None, 'missing'],
                         ['bad-ts', '5', 'invalid timestamp'],
                         ['250', 'not-a-duration', 'invalid duration']],
                'transport_truncated': False,
            })()

    profile = type('Profile', (), {'identity': {'event_id': 'session:11'}})()
    result = module.PerfettoQueryDispatcher(Service()).call(
        {'sql': 'SELECT ts, dur, name FROM slice', 'trace_scope': 'scope'}, profile)

    assert result['observed_window_ns'] == {'start_ns': 100, 'end_ns': 250}
    assert result['observed_window_warnings'] == [
        {'kind': 'invalid_duration', 'rows': 1},
        {'kind': 'invalid_timestamp', 'rows': 1},
        {'kind': 'missing_duration', 'rows': 1},
        {'kind': 'negative_duration', 'rows': 1},
    ]


def test_observed_window_keeps_warning_when_all_timestamps_are_invalid():
    module = query_module()
    window, warnings = module._observed_window(
        ['ts', 'dur'], [['bad', '4'], [None, '5']])

    assert window is None
    assert warnings == [{'kind': 'invalid_timestamp', 'rows': 2}]


def test_observed_window_rejects_fractional_nanoseconds_without_truncating():
    module = query_module()
    window, warnings = module._observed_window(
        ['ts', 'dur'], [[100.5, 4], [200, 5.5], ['300.0', '2.0']])

    assert window == {'start_ns': 200, 'end_ns': 302}
    assert warnings == [
        {'kind': 'invalid_duration', 'rows': 1},
        {'kind': 'invalid_timestamp', 'rows': 1},
    ]


def test_observed_window_rejects_nanoseconds_outside_signed_64_bit_range():
    module = query_module()
    maximum = (1 << 63) - 1
    window, warnings = module._observed_window(
        ['ts', 'dur'], [
            [str(maximum + 1), '3'],
            ['10', str(maximum + 1)],
            [str(maximum - 1), '2'],
        ])

    assert window == {'start_ns': 10, 'end_ns': maximum - 1}
    assert warnings == [
        {'kind': 'invalid_duration', 'rows': 1},
        {'kind': 'invalid_timestamp', 'rows': 1},
        {'kind': 'window_overflow', 'rows': 1},
    ]


def test_archived_trace_supports_schema_modules_and_session_local_tables():
    root = Path(__file__).resolve().parents[3]
    archived = root / 'runs/stage5_profile_fill/stage5_profile_fill/deepseek_v4.sparse_attn_flash/20261114T191810Z_011b69486b5f'
    if not archived.is_dir():
        pytest.skip('the verified archived Profile is unavailable')
    profile = importlib.import_module('modes.basic_wiki-perfetto.profile').resolve_profile(archived)
    service_module = importlib.import_module('modes.basic_wiki-perfetto.trace_service')
    service = service_module.TraceService()
    dispatcher = query_module().PerfettoQueryDispatcher(service)
    try:
        inventory = dispatcher.call({'sql': 'SELECT * FROM slice LIMIT 0'}, profile)
        assert {'ts', 'dur', 'track_id', 'name'} <= set(inventory['columns'])
        scope = inventory['trace_scope']
        fractional = dispatcher.call(
            {'sql': 'SELECT 100.5 AS ts, 2.5 AS dur', 'trace_scope': scope}, profile)
        assert fractional['rows'] == [['100.500000', '2.500000']]
        assert fractional['observed_window_ns'] is None
        assert fractional['observed_window_warnings'] == [
            {'kind': 'invalid_timestamp', 'rows': 1},
        ]
        fractional_duration = dispatcher.call(
            {'sql': 'SELECT 100 AS ts, 2.5 AS dur', 'trace_scope': scope}, profile)
        assert fractional_duration['rows'] == [['100', '2.500000']]
        assert fractional_duration['observed_window_ns'] == {'start_ns': 100, 'end_ns': 100}
        assert fractional_duration['observed_window_warnings'] == [
            {'kind': 'invalid_duration', 'rows': 1},
        ]
        integral = dispatcher.call(
            {'sql': 'SELECT 100.0 AS ts, 2.0 AS dur', 'trace_scope': scope}, profile)
        assert integral['observed_window_ns'] == {'start_ns': 100, 'end_ns': 102}
        assert integral['observed_window_warnings'] == []
        maximum = (1 << 63) - 1
        overflow = dispatcher.call(
            {'sql': f'SELECT {maximum - 1} AS ts, 2 AS dur', 'trace_scope': scope}, profile)
        assert overflow['observed_window_ns'] == {
            'start_ns': maximum - 1, 'end_ns': maximum - 1}
        assert overflow['observed_window_warnings'] == [
            {'kind': 'window_overflow', 'rows': 1},
        ]
        dispatcher.call({'sql': 'INCLUDE PERFETTO MODULE intervals.intersect',
                         'trace_scope': scope}, profile)
        dispatcher.call({'sql': 'CREATE PERFETTO TABLE selected_slices AS SELECT ts, dur FROM slice',
                         'trace_scope': scope}, profile)
        count = dispatcher.call({'sql': 'SELECT COUNT(*) AS n FROM selected_slices',
                                 'trace_scope': scope}, profile)
        assert count['rows'] == [['946']]
        assert service.conversion_count == 1
        assert service.server_start_count == 1
        assert '--unshare-net' in service.active.sandbox_argv
        with pytest.raises(service_module.TraceProcessorError):
            dispatcher.call({'sql': "SELECT read_file('/etc/passwd')",
                             'trace_scope': scope}, profile)
    finally:
        service.close()


@pytest.mark.parametrize('case_id,expected_scopes', [
    ('deepseek_v4.sparse_attn_flash', 1),
    ('deepseek_v4.lm_head_tp2_flash', 2),
    ('deepseek_v4.prefill_moe_ep8_demo', 8),
    ('deepseek_v4_flash_dspark.prefill_layer_hca_flash', 4),
    ('deepseek_v4.moe_ep_ep4_flash', 4),
])
def test_every_skill_sql_example_executes_on_representative_profiles(case_id, expected_scopes):
    root = Path(__file__).resolve().parents[3]
    coverage = json.loads((root / 'modes/basic_wiki-tool/reports/stage5/evidence/'
                           'selected_coverage_audit.json').read_text())['cases']
    selected = coverage.get(case_id)
    if not selected or not Path(selected['selected_session_root']).is_dir():
        pytest.skip(f'the archived Profile for {case_id} is unavailable')
    guide = root / 'modes/basic_wiki-perfetto/knowledge/perfetto/references/perfetto-sql.md'
    examples = re.findall(r'```sql\s*\n(.*?)\n```', guide.read_text(), re.S)
    assert examples, 'the Agent-facing SQL reference must ship executable examples'
    profile_module = importlib.import_module('modes.basic_wiki-perfetto.profile')
    profile = profile_module.resolve_profile(
        selected['selected_session_root'], selected['selected_profile'], case_id=case_id)
    assert len(profile.artifact_paths('chip_swimlane_records.json')) == expected_scopes
    service_module = importlib.import_module('modes.basic_wiki-perfetto.trace_service')
    service = service_module.TraceService()
    dispatcher = query_module().PerfettoQueryDispatcher(service)
    try:
        catalog = service.catalog(profile)
        assert len(catalog) == expected_scopes
        scope = catalog[0]['scope_id']
        for sql in examples:
            result = dispatcher.call({'sql': sql, 'row_limit': 100,
                                      'trace_scope': scope}, profile)
            assert result['profile_event_id'] == profile.identity['event_id']
            assert result['candidate_sha256'] == profile.identity['candidate_sha256']
            assert result['trace_scope'] == scope
            assert result['trace_sha256']
            assert result['result_status'] in {'ok', 'empty', 'truncated'}
    finally:
        service.close()
