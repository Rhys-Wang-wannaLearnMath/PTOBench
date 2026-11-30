"""Replay selected existing combined Profiles without hardware actions."""
import argparse
import hashlib
import importlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
MODE = ROOT / 'modes/basic_wiki-perfetto'
COVERAGE = ROOT / 'modes/basic_wiki-tool/reports/stage5/evidence/selected_coverage_audit.json'
REPORTS = MODE / 'reports/acceptance/stage3'


def _save(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + '\n')
    temporary.replace(path)


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _implementation_digest():
    paths = [MODE / name for name in (
        'trace_service.py', 'perfetto_query.py', 'renderer.py', 'ui_runtime.py')]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def replay(split, output, *, limit=None, resume=True):
    sys.path.insert(0, str(ROOT / 'evaluator'))
    profile_module = importlib.import_module('modes.basic_wiki-perfetto.profile')
    service_module = importlib.import_module('modes.basic_wiki-perfetto.trace_service')
    query_module = importlib.import_module('modes.basic_wiki-perfetto.perfetto_query')
    renderer_module = importlib.import_module('modes.basic_wiki-perfetto.renderer')
    selected = json.loads(COVERAGE.read_text())['cases']
    cases = [(case_id, case) for case_id, case in sorted(selected.items())
             if split == 'all' or case['split'] == split]
    if limit is not None:
        cases = cases[:limit]

    implementation_sha256 = _implementation_digest()
    result = {'schema_version': 1, 'split': split, 'hardware_actions': 0,
              'implementation_sha256': implementation_sha256,
              'source': str(COVERAGE.relative_to(ROOT)), 'profiles': {}}
    output = Path(output)
    if resume and output.is_file():
        previous = json.loads(output.read_text())
        if (previous.get('split') == split and previous.get('source') == result['source']
                and previous.get('implementation_sha256') == implementation_sha256):
            result['profiles'] = previous.get('profiles', {})

    for case_id, case in cases:
        if case_id in result['profiles'] and result['profiles'][case_id].get('complete'):
            continue
        archive = profile_module.resolve_profile(
            case['selected_session_root'], case['selected_profile'], case_id=case_id)
        catalog_service = service_module.TraceService()
        catalog = catalog_service.catalog(archive)
        catalog_service.close()
        profile_result = {
            'profile_event_id': archive.identity['event_id'],
            'case_id': case_id,
            'split': case['split'],
            'candidate_sha256': archive.identity['candidate_sha256'],
            'device_count': case.get('device_count'),
            'scopes': {},
            'complete': False,
        }
        result['profiles'][case_id] = profile_result
        _save(output, result)

        for entry in catalog:
            scope_id = entry['scope_id']
            prior = profile_result['scopes'].get(scope_id)
            if prior and prior.get('complete'):
                continue
            scope_result = {
                'catalog': entry,
                'conversion_status': entry['conversion_status'],
                'query_status': 'not_run',
                'render_status': 'not_run',
                'hardware_actions': 0,
            }
            profile_result['scopes'][scope_id] = scope_result
            _save(output, result)
            if entry['conversion_status'] == 'input_error':
                scope_result.update(query_status='blocked_by_input_error',
                                    render_status='blocked_by_input_error', complete=True)
                _save(output, result)
                continue

            scratch = Path(tempfile.mkdtemp(prefix='stage3-full-replay-'))
            workspace = scratch / 'workspace'
            workspace.mkdir()
            service = service_module.TraceService(scratch_parent=scratch)
            dispatcher = query_module.PerfettoQueryDispatcher(service)
            renderer = renderer_module.SwimlaneRenderer(service, workspace, dispatcher)
            try:
                started = time.perf_counter()
                query = dispatcher.call({
                    'sql': 'SELECT COUNT(*) AS slice_count FROM slice',
                    'trace_scope': scope_id,
                }, archive)
                scope_result['query_wall_ms'] = int((time.perf_counter() - started) * 1000)
                scope_result['conversion_status'] = query.get('conversion_status', 'converted')
                scope_result['query_status'] = query.get('result_status', 'failed')
                scope_result['query'] = {key: query.get(key) for key in (
                    'profile_event_id', 'candidate_sha256', 'trace_scope', 'trace_sha256',
                    'query_sha256', 'scope_labels', 'scope_input_paths', 'scope_label_source',
                    'conversion_status', 'result_status', 'row_count', 'rows', 'truncated',
                    'truncation_reasons', 'query_elapsed_ms', 'response_bytes')}

                started = time.perf_counter()
                rendered = renderer.call({'trace_scope': scope_id}, archive)
                scope_result['render_wall_ms'] = int((time.perf_counter() - started) * 1000)
                image = Path(rendered['image_path'])
                png = image.read_bytes()
                image_hash = _digest(png)
                dimensions = renderer_module._png_dimensions(png)
                identity_match = (
                    query.get('profile_event_id') == rendered.get('profile_event_id')
                    and query.get('candidate_sha256') == rendered.get('candidate_sha256')
                    and query.get('trace_scope') == rendered.get('trace_scope')
                    and query.get('trace_sha256') == rendered.get('trace_sha256')
                    and query.get('scope_labels') == rendered.get('scope_labels'))
                scope_result.update({
                    'render_status': 'ok' if dimensions and image_hash == rendered['screenshot_sha256'] else 'invalid_image',
                    'identity_match': identity_match,
                    'render': {key: rendered.get(key) for key in (
                        'profile_event_id', 'candidate_sha256', 'trace_scope', 'trace_sha256',
                        'scope_labels', 'scope_input_paths', 'scope_label_source', 'conversion_status',
                        'requested_window_ns', 'ui_window_request', 'displayed_window',
                        'displayed_window_status', 'tracks', 'resolved_tracks',
                        'approximate_tracks', 'ambiguous_tracks', 'missing_tracks',
                        'highlight_sql_sha256', 'screenshot_sha256', 'screenshot_dimensions',
                        'view_kind', 'readability_hint', 'ui_build')},
                    'image_bytes': len(png),
                    'image_png_signature_valid': dimensions is not None,
                    'image_sha256_matches': image_hash == rendered['screenshot_sha256'],
                })
                scope_result['complete'] = True
            except Exception as error:
                scope_result['error'] = f'{type(error).__name__}: {error}'
                if scope_result['conversion_status'] == 'indexed':
                    scope_result['conversion_status'] = 'failed'
                elif scope_result['query_status'] != 'not_run':
                    scope_result['render_status'] = 'failed'
                scope_result['complete'] = True
            finally:
                service.close()
                shutil.rmtree(scratch, ignore_errors=True)
            _save(output, result)

        profile_result['complete'] = all(
            scope.get('complete') for scope in profile_result['scopes'].values())
        _save(output, result)

    scopes = [scope for profile in result['profiles'].values()
              for scope in profile.get('scopes', {}).values()]
    result['summary'] = {
        'profiles': len(result['profiles']),
        'profiles_complete': sum(profile.get('complete') is True
                                 for profile in result['profiles'].values()),
        'scopes': len(scopes),
        'conversion_ok': sum(scope.get('conversion_status') == 'converted' for scope in scopes),
        'query_ok': sum(scope.get('query_status') == 'ok' for scope in scopes),
        'render_ok': sum(scope.get('render_status') == 'ok' for scope in scopes),
        'identity_match': sum(scope.get('identity_match') is True for scope in scopes),
        'input_errors': sum(scope.get('conversion_status') == 'input_error' for scope in scopes),
        'errors': sum(bool(scope.get('error')) for scope in scopes),
        'hardware_actions': 0,
    }
    _save(output, result)
    return result['summary']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('formal_60', 'heldout_15', 'all'), default='formal_60')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--no-resume', action='store_true')
    args = parser.parse_args()
    output = args.output or REPORTS / f'{args.split}_offline_replay.json'
    print(json.dumps(replay(args.split, output, limit=args.limit,
                            resume=not args.no_resume), indent=2))


if __name__ == '__main__':
    main()
