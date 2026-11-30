"""Re-render one verified overview PNG for each Case in the completed replay."""
import argparse
import hashlib
import importlib
import json
import shutil
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
MODE = ROOT / 'modes/basic_wiki-perfetto'
ACCEPTANCE = MODE / 'reports/acceptance/stage3'
COVERAGE = ROOT / 'modes/basic_wiki-tool/reports/stage5/evidence/selected_coverage_audit.json'
REPLAY = ACCEPTANCE / 'current_digest_full_replay.json'


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _implementation_digest():
    digest = hashlib.sha256()
    for name in ('trace_service.py', 'perfetto_query.py', 'renderer.py', 'ui_runtime.py'):
        digest.update(name.encode())
        digest.update((MODE / name).read_bytes())
    return digest.hexdigest()


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + '\n')
    temporary.replace(path)


def _valid_entry(output, entry):
    try:
        image = (output / entry['image']).read_bytes()
        sidecar = json.loads((output / entry['sidecar']).read_text())
    except (KeyError, OSError, ValueError):
        return False
    return (_digest(image) == entry.get('image_sha256') == sidecar.get('screenshot_sha256')
            and sidecar.get('trace_sha256') == entry.get('trace_sha256'))


def export(output, *, limit=None, resume=True):
    sys.path.insert(0, str(ROOT / 'evaluator'))
    profile_module = importlib.import_module('modes.basic_wiki-perfetto.profile')
    service_module = importlib.import_module('modes.basic_wiki-perfetto.trace_service')
    query_module = importlib.import_module('modes.basic_wiki-perfetto.perfetto_query')
    renderer_module = importlib.import_module('modes.basic_wiki-perfetto.renderer')
    selected = json.loads(COVERAGE.read_text())['cases']
    replay = json.loads(REPLAY.read_text())
    implementation_sha256 = _implementation_digest()
    if replay.get('implementation_sha256') != implementation_sha256:
        raise RuntimeError('full replay does not match the current Mode implementation')
    replay_sha256 = _digest(REPLAY.read_bytes())
    cases = sorted(selected.items())
    if limit is not None:
        cases = cases[:limit]

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    index_path = output / 'visual_corpus.json'
    result = {'schema_version': 1, 'source_replay_sha256': replay_sha256,
              'implementation_sha256': implementation_sha256, 'hardware_actions': 0,
              'cases': {}}
    if resume and index_path.is_file():
        previous = json.loads(index_path.read_text())
        if (previous.get('source_replay_sha256') == replay_sha256
                and previous.get('implementation_sha256') == implementation_sha256):
            result['cases'] = {case_id: entry for case_id, entry in previous.get('cases', {}).items()
                               if _valid_entry(output, entry)}

    for case_id, case in cases:
        if case_id in result['cases']:
            continue
        profile_result = replay['profiles'].get(case_id)
        if not profile_result:
            raise RuntimeError(f'Case missing from full replay: {case_id}')
        successful = [(scope_id, scope) for scope_id, scope in sorted(profile_result['scopes'].items())
                      if scope.get('render_status') == 'ok' and scope.get('identity_match') is True]
        if not successful:
            result['cases'][case_id] = {'status': 'no_verified_scope'}
            _save(index_path, result)
            continue
        scope_id, previous_scope = successful[0]
        archive = profile_module.resolve_profile(
            case['selected_session_root'], case['selected_profile'], case_id=case_id)
        scratch = Path(tempfile.mkdtemp(prefix='stage3-visual-export-'))
        workspace = scratch / 'workspace'
        workspace.mkdir()
        service = service_module.TraceService(scratch_parent=scratch)
        renderer = renderer_module.SwimlaneRenderer(
            service, workspace, query_module.PerfettoQueryDispatcher(service))
        try:
            rendered = renderer.call({'trace_scope': scope_id}, archive)
            image_source = Path(rendered['image_path'])
            sidecar_source = Path(rendered['metadata_path'])
            image_bytes = image_source.read_bytes()
            sidecar = json.loads(sidecar_source.read_text())
            image_sha256 = _digest(image_bytes)
            expected = previous_scope['render']
            if (image_sha256 != rendered.get('screenshot_sha256')
                    or image_sha256 != sidecar.get('screenshot_sha256')
                    or rendered.get('profile_event_id') != profile_result['profile_event_id']
                    or rendered.get('candidate_sha256') != profile_result['candidate_sha256']
                    or rendered.get('trace_scope') != scope_id
                    or rendered.get('trace_sha256') != expected.get('trace_sha256')
                    or rendered.get('trace_sha256') != previous_scope['query'].get('trace_sha256')):
                raise RuntimeError('exported PNG identity/hash disagrees with the verified replay')

            case_dir = output / case_id
            case_dir.mkdir(parents=True, exist_ok=True)
            image_path = case_dir / 'overview.png'
            sidecar_path = case_dir / 'overview.json'
            sidecar['image_path'] = str(image_path.relative_to(output))
            image_tmp = image_path.with_suffix('.png.tmp')
            sidecar_tmp = sidecar_path.with_suffix('.json.tmp')
            image_tmp.write_bytes(image_bytes)
            sidecar_bytes = (json.dumps(sidecar, indent=2, ensure_ascii=False, sort_keys=True) + '\n').encode()
            sidecar_tmp.write_bytes(sidecar_bytes)
            image_tmp.replace(image_path)
            sidecar_tmp.replace(sidecar_path)
            result['cases'][case_id] = {
                'status': 'ok', 'split': case['split'], 'scope_id': scope_id,
                'profile_event_id': rendered['profile_event_id'],
                'candidate_sha256': rendered['candidate_sha256'],
                'trace_sha256': rendered['trace_sha256'], 'view_kind': rendered['view_kind'],
                'dimensions': rendered['screenshot_dimensions'],
                'image': str(image_path.relative_to(output)),
                'sidecar': str(sidecar_path.relative_to(output)),
                'image_sha256': image_sha256, 'sidecar_sha256': _digest(sidecar_bytes),
            }
        except Exception as error:
            result['cases'][case_id] = {'status': 'error', 'error': f'{type(error).__name__}: {error}'}
        finally:
            service.close()
            shutil.rmtree(scratch, ignore_errors=True)
        _save(index_path, result)

    statuses = [entry.get('status') for entry in result['cases'].values()]
    result['summary'] = {'selected_cases': len(cases), 'exported': statuses.count('ok'),
                         'errors': statuses.count('error'),
                         'missing_verified_scope': statuses.count('no_verified_scope'),
                         'hardware_actions': 0}
    _save(index_path, result)
    return result['summary']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ACCEPTANCE / 'visual_case_corpus')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--no-resume', action='store_true')
    args = parser.parse_args()
    print(json.dumps(export(args.output, limit=args.limit, resume=not args.no_resume), indent=2))


if __name__ == '__main__':
    main()
