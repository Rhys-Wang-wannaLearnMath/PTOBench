"""Check SQL track-ID selection in representative archived Profile scopes."""
import hashlib
import importlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
import uuid


ROOT = Path(__file__).resolve().parents[4]
MODE = ROOT / 'modes/basic_wiki-perfetto'
STAGE3 = MODE / 'reports/acceptance/stage3'
COVERAGE = ROOT / 'modes/basic_wiki-tool/reports/stage5/evidence/selected_coverage_audit.json'
AUDIT = STAGE3 / 'trace_catalog_audit.json'
CASES = (
    ('deepseek_v3_2.deepseek_v3_2_decode_front_scope4_full', 'Formal single-scope'),
    ('deepseek_v4.lm_head_tp2_demo', 'Formal two-scope'),
    ('deepseek_v4.moe_ep8_demo', 'Formal eight-scope'),
    ('deepseek_v4.moe_ep_ep4_flash', 'Held-out four-scope'),
)


def run():
    sys.path.insert(0, str(ROOT / 'evaluator'))
    profile_module = importlib.import_module('modes.basic_wiki-perfetto.profile')
    service_module = importlib.import_module('modes.basic_wiki-perfetto.trace_service')
    query_module = importlib.import_module('modes.basic_wiki-perfetto.perfetto_query')
    renderer_module = importlib.import_module('modes.basic_wiki-perfetto.renderer')
    coverage = json.loads(COVERAGE.read_text())['cases']
    audit = json.loads(AUDIT.read_text())['profiles']
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]
    output_root = STAGE3 / 'track_mapping_corpus' / run_id
    samples = []

    for case_id, stratum in CASES:
        selection = coverage[case_id]
        archive = profile_module.resolve_profile(
            selection['selected_session_root'], selection['selected_profile'], case_id=case_id)
        service = service_module.TraceService(scratch_parent=output_root / case_id)
        dispatcher = query_module.PerfettoQueryDispatcher(service)
        workspace = output_root / case_id / 'workspace'
        workspace.mkdir(parents=True, exist_ok=True)
        renderer = renderer_module.SwimlaneRenderer(service, workspace, dispatcher)
        try:
            catalog = service.catalog(archive)
            assert catalog, f'{case_id}: expected at least one trace scope'
            scope = catalog[0]
            scope_id = scope['scope_id']
            inventory = dispatcher.call({
                'trace_scope': scope_id,
                'sql': ('SELECT track_id, COUNT(*) AS slice_count FROM slice '
                        'WHERE track_id IS NOT NULL GROUP BY track_id '
                        'ORDER BY slice_count DESC, track_id LIMIT 1'),
            }, archive)
            assert inventory.get('result_status') == 'ok' and inventory.get('rows'), (
                case_id, scope_id, inventory.get('result_status'))
            track_id = str(int(inventory['rows'][0][0]))
            highlight_sql = (
                'SELECT ts, dur, name, track_id FROM slice '
                f'WHERE track_id = {track_id} AND dur > 0 '
                'ORDER BY dur DESC, ts LIMIT 5')
            rendered = renderer.call({
                'trace_scope': scope_id,
                'track_ids': [track_id],
                'highlight_sql': highlight_sql,
            }, archive)
            sidecar_path = Path(rendered['metadata_path'])
            png_path = Path(rendered['image_path'])
            sidecar = json.loads(sidecar_path.read_text())
            png_hash = hashlib.sha256(png_path.read_bytes()).hexdigest()
            mapping = sidecar['track_ui_mapping']
            entry = next((row for row in mapping.get('tracks', [])
                          if row.get('track_id') == track_id), None)
            ui_tracks = entry.get('ui_tracks', []) if entry else []
            samples.append({
                'case_id': case_id,
                'stratum': stratum,
                'profile_event_id': archive.identity['event_id'],
                'candidate_sha256': archive.identity['candidate_sha256'],
                'trace_scope': scope_id,
                'scope_labels': scope.get('labels', {}),
                'trace_sha256': rendered['trace_sha256'],
                'slice_count_query_sha256': inventory['query_sha256'],
                'selected_track_id': track_id,
                'highlight_sql_sha256': sidecar['highlight_sql_sha256'],
                'highlight_row_count': sidecar['highlight_row_count'],
                'highlight_truncated': sidecar['highlight_truncated'],
                'track_ui_mapping_status': mapping.get('status'),
                'track_ui_status': entry.get('status') if entry else 'unmapped',
                'ui_tracks': ui_tracks,
                'image': str(png_path.relative_to(STAGE3)),
                'sidecar': str(sidecar_path.relative_to(STAGE3)),
                'image_bytes': len(png_path.read_bytes()),
                'image_sha256': png_hash,
                'sidecar_hash_matches': png_hash == sidecar['screenshot_sha256'],
                'hardware_actions': 0,
            })
        finally:
            service.close()

    implementation_hash = hashlib.sha256()
    for filename in ('trace_service.py', 'perfetto_query.py', 'renderer.py', 'ui_runtime.py'):
        implementation_hash.update(filename.encode())
        implementation_hash.update((MODE / filename).read_bytes())
    report = {
        'schema_version': 1,
        'recorded_at': datetime.now(timezone.utc).isoformat(),
        'implementation_sha256': implementation_hash.hexdigest(),
        'selection': 'top slice-count SQL track_id per first catalog scope, selected exactly for render',
        'samples': samples,
        'summary': {
            'profiles': len(samples),
            'scopes': len(samples),
            'mapped': sum(sample['track_ui_status'] == 'resolved' for sample in samples),
            'visible': sum(any(track.get('visible') is True for track in sample['ui_tracks'])
                           for sample in samples),
            'sidecar_hash_matches': sum(sample['sidecar_hash_matches'] for sample in samples),
            'hardware_actions': 0,
        },
        'limits': [
            'One scope per representative Profile was sampled; this is not corpus-wide coverage.',
            'Local image preview does not count as Pi native read.',
            'Scope labels are preserved from the Catalog and are not inferred from list position.',
        ],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / 'report.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + '\n')
    return output_root, report


if __name__ == '__main__':
    path, result = run()
    print(json.dumps({'report': str(path / 'report.json'), 'summary': result['summary']}, indent=2))
