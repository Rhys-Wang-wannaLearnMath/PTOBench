"""Host-side budget, handoff, and archive helpers for Two-Stage Fresh-Context Relay."""
from __future__ import annotations

import hashlib
import json
import math
import os
import grp
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

import common
import file_tree
import session
import workspace
from modes._shared import recording


def read_session_and_events(run_root):
    root = Path(run_root)
    record = session.read_session(root, repair=False)
    with file_tree.open_file(root / 'events.jsonl') as fd, os.fdopen(os.dup(fd), 'r', errors='replace') as stream:
        events = []
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as error:
                raise ValueError('events.jsonl contains an invalid committed event') from error
            if isinstance(row, dict):
                events.append(row)
    return record, events


def count_accepted_hardware_actions(events, *, min_seq=None, max_seq=None):
    return sum(1 for event in events
               if event.get('action') in {'evaluate', 'profile'}
               and event.get('hardware_action') is True
               and (min_seq is None or event.get('seq', 0) >= min_seq)
               and (max_seq is None or event.get('seq', 0) <= max_seq))


def compute_remaining_budget(record, actions_used):
    budget = record['budget']['max_hardware_actions']
    return 'unlimited' if budget == 'unlimited' else max(0, budget - actions_used)


def select_best_valid_event(events, *, min_seq=None, max_seq=None):
    candidates, timed = [], []
    for event in events:
        seq = event.get('seq', 0)
        if min_seq is not None and seq < min_seq or max_seq is not None and seq > max_seq:
            continue
        if (event.get('action') not in {'evaluate', 'profile'} or event.get('error_code') is not None
                or event.get('exit_code') != 0 or event.get('state') != 'completed'
                or event.get('hardware_action') is not True or event.get('action_started') is not True
                or event.get('integrity_passed') is not True
                or not (event.get('snapshot_id') or event.get('snapshot_error'))):
            continue
        latency = (event.get('observation') or {}).get('latency_us')
        if type(latency) in (int, float) and math.isfinite(latency) and latency > 0:
            timed.append((float(latency), seq, event))
        candidates.append((seq, event))
    if timed:
        return min(timed, key=lambda item: (item[0], item[1]))[2]
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def resolve_restore_source(run_root, record, best_event, initial_workspace):
    if best_event:
        sid = best_event.get('snapshot_id')
        if sid:
            return 'best_valid_snapshot', Path(record['snapshots_root']) / sid / 'source' / 'candidate', best_event.get('content_sha256')
        seq = best_event['seq']
        return 'best_valid_snapshot', Path(run_root) / 'staging' / f'action_{seq:06d}' / 'workspace' / 'candidate', best_event.get('content_sha256')
    return 'initial_baseline', Path(initial_workspace) / '.benchmark_context/starting_point/candidate', None


def read_baseline_latency_us(run_root, initial_workspace):
    for path in (Path(run_root) / 'baseline.json', Path(initial_workspace) / '.benchmark_context/reference.json'):
        try:
            data = json.loads(path.read_text())
            reference = data.get('reference_performance')
            if isinstance(reference, dict) and reference:
                fixtures = [{'median_effective_us': value, 'speedup': 1.0}
                            for value in reference.values()]
                return common.fixture_aggregate(fixtures)['latency_us']
            fixtures = data.get('fixtures') or data.get('runs') or []
            fixtures = list(fixtures.values()) if isinstance(fixtures, dict) else fixtures
            fixtures = [{'median_effective_us': item['median_effective_us'], 'speedup': 1.0}
                        for item in fixtures]
            return common.fixture_aggregate(fixtures)['latency_us']
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return None


def fork_workspace_via_cli(run_root, source_workspace, benchmark_root):
    env = {key: value for key, value in os.environ.items() if key != 'PTOBENCH_RPC_SOCKET'}
    env['PTOBENCH_SESSION_ROOT'] = str(run_root)
    try:
        result = subprocess.run([sys.executable, str(Path(benchmark_root) / 'ptobench'), 'fork', str(source_workspace)],
                                cwd=source_workspace, env=env, capture_output=True, text=True, check=False)
    except OSError as error:
        return None, {'error': 'fork_failed', 'detail': str(error)}
    try:
        payload = json.loads(result.stdout)
    except ValueError:
        return None, {'error': 'invalid_fork_response', 'detail': result.stderr[-1000:]}
    if result.returncode or payload.get('state') == 'rejected' or payload.get('error_code'):
        return None, {'error': payload.get('error_code', 'fork_failed'), 'detail': payload.get('message', '')}
    name = payload.get('workspace') or payload.get('workspace_path') or payload.get('path')
    path = Path(name) if name else None
    if path and not path.is_absolute():
        path = Path(run_root) / 'workspaces' / path
    return (path, None) if path and path.is_dir() else (None, {'error': 'invalid_fork_response'})


def restore_candidate_cleanly(source_candidate, target_workspace, *, expected_sha256=None):
    source, target = Path(source_candidate), Path(target_workspace)
    if target.is_symlink() or not target.is_dir():
        raise ValueError('handoff target workspace must be a real directory')
    staged = target / f'.candidate_restore_{uuid.uuid4().hex}'
    old = target / f'.candidate_old_{uuid.uuid4().hex}'
    try:
        workspace.copy_candidate_tree(source, staged)
        if expected_sha256 and workspace.source_manifest(staged)['content_sha256'] != expected_sha256:
            raise ValueError('handoff snapshot content hash mismatch')
        workspace._normalize_candidate(staged)
        os.replace(target / 'candidate', old)
        try:
            os.replace(staged, target / 'candidate')
        except BaseException:
            os.replace(old, target / 'candidate')
            raise
        shutil.rmtree(old)
        workspace._normalize_candidate(target / 'candidate')
    finally:
        if staged.exists():
            with file_tree.open_directory(target) as descriptor:
                file_tree.remove_at(descriptor, staged.name)


def validate_seed_round1_run(method_options, experiment):
    if not isinstance(method_options, dict) or set(method_options) - {'seed_round1_run', 'total_hardware_budget'}:
        raise ValueError('method_options contains unsupported fields')
    if not isinstance(method_options.get('seed_round1_run'), str) or not method_options['seed_round1_run'].strip():
        raise ValueError('method_options.seed_round1_run is required')
    supplied_root = Path(method_options['seed_round1_run']).expanduser()
    if supplied_root.is_symlink() or not supplied_root.is_dir():
        raise ValueError('seed_round1_run must point to an existing Session directory')
    seed_root = supplied_root.resolve()
    record, events = read_session_and_events(seed_root)
    if (record.get('mode') or {}).get('id') != 'basic':
        raise ValueError('seed_round1_run must point to a completed basic Session')
    if record.get('case_id') != experiment.get('case'):
        raise ValueError('seed_round1_run case does not match experiment case')
    if (record.get('exploration_closed') is not True or record.get('active_action') is not None
            or record.get('status') not in {'completed', 'failed'}):
        raise ValueError('seed_round1_run must be a completed Session')
    total = method_options.get('total_hardware_budget', record['budget']['max_hardware_actions'])
    if total != 'unlimited' and (type(total) is not int or total < 1):
        raise ValueError('total_hardware_budget must be a positive integer or unlimited')
    used = count_accepted_hardware_actions(events)
    remaining = 'unlimited' if total == 'unlimited' else total - used
    requested = experiment['budget']['max_hardware_actions']
    if remaining != 'unlimited' and (remaining <= 0 or requested == 'unlimited' or requested > remaining):
        raise ValueError('new Session budget must be positive and no greater than the seed remaining budget')
    initial = record['workspaces']['worker_000']['path']
    best = select_best_valid_event(events)
    source_info, source, digest = resolve_restore_source(seed_root, record, best, seed_root / initial)
    if not source.is_dir():
        raise ValueError('seed best candidate or initial baseline is unavailable')
    return {'run': str(seed_root), 'actions_used': used, 'remaining_budget': remaining,
            'total_hardware_budget': total,
            'best_latency_us': (best.get('observation') or {}).get('latency_us') if best else None,
            'best_snapshot_id': best.get('snapshot_id') if best else None,
            'handoff_source': source_info, 'candidate_source': str(source), 'content_sha256': digest,
            'workspaces': sorted(record.get('workspaces', {})), 'case_id': record['case_id']}


def mirror_seed_outputs(seed_root, seed_record, target_worker_000):
    results = []
    share_gid = grp.getgrnam('ptobench-share').gr_gid
    for name in sorted(seed_record.get('workspaces', {})):
        source = Path(seed_root) / seed_record['workspaces'][name]['path'] / '.benchmark_outputs'
        if not source.is_dir():
            continue
        destination = Path(target_worker_000) / '.round1_outputs' / name
        if destination.parent.is_symlink() or destination.is_symlink():
            raise ValueError('seed output destination cannot be a symlink')
        destination.mkdir(parents=True, exist_ok=True)
        os.chown(destination.parent, -1, share_gid)
        os.chmod(destination.parent, 0o750)
        os.chown(destination, -1, share_gid)
        os.chmod(destination, 0o750)
        for parent, dirs, files in os.walk(source, followlinks=False):
            rel = Path(parent).relative_to(source)
            out = destination / rel
            out.mkdir(parents=True, exist_ok=True)
            os.chown(out, -1, share_gid)
            os.chmod(out, 0o750)
            for item in list(dirs):
                if (Path(parent) / item).is_symlink():
                    raise ValueError('seed output contains a symbolic link')
            for item in files:
                src = Path(parent) / item
                if src.is_symlink() or not src.is_file():
                    raise ValueError('seed output contains a symbolic link or special file')
                file_tree.atomic_bytes(out / item, recording.read_bytes(src), mode=0o640)
                os.chown(out / item, -1, share_gid)
                os.chmod(out / item, 0o640)
        results.append(f'../worker_000/.round1_outputs/{name}/')
    return results


def summarize_round_tokens(native_jsonl_paths):
    totals = {'input_tokens': 0, 'output_tokens': 0, 'cached_input_tokens': 0,
              'cached_output_tokens': 0, 'reported_total_tokens': 0, 'provider_total_tokens': 0}
    found = set()
    for path in native_jsonl_paths:
        for row in recording._json_lines(path):
            message = row.get('message')
            usage = message.get('usage') if isinstance(message, dict) and message.get('role') == 'assistant' else None
            if not isinstance(usage, dict):
                continue
            mapping = {'input_tokens': ('input', 'input_tokens'), 'output_tokens': ('output', 'output_tokens'),
                       'cached_input_tokens': ('cacheRead', 'cached_input_tokens'),
                       'cached_output_tokens': ('cacheWrite', 'cached_output_tokens'),
                       'reported_total_tokens': ('total_tokens', 'total'), 'provider_total_tokens': ('totalTokens',)}
            for name, keys in mapping.items():
                value = next((usage[k] for k in keys if type(usage.get(k)) is int and usage[k] >= 0), None)
                if value is not None:
                    totals[name] += value
                    found.add(name)
    if not found:
        return {'status': 'unavailable', **{key: None for key in totals}}
    if 'reported_total_tokens' not in found and found & {'input_tokens', 'output_tokens'}:
        totals['reported_total_tokens'] = totals['input_tokens'] + totals['output_tokens']
    for key in totals:
        if key not in found and key != 'reported_total_tokens':
            totals[key] = None
    return {'status': 'available', **totals}


def extract_session_ids_from_stdout(stdout_log):
    return [row['id'] for row in recording._json_lines(stdout_log)
            if row.get('type') == 'session' and isinstance(row.get('id'), str)]


def collect_round_artifacts(run_root, round_dir, workspace_path, *, started, close_reason, known_session_ids=None):
    root, dest = Path(run_root), Path(round_dir)
    native_dest = dest / 'native'
    native_dest.mkdir(parents=True, exist_ok=True)
    stdout = dest / 'stdout.log'
    ids = set(known_session_ids if known_session_ids is not None else
              (extract_session_ids_from_stdout(stdout) if stdout.is_file() else []))
    files = []
    if started:
        for path in sorted((root / 'agent/native').glob('*.jsonl')):
            header = next(recording._json_lines(path), {})
            if header.get('cwd') != str(workspace_path) or (ids and header.get('id') not in ids):
                continue
            data = recording.read_bytes(path)
            file_tree.atomic_bytes(path, data, mode=0o440)
            file_tree.atomic_bytes(native_dest / path.name, data, mode=0o440)
            files.append(str(native_dest / path.name))
    if stdout.is_file():
        file_tree.atomic_bytes(dest / 'events.jsonl', recording.read_bytes(stdout), mode=0o440)
    return {'status': 'recorded' if files else ('missing' if started else 'not_started'),
            'native_session_ids': sorted(ids), 'files': files, 'close_reason': close_reason}


def readonly_archive(path):
    target = Path(path)
    if target.is_symlink():
        raise ValueError('archive path cannot be a symlink')
    if target.is_file():
        file_tree.atomic_bytes(target, recording.read_bytes(target), mode=0o440)
        return
    if not target.exists():
        return
    for parent, dirs, files in os.walk(target, topdown=False, followlinks=False):
        for name in files:
            item = Path(parent) / name
            if item.is_symlink() or not item.is_file():
                raise ValueError('archive contains a symlink or special file')
            file_tree.atomic_bytes(item, recording.read_bytes(item), mode=0o440)
        for name in dirs:
            if (Path(parent) / name).is_symlink():
                raise ValueError('archive contains a symlink')
        Path(parent).chmod(0o550)


def build_relay_summary(run_root, record, events, relay_state, round1_native_files, round2_native_files):
    boundary = relay_state.get('round1_end_seq')
    if boundary is None:
        boundary = max((e.get('seq', 0) for e in events if e.get('action') != 'finish'), default=0)
    r1 = [e for e in events if e.get('seq', 0) <= boundary]
    r2 = [e for e in events if e.get('seq', 0) > boundary]
    best1, best2 = select_best_valid_event(r1), select_best_valid_event(r2)
    triggered = bool(relay_state.get('round2_triggered'))
    summary = {'schema_version': 1,
        'max_hardware_actions': relay_state.get('total_hardware_budget', record['budget']['max_hardware_actions']),
        'round1_actions_used': count_accepted_hardware_actions(r1), 'round2_triggered': triggered,
        'round2_actions_used': count_accepted_hardware_actions(r2) if triggered else 0,
        'round1_best_latency_us': (best1.get('observation') or {}).get('latency_us') if best1 else None,
        'round2_best_latency_us': (best2.get('observation') or {}).get('latency_us') if best2 else None,
        'round1_tokens': summarize_round_tokens(round1_native_files) if relay_state.get('round1_started') else None,
        'round2_tokens': summarize_round_tokens(round2_native_files) if triggered else None,
        'handoff_source': relay_state.get('handoff_source') if triggered else None,
        'baseline_latency_us': relay_state.get('baseline_latency_us'),
        'round1_best_snapshot_id': best1.get('snapshot_id') if best1 else None,
        'round2_best_snapshot_id': best2.get('snapshot_id') if best2 else None,
        'round1_workspace': relay_state.get('round1_workspace', 'worker_000'),
        'round2_workspace': relay_state.get('round2_workspace') if triggered else None,
        'round1_end_seq': boundary, 'round2_skip_reason': None if triggered else relay_state.get('round2_skip_reason', 'not_started'),
        'execution_mode': relay_state.get('execution_mode', 'native_two_stage'),
        'seed_round1_run': relay_state.get('seed_round1_run'),
        'seed_round1_final_result': relay_state.get('seed_round1_final_result')}
    return summary
