#!/usr/bin/env python3
"""Two-stage fresh-context relay participant."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import threading
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'evaluator')]

import agent_launch
import isolation
import file_tree
from modes._shared.adapters import BackendUnavailable, get_adapter
from modes._shared.config import ConfigError, load_profile, render
from modes._shared import provenance, provider, recording

DIRECTORY = Path(__file__).resolve().parent
prompt = importlib.import_module('modes.two-stage.prompt')
relay = importlib.import_module('modes.two-stage.relay')


def preflight(request):
    experiment = request['experiment']
    optimizer = experiment['optimizer']
    if optimizer['backend'] != 'pi':
        raise ConfigError('two-stage supports only Pi')
    ready_profile = recording.prepare_profile(provider.configure(
        load_profile('pi', optimizer['profile']), DIRECTORY))
    info = get_adapter('pi').preflight(ready_profile)
    result = {'schema_version': 1, 'profile': ready_profile, 'backend': info.to_dict(),
              'optimizer_metadata': {'command': ready_profile['argv'], 'tool_version': info.version}}
    options = experiment.get('method_options')
    if options is not None and options != {}:
        try:
            result['seed_round1'] = relay.validate_seed_round1_run(options, experiment)
        except ValueError as error:
            raise ConfigError(str(error)) from error
    return result


def prepare(request):
    context, ready = request['context'], request['preflight']
    run_root, workspace = Path(context['session_root']), Path(context['workspace'])
    profile = ready['profile']
    gateway = isolation.enabled() and bool(profile.get('mode_provider'))
    profile = provider.prepare(profile, run_root, gateway=gateway)
    instructions = (DIRECTORY / 'instructions.md').read_text()
    text = prompt.make_round1_prompt(request['experiment'], context, context['case'], instructions)
    argv, additions = render(profile, workspace, run_root, text)
    configuration = provenance.freeze_agent(run_root, profile, workspace, {**os.environ, **additions})
    files = {name: hashlib.sha256((DIRECTORY / name).read_bytes()).hexdigest()
             for name in ('runner.py', 'prompt.py', 'relay.py', 'instructions.md', 'mode.yaml')}
    records = {'prompt.txt': text, 'profile.json': profile,
        'mode.json': {'id': 'two-stage', 'instructions': instructions, 'files': files},
        'backend.json': {'backend': ready['backend'], 'argv': argv, 'cwd': str(workspace),
                         'profile_sha256': profile['sha256']},
        'agent/configuration.json': configuration}
    if ready.get('seed_round1'):
        records['method/seed_round1.json'] = {key: value for key, value in ready['seed_round1'].items()
                                               if key != 'candidate_source'}
    return {'schema_version': 1, 'records': records,
            'archives': {'agent_configuration': 'agent/config'}}


def _atomic_json(path, value):
    file_tree.atomic_bytes(path, (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode())


def _run_pi_round(profile, run_root, workspace_path, prompt_text, round_dir, stop_event=None):
    round_dir.mkdir(parents=True, exist_ok=True)
    argv, additions = render(profile, workspace_path, run_root, prompt_text)
    environment = {**os.environ, **additions, **provider.credentials(profile)}
    argv, environment = isolation.agent_command(argv, cwd=workspace_path, environment=environment,
        workspace=workspace_path, session_root=run_root, backend='pi')
    _atomic_json(round_dir / 'meta.json', {'workspace': workspace_path.name, 'started': True,
                                           'started_at': time.time(), 'exit_code': None})
    file_tree.atomic_bytes(round_dir / 'prompt.txt', prompt_text.encode())
    process = None
    selector = selectors.DefaultSelector()
    logs = [(round_dir / 'stdout.log', sys.stdout), (round_dir / 'stderr.log', sys.stderr)]
    streams = []
    try:
        process = subprocess.Popen(argv, cwd=workspace_path, env=environment,
                                   stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        for index, (path, parent) in enumerate(logs):
            stream = path.open('wb')
            streams.append((stream, parent))
            pipe = process.stdout if index == 0 else process.stderr
            selector.register(pipe, selectors.EVENT_READ, stream)
        while selector.get_map():
            for key, _ in selector.select(0.1):
                data = os.read(key.fileobj.fileno(), 65536)
                if not data:
                    selector.unregister(key.fileobj)
                    continue
                key.data.write(data)
                key.data.flush()
                target = sys.stdout if key.fileobj is process.stdout else sys.stderr
                target.buffer.write(data)
                target.buffer.flush()
            if stop_event and stop_event.is_set():
                if process.poll() is None:
                    try:
                        process.terminate()
                    except (ProcessLookupError, PermissionError):
                        pass
                break
        rc = process.wait()
        return rc
    finally:
        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except (ProcessLookupError, PermissionError):
                pass
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except (ProcessLookupError, PermissionError):
                    pass
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
        agent_launch.cleanup_request_after_process(environment, process)
        selector.close()
        for stream, _ in streams:
            stream.close()
        _atomic_json(round_dir / 'meta.json', {'workspace': workspace_path.name, 'started': True,
            'ended_at': time.time(), 'exit_code': process.returncode if process else None})


def _session_budget(record):
    return record['budget']['max_hardware_actions']


def _state_path(run_root):
    return Path(run_root) / 'method/relay_state.json'


def run(request):
    ready, context = request['preflight'], request['context']
    profile = ready['profile']
    isolation.require_agent_isolation(profile)
    root = Path(context['session_root'])
    if profile.get('mode_provider'):
        profile = json.loads((root / 'profile.json').read_text())
    method_dir = root / 'method'
    method_dir.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    previous = {}
    def handle_signal(signum, frame):
        stop.set()
    old_handlers = {sig: signal.signal(sig, handle_signal) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        seed = ready.get('seed_round1')
        if seed:
            seed_root = Path(seed['run'])
            seed_record, seed_events = relay.read_session_and_events(seed_root)
            seed_boundary = max((event.get('seq', 0) for event in seed_events), default=0)
            worker0 = Path(context['workspace'])
            outputs = relay.mirror_seed_outputs(seed_root, seed_record, worker0)
            workspace_path, failure = relay.fork_workspace_via_cli(root, worker0, ROOT)
            if failure:
                _atomic_json(_state_path(root), {'round1_started': False, 'round2_triggered': False,
                    'round2_skip_reason': 'fork_failed:' + failure['error'], 'execution_mode': 'seeded_from_run',
                    'seed_round1_run': str(seed_root)})
                return 0
            source = Path(seed['candidate_source'])
            handoff_source = seed['handoff_source']
            relay.restore_candidate_cleanly(source, workspace_path, expected_sha256=seed.get('content_sha256'))
            budget = _session_budget(relay.read_session_and_events(root)[0])
            baseline = relay.read_baseline_latency_us(seed_root, seed_root / seed_record['workspaces']['worker_000']['path'])
            speedup = baseline / seed['best_latency_us'] if baseline and seed.get('best_latency_us') else None
            text = prompt.make_round2_prompt(request['experiment'], context, context['case'],
                (DIRECTORY / 'instructions.md').read_text(), workspace_name=workspace_path.name,
                prev_outputs_paths=outputs, remaining_budget=budget, handoff_source=handoff_source,
                baseline_latency_us=baseline, round1_best_latency_us=seed.get('best_latency_us'), current_speedup=speedup)
            state = {'round1_started': False, 'round2_triggered': True, 'round2_workspace': workspace_path.name,
                'round1_end_seq': max((e.get('seq', 0) for e in relay.read_session_and_events(root)[1]), default=0),
                'seed_round1_end_seq': seed_boundary, 'seed_round1_actions_used': seed['actions_used'],
                'seed_round1_best_latency_us': seed.get('best_latency_us'),
                'seed_round1_best_snapshot_id': seed.get('best_snapshot_id'),
                'seed_round1_workspaces': seed.get('workspaces', []),
                'handoff_source': handoff_source, 'baseline_latency_us': baseline,
                'execution_mode': 'seeded_from_run', 'seed_round1_run': str(seed_root),
                'total_hardware_budget': seed['total_hardware_budget'],
                'seed_round1_final_result': (str(seed_root / 'final_result.json')
                    if (seed_root / 'final_result.json').is_file() else None)}
            _atomic_json(_state_path(root), state)
            return _run_pi_round(profile, root, workspace_path, text, method_dir / 'round_2', stop)

        worker0 = Path(context['workspace'])
        state = {'round1_workspace': worker0.name, 'round1_started': True, 'round2_triggered': False,
                 'execution_mode': 'native_two_stage'}
        _atomic_json(_state_path(root), state)
        rc1 = _run_pi_round(profile, root, worker0, (root / 'prompt.txt').read_text(), method_dir / 'round_1', stop)
        state['round1_exit_code'] = rc1
        r1_dir = method_dir / 'round_1'
        r1_ids = relay.extract_session_ids_from_stdout(r1_dir / 'stdout.log')
        relay.collect_round_artifacts(root, r1_dir, worker0, started=True,
                                      close_reason=request.get('close_reason'), known_session_ids=r1_ids)
        record, events = relay.read_session_and_events(root)
        state['round1_end_seq'] = max((e.get('seq', 0) for e in events), default=0)
        used = relay.count_accepted_hardware_actions(events)
        remaining = relay.compute_remaining_budget(record, used)
        if stop.is_set():
            reason = 'interrupted'
        elif rc1 != 0:
            reason = 'round1_nonzero_exit'
        elif remaining != 'unlimited' and remaining <= 0:
            reason = 'budget_exhausted'
        elif record.get('status') != 'running' or record.get('exploration_closed'):
            reason = 'exploration_closed'
        else:
            reason = None
        if reason:
            state['round2_skip_reason'] = reason
            _atomic_json(_state_path(root), state)
            return rc1
        best = relay.select_best_valid_event(events)
        source_kind, source, digest = relay.resolve_restore_source(root, record, best, worker0)
        workspace_path, failure = relay.fork_workspace_via_cli(root, worker0, ROOT)
        if failure:
            state['round2_skip_reason'] = 'fork_failed:' + failure['error']
            _atomic_json(_state_path(root), state)
            return rc1
        relay.restore_candidate_cleanly(source, workspace_path, expected_sha256=digest)
        names = sorted(record.get('workspaces', {}).keys())
        outputs = [f'../{name}/.benchmark_outputs/' for name in names]
        baseline = relay.read_baseline_latency_us(root, worker0)
        best_latency = (best.get('observation') or {}).get('latency_us') if best else None
        speedup = baseline / best_latency if baseline and best_latency else None
        text = prompt.make_round2_prompt(request['experiment'], context, context['case'],
            (DIRECTORY / 'instructions.md').read_text(), workspace_name=workspace_path.name,
            prev_outputs_paths=outputs, remaining_budget=remaining, handoff_source=source_kind,
            baseline_latency_us=baseline, round1_best_latency_us=best_latency, current_speedup=speedup)
        state.update(round2_triggered=True, round2_workspace=workspace_path.name,
                     handoff_source=source_kind, baseline_latency_us=baseline)
        _atomic_json(_state_path(root), state)
        return _run_pi_round(profile, root, workspace_path, text, method_dir / 'round_2', stop)
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


def collect(request):
    context = request['context']
    root = Path(context['session_root'])
    record, events = relay.read_session_and_events(root)
    state_path = _state_path(root)
    try:
        state = json.loads(state_path.read_text())
    except (OSError, ValueError):
        seed = request.get('preflight', {}).get('seed_round1')
        state = {'round1_started': (root / 'method/round_1').is_dir(), 'round2_triggered': False,
                 'execution_mode': 'seeded_from_run' if seed else 'native_two_stage',
                 }
        if seed:
            state.update(seed_round1_run=seed['run'], seed_round1_actions_used=seed['actions_used'],
                seed_round1_best_latency_us=seed.get('best_latency_us'),
                seed_round1_best_snapshot_id=seed.get('best_snapshot_id'),
                seed_round1_workspaces=seed.get('workspaces', []),
                handoff_source=seed.get('handoff_source'),
                total_hardware_budget=seed.get('total_hardware_budget'),
                seed_round1_final_result=(str(Path(seed['run']) / 'final_result.json')
                    if (Path(seed['run']) / 'final_result.json').is_file() else None))
        else:
            state['round1_workspace'] = Path(context['workspace']).name
    if state.get('round1_started') and not state.get('round2_triggered') and not state.get('round2_skip_reason'):
        if request.get('close_reason') in ('user_interrupt', 'user_interrupted', 'interrupted'):
            state['round2_skip_reason'] = 'interrupted'
        elif record.get('close_reason') == 'user_interrupt':
            state['round2_skip_reason'] = 'interrupted'
        elif record.get('status') == 'exhausted':
            state['round2_skip_reason'] = 'budget_exhausted'
        elif record.get('exploration_closed'):
            state['round2_skip_reason'] = 'exploration_closed'
    native1, native2 = [], []
    for key, name in (('round1_workspace', 'round_1'), ('round2_workspace', 'round_2')):
        round_dir = root / 'method' / name
        if not round_dir.is_dir():
            continue
        ws_name = state.get(key)
        if ws_name:
            ws = root / 'workspaces' / ws_name
            artifacts = relay.collect_round_artifacts(root, round_dir, ws, started=True,
                close_reason=request.get('close_reason'))
            paths = [Path(item) for item in artifacts['files']]
            if name == 'round_1':
                native1 = paths
            else:
                native2 = paths
    stdout = root / 'stdout.log'
    if stdout.is_file():
        file_tree.atomic_bytes(root / 'agent/events.jsonl', recording.read_bytes(stdout), mode=0o440)
    summary = relay.build_relay_summary(root, record, events, state, native1, native2)
    summary['max_hardware_actions'] = state.get('total_hardware_budget', summary['max_hardware_actions'])
    if state.get('execution_mode') == 'seeded_from_run':
        seed_root = Path(state['seed_round1_run'])
        seed_record, seed_events = relay.read_session_and_events(seed_root)
        seed_paths = []
        seed_workspace_paths = {str((seed_root / seed_record['workspaces'][name]['path']).resolve())
                                for name in state.get('seed_round1_workspaces', [])}
        for path in (seed_root / 'agent/native').glob('*.jsonl'):
            header = next(recording._json_lines(path), {})
            if header.get('cwd') in seed_workspace_paths:
                seed_paths.append(path)
        summary['round1_actions_used'] = state.get('seed_round1_actions_used', 0)
        summary['round1_best_latency_us'] = state.get('seed_round1_best_latency_us')
        summary['round1_best_snapshot_id'] = state.get('seed_round1_best_snapshot_id')
        summary['round1_tokens'] = relay.summarize_round_tokens(seed_paths)
        summary['round1_end_seq'] = state.get('seed_round1_end_seq')
    _atomic_json(root / 'method/relay_summary.json', summary)
    all_native = recording.collect(root, request['preflight']['profile'], Path(context['workspace']),
                                   started=request.get('started', False), close_reason=request.get('close_reason'))
    native_ids, native_files = [], []
    for path in sorted((root / 'agent/native').glob('*.jsonl')):
        header = next(recording._json_lines(path), {})
        identity = header.get('id')
        if isinstance(identity, str):
            native_ids.append(identity)
        data = recording.read_bytes(path)
        native_files.append({'path': str(path.relative_to(root)), 'source': str(path),
                             'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)})
    missing_required_transcript = (
        state.get('round2_triggered') and not native2
        or (state.get('execution_mode') != 'seeded_from_run'
            and state.get('round1_started') and not native1)
    )
    if missing_required_transcript:
        all_native['status'] = 'missing'
    elif native_files:
        all_native['native_session_ids'] = sorted(set(native_ids))
        all_native['files'] = native_files
        all_native['status'] = 'recorded'
    archives = {}
    for relative, archive in (('agent/native', 'agent_native_archive'), ('agent/events.jsonl', 'agent_events_archive'),
        ('method/round_1', 'round_1_archive'), ('method/round_2', 'round_2_archive'),
        ('method/relay_state.json', 'relay_state_archive')):
        if (root / relative).exists():
            relay.readonly_archive(root / relative)
            archives[archive] = relative
    return {'schema_version': 1, 'records': {'agent/session.json': all_native,
        'method/relay_summary.json': summary}, 'archives': archives, 'recording': all_native}


def main():
    try:
        operation, filename = sys.argv[1:]
        request = json.loads(Path(filename).read_text())
        result = {'preflight': preflight, 'prepare': prepare, 'run': run, 'collect': collect}[operation](request)
        if operation == 'run':
            return result if type(result) is int else 0
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception as error:
        known = isinstance(error, (ConfigError, BackendUnavailable))
        print(json.dumps({'schema_version': 1, 'error_code': getattr(error, 'error_code', 'infrastructure_error'),
                          'message': str(error) if known else 'Two-stage participant operation failed'}))
        return 2 if getattr(error, 'error_code', None) == 'invalid_request' else 5


if __name__ == '__main__':
    raise SystemExit(main())
