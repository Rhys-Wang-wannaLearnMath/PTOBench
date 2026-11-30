#!/usr/bin/env python3
"""Basic single-Agent lifecycle with the read-only optimization Wiki."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[1]
sys.path[:0] = [str(DIRECTORY), str(ROOT), str(ROOT / 'evaluator')]

import isolation
from modes._shared.adapters import BackendUnavailable, get_adapter
from modes._shared.config import ConfigError, load_profile, render
from modes._shared import provenance, recording, provider

resources = importlib.import_module('modes.basic_wiki.resources')
make_prompt = importlib.import_module('modes.basic_wiki.prompt').make_prompt


def preflight(request):
    optimizer = request['experiment']['optimizer']
    if optimizer['backend'] != 'pi':
        raise ConfigError('basic_wiki supports only Pi')
    resources.inventory(ROOT / 'pto_wiki/pypto_wiki')
    profile = recording.prepare_profile(provider.configure(
        load_profile(optimizer['backend'], optimizer['profile']), DIRECTORY))
    info = get_adapter(optimizer['backend']).preflight(profile)
    return {'schema_version': 1, 'profile': profile, 'backend': info.to_dict(),
            'optimizer_metadata': {'command': profile['argv'], 'tool_version': info.version}}


def prepare(request):
    context = request['context']
    run_root, workspace = Path(context['session_root']), Path(context['workspace'])
    ready = request['preflight']
    ready_profile = ready['profile']
    gateway = (isolation.enabled() and ready_profile.get('backend') == 'pi'
               and bool(ready_profile.get('mode_provider')))
    profile = provider.prepare(ready_profile, run_root, gateway=gateway)
    wiki = resources.freeze_wiki(ROOT / 'pto_wiki/pypto_wiki', run_root, workspace)
    instructions = (DIRECTORY / 'instructions.md').read_bytes()
    prompt = make_prompt(request['experiment'], context, context['case'], instructions.decode(),
                         Path(wiki['visible_path']) / 'INDEX.md')
    resources.readonly(run_root / 'method/resources')
    argv, additions = render(profile, workspace, run_root, prompt)
    configuration = provenance.freeze_agent(run_root, profile, workspace, {**os.environ, **additions})
    identities = {name: hashlib.sha256((DIRECTORY / name).read_bytes()).hexdigest()
                  for name in ('runner.py', 'prompt.py', 'instructions.md', 'resources.py', 'mode.yaml')}
    mode = {'id': 'basic_wiki', 'instructions': instructions.decode(), 'files': identities}
    return {'schema_version': 1, 'records': {
        'prompt.txt': prompt, 'profile.json': profile, 'mode.json': mode,
        'method/wiki.json': wiki,
        'backend.json': {'backend': ready['backend'], 'argv': argv, 'cwd': str(workspace),
                         'profile_sha256': profile['sha256']},
        'agent/configuration.json': configuration},
        'archives': {'agent_configuration': 'agent/config', 'wiki_resources': 'method/resources'}}


def run(request):
    import agent_launch
    profile = request['preflight']['profile']
    isolation.require_agent_isolation(profile)
    context = request['context']
    run_root = Path(context['session_root'])
    if profile.get('mode_provider'):
        profile = json.loads((run_root / 'profile.json').read_text())
    prompt = (run_root / 'prompt.txt').read_text()
    argv, additions = render(profile, context['workspace'], run_root, prompt)
    environment = {**os.environ, **additions, **provider.credentials(profile)}
    argv, environment = isolation.agent_command(
        argv, cwd=context['workspace'], environment=environment,
        workspace=context['workspace'], session_root=run_root, backend='pi',
    )
    return agent_launch.run_process(argv, cwd=context['workspace'], environment=environment)


def collect(request):
    context = request['context']
    run_root = Path(context['session_root'])
    result = recording.collect(run_root, request['preflight']['profile'], Path(context['workspace']),
                               started=request['started'], close_reason=request['close_reason'])
    wiki = json.loads((run_root / 'method/wiki.json').read_text())
    verification = resources.verify_wiki(wiki)
    if not verification['unchanged']:
        result = {**result, 'status': 'missing', 'reason': 'Wiki copy integrity failed'}
    archives = {name: relative for name, relative in (
        ('agent_native_archive', 'agent/native'), ('agent_events_archive', 'agent/events.jsonl'))
        if (run_root / relative).exists()}
    for relative in archives.values():
        path = run_root / relative
        if path.is_dir():
            resources.readonly(path)
        else:
            path.chmod(0o440)
    return {'schema_version': 1, 'records': {'agent/session.json': result,
             'method/wiki_verification.json': verification}, 'archives': archives, 'recording': result}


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
                          'message': str(error) if known else 'basic_wiki participant operation failed'}))
        return 2 if getattr(error, 'error_code', None) == 'invalid_request' else 5


if __name__ == '__main__':
    raise SystemExit(main())
