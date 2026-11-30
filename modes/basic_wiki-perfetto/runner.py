#!/usr/bin/env python3
"""Basic single-Agent lifecycle with the read-only PyPTO Wiki."""
import hashlib
import grp
import importlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys

sys.dont_write_bytecode = True
DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[1]
sys.path[:0] = [str(DIRECTORY), str(ROOT), str(ROOT / 'evaluator')]

import isolation
from modes._shared.adapters import BackendUnavailable, get_adapter
from modes._shared.config import ConfigError, load_profile, render
from modes._shared import provenance, recording, provider

resources = importlib.import_module('modes.basic_wiki-perfetto.resources')
make_prompt = importlib.import_module('modes.basic_wiki-perfetto.prompt').make_prompt
tools = importlib.import_module('modes.basic_wiki-perfetto.tools')


def with_perfetto_skill(argv, skill_file, prompt):
    """Pass the frozen Mode skill to Pi without changing the user's message."""
    argv = list(map(str, argv))
    skill_file = str(skill_file)
    for index, value in enumerate(argv[:-1]):
        if value == '--skill' and argv[index + 1] == skill_file:
            return argv
        if value == f'--skill={skill_file}':
            return argv
    try:
        index = argv.index(prompt)
    except ValueError:
        index = argv.index('{prompt}') if '{prompt}' in argv else len(argv)
    argv[index:index] = ['--skill', skill_file]
    return argv


def configure_image_read(config_directory):
    """Keep Pi image reads raw when the sandbox lacks its resize runtime."""
    settings_path = Path(config_directory) / 'settings.json'
    if not settings_path.is_file():
        return
    settings = json.loads(settings_path.read_text())
    settings['images'] = {**settings.get('images', {}), 'autoResize': False}
    mode = settings_path.stat().st_mode & 0o777
    try:
        settings_path.chmod(mode | 0o200)
        settings_path.write_text(json.dumps(settings, indent=2) + '\n')
    finally:
        settings_path.chmod(mode)


def preflight(request):
    optimizer = request['experiment']['optimizer']
    if optimizer['backend'] != 'pi':
        raise ConfigError('basic_wiki-perfetto supports only Pi')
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
    profile = provider.prepare(ready['profile'], run_root,
                               gateway=isolation.enabled() and bool(ready['profile'].get('mode_provider')))
    configure_image_read(run_root / 'agent/pi-config')
    wiki = resources.freeze_wiki(ROOT / 'pto_wiki/pypto_wiki', run_root, workspace)
    guide = resources.freeze_resources(DIRECTORY / 'knowledge/perfetto', run_root,
                                       workspace, 'perfetto', 'SKILL.md')
    instructions = (DIRECTORY / 'instructions.md').read_bytes()
    prompt = make_prompt(request['experiment'], context, context['case'], instructions.decode(),
                         Path(wiki['visible_path']) / 'INDEX.md',
                         Path(guide['visible_path']) / 'SKILL.md')
    extension_root = run_root / 'agent/pi-tools'
    extension_root.mkdir(parents=True, exist_ok=True)
    gid = grp.getgrnam('ptobench-share').gr_gid
    os.chown(extension_root, -1, gid)
    extension_root.chmod(0o750)
    extension = extension_root / 'pi_perfetto.ts'
    shutil.copyfile(DIRECTORY / 'bridge/pi_perfetto.ts', extension)
    manifest = json.loads((DIRECTORY / 'perfetto_manifest.json').read_text())
    specs = extension_root / 'perfetto_specs.json'
    specs.write_text(json.dumps(manifest['specifications'], indent=2) + '\n')
    for path in (extension, specs):
        os.chown(path, -1, gid)
        path.chmod(0o440)
    resources.readonly(run_root / 'method/resources')
    argv, additions = render(profile, workspace, run_root, prompt)
    skill_file = Path(guide['visible_path']) / 'SKILL.md'
    argv = with_perfetto_skill(argv, skill_file, prompt)
    configured_profile = {**profile, 'argv': argv}
    configuration = provenance.freeze_agent(run_root, configured_profile, workspace,
                                             {**os.environ, **additions})
    files = ('runner.py', 'prompt.py', 'instructions.md', 'resources.py', 'mode.yaml',
             'tools.py', 'renderer.py', 'perfetto_manifest.json', 'bridge/pi_perfetto.ts',
             'trace_service.py', 'perfetto_query.py', 'ui_runtime.py', 'ui_runner.cjs',
             'knowledge/perfetto/SKILL.md',
             'knowledge/perfetto/references/pypto-workflow.md')
    identities = {name: hashlib.sha256((DIRECTORY / name).read_bytes()).hexdigest() for name in files}
    mode = {'id': 'basic_wiki-perfetto', 'instructions': instructions.decode(), 'files': identities}
    return {'schema_version': 1, 'records': {
        'prompt.txt': prompt, 'profile.json': profile, 'mode.json': mode,
        'method/wiki.json': wiki, 'method/perfetto_guidance.json': guide,
        'backend.json': {'backend': ready['backend'], 'argv': argv, 'cwd': str(workspace),
                         'profile_sha256': profile['sha256']},
        'agent/configuration.json': configuration},
        'archives': {'agent_configuration': 'agent/config', 'wiki_resources': 'method/resources/pypto_wiki',
                     'perfetto_guidance': 'method/resources/perfetto',
                     'perfetto_extension': 'agent/pi-tools/pi_perfetto.ts',
                     'perfetto_specifications': 'agent/pi-tools/perfetto_specs.json'}}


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
    argv = with_perfetto_skill(argv, Path(context['workspace']) / '.mode_resources/perfetto/SKILL.md', prompt)
    environment = {**os.environ, **additions, **provider.credentials(profile)}
    server = None
    previous = {}
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.signal(signum, stop)
        server = tools.ToolServer(tools.PerfettoToolAdapter(run_root, workspace=context['workspace']),
                                  run_root / 'agent/perfetto.sock',
                                  run_root / 'method/perfetto_calls')
        argv, environment = isolation.agent_command(
            argv, cwd=context['workspace'], environment=environment,
            workspace=context['workspace'], session_root=run_root, backend='pi',
            pi_tool_extension=run_root / 'agent/pi-tools/pi_perfetto.ts',
            pi_tool_socket=server.path)
        return agent_launch.run_process(argv, cwd=context['workspace'], environment=environment)
    finally:
        for signum in previous:
            signal.signal(signum, signal.SIG_IGN)
        try:
            if server is not None:
                server.close()
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)


def collect(request):
    context = request['context']
    run_root = Path(context['session_root'])
    result = recording.collect(run_root, request['preflight']['profile'], Path(context['workspace']),
                               started=request['started'], close_reason=request['close_reason'])
    tools.interrupt_unfinished(run_root / 'method/perfetto_calls')
    (run_root / 'agent/perfetto.sock').unlink(missing_ok=True)
    wiki = json.loads((run_root / 'method/wiki.json').read_text())
    verification = resources.verify_wiki(wiki)
    if not verification['unchanged']:
        result = {**result, 'status': 'missing', 'reason': 'Wiki copy integrity failed'}
    guide_path = run_root / 'method/perfetto_guidance.json'
    guide_verification = None
    if guide_path.exists():
        guide_verification = resources.verify_resources(json.loads(guide_path.read_text()))
        if not guide_verification['unchanged']:
            result = {**result, 'status': 'missing', 'reason': 'Perfetto guidance integrity failed'}
    archives = {name: relative for name, relative in (
        ('agent_native_archive', 'agent/native'), ('agent_events_archive', 'agent/events.jsonl'))
        if (run_root / relative).exists()}
    archives.update({name: relative for name, relative in (
        ('perfetto_calls', 'method/perfetto_calls'),
        ('perfetto_registration', 'method/perfetto_registration.json'),
        ('perfetto_guidance', 'method/resources/perfetto'))
        if (run_root / relative).exists()})
    for relative in archives.values():
        path = run_root / relative
        if path.is_dir():
            resources.readonly(path)
        else:
            path.chmod(0o440)
    records = {'agent/session.json': result, 'method/wiki_verification.json': verification}
    if guide_verification is not None:
        records['method/perfetto_guidance_verification.json'] = guide_verification
    return {'schema_version': 1, 'records': records, 'archives': archives, 'recording': result}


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
                          'message': str(error) if known else 'basic_wiki-perfetto participant operation failed'}))
        return 2 if getattr(error, 'error_code', None) == 'invalid_request' else 5


if __name__ == '__main__':
    raise SystemExit(main())
