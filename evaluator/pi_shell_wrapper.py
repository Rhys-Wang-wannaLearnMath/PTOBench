#!/usr/bin/python3
"""Run Pi's Bash tool in a child mount and PID namespace on the same Workspace."""
import json
import os
from pathlib import Path
import sys


ALLOWED_NAMES = {
    'PATH', 'LANG', 'LC_ALL', 'TZ', 'TERM', 'LD_LIBRARY_PATH', 'HOME', 'TMPDIR',
    'PTOAS_ROOT', 'CANN_ROOT',
    'CMAKE_BUILD_PARALLEL_LEVEL', 'MAKEFLAGS', 'OMP_NUM_THREADS',
    'PTOBENCH_RPC_SOCKET', 'PTOBENCH_CANNBOT_SOCKET', 'PTOBENCH_SANDBOX',
    'PTOBENCH_STACK_SRC_ROOT',
    'PTOBENCH_AGENT_DISPATCH_ID', 'PTOBENCH_AGENT_PARENT_TOOL_CALL_ID',
    'PYTHONDONTWRITEBYTECODE', 'PYTHONNOUSERSITE',
}


def sandbox_argv(command, *, cwd, environment, config):
    workspace_root = Path(config['workspace_root']).resolve(strict=True)
    working_directory = Path(cwd).resolve(strict=True)
    try:
        working_directory.relative_to(workspace_root)
    except ValueError as error:
        raise RuntimeError('Pi Shell must start inside the current Session Workspace') from error
    argv = [
        config['bwrap'], '--die-with-parent', '--unshare-user', '--unshare-pid', '--unshare-ipc',
        '--unshare-uts', '--cap-drop', 'ALL', '--ro-bind', '/', '/', '--proc', '/proc',
        '--dev', '/dev', '--tmpfs', '/tmp', '--tmpfs', '/home/ptobench',
        '--bind', str(workspace_root), str(workspace_root),
        '--tmpfs', '/run/ptobench/internal',
    ]
    # Re-bind sibling pto_stack_src RO so it remains visible even when session_root lives under /tmp.
    stack_src_root = workspace_root.parent / 'pto_stack_src'
    if stack_src_root.is_dir():
        argv.extend(['--ro-bind', str(stack_src_root), str(stack_src_root)])
    # Masking /run/ptobench/internal removes runtime/, network/api.sock, pi-config/,
    # pi-tools/ (including extensions), and agent-sessions/ in one mount while keeping
    # /run/ptobench/cli.sock and /run/ptobench/cannbot.sock available.
    filtered = {key: value for key, value in environment.items()
                if key in ALLOWED_NAMES or key.startswith(('ASCEND_', 'HCCL_'))}
    filtered.update(HOME='/home/ptobench', TMPDIR='/tmp', PYTHONDONTWRITEBYTECODE='1',
                    PYTHONNOUSERSITE='1', PTOBENCH_SANDBOX='1')
    for key, value in sorted(filtered.items()):
        argv.extend(['--setenv', key, value])
    argv.extend(['--chdir', str(working_directory), '--', '/bin/bash', *map(str, command)])
    return argv


def main():
    config = json.loads((Path(__file__).resolve().parent / 'shell.json').read_text())
    argv = sandbox_argv(sys.argv[1:], cwd=os.getcwd(), environment=os.environ, config=config)
    os.execve(config['bwrap'], argv, {'PATH': os.defpath})


if __name__ == '__main__':
    main()
