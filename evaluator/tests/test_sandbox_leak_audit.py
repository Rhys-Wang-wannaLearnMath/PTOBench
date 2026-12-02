from __future__ import annotations

import grp
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

import agent_launch
import common
import isolation
import sandbox_supervisor

TEST_PYTHON = str(Path(sys.prefix) / 'bin/python')


class SandboxLeakAuditTests(unittest.TestCase):
    def setUp(self):
        self._orig_sandbox = os.environ.get('PTOBENCH_SANDBOX')
        os.environ['PTOBENCH_SANDBOX'] = '1'
        isolation.check_available()

    def tearDown(self):
        if self._orig_sandbox is None:
            os.environ.pop('PTOBENCH_SANDBOX', None)
        else:
            os.environ['PTOBENCH_SANDBOX'] = self._orig_sandbox

    def _prepare_agent_session(self, base: Path):
        share_gid = grp.getgrnam('ptobench-share').gr_gid

        def shared(path: Path, mode: int):
            os.chown(path, os.getuid(), share_gid)
            path.chmod(mode)

        shared(base, 0o2710)
        root = base / 'session'
        root.mkdir()
        shared(root, 0o2710)
        workspaces = root / 'workspaces'
        workspaces.mkdir()
        shared(workspaces, 0o2750)
        workspace = workspaces / 'worker_000'
        workspace.mkdir()
        shared(workspace, 0o2750)
        for name, mode in (('candidate', 0o2770), ('.benchmark_context', 0o2750), ('.benchmark_outputs', 0o2750)):
            d = workspace / name
            d.mkdir()
            shared(d, mode)
        endpoints = root / 'broker-endpoints'
        endpoints.mkdir()
        shared(endpoints, 0o2710)
        rpc, gateway = endpoints / 'rpc.sock', endpoints / 'api.sock'
        s_rpc = socket.socket(socket.AF_UNIX)
        s_rpc.bind(str(rpc))
        s_rpc.listen(1)
        self.addCleanup(s_rpc.close)
        s_api = socket.socket(socket.AF_UNIX)
        s_api.bind(str(gateway))
        s_api.listen(1)
        self.addCleanup(s_api.close)
        transport_dir, transport = sandbox_supervisor._copy_cli_transport(root)
        self.addCleanup(shutil.rmtree, transport_dir, True)
        env = {
            'PATH': os.environ.get('PATH', os.defpath),
            'PTOBENCH_RPC_SOCKET': str(rpc),
            'PTOBENCH_API_PROXY_SOCKET': str(gateway),
            'PTOBENCH_CLIENT_PATH': str(transport),
        }
        return root, workspace, env

    def test_agent_sandbox_and_pi_shell_have_compilers_and_zero_leaks(self):
        with tempfile.TemporaryDirectory(prefix='ptobench-leak-audit-') as tmp:
            root, workspace, env = self._prepare_agent_session(Path(tmp))
            result_file = workspace / 'candidate' / 'audit_result.json'
            stack_src = str((root / 'pto_stack_src').resolve())
            probe = f'''
import glob, json, os, pathlib, subprocess

out = {{}}
# 1. Verify inside nested ptobench-shell (Pi Bash tool)
shell_script = """
set -e
test ! -e /ptobench
test ! -e /run/ptobench/internal/network/api.sock
test -z "$(ls -A /run/ptobench/internal)"
ptoas --version >/dev/null
ccec --version >/dev/null
if ls /dev/davinci* >/dev/null 2>&1; then
    echo "LEAK: davinci device visible" >&2
    exit 91
fi
test -f ../../pto_stack_src/pypto_python/__init__.py
test -f ../../pto_stack_src/pypto_cpp/src/backend/common/soc.cpp
test -f ../../pto_stack_src/pypto_build/compile_commands.json
test -d ../../pto_stack_src/pto_isa/include
test -f ../../pto_stack_src/simpler/pto_isa.pin
test -f "$PTOBENCH_STACK_SRC_ROOT/pypto_python/__init__.py"
echo "SHELL_OK"
"""
proc = subprocess.run(
    ['/run/ptobench/internal/pi-tools/ptobench-shell', '-c', shell_script],
    cwd={str(workspace)!r}, capture_output=True, text=True, check=False,
)
assert proc.returncode == 0, f"ptobench-shell failed rc={{proc.returncode}} stdout={{proc.stdout}} stderr={{proc.stderr}}"
assert 'SHELL_OK' in proc.stdout
out['shell_ok'] = True

# 2. Verify read-only on <session_root>/pto_stack_src
stack_src = {stack_src!r}
for ro_target in (
    stack_src + '/pypto_python/__init__.py',
    stack_src + '/pypto_cpp/src/backend/common/soc.cpp',
    stack_src + '/simpler/pto_isa.pin',
):
    try:
        with open(ro_target, 'a'):
            pass
    except OSError:
        pass
    else:
        raise AssertionError('pto_stack_src was writable: ' + ro_target)

# 3. Exhaustive leak audit: forbidden paths MUST NOT exist or contain files
forbidden_absent = [
    '/ptobench',
    '/dev/davinci0',
    '/dev/davinci_manager',
    '/dev/devmm_svm',
    '/dev/hisi_hdc',
    '/data2/ziruiwang/ptobench/sealed_assets',
    '/data2/ziruiwang/ptobench/sealed_assets_opt',
    {str(common.BENCHMARK_ROOT / '.git')!r},
    {str(common.REPO_ROOT / '.git')!r},
    {str(common.BENCHMARK_ROOT / 'cases')!r},
    {str(common.BENCHMARK_ROOT / 'sealed_assets')!r},
    {str(common.BENCHMARK_ROOT / 'modes/basic/.env')!r},
    {str(common.BENCHMARK_ROOT / 'evaluator/referee_host.py')!r},
    {str(common.BENCHMARK_ROOT / 'evaluator/sandbox_supervisor.py')!r},
    '/data1/home/ziruiwang/pypto-official-747e1e4b/examples',
    '/data1/home/ziruiwang/pypto-official-747e1e4b/tests',
    '/data1/home/ziruiwang/pypto-official-747e1e4b/benchmarks',
    '/data1/home/ziruiwang/pypto-official-747e1e4b/docs',
    '/data1/home/ziruiwang/pypto-official-747e1e4b/.git',
    stack_src + '/pypto_cpp/examples',
    stack_src + '/pypto_cpp/tests',
    stack_src + '/pypto_cpp/benchmarks',
    stack_src + '/pypto_cpp/docs',
    stack_src + '/pypto_cpp/scripts',
    stack_src + '/pypto_cpp/.git',
    stack_src + '/pto_isa/kernels',
    stack_src + '/pto_isa/tests',
    stack_src + '/pto_isa/demos',
    stack_src + '/pto_isa/.git',
]
leaks = [p for p in forbidden_absent if pathlib.Path(p).exists()]
assert not leaks, f'Forbidden paths visible in Agent sandbox: {{leaks}}'

# 4. Masked goldens directories must contain zero golden files
for gdir in (
    stack_src + '/simpler/simpler_setup/goldens',
    *glob.glob(str(pathlib.Path(os.path.realpath({TEST_PYTHON!r})).parents[1]) + '/lib/python*/site-packages/simpler_setup/goldens'),
):
    gp = pathlib.Path(gdir)
    if gp.exists():
        py_files = list(gp.rglob('*.py'))
        assert not py_files, f'Golden python files visible under {{gdir}}: {{py_files}}'

# 5. Also verify pto-isa under site-packages has no kernels/tests/demos/.git
for pto_dir in glob.glob(str(pathlib.Path({sys.prefix!r}) / 'lib/python*/site-packages/simpler_setup/_assets/build/pto-isa')):
    for bad in ('kernels', 'tests', 'demos', '.git'):
        assert not (pathlib.Path(pto_dir) / bad).exists(), f'pto-isa leak: {{pto_dir}}/{{bad}}'

pathlib.Path({str(result_file)!r}).write_text(json.dumps(out))
'''
            cmd, launch_env = isolation.agent_command(
                [TEST_PYTHON, '-c', probe],
                cwd=workspace,
                environment=env,
                workspace=workspace,
                session_root=root,
            )
            manifest = json.loads((root / 'filesystem_isolation.json').read_text())
            self.assertEqual(manifest['symlinks'], [])
            self.assertFalse(any(m['access'] == 'device' for m in manifest['mounts']))
            self.assertFalse(any(m['destination'] == '/ptobench' or m['destination'].startswith('/ptobench/')
                                 for m in manifest['mounts']))
            rw_dests = {m['destination'] for m in manifest['mounts'] if m['access'] == 'rw'}
            self.assertEqual(
                rw_dests,
                {str((root / 'workspaces').resolve()),
                 '/run/ptobench/internal/agent-sessions',
                 '/run/ptobench/internal/runtime/bridge'},
            )
            rc = agent_launch.run_process(cmd, cwd=workspace, environment=launch_env)
            self.assertEqual(rc, 0)
            self.assertTrue(result_file.is_file())
            self.assertTrue(json.loads(result_file.read_text())['shell_ok'])

    def test_eval_worker_view_has_zero_leaks(self):
        with tempfile.TemporaryDirectory(prefix='ptobench-worker-audit-') as tmp:
            runtime_tree = isolation.copy_runtime(Path(tmp) / 'runtime')
            view = isolation.View().system()
            isolation.runtime_mounts(view, runtime_tree)
            probe = f'''
import glob, pathlib, sys
forbidden = [
    '/data2/ziruiwang/ptobench/sealed_assets',
    '/data2/ziruiwang/ptobench/sealed_assets_opt',
    {str(common.BENCHMARK_ROOT / '.git')!r},
    {str(common.BENCHMARK_ROOT / 'modes/basic/.env')!r},
    {str(common.BENCHMARK_ROOT / 'evaluator/referee_host.py')!r},
    {str(common.BENCHMARK_ROOT / 'evaluator/sandbox_supervisor.py')!r},
    {str(common.BENCHMARK_ROOT / 'cases')!r},
    '/data1/home/ziruiwang/pypto-official-747e1e4b/examples',
    '/data1/home/ziruiwang/pypto-official-747e1e4b/tests',
    '/data1/home/ziruiwang/pypto-official-747e1e4b/benchmarks',
    '/data1/home/ziruiwang/pypto-official-747e1e4b/docs',
]
leaks = [p for p in forbidden if pathlib.Path(p).exists()]
assert not leaks, f'Worker leaks: {{leaks}}'
for pto_dir in glob.glob(str(pathlib.Path(sys.prefix) / 'lib/python*/site-packages/simpler_setup/_assets/build/pto-isa')):
    for bad in ('kernels', 'tests', 'demos', '.git'):
        assert not (pathlib.Path(pto_dir) / bad).exists(), f'Worker pto-isa leak: {{pto_dir}}/{{bad}}'
for gdir in glob.glob(str(pathlib.Path(sys.prefix) / 'lib/python*/site-packages/simpler_setup/goldens')):
    assert not list(pathlib.Path(gdir).rglob('*.py')), f'Worker goldens leak: {{gdir}}'
'''
            env = isolation.clean_environment()
            proc = subprocess.run(
                view.argv([TEST_PYTHON, '-c', probe], cwd='/tmp', environment=env),
                env=isolation.sandbox_launcher_environment(env),
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == '__main__':
    unittest.main()
