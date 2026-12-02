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
import ptobench_toolchain
import sandbox_supervisor
import workspace as workspace_mod

TEST_PYTHON = str(Path(sys.prefix) / 'bin/python')


class PtobenchToolchainCliTests(unittest.TestCase):
    def setUp(self):
        self._orig_sandbox = os.environ.get('PTOBENCH_SANDBOX')
        os.environ['PTOBENCH_SANDBOX'] = '1'
        isolation.check_available()

    def tearDown(self):
        if self._orig_sandbox is None:
            os.environ.pop('PTOBENCH_SANDBOX', None)
        else:
            os.environ['PTOBENCH_SANDBOX'] = self._orig_sandbox

    def _create_sandboxed_workspace(self, base: Path, case_id: str):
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
        ws = workspaces / 'worker_000'
        case_dir, sealed, case = common.resolve_case(case_id)
        workspace_mod.init_workspace(case_dir, sealed, case, ws, publish=True)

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
        return root, ws, env

    def _run_in_agent_shell(self, root: Path, ws: Path, env: dict, script: str) -> tuple[int, str, str]:
        out_file = ws / 'candidate' / '.cli_test_out.json'
        probe = f'''
import json, pathlib, subprocess
p = subprocess.run(
    ['/run/ptobench/internal/pi-tools/ptobench-shell', '-c', {script!r}],
    cwd={str(ws)!r}, capture_output=True, text=True, check=False,
)
pathlib.Path({str(out_file)!r}).write_text(json.dumps({{
    'rc': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr,
}}))
'''
        cmd, launch_env = isolation.agent_command(
            [TEST_PYTHON, '-c', probe],
            cwd=ws,
            environment=env,
            workspace=ws,
            session_root=root,
        )
        rc = agent_launch.run_process(cmd, cwd=ws, environment=launch_env)
        self.assertEqual(rc, 0)
        res = json.loads(out_file.read_text(encoding='utf-8'))
        out_file.unlink(missing_ok=True)
        return res['rc'], res['stdout'], res['stderr']

    def test_checkout_rejects_traversal_symlinks_unknown_layers(self):
        with tempfile.TemporaryDirectory(prefix='ptobench-cli-sec-') as tmp:
            ws = Path(tmp) / 'ws'
            (ws / 'candidate').mkdir(parents=True)
            for bad_args in (
                ['checkout', 'unknown_layer', 'foo.py', str(ws)],
                ['checkout', 'pto-isa', '../etc/passwd', str(ws)],
                ['checkout', 'pto-isa', '/etc/passwd', str(ws)],
                ['checkout', 'pto-isa', 'kernels/foo.hpp', str(ws)],
                ['checkout', 'pypto_cpp', 'examples/foo.py', str(ws)],
                ['checkout', 'simpler', 'simpler_setup/goldens/foo.py', str(ws)],
            ):
                rc = ptobench_toolchain.main(bad_args)
                self.assertNotEqual(rc, 0, f'expected failure for {bad_args}')

    def test_agent_sandbox_compile_jit_l2_lock_ir_checkout_diff_and_simpler_build(self):
        with tempfile.TemporaryDirectory(prefix='ptobench-cli-l2-') as tmp:
            root, ws, env = self._create_sandboxed_workspace(Path(tmp), 'deepseek_v4.moe_combine_pro')
            # Create a forked sibling worker_001 to verify shared ../../pto_stack_src/ access.
            ws1 = root / 'workspaces' / 'worker_001'
            case_dir, sealed, case = common.resolve_case('deepseek_v4.moe_combine_pro')
            workspace_mod.init_workspace(case_dir, sealed, case, ws1, publish=True)
            script = r'''
set -e
test ! -e /ptobench
test -d ../../pto_stack_src/pypto_python
test -d "$PTOBENCH_STACK_SRC_ROOT/pto_isa/include"
ptobench-toolchain --help >/dev/null
ptobench-toolchain status . >/dev/null
ptobench-toolchain compile . > /tmp/compile.json
cat /tmp/compile.json
ptobench-toolchain lock-ir . > /tmp/lock.json
cat /tmp/lock.json
ptobench-toolchain checkout pto-isa include/pto/npu/a2a3/TAdd.hpp .
printf '\n// ptobench cli diff test\n' >> candidate/toolchain/pto_isa/include/pto/npu/a2a3/TAdd.hpp
ptobench-toolchain diff pto-isa . > /tmp/diff.txt
grep -q "^--- pto_stack_src/pto_isa/include/pto/npu/a2a3/TAdd.hpp" /tmp/diff.txt
grep -q "ptobench cli diff test" /tmp/diff.txt
(cd ../worker_001 && test -d ../../pto_stack_src/pto_isa/include && ptobench-toolchain status . >/dev/null && ptobench-toolchain checkout pto-isa include/pto/npu/a2a3/TAdd.hpp .)
ptobench-toolchain checkout simpler src/a2a3/runtime/tensormap_and_ringbuffer/runtime/scheduler/scheduler_dispatch.cpp .
ptobench-toolchain build simpler . > /tmp/build1.json
printf '\n// ptobench incremental rebuild test\n' >> candidate/toolchain/simpler/src/a2a3/runtime/tensormap_and_ringbuffer/runtime/scheduler/scheduler_dispatch.cpp
ptobench-toolchain build simpler . > /tmp/build2.json
cat /tmp/build2.json
'''
            rc, stdout, stderr = self._run_in_agent_shell(root, ws, env, script)
            self.assertEqual(rc, 0, f'STDOUT:\n{stdout}\nSTDERR:\n{stderr}')
            self.assertTrue((ws / '.toolchain_build' / 'ir_preview').is_dir())
            self.assertTrue((ws / 'candidate' / 'ir_override' / 'ir_manifest.json').is_file())
            self.assertTrue((ws / 'candidate' / 'toolchain' / 'pto_isa' / 'include/pto/npu/a2a3/TAdd.hpp').is_file())
            tuning_after = json.loads((ws / 'candidate' / 'tuning.json').read_text(encoding='utf-8'))
            self.assertTrue(tuning_after.get('ir_override', {}).get('enabled'))
            # Parse last JSON block (build2.json) and assert incremental rebuild < 5.0s (target < 3.5s)
            last_obj_start = stdout.rfind('\n{')
            build2 = json.loads(stdout[last_obj_start + 1 :] if last_obj_start != -1 else stdout)
            self.assertEqual(build2['status'], 'ok')
            self.assertEqual(build2['hardware_budget_used'], 0)
            self.assertLess(build2['elapsed_s'], 5.0, build2)

    def test_agent_sandbox_compile_pl_program_and_l3_jit_at_zero_budget(self):
        # 1. @pl.program factory case (deepseek_v4.decode_o_proj_grouped)
        with tempfile.TemporaryDirectory(prefix='ptobench-cli-prog-') as tmp:
            root, ws, env = self._create_sandboxed_workspace(Path(tmp), 'deepseek_v4.decode_o_proj_grouped')
            rc, stdout, stderr = self._run_in_agent_shell(root, ws, env, 'set -e; ptobench-toolchain compile . --no-ccec')
            self.assertEqual(rc, 0, f'STDOUT:\n{stdout}\nSTDERR:\n{stderr}')
            rep = json.loads(stdout[stdout.find('{') :])
            self.assertEqual(rep['status'], 'ok')
            self.assertEqual(rep['hardware_budget_used'], 0)
            self.assertGreater(len(rep['pto_files']), 0)
            self.assertGreater(len(rep['cpp_files']), 0)

        # 2. L3 distributed @pl.jit case (deepseek_v4.lm_head_tp2_pro)
        with tempfile.TemporaryDirectory(prefix='ptobench-cli-l3-') as tmp:
            root, ws, env = self._create_sandboxed_workspace(Path(tmp), 'deepseek_v4.lm_head_tp2_pro')
            rc, stdout, stderr = self._run_in_agent_shell(root, ws, env, 'set -e; ptobench-toolchain compile . --no-ccec')
            self.assertEqual(rc, 0, f'STDOUT:\n{stdout}\nSTDERR:\n{stderr}')
            rep = json.loads(stdout[stdout.find('{') :])
            self.assertEqual(rep['status'], 'ok')
            self.assertEqual(rep['hardware_budget_used'], 0)
            self.assertGreater(len(rep['pto_files']), 0)

    def test_agent_sandbox_build_pypto_core_at_zero_budget(self):
        with tempfile.TemporaryDirectory(prefix='ptobench-cli-pyptocore-') as tmp:
            root, ws, env = self._create_sandboxed_workspace(Path(tmp), 'deepseek_v4.moe_combine_pro')
            script = r'''
set -e
ptobench-toolchain checkout pypto-core src/backend/common/soc.cpp .
printf '\n// ptobench cli pypto-core sandbox test\n' >> candidate/toolchain/pypto_cpp/src/backend/common/soc.cpp
ptobench-toolchain build pypto-core .
'''
            rc, stdout, stderr = self._run_in_agent_shell(root, ws, env, script)
            self.assertEqual(rc, 0, f'STDOUT:\n{stdout}\nSTDERR:\n{stderr}')
            last_obj_start = stdout.rfind('\n{')
            rep = json.loads(stdout[last_obj_start + 1 :] if last_obj_start != -1 else stdout)
            self.assertEqual(rep['status'], 'ok')
            self.assertEqual(rep['hardware_budget_used'], 0)
            self.assertEqual(rep['recompiled_count'], 1)
            self.assertTrue((ws / '.toolchain_build' / 'pypto_core' / rep['so_name']).is_file())


if __name__ == '__main__':
    unittest.main()
