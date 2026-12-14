"""Cross-mode opt full-stack alignment, sandbox manifest, and secret-redaction suite for all 8+1 Modes."""
from __future__ import annotations

import grp
import json
import os
from pathlib import Path
import re
import shutil
import socket
import tempfile
import unittest
from unittest.mock import patch

import agent_launch
import common
import isolation
import sandbox_supervisor
import workspace as workspace_mod
from launcher import methods as launcher_methods


IMPLEMENTED_MODES = (
    'basic',
    'basic_wiki',
    'basic_tool',
    'basic_wiki-tool',
    'basic_perfetto',
    'basic_wiki-perfetto',
    'cannbot',
    'ptomni',
    'two-stage',
)

_SECRET_RE = re.compile(r'(?:(?<![A-Za-z0-9_-])sk-[A-Za-z0-9]{16,}|Bearer\s+(?!ptobench-local-model-gateway\b)[A-Za-z0-9._-]{16,})')


def _extract_env_secret_values(mode_dir: Path) -> list[str]:
    """Read raw secret values from modes/<mode>/.env strictly in-memory for negative leak checks (never log)."""
    env_file = mode_dir / '.env'
    if not env_file.is_file():
        return []
    values: list[str] = []
    for raw_line in env_file.read_text(encoding='utf-8', errors='ignore').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, _, val = line.partition('=')
        key_u = key.strip().upper()
        val = val.strip().strip('"').strip("'")
        if val and len(val) >= 12 and any(tok in key_u for tok in ('KEY', 'TOKEN', 'SECRET')):
            values.append(val)
    return values


class AllModesOptAlignmentTests(unittest.TestCase):
    def _setup_session(self, base: Path, case_id: str = 'deepseek_v4.moe_combine_pro'):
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
        session_id = f'align-{base.name}'
        (root / 'session.json').write_text(json.dumps({
            'schema_version': 1,
            'session_id': session_id,
            'session_root': str(root.resolve()),
            'case_id': case['case_id'],
            'workspaces': {'worker_000': str(ws.resolve())},
        }, indent=2) + '\n', encoding='utf-8')
        return root, ws, case, session_id

    def test_ours_mode_is_cleanly_rejected_as_unimplemented(self):
        with self.assertRaisesRegex(launcher_methods.MethodError, 'not implemented'):
            launcher_methods.load_method('ours')

    def test_all_eight_implemented_modes_preflight_prepare_prompts_secrets_and_sandbox_mounts(self):
        for mode_id in IMPLEMENTED_MODES:
            with self.subTest(mode=mode_id):
                method = launcher_methods.load_method(mode_id)
                self.assertEqual(method['id'], mode_id)
                self.assertTrue(method['implemented'])
                self.assertEqual(method['profile_strategy'], 'combined')

                preflight_req = {
                    'experiment': {
                        'mode': mode_id,
                        'case': 'deepseek_v4.moe_combine_pro',
                        'optimizer': {'id': 'align_test', 'backend': 'pi', 'profile': 'default'},
                    },
                }
                preflight = launcher_methods.call(method, 'preflight', preflight_req)
                self.assertEqual(preflight['profile']['backend'], 'pi')

                with tempfile.TemporaryDirectory(prefix=f'align-{mode_id}-') as tmp:
                    root, ws, case, session_id = self._setup_session(Path(tmp))
                    prepare_req = {
                        'experiment': preflight_req['experiment'],
                        'context': {
                            'session_root': str(root),
                            'session_id': session_id,
                            'workspace': str(ws),
                            'case': {
                                'case_id': case['case_id'],
                                'module': case['module'],
                                'entry': case['entry'],
                            },
                            'budget': {'max_hardware_actions': 4},
                        },
                        'preflight': preflight,
                    }
                    prepared = launcher_methods.call(method, 'prepare', prepare_req)
                    records = prepared.get('records') or {}

                    # 1. Verify full-stack pto_stack_src + TOOLCHAIN_GUIDE + ptobench-toolchain contract.
                    if mode_id == 'ptomni':
                        templates = records.get('method/ptomni/prompt_templates.json') or {}
                        for role in ('Compute', 'Dataflow', 'Schedule', 'Assembler'):
                            text = templates.get(role, '')
                            for tok in ('../../pto_stack_src/', '$PTOBENCH_STACK_SRC_ROOT',
                                        '.benchmark_context/TOOLCHAIN_GUIDE.md', 'ptobench-toolchain'):
                                self.assertIn(tok, text, f'{mode_id}:{role} missing {tok}')
                            self.assertNotIn('/ptobench/', text, f'{mode_id}:{role} still references /ptobench/')
                    else:
                        prompt_text = records.get('prompt.txt', '')
                        for tok in ('../../pto_stack_src/', '$PTOBENCH_STACK_SRC_ROOT',
                                    '.benchmark_context/TOOLCHAIN_GUIDE.md', 'ptobench-toolchain'):
                            self.assertIn(tok, prompt_text, f'{mode_id} prompt missing {tok}')
                        self.assertNotIn('/ptobench/', prompt_text, f'{mode_id} prompt still references /ptobench/')

                    # 2. Verify zero leaked secrets in prepared records and agent/config/ or agent/pi-config/.
                    secrets = _extract_env_secret_values(common.BENCHMARK_ROOT / 'modes' / mode_id)
                    blobs_to_check: list[tuple[str, str]] = [
                        ('prepare.records', json.dumps(records, ensure_ascii=False)),
                    ]
                    for cfg_dir in (root / 'agent/config', root / 'agent/pi-config'):
                        if cfg_dir.is_dir():
                            for f in cfg_dir.rglob('*'):
                                if f.is_file() and not f.is_symlink():
                                    blobs_to_check.append((str(f.relative_to(root)), f.read_text(encoding='utf-8', errors='ignore')))
                    for label, text in blobs_to_check:
                        self.assertIsNone(_SECRET_RE.search(text), f'{mode_id}: secret-like token found in {label}')
                        for secret_val in secrets:
                            self.assertFalse(secret_val in text, f'{mode_id}: raw .env secret leaked in {label}')

                    # 3. Verify Agent sandbox filesystem_isolation.json invariants.
                    endpoints = root / 'broker-endpoints'
                    endpoints.mkdir()
                    rpc, gateway = endpoints / 'rpc.sock', endpoints / 'api.sock'
                    s_rpc = socket.socket(socket.AF_UNIX)
                    s_rpc.bind(str(rpc))
                    s_rpc.listen(1)
                    s_api = socket.socket(socket.AF_UNIX)
                    s_api.bind(str(gateway))
                    s_api.listen(1)
                    transport_dir, transport = sandbox_supervisor._copy_cli_transport(root)
                    try:
                        env = {
                            'PATH': os.environ.get('PATH', os.defpath),
                            'PTOBENCH_RPC_SOCKET': str(rpc),
                            'PTOBENCH_API_PROXY_SOCKET': str(gateway),
                            'PTOBENCH_CLIENT_PATH': str(transport),
                        }
                        with patch.object(agent_launch, 'prepare',
                                          side_effect=lambda cmd, cwd, req: (cmd, {'PATH': os.defpath})):
                            isolation.agent_command(
                                ['pi', '--session-dir', str(root / 'agent/native'), '{prompt}'],
                                cwd=ws, environment=env, workspace=ws, session_root=root, backend='pi',
                            )
                        manifest = json.loads((root / 'filesystem_isolation.json').read_text(encoding='utf-8'))
                        mounts = manifest['mounts']
                        self.assertFalse(
                            any(m['destination'] == '/ptobench' or m['destination'].startswith('/ptobench/')
                                for m in mounts),
                            f'{mode_id}: /ptobench mount found in Agent manifest',
                        )
                        stack_prefix = str((root / 'pto_stack_src').absolute()) + '/'
                        stack_mounts = [m for m in mounts if m['destination'].startswith(stack_prefix)]
                        self.assertGreaterEqual(len(stack_mounts), 5, f'{mode_id}: missing pto_stack_src mounts')
                        self.assertTrue(all(m['access'] == 'ro' for m in stack_mounts), f'{mode_id}: non-RO stack mount')
                        for cli_dest in ('/usr/local/bin/ptobench', '/usr/local/bin/ptobench-toolchain'):
                            self.assertTrue(
                                any(m['destination'] == cli_dest and m['access'] == 'ro' for m in mounts),
                                f'{mode_id}: missing RO CLI {cli_dest}',
                            )
                        self.assertFalse(any('/dev/davinci' in m['destination'] or m['access'] == 'device' for m in mounts))
                        self.assertFalse(any('sealed_assets' in m['source'] or 'sealed_assets' in m['destination'] for m in mounts))
                    finally:
                        s_rpc.close()
                        s_api.close()
                        shutil.rmtree(transport_dir, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
