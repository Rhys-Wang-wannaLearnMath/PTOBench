from __future__ import annotations

import importlib
import ast
import errno
import grp
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import stat
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys_path = str(ROOT / 'evaluator')
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)


relay = importlib.import_module('modes.two-stage.relay')
prompt = importlib.import_module('modes.two-stage.prompt')
runner = importlib.import_module('modes.two-stage.runner')
from action_test_support import ActionTestBase
import snapshots


class RelayUnitTests(unittest.TestCase):
    def test_t1_run_skips_handoff_after_budget_is_exhausted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'session'
            worker0 = root / 'workspaces/worker_000'
            worker0.mkdir(parents=True)
            (root / 'prompt.txt').write_text('round one')
            record = {'budget': {'max_hardware_actions': 2}, 'status': 'running',
                      'exploration_closed': False, 'workspaces': {'worker_000': {'path': 'workspaces/worker_000'}}}
            events = [{'seq': seq, 'action': 'evaluate', 'hardware_action': True} for seq in (1, 2)]
            request = {'context': {'session_root': str(root), 'workspace': str(worker0),
                'case': {'module': 'm', 'entry': 'e'}, 'budget': {'max_hardware_actions': 2}},
                'experiment': {'case': 'case', 'budget': {'max_hardware_actions': 2}},
                'preflight': {'profile': {'backend': 'pi', 'argv': ['pi', '{prompt}'], 'env': {}}}}
            def finished_round(*args, **kwargs):
                args[4].mkdir(parents=True, exist_ok=True)
                (args[4] / 'stdout.log').write_text('')
                return 0
            with patch.object(runner.isolation, 'require_agent_isolation'), \
                 patch.object(runner, '_run_pi_round', side_effect=finished_round), \
                 patch.object(relay, 'read_session_and_events', return_value=(record, events)), \
                 patch.object(relay, 'collect_round_artifacts'), \
                 patch.object(relay, 'fork_workspace_via_cli') as fork:
                self.assertEqual(runner.run(request), 0)
            fork.assert_not_called()
            state = json.loads((root / 'method/relay_state.json').read_text())
            self.assertEqual(state['round2_skip_reason'], 'budget_exhausted')

    def test_run_reloads_prepared_mode_provider_profile_after_isolation_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'session'
            worker = root / 'workspaces/worker_000'
            worker.mkdir(parents=True)
            (root / 'prompt.txt').write_text('round one')
            prepared = {'backend': 'pi', 'mode_provider': {'provider': 'test'},
                'argv': ['pi', '--extension', str(root / 'agent/pi-config/unlimited-output.ts'), '{prompt}'],
                'env': {'PI_CODING_AGENT_DIR': str(root / 'agent/pi-config'), 'PI_OFFLINE': '1'}}
            (root / 'profile.json').write_text(json.dumps(prepared))
            record = {'budget': {'max_hardware_actions': 2}, 'status': 'running',
                'exploration_closed': False, 'workspaces': {'worker_000': {'path': 'workspaces/worker_000'}}}
            request = {'context': {'session_root': str(root), 'workspace': str(worker)},
                'preflight': {'profile': {'backend': 'pi', 'mode_provider': {'provider': 'test'}}},
                'experiment': {'case': 'case'}}
            def failed_round(*args, **kwargs):
                args[4].mkdir(parents=True, exist_ok=True)
                (args[4] / 'stdout.log').write_text('')
                return 1
            with patch.object(runner.isolation, 'require_agent_isolation') as isolation_check, \
                 patch.object(runner, '_run_pi_round', side_effect=failed_round) as run_round, \
                 patch.object(relay, 'collect_round_artifacts'), \
                 patch.object(relay, 'read_session_and_events', return_value=(record, [])):
                runner.run(request)
            isolation_check.assert_called_once_with(request['preflight']['profile'])
            self.assertEqual(run_round.call_args.args[0], prepared)

    def test_empty_method_options_uses_native_preflight(self):
        profile = {'backend': 'pi', 'argv': ['pi', '{prompt}'], 'env': {}}
        class Backend:
            def preflight(self, value):
                return type('Info', (), {'to_dict': lambda self: {'backend': 'pi'},
                    'version': 'test'})()
        request = {'experiment': {'optimizer': {'backend': 'pi', 'profile': 'default'},
            'method_options': {}}}
        with patch.object(runner, 'load_profile', return_value=profile), \
             patch.object(runner.provider, 'configure', return_value=profile), \
             patch.object(runner.recording, 'prepare_profile', return_value=profile), \
             patch.object(runner, 'get_adapter', return_value=Backend()):
            result = runner.preflight(request)
        self.assertNotIn('seed_round1', result)

    def test_t1_collect_recovers_budget_kill_without_round2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'run'
            workspace = root / 'workspaces/worker_000'
            round1 = root / 'method/round_1'
            workspace.mkdir(parents=True)
            round1.mkdir(parents=True)
            (round1 / 'stdout.log').write_text('round one ended at budget limit\n')
            record = {'budget': {'max_hardware_actions': 3}, 'status': 'exhausted',
                'exploration_closed': True, 'close_reason': 'budget_exhausted',
                'workspaces': {'worker_000': {'path': 'workspaces/worker_000'}}}
            events = [{'seq': seq, 'action': 'evaluate', 'hardware_action': True}
                      for seq in (1, 2, 3)]
            request = {'context': {'session_root': str(root), 'workspace': str(workspace)},
                'preflight': {'profile': {'backend': 'pi'}}, 'started': True,
                'close_reason': 'budget_exhausted'}
            with patch.object(relay, 'read_session_and_events', return_value=(record, events)), \
                 patch.object(runner.recording, 'collect', return_value={'status': 'recorded'}):
                result = runner.collect(request)
            summary = result['records']['method/relay_summary.json']
            self.assertFalse(summary['round2_triggered'])
            self.assertEqual(summary['round1_actions_used'], 3)
            self.assertEqual(summary['round2_actions_used'], 0)
            self.assertIsNone(summary['round2_tokens'])
            self.assertEqual(summary['round2_skip_reason'], 'budget_exhausted')
            self.assertFalse((root / 'method/round_2').exists())
            self.assertEqual(stat.S_IMODE(round1.stat().st_mode), 0o550)

    def test_t2_run_uses_actual_fork_workspace_and_handoff_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'session'
            worker0 = root / 'workspaces/worker_000'
            worker0.mkdir(parents=True)
            (worker0 / 'candidate').mkdir()
            (worker0 / 'candidate/r1.py').write_text('round one candidate')
            worker3 = root / 'workspaces/worker_003'
            worker3.mkdir()
            (worker3 / 'candidate').mkdir()
            (worker3 / 'candidate/dirty_failed.py').write_text('must be removed')
            best = Path(tmp) / 'snapshot/source/candidate'
            (best / 'ir_override/artifact').mkdir(parents=True)
            (best / 'toolchain/pto_isa').mkdir(parents=True)
            (best / 'candidate.py').write_text('best candidate')
            (best / 'tuning.json').write_text('{}')
            (best / 'ir_override/artifact/kernel.pto').write_text('best IR')
            (best / 'toolchain/pto_isa/header.hpp').write_text('best header')
            (root / 'prompt.txt').write_text('round one')
            record = {'budget': {'max_hardware_actions': 6}, 'status': 'running',
                'exploration_closed': False,
                'workspaces': {'worker_000': {'path': 'workspaces/worker_000'},
                               'worker_002': {'path': 'workspaces/worker_002'}}}
            event = self._valid_event(1, 5)
            request = {'context': {'session_root': str(root), 'workspace': str(worker0),
                'case': {'module': 'm', 'entry': 'e'}, 'budget': {'max_hardware_actions': 6}},
                'experiment': {'case': 'case', 'budget': {'max_hardware_actions': 6}},
                'preflight': {'profile': {'backend': 'pi', 'argv': ['pi', '{prompt}'], 'env': {}}}}
            def finished_round(*args, **kwargs):
                args[4].mkdir(parents=True, exist_ok=True)
                (args[4] / 'stdout.log').write_text('')
                return 0
            with patch.object(runner.isolation, 'require_agent_isolation'), \
                 patch.object(runner, '_run_pi_round', side_effect=finished_round) as run_round, \
                 patch.object(relay, 'read_session_and_events', return_value=(record, [event])), \
                 patch.object(relay, 'collect_round_artifacts'), \
                 patch.object(relay, 'fork_workspace_via_cli', return_value=(worker3, None)), \
                 patch.object(relay, 'resolve_restore_source', return_value=('best_valid_snapshot', best, None)), \
                 patch.object(relay, 'read_baseline_latency_us', return_value=10.0):
                self.assertEqual(runner.run(request), 0)
            self.assertEqual(run_round.call_count, 2)
            self.assertIn('registered workspace worker_003', run_round.call_args.args[3])
            self.assertIn('../worker_002/.benchmark_outputs/', run_round.call_args.args[3])
            self.assertEqual(run_round.call_args.args[2], worker3)
            restored = worker3 / 'candidate'
            self.assertFalse((restored / 'dirty_failed.py').exists())
            self.assertEqual((restored / 'candidate.py').read_text(), 'best candidate')
            self.assertEqual((restored / 'tuning.json').read_text(), '{}')
            self.assertEqual((restored / 'ir_override/artifact/kernel.pto').read_text(), 'best IR')
            self.assertEqual((restored / 'toolchain/pto_isa/header.hpp').read_text(), 'best header')
            self.assertEqual((worker0 / 'candidate/r1.py').read_text(), 'round one candidate')

    def test_t3_run_restores_initial_baseline_after_all_round1_actions_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'session'
            worker0 = root / 'workspaces/worker_000'
            baseline = worker0 / '.benchmark_context/starting_point/candidate'
            baseline.mkdir(parents=True)
            (baseline / 'clean.py').write_text('initial baseline')
            (worker0 / 'candidate').mkdir()
            (worker0 / 'candidate/dirty_failed.py').write_text('failed candidate')
            worker1 = root / 'workspaces/worker_004'
            (worker1 / 'candidate').mkdir(parents=True)
            (worker1 / 'candidate/dirty_failed.py').write_text('fork copy of failed candidate')
            (root / 'prompt.txt').write_text('round one prompt')
            record = {'budget': {'max_hardware_actions': 5}, 'status': 'running',
                'exploration_closed': False,
                'workspaces': {'worker_000': {'path': 'workspaces/worker_000'}}}
            failed_events = [
                {'seq': 1, 'action': 'evaluate', 'hardware_action': True,
                 'state': 'completed', 'exit_code': 1, 'error_code': 'action_failed'},
                {'seq': 2, 'action': 'profile', 'hardware_action': True,
                 'state': 'completed', 'exit_code': 0, 'error_code': None},
            ]
            request = {'context': {'session_root': str(root), 'workspace': str(worker0),
                'case': {'module': 'm', 'entry': 'e'}, 'budget': {'max_hardware_actions': 5}},
                'experiment': {'case': 'case', 'budget': {'max_hardware_actions': 5}},
                'preflight': {'profile': {'backend': 'pi', 'argv': ['pi', '{prompt}'], 'env': {}}}}
            def finished_round(*args, **kwargs):
                args[4].mkdir(parents=True, exist_ok=True)
                (args[4] / 'stdout.log').write_text('')
                return 0
            with patch.object(runner.isolation, 'require_agent_isolation'), \
                 patch.object(runner, '_run_pi_round', side_effect=finished_round) as run_round, \
                 patch.object(relay, 'read_session_and_events', return_value=(record, failed_events)), \
                 patch.object(relay, 'collect_round_artifacts'), \
                 patch.object(relay, 'fork_workspace_via_cli', return_value=(worker1, None)), \
                 patch.object(relay, 'read_baseline_latency_us', return_value=10.0):
                self.assertEqual(runner.run(request), 0)
            restored = worker1 / 'candidate'
            self.assertFalse((restored / 'dirty_failed.py').exists())
            self.assertEqual((restored / 'clean.py').read_text(), 'initial baseline')
            round2_prompt = run_round.call_args.args[3]
            self.assertIn('clean initial baseline', round2_prompt)
            self.assertNotIn('Round-1 best latency:', round2_prompt)
            self.assertNotIn('Current speedup:', round2_prompt)

    def test_t1_budget_exhaustion_has_no_second_round(self):
        events = [{'seq': i, 'action': 'evaluate', 'hardware_action': True} for i in range(1, 4)]
        summary = relay.build_relay_summary(Path('/unused'), {'budget': {'max_hardware_actions': 3}}, events,
            {'round1_started': True, 'round1_end_seq': 3, 'round2_triggered': False,
             'round2_skip_reason': 'budget_exhausted'}, [], [])
        self.assertEqual(summary['round1_actions_used'], 3)
        self.assertEqual(summary['round2_skip_reason'], 'budget_exhausted')
        self.assertIsNone(summary['round2_tokens'])

    def test_seed_total_hardware_budget_overrides_new_session_budget_in_summary(self):
        summary = relay.build_relay_summary(Path('/unused'),
            {'budget': {'max_hardware_actions': 3}}, [],
            {'round2_triggered': True, 'total_hardware_budget': 11}, [], [])
        self.assertEqual(summary['max_hardware_actions'], 11)

    def test_t2_handoff_selects_fastest_snapshot_and_restores_clean_tree(self):
        events = [self._valid_event(1, 10), self._valid_event(2, 6)]
        self.assertEqual(relay.select_best_valid_event(events)['snapshot_id'], 'snapshot_000002')
        self.test_restore_replaces_dirty_candidate_without_touching_context()

    def test_t3_initial_baseline_prompt_does_not_claim_round_one_metrics(self):
        args = ({'case': 'x'}, {'budget': {'max_hardware_actions': 5}},
                {'module': 'm', 'entry': 'e'}, 'instructions')
        result = prompt.make_round2_prompt(*args, workspace_name='worker_003', prev_outputs_paths=[],
            remaining_budget=3, handoff_source='initial_baseline', baseline_latency_us=12,
            round1_best_latency_us=None, current_speedup=None)
        self.assertIn('clean initial baseline', result)
        self.assertNotIn('Round-1 best latency:', result)
        self.assertNotIn('Current speedup:', result)

    def test_t5_best_candidate_selection_spans_both_rounds(self):
        first, second = self._valid_event(1, 8), self._valid_event(2, 4)
        summary = relay.build_relay_summary(Path('/unused'), {'budget': {'max_hardware_actions': 8}},
            [first, second], {'round1_end_seq': 1, 'round2_triggered': True, 'round2_workspace': 'worker_001'}, [], [])
        self.assertEqual(summary['round1_best_latency_us'], 8)
        self.assertEqual(summary['round2_best_latency_us'], 4)

    def test_t6_agent_launch_uses_workspace_session_and_no_custom_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / 'workspaces/worker_003'
            workspace.mkdir(parents=True)
            pipes = [os.pipe(), os.pipe()]
            for read_fd, write_fd in pipes:
                os.close(write_fd)
            class Process:
                stdout, stderr = (os.fdopen(pipes[0][0], 'rb', buffering=0),
                                  os.fdopen(pipes[1][0], 'rb', buffering=0))
                returncode = 0
                def poll(self): return 0
                def wait(self, *args, **kwargs): return 0
            captured = {}
            def agent_command(argv, **kwargs):
                captured['argv'] = argv
                captured.update(kwargs)
                return argv, kwargs['environment']
            with patch.object(runner.isolation, 'agent_command', side_effect=agent_command), \
                 patch.object(runner.subprocess, 'Popen', return_value=Process()) as popen, \
                 patch.object(runner.agent_launch, 'cleanup_request_after_process'):
                self.assertEqual(runner._run_pi_round({'argv': ['pi', '--mode', 'json', '--session-dir',
                    '{session_root}/agent/native', '{prompt}'], 'env': {}}, root,
                    workspace, 'prompt', root / 'method/round_2'), 0)
            self.assertEqual(Path(captured['cwd']), workspace)
            self.assertEqual(Path(captured['workspace']), workspace)
            self.assertEqual(Path(captured['session_root']), root)
            session_index = captured['argv'].index('--session-dir')
            self.assertEqual(Path(captured['argv'][session_index + 1]), root / 'agent/native')
            self.assertFalse(any(flag in captured['argv'] for flag in ('--continue', '--resume', '--session')))
            self.assertNotIn('pi_tool_extension', captured)
            self.assertNotIn('pi_tool_socket', captured)
            self.assertNotIn('start_new_session', popen.call_args.kwargs)
            self.assertIs(popen.call_args.kwargs['stdin'], subprocess.DEVNULL)

    def test_t7_archives_are_read_only_and_token_counts_do_not_read_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'archive'
            folder.mkdir()
            file = folder / 'native.jsonl'
            file.write_text(json.dumps({'message': {'role': 'assistant', 'usage': {'input': 2, 'output': 3}}}) + '\n')
            (folder / 'events.jsonl').write_text(json.dumps({'message': {'role': 'assistant', 'usage': {'input': 900}}}) + '\n')
            self.assertEqual(relay.summarize_round_tokens([file])['input_tokens'], 2)
            relay.readonly_archive(folder)
            self.assertEqual(file.stat().st_mode & 0o777, 0o440)
            self.assertEqual(folder.stat().st_mode & 0o777, 0o550)

    def test_t7_native_transcripts_are_assigned_by_session_and_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'run'
            native = root / 'agent/native'
            round_dir = root / 'method/round_2'
            workspace2 = root / 'workspaces/worker_003'
            native.mkdir(parents=True)
            round_dir.mkdir(parents=True)
            workspace2.mkdir(parents=True)
            (round_dir / 'stdout.log').write_text(json.dumps({'type': 'session', 'id': 'session-2'}) + '\n')
            for sid, cwd in (('session-1', str(root / 'workspaces/worker_000')),
                             ('session-2', str(workspace2))):
                (native / f'{sid}.jsonl').write_text(json.dumps({'type': 'session', 'id': sid, 'cwd': cwd}) + '\n')
            result = relay.collect_round_artifacts(root, round_dir, workspace2, started=True,
                close_reason='completed')
            self.assertEqual(result['native_session_ids'], ['session-2'])
            self.assertEqual([Path(path).name for path in result['files']], ['session-2.jsonl'])
            self.assertTrue((round_dir / 'events.jsonl').is_file())

    def test_t7_launcher_counts_both_round_transcripts_but_not_method_event_copies(self):
        from launcher import runner as launcher_runner
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            native = root / 'agent/native'
            native.mkdir(parents=True)
            for sid, usage in (('r1', {'input': 11, 'output': 2, 'cacheRead': 3}),
                               ('r2', {'input': 7, 'output': 5, 'cacheRead': 1})):
                (native / f'{sid}.jsonl').write_text(
                    json.dumps({'type': 'session', 'id': sid}) + '\n' +
                    json.dumps({'type': 'message_end', 'message': {'role': 'assistant', 'usage': usage}}) + '\n')
            method = root / 'method/round_1'
            method.mkdir(parents=True)
            (method / 'events.jsonl').write_text(json.dumps({'message': {'role': 'assistant',
                'usage': {'input': 1000, 'output': 1000}}}) + '\n')
            result = launcher_runner._token_usage(root)
            self.assertEqual(result['input_tokens'], 18)
            self.assertEqual(result['output_tokens'], 7)
            self.assertEqual(result['cached_input_tokens'], 4)

    def test_t7_collect_recovers_interrupted_round_when_foreign_file_chmod_would_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'run'
            workspace = root / 'workspaces/worker_000'
            round1 = root / 'method/round_1'
            native = root / 'agent/native'
            for directory in (workspace, round1, native):
                directory.mkdir(parents=True)
            transcript = native / 'session-1.jsonl'
            transcript.write_text(json.dumps({'type': 'session', 'id': 'session-1',
                'cwd': str(workspace)}) + '\n' + json.dumps({'message': {'role': 'assistant',
                'usage': {'input': 4, 'output': 2}}}) + '\n')
            transcript.chmod(0o400)
            (round1 / 'stdout.log').write_text(json.dumps({'type': 'session', 'id': 'session-1'}) + '\n')
            (root / 'agent').mkdir(exist_ok=True)
            record = {'budget': {'max_hardware_actions': 5}, 'status': 'running',
                'exploration_closed': True, 'close_reason': 'user_interrupt',
                'workspaces': {'worker_000': {'path': 'workspaces/worker_000'}}}
            request = {'context': {'session_root': str(root), 'workspace': str(workspace)},
                'preflight': {'profile': {'backend': 'pi'}}, 'started': True,
                'close_reason': 'user_interrupt'}
            original_chmod = Path.chmod
            def deny_chmod_on_files(path, mode, *args, **kwargs):
                if path.is_file():
                    raise PermissionError(errno.EPERM, 'simulated foreign-owned transcript')
                return original_chmod(path, mode, *args, **kwargs)
            with patch.object(relay, 'read_session_and_events', return_value=(record, [])), \
                 patch.object(runner.recording, 'collect', return_value={'status': 'recorded'}), \
                 patch.object(Path, 'chmod', deny_chmod_on_files):
                result = runner.collect(request)
            summary = result['records']['method/relay_summary.json']
            self.assertEqual(summary['round2_skip_reason'], 'interrupted')
            self.assertEqual((round1 / 'native/session-1.jsonl').read_text(), transcript.read_text())
            self.assertEqual(stat.S_IMODE((round1 / 'native/session-1.jsonl').stat().st_mode), 0o440)
            self.assertIn('round_1_archive', result['archives'])

    def test_collect_marks_recording_missing_when_triggered_round_has_no_native_transcript(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'run'
            workspace1 = root / 'workspaces/worker_000'
            workspace2 = root / 'workspaces/worker_001'
            round1 = root / 'method/round_1'
            round2 = root / 'method/round_2'
            native = root / 'agent/native'
            for directory in (workspace1, workspace2, round1, round2, native):
                directory.mkdir(parents=True)
            (round1 / 'stdout.log').write_text(json.dumps({'type': 'session', 'id': 'r1'}) + '\n')
            (native / 'r1.jsonl').write_text(json.dumps({'type': 'session', 'id': 'r1',
                'cwd': str(workspace1)}) + '\n')
            (root / 'method/relay_state.json').write_text(json.dumps({'round1_started': True,
                'round1_workspace': 'worker_000', 'round2_triggered': True,
                'round2_workspace': 'worker_001', 'round1_end_seq': 1}))
            record = {'budget': {'max_hardware_actions': 4}, 'status': 'running',
                'workspaces': {'worker_000': {'path': 'workspaces/worker_000'},
                    'worker_001': {'path': 'workspaces/worker_001'}}}
            request = {'context': {'session_root': str(root), 'workspace': str(workspace1)},
                'preflight': {'profile': {'backend': 'pi'}}, 'started': True}
            with patch.object(relay, 'read_session_and_events', return_value=(record, [])), \
                 patch.object(runner.recording, 'collect', return_value={'status': 'missing'}):
                result = runner.collect(request)
            self.assertEqual(result['recording']['status'], 'missing')

    def test_t9_seeded_round2_run_forks_restores_and_collects_seed_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root, seed_root = base / 'new-run', base / 'seed-run'
            worker0 = root / 'workspaces/worker_000'
            worker1 = root / 'workspaces/worker_004'
            worker0.mkdir(parents=True)
            worker1.mkdir()
            seed_root.mkdir()
            (root / 'prompt.txt').write_text('round one prompt')
            seed_record = {'budget': {'max_hardware_actions': 4}, 'status': 'running',
                'workspaces': {'worker_000': {'path': 'workspaces/worker_000'}}}
            seed_events = [{'seq': 3, 'action': 'evaluate'}]
            new_record = {'budget': {'max_hardware_actions': 4}, 'status': 'running',
                'exploration_closed': False, 'workspaces': {'worker_000': {'path': 'workspaces/worker_000'}}}
            request = {'context': {'session_root': str(root), 'workspace': str(worker0),
                'case': {'module': 'm', 'entry': 'e'}, 'budget': {'max_hardware_actions': 4}},
                'experiment': {'case': 'c'},
                'preflight': {'profile': {'backend': 'pi', 'argv': ['pi', '{prompt}'], 'env': {}},
                'seed_round1': {'run': str(seed_root), 'candidate_source': str(base / 'candidate'),
                        'handoff_source': 'best_valid_snapshot', 'content_sha256': None,
                        'actions_used': 2, 'best_latency_us': 8, 'best_snapshot_id': 'snapshot_000003',
                        'workspaces': ['worker_000'], 'total_hardware_budget': 8}},
                'close_reason': 'completed'}
            (seed_root / 'agent/native').mkdir(parents=True)
            (seed_root / 'agent/native/seed.jsonl').write_text(json.dumps({'type': 'session',
                'id': 'seed', 'cwd': str(seed_root / 'workspaces/worker_000')}) + '\n' +
                json.dumps({'message': {'role': 'assistant', 'usage': {'input': 9, 'output': 2}}}) + '\n')
            def read_records(path):
                if Path(path) == seed_root:
                    return ({'budget': {'max_hardware_actions': 5}, 'workspaces': {
                        'worker_000': {'path': 'workspaces/worker_000'}}}, seed_events)
                return new_record, []
            with patch.object(runner.isolation, 'require_agent_isolation'), \
                 patch.object(relay, 'read_session_and_events', side_effect=read_records), \
                 patch.object(relay, 'mirror_seed_outputs', return_value=['../worker_000/.round1_outputs/worker_000/']) as mirror, \
                 patch.object(relay, 'fork_workspace_via_cli', return_value=(worker1, None)), \
                 patch.object(relay, 'restore_candidate_cleanly') as restore, \
                 patch.object(relay, 'read_baseline_latency_us', return_value=10), \
                 patch.object(runner.recording, 'collect', return_value={'status': 'recorded'}), \
                 patch.object(runner, '_run_pi_round', return_value=0) as round_run:
                self.assertEqual(runner.run(request), 0)
                runner.collect({**request, 'started': True})
            mirror.assert_called_once()
            restore.assert_called_once_with(Path(request['preflight']['seed_round1']['candidate_source']), worker1,
                expected_sha256=None)
            self.assertIn('registered workspace worker_004', round_run.call_args.args[3])
            self.assertIn('../worker_000/.round1_outputs/worker_000/', round_run.call_args.args[3])
            summary = json.loads((root / 'method/relay_summary.json').read_text())
            self.assertEqual(summary['execution_mode'], 'seeded_from_run')
            self.assertEqual(summary['max_hardware_actions'], 8)
            self.assertEqual(summary['round1_actions_used'], 2)
            self.assertEqual(summary['round1_tokens']['input_tokens'], 9)
            self.assertEqual(summary['seed_round1_run'], str(seed_root))
            self.assertIsNone(summary['seed_round1_final_result'])
            state = json.loads((root / 'method/relay_state.json').read_text())
            self.assertEqual(state['total_hardware_budget'], 8)

    def test_t9_seed_options_reject_unknown_fields(self):
        with self.assertRaisesRegex(ValueError, 'unsupported fields'):
            relay.validate_seed_round1_run({'unexpected': True}, {'case': 'case'})

    def test_t9_seed_preflight_validates_case_closure_and_remaining_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'seed'
            root.mkdir()
            candidate = root / 'workspaces/worker_000/.benchmark_context/starting_point/candidate'
            candidate.mkdir(parents=True)
            record = {'case_id': 'case-a', 'mode': {'id': 'basic'}, 'status': 'failed',
                'exploration_closed': True, 'active_action': None,
                'usage': {'hardware_actions': 2, 'finish_actions': 0},
                'budget': {'max_hardware_actions': 5},
                'workspaces': {'worker_000': {'path': 'workspaces/worker_000'}}}
            events = [{'seq': seq, 'action': 'evaluate', 'hardware_action': True} for seq in (1, 2)]
            with patch.object(relay, 'read_session_and_events', return_value=(record, events)):
                result = relay.validate_seed_round1_run({'seed_round1_run': str(root),
                    'total_hardware_budget': 7},
                    {'case': 'case-a', 'budget': {'max_hardware_actions': 3}})
                self.assertEqual(result['remaining_budget'], 5)
                self.assertEqual(result['total_hardware_budget'], 7)
                self.assertEqual(result['handoff_source'], 'initial_baseline')
                self.assertEqual(Path(result['candidate_source']), candidate)
                with self.assertRaisesRegex(ValueError, 'case does not match'):
                    relay.validate_seed_round1_run({'seed_round1_run': str(root)},
                        {'case': 'case-b', 'budget': {'max_hardware_actions': 3}})
                with self.assertRaisesRegex(ValueError, 'no greater'):
                    relay.validate_seed_round1_run({'seed_round1_run': str(root)},
                        {'case': 'case-a', 'budget': {'max_hardware_actions': 4}})
                with self.assertRaisesRegex(ValueError, 'no greater'):
                    relay.validate_seed_round1_run({'seed_round1_run': str(root),
                        'total_hardware_budget': 2},
                        {'case': 'case-a', 'budget': {'max_hardware_actions': 1}})
                record['exploration_closed'] = False
                with self.assertRaisesRegex(ValueError, 'completed Session'):
                    relay.validate_seed_round1_run({'seed_round1_run': str(root)},
                        {'case': 'case-a', 'budget': {'max_hardware_actions': 1}})

    def test_t9_seed_outputs_are_mirrored_read_only_under_round1_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed_ws = root / 'seed/workspaces/worker_000'
            output = seed_ws / '.benchmark_outputs/combined'
            output.mkdir(parents=True)
            (output / 'profile.txt').write_text('seed profile')
            target = root / 'new/workspaces/worker_000'
            target.mkdir(parents=True)
            paths = relay.mirror_seed_outputs(root / 'seed',
                {'workspaces': {'worker_000': {'path': 'workspaces/worker_000'}}}, target)
            mirrored = target / '.round1_outputs/worker_000/combined/profile.txt'
            self.assertEqual(paths, ['../worker_000/.round1_outputs/worker_000/'])
            self.assertEqual(mirrored.read_text(), 'seed profile')
            self.assertEqual(stat.S_IMODE(mirrored.stat().st_mode), 0o640)
            self.assertEqual(stat.S_IMODE(mirrored.parent.stat().st_mode), 0o750)

    def test_t8_sources_keep_scope_and_instructions_aligned(self):
        basic_dir = Path(__file__).resolve().parents[2] / 'basic'
        two_stage_dir = Path(__file__).resolve().parents[1]
        self.assertEqual((basic_dir / 'instructions.md').read_bytes(), (two_stage_dir / 'instructions.md').read_bytes())
        for path in two_stage_dir.glob('*.py'):
            source = path.read_text()
            self.assertNotRegex(source, r'modes\.(?:basic|ptomni|cannbot)')
            self.assertNotRegex(source, r'pypto_wiki|ptomni_guard|Scoreboard|Stagnation Nudge|restore_champion')

    @staticmethod
    def _valid_event(seq, latency):
        return {'seq': seq, 'action': 'evaluate', 'hardware_action': True, 'action_started': True,
                'state': 'completed', 'exit_code': 0, 'error_code': None, 'integrity_passed': True,
                'snapshot_id': f'snapshot_{seq:06d}', 'observation': {'latency_us': latency}}

    def test_t4_counts_only_accepted_exploration_actions_in_seq_window(self):
        events = [
            {'seq': 1, 'action': 'evaluate', 'hardware_action': True},
            {'seq': 2, 'action': 'profile', 'hardware_action': True, 'error_code': 'action_failed'},
            {'seq': 3, 'action': 'evaluate', 'hardware_action': False},
            {'seq': 4, 'action': 'fork', 'hardware_action': False},
            {'seq': 5, 'action': 'finish', 'hardware_action': True},
        ]
        self.assertEqual(relay.count_accepted_hardware_actions(events), 2)
        self.assertEqual(relay.count_accepted_hardware_actions(events, min_seq=2, max_seq=3), 1)
        shared_events = events + [
            {'seq': 6, 'action': 'profile', 'hardware_action': True},
            {'seq': 7, 'action': 'evaluate', 'hardware_action': True},
        ]
        summary = relay.build_relay_summary(Path('/unused'), {
            'budget': {'max_hardware_actions': 6}, 'usage': {'hardware_actions': 4}},
            shared_events, {'round1_end_seq': 5, 'round2_triggered': True,
                'round2_workspace': 'worker_001'}, [], [])
        self.assertEqual(summary['round1_actions_used'] + summary['round2_actions_used'], 4)

    def test_selects_lowest_valid_latency_and_earliest_tie(self):
        def event(seq, latency, **overrides):
            value = {'seq': seq, 'action': 'evaluate', 'hardware_action': True,
                     'action_started': True, 'state': 'completed', 'exit_code': 0,
                     'error_code': None, 'integrity_passed': True, 'snapshot_id': f's{seq}',
                     'observation': {'latency_us': latency}}
            value.update(overrides)
            return value

        best = relay.select_best_valid_event([
            event(1, 9), event(2, 5), event(3, 5), event(4, 1, state='rejected'),
        ])
        self.assertEqual(best['seq'], 2)

    def test_remaining_budget_supports_unlimited_and_clamps_at_zero(self):
        self.assertEqual(relay.compute_remaining_budget({'budget': {'max_hardware_actions': 8}}, 3), 5)
        self.assertEqual(relay.compute_remaining_budget({'budget': {'max_hardware_actions': 2}}, 3), 0)
        self.assertEqual(relay.compute_remaining_budget({'budget': {'max_hardware_actions': 'unlimited'}}, 3), 'unlimited')

    def test_round_one_prompt_matches_basic_and_round_two_workspace_is_dynamic(self):
        basic = importlib.import_module('modes.basic.prompt')
        args = ({'case': 'x'}, {'budget': {'max_hardware_actions': 6}},
                {'module': 'm', 'entry': 'e'}, 'instructions')
        self.assertEqual(prompt.make_round1_prompt(*args), basic.make_prompt(*args))
        round2 = prompt.make_round2_prompt(*args, workspace_name='worker_007',
            prev_outputs_paths=['../worker_000/.benchmark_outputs/'], remaining_budget=3,
            handoff_source='initial_baseline', baseline_latency_us=10,
            round1_best_latency_us=None, current_speedup=None)
        self.assertIn('registered workspace worker_007', round2)
        self.assertIn('../worker_000/.benchmark_outputs/', round2)
        self.assertNotIn('Round-1 best latency:', round2)

    def test_restore_replaces_dirty_candidate_without_touching_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / 'source'
            target = base / 'worker_001'
            (source / 'ir_override/artifact').mkdir(parents=True)
            (source / 'toolchain/pto_isa').mkdir(parents=True)
            (source / 'candidate.py').write_text('best')
            (source / 'tuning.json').write_text('{}')
            (source / 'ir_override/artifact/k.pto').write_text('ir')
            (source / 'toolchain/pto_isa/x.hpp').write_text('header')
            (target / 'candidate').mkdir(parents=True)
            (target / 'candidate/dirty.py').write_text('dirty')
            (target / '.benchmark_context/starting_point').mkdir(parents=True)
            sentinel = target / '.benchmark_context/starting_point/sentinel'
            sentinel.write_text('protected')
            relay.restore_candidate_cleanly(source, target)
            self.assertFalse((target / 'candidate/dirty.py').exists())
            self.assertEqual((target / 'candidate/ir_override/artifact/k.pto').read_text(), 'ir')
            self.assertEqual((target / 'candidate/toolchain/pto_isa/x.hpp').read_text(), 'header')
            self.assertEqual(sentinel.read_text(), 'protected')
            share_gid = grp.getgrnam('ptobench-share').gr_gid
            for path in (target / 'candidate', target / 'candidate/ir_override',
                         target / 'candidate/ir_override/artifact', target / 'candidate/candidate.py'):
                info = path.stat()
                self.assertEqual(info.st_gid, share_gid)
                self.assertEqual(stat.S_IMODE(info.st_mode), 0o660 if path.is_file() else 0o2770)

    def test_restore_failure_cleans_staged_candidate_without_masking_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / 'source'
            target = base / 'worker'
            source.mkdir()
            (source / 'candidate.py').write_text('candidate')
            (target / 'candidate').mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, 'content hash mismatch'):
                relay.restore_candidate_cleanly(source, target, expected_sha256='wrong')
            self.assertEqual(list(target.glob('.candidate_restore_*')), [])

    def test_collect_round_artifacts_handles_missing_stdout_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'run'
            round_dir = root / 'method/round_2'
            workspace = root / 'workspaces/worker_001'
            (root / 'agent/native').mkdir(parents=True)
            round_dir.mkdir(parents=True)
            workspace.mkdir(parents=True)
            result = relay.collect_round_artifacts(root, round_dir, workspace,
                started=True, close_reason='interrupted')
            self.assertEqual(result['status'], 'missing')
            self.assertEqual(result['native_session_ids'], [])

    def test_reference_performance_summary_is_a_valid_baseline_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'run'
            worker = root / 'workspaces/worker_000'
            (worker / '.benchmark_context').mkdir(parents=True)
            (worker / '.benchmark_context/reference.json').write_text(json.dumps({
                'reference_performance': {'fixture_000': 169.67}}))
            self.assertEqual(relay.read_baseline_latency_us(root, worker), 169.67)

    def test_fork_workspace_sets_session_root_for_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'run'
            source = root / 'workspaces/worker_000'
            target = root / 'workspaces/worker_001'
            source.mkdir(parents=True)
            target.mkdir()
            captured = {}
            def fork(*args, **kwargs):
                captured.update(kwargs)
                return type('Result', (), {'returncode': 0,
                    'stdout': json.dumps({'workspace': 'worker_001'}), 'stderr': ''})()
            with patch.object(relay.subprocess, 'run', side_effect=fork):
                path, error = relay.fork_workspace_via_cli(root, source, Path(tmp))
            self.assertIsNone(error)
            self.assertEqual(path, target)
            self.assertEqual(captured['env']['PTOBENCH_SESSION_ROOT'], str(root))

    def test_token_summary_keeps_unavailable_distinct_from_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / 'native.jsonl'
            file.write_text(json.dumps({'type': 'message', 'message': {'role': 'assistant', 'usage': {
                'input': 3, 'output': 4, 'cacheRead': 5, 'cacheWrite': 6, 'totalTokens': 18}}}) + '\n')
            summary = relay.summarize_round_tokens([file])
            self.assertEqual(summary['input_tokens'], 3)
            self.assertEqual(summary['cached_input_tokens'], 5)
            self.assertEqual(summary['provider_total_tokens'], 18)
            file.write_text('{}\n')
            self.assertEqual(relay.summarize_round_tokens([file])['status'], 'unavailable')

    def test_summary_has_null_round_two_metrics_when_round_two_was_not_triggered(self):
        summary = relay.build_relay_summary(Path('/unused'), {'budget': {'max_hardware_actions': 3}}, [],
            {'round2_triggered': False, 'round1_end_seq': 3}, [], [])
        self.assertFalse(summary['round2_triggered'])
        self.assertEqual(summary['round2_actions_used'], 0)
        self.assertIsNone(summary['round2_tokens'])
        self.assertIsNone(summary['handoff_source'])


class S4RelayIntegrationTests(ActionTestBase):
    def test_t5_real_s4_selects_the_best_snapshot_from_either_round_once(self):
        for r1_latency, r2_latency, expected in ((5.0, 7.0, 5.0), (6.0, 4.0, 4.0)):
            with self.subTest(r1_latency=r1_latency, r2_latency=r2_latency):
                self.handle = self.create(budget=4, optimizer='pi')
                self.env['PTOBENCH_SESSION_ROOT'] = str(self.handle.session_root)
                self.configure(median=r1_latency)
                process, result = self.cli(['evaluate'])
                self.assertEqual(process.returncode, 0, result)
                process, fork_result = self.cli(['fork', str(self.handle.initial_workspace)])
                self.assertEqual(process.returncode, 0, fork_result)
                child = Path(fork_result['workspace'])
                if not child.is_absolute():
                    child = self.handle.session_root / 'workspaces' / child.name
                self.configure(median=r2_latency)
                process, result = self.cli(['evaluate', str(child)], cwd=child)
                self.assertEqual(process.returncode, 0, result)
                with patch.dict(os.environ, self.env):
                    final = snapshots.finalize_session(self.handle.session_root, 'optimizer_exit').to_dict()
                events = self.events()
                self.assertEqual(final['status'], 'completed', final)
                self.assertEqual(final['best_observed_latency_us'], expected)
                self.assertEqual(final['finish_actions_used'], 1)
                self.assertEqual(sum(event['action'] == 'finish' for event in events), 1)


if __name__ == '__main__':
    unittest.main()
