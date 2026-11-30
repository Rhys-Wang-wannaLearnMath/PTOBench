"""Real CLI subprocesses in a copied public layer with a controlled CPU Evaluator."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from session_test_support import SessionTestBase, write_json
import common

SOURCE_BENCHMARK = Path(__file__).resolve().parents[2]


def copy_test_modes(destination):
    """Copy mode code without local credentials or the large reference corpus."""
    source = SOURCE_BENCHMARK / 'modes'
    bundles = {source / mode for mode in ('basic', 'cannbot')}
    excluded = {'__pycache__', '.env', 'knowledge', 'reports', 'dist', 'build', '.pytest_cache', '.ruff_cache'}
    shutil.copytree(source, destination, ignore=lambda directory, names: [
        name for name in names
        if name in excluded and (name != 'knowledge' or Path(directory) in bundles)
        or name.endswith('.egg-info')
    ])
    provider = ('LLM_PROVIDER=test-provider\nLLM_BASE_URL=http://127.0.0.1:8765/v1\n'
                'LLM_API=openai-responses\nLLM_MODEL=test-model\nLLM_REASONING=high\n'
                'LLM_API_KEY=test-provider-key\n')
    for mode in ('basic', 'cannbot'):
        env_file = destination / mode / '.env'
        env_file.write_text(provider)
        env_file.chmod(0o600)

FAKE_EVALUATOR = r'''
import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path
import common
common.await_action_start()
p=argparse.ArgumentParser()
for name in ('case','candidate','phase','profile-mode','result'):
    p.add_argument('--'+name, required=True)
p.add_argument('--measurement-mode', choices=('formal','exploration'), default='formal')
p.add_argument('--skip-correctness', action='store_true')
a=p.parse_args()
control=json.loads(Path(os.environ['S3_CONTROL']).read_text()) if 'S3_CONTROL' in os.environ else {}
if 'S3_COUNTER' in os.environ:
    with open(os.environ['S3_COUNTER'],'a') as f: f.write(json.dumps(vars(a))+'\n')
root=Path(__file__).resolve().parents[1]
w=Path(a.candidate)
if control.get('inspect_before'):
    Path(control['inspect_before']).write_text(json.dumps({'outputs':(w/'.benchmark_outputs').exists(),
        'cache':(w/'__pycache__').exists(),'helper':(w/'candidate/helper.py').read_text(),
        'context_config':(w/'.benchmark_context/config.py').read_text()}))
artifacts=w/'.benchmark_outputs'/a.profile_mode
artifacts.mkdir(parents=True,exist_ok=True)
(artifacts/'generation.txt').write_text(str(control.get('generation',1)))
if control.get('generation',1)==1: (artifacts/'first_only.txt').write_text('first')
if control.get('huge_logs'):
    os.write(1,b'O'*1048576+b'\n')
    os.write(2,b'E'*1048576+b'\n')
if control.get('worker_logs'):
    diagnostics=Path(a.result).parent/'worker_diagnostics/fixture_000'
    diagnostics.mkdir(parents=True)
    (diagnostics/'worker_stdout.log').write_text('isolated worker stdout\n')
    (diagnostics/'worker_stderr.log').write_text('isolated worker stderr\n')
    (diagnostics/'worker_process.json').write_text(json.dumps({'schema_version':1,'exit_code':0,
        'summary_present':True,'execution_status':'unavailable'}))
print('fake evaluator stdout',flush=True)
print('fake evaluator stderr',file=sys.stderr,flush=True)
candidate_source = (w/'candidate/helper.py').read_text() if (w/'candidate/helper.py').is_file() else ''
if '# PTOBENCH_TEST_PAUSE' in candidate_source:
    action_dir = Path(a.result).parent
    ready = action_dir / 'test-ready'
    release = action_dir / 'test-release'
    ready.write_text('ready')
    deadline=time.monotonic()+15
    while not release.exists() and time.monotonic()<deadline: time.sleep(.01)
    ready.unlink(missing_ok=True)
    release.unlink(missing_ok=True)
if control.get('child'):
    child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'])
    Path(control['child_pid']).write_text(str(child.pid))
if control.get('hang'):
    if control.get('ignore_term'): signal.signal(signal.SIGTERM,signal.SIG_IGN)
    Path(control['ready']).write_text('ready')
    while True: time.sleep(.05)
if control.get('tamper')=='source': (w/'candidate/helper.py').write_text('VALUE = 999\n')
if control.get('tamper')=='source_link':
    (w/'candidate/helper.py').unlink(); (w/'candidate/helper.py').symlink_to(control['sentinel'])
if control.get('tamper')=='context':
    q=w/'.benchmark_context/config.py'; q.chmod(0o600); q.write_text('tampered\n')
if control.get('tamper')=='fixed': (root/'cases/test/case/public/config.py').write_text('tampered\n')
if control.get('tamper')=='record': Path(control['session_root'],'session.json').write_text('{}')
if control.get('crash'): raise RuntimeError('fake Evaluator exception')
if control.get('missing'): sys.exit(0)
candidate_source = (w/'candidate/helper.py').read_text() if (w/'candidate/helper.py').is_file() else ''
default_median = 7.0 if candidate_source.strip() == 'VALUE = 2' else (10.0 if a.profile_mode=='clean' else None)
run={'fixture_id':'fixture_000','passed':not control.get('fail'),'median_effective_us':control.get('median',default_median)}
run['input_identity_sha256']=common.fixture_input_identity(common.case_paths(a.case)[1]/'fixtures/fixture_000')
if control.get('missing_input_identity'): run.pop('input_identity_sha256')
if control.get('wrong_input_identity'): run['input_identity_sha256']='0'*64
if a.profile_mode=='clean': run['speedup']=control.get('speedup',2.0)
run['samples_effective_us']=[run['median_effective_us']] if run['median_effective_us'] is not None else []
run['raw_samples_effective_us']=list(run['samples_effective_us'])
run['measurement_config']={'metric':'effective','unit':'us','requested_warmup':0,'requested_rounds':1,'actual_warmup':0,'actual_rounds':1}
if control.get('latency')=='nan': run['median_effective_us']=float('nan')
if control.get('latency')=='zero': run['median_effective_us']=0
if control.get('bad_fixture'): run['fixture_id']='fixture_001'
if control.get('missing_speedup'): run.pop('speedup',None)
result={'schema_version':1,'case_id':a.case,'candidate':str(w),'phase':a.phase,'profiling_mode':a.profile_mode,
        'official_score':a.profile_mode=='clean','diagnostic_only':a.profile_mode!='clean',
        'verdict':'FAIL' if control.get('fail') else 'PASS','runs':[run],
        'bootstrap_marker':os.environ.get('PYPTO_BENCH_ENV'),'inherited_profile':os.environ.get('PYPTO_BENCH_PROFILE')}
if control.get('bad_case'): result['case_id']='evil.case'
if control.get('bad_mode'): result['profiling_mode']='clean'
if control.get('bad_phase'): result['phase']='performance'
Path(a.result).write_text(json.dumps(result)+'\n')
sys.exit(1 if control.get('fail') or control.get('nonzero') else 0)
'''


class ActionTestBase(SessionTestBase):
    def setUp(self):
        super().setUp()
        old = self.bench
        self.bench = self.repo / 'benchmarks/pypto_lib_bench-v0.2'
        self.bench.parent.mkdir()
        old.rename(self.bench)
        common.BENCHMARK_ROOT = self.bench
        # Copy only the public layer; real canonical Case assets are never copied.
        for path in (SOURCE_BENCHMARK / 'evaluator').glob('*.py'):
            shutil.copyfile(path, self.bench / 'evaluator' / path.name)
        with (self.bench / 'evaluator/agent_launch.py').open('a') as stream:
            stream.write('''\n\n# These tests exercise Bubblewrap views; host sudo and dispatcher behavior is tested separately.\ndef prepare(command, cwd, request_directory):\n    return command, {"PATH": os.defpath}\n''')
        shutil.copyfile(SOURCE_BENCHMARK / 'evaluator/pi_file_guard.mjs',
                        self.bench / 'evaluator/pi_file_guard.mjs')
        shutil.rmtree(self.bench / 'modes')
        copy_test_modes(self.bench / 'modes')
        shutil.copyfile(SOURCE_BENCHMARK / 'ptobench', self.bench / 'ptobench')
        (self.bench / 'evaluator/evaluate.py').write_text(FAKE_EVALUATOR)
        (self.bench / 'bench').unlink(missing_ok=True)
        self.control = self.repo / 'control.json'
        self.counter = self.repo / 'calls.jsonl'
        write_json(self.control, {})
        self.env = {**os.environ, 'S3_CONTROL': str(self.control), 'S3_COUNTER': str(self.counter),
                    # Fake tools use host-only harness controls. Boundary tests opt
                    # back into the actual sandbox path with value '1'.
                    'PTOBENCH_SANDBOX': '0',
                    'PYTHONDONTWRITEBYTECODE': '1', 'PYPTO_BENCH_ENV': 'wrong:bootstrap', 'PYPTO_BENCH_PROFILE': 'hardware'}
        self.handle = self.create(budget=20)
        self.env['PTOBENCH_SESSION_ROOT'] = str(self.handle.session_root)
        self.python = str(Path(sys.executable).resolve())

    def cli(self, args, *, cwd=None, env=None, timeout=30):
        process = subprocess.run([self.python, str(self.bench / 'ptobench'), *args],
                  cwd=cwd or self.handle.initial_workspace, env=env or self.env,
                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        lines = process.stdout.decode().splitlines()
        value = json.loads(lines[-1]) if lines else None
        return process, value

    def start_cli(self, args):
        process = subprocess.Popen([self.python, str(self.bench / 'ptobench'), *args], cwd=self.handle.initial_workspace,
                                   env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.addCleanup(lambda: process.kill() if process.poll() is None else None)
        return process

    def calls(self, include_final_profile=False):
        """Count Agent/finish launches; opt in for post-finish diagnostics."""
        calls = [json.loads(line) for line in self.counter.read_text().splitlines()] if self.counter.exists() else []
        if include_final_profile:
            return calls
        return [call for call in calls if Path(call.get('candidate', '')).parts[-3:]
                != ('final', 'profile', 'workspace')]

    def events(self):
        return [json.loads(line) for line in (self.handle.session_root / 'events.jsonl').read_text().splitlines()]

    def configure(self, **values):
        write_json(self.control, values)

    def wait_file(self, path, process, timeout=10):
        deadline=time.monotonic()+timeout
        while not path.exists() and process.poll() is None and time.monotonic()<deadline:
            time.sleep(.01)
        self.assertTrue(path.exists(), f'child did not reach {path}: exit={process.poll()}')

    def snapshot(self, result):
        return self.handle.snapshots_root / result['snapshot_id']
