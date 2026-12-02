#!/data1/home/ziruiwang/pypto-lib/.venv-official/bin/python
"""Isolated `opt` branch baseline initializer and resumable external-referee timer.

Key invariants:
- NEVER modifies `/data2/ziruiwang/ptobench/sealed_assets` (dev/clean baseline assets).
- `--init-sealed-root` populates `/data2/ziruiwang/ptobench/sealed_assets_opt` by
  hardlinking immutable fixture tensors (`*.pt`), `ref/`, `oracle/`, `official/`,
  `manifest.json`, and `evaluate.py` (0 GiB extra tensor disk space) while copying
  `ref_performance.json` and `certification.json` as independent new inodes.
- `--timing-only` (default) re-times Ref (`sealed/ref/ref_npu.py`) with unmodified
  default toolchain + Case default tuning inside isolated Bubblewrap + external C++
  `libptobench_referee.so`, validating outputs against existing sealed `fixtures/*/out/*.pt`
  (skipping multi-hour CPU oracle recomputation).
- Supports `--cases <csv-or-file>`, `--all`, `--resume`, and `--sync-repo-metadata`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
BENCHMARK_ROOT = EVAL_DIR.parent
for _p in (str(BENCHMARK_ROOT), str(EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common
import timing_policy
import verify_tuning


DEFAULT_SOURCE_SEALED_ROOT = Path('/data2/ziruiwang/ptobench/sealed_assets')
DEFAULT_OPT_SEALED_ROOT = Path('/data2/ziruiwang/ptobench/sealed_assets_opt')
METADATA_COPY_NAMES = frozenset(('ref_performance.json', 'certification.json'))


def init_sealed_opt_root(
    source_root: Path = DEFAULT_SOURCE_SEALED_ROOT,
    dest_root: Path = DEFAULT_OPT_SEALED_ROOT,
) -> dict[str, int]:
    """Create/sync `dest_root` from `source_root` via hardlinks for immutable files and fresh copies for metadata."""
    src = Path(source_root).resolve()
    dst = Path(dest_root).resolve()
    if src == dst:
        raise ValueError('source_root and dest_root must be distinct paths (refusing to mutate source)')
    if not src.is_dir():
        raise FileNotFoundError(f'source sealed root does not exist: {src}')
    dst.mkdir(parents=True, exist_ok=True)

    stats = {'dirs': 0, 'hardlinked': 0, 'copied_metadata': 0, 'skipped_existing': 0}
    for dirpath, dirnames, filenames in os.walk(src):
        rel_dir = Path(dirpath).relative_to(src)
        target_dir = dst / rel_dir
        if not target_dir.exists():
            target_dir.mkdir(parents=True, exist_ok=True)
            stats['dirs'] += 1
        for fname in filenames:
            src_file = Path(dirpath) / fname
            dst_file = target_dir / fname
            if src_file.is_symlink():
                continue
            if dst_file.exists():
                stats['skipped_existing'] += 1
                continue
            if fname in METADATA_COPY_NAMES:
                # Independent inode copy so metadata updates can NEVER touch source_root.
                shutil.copyfile(src_file, dst_file)
                stats['copied_metadata'] += 1
            else:
                try:
                    os.link(src_file, dst_file)
                    stats['hardlinked'] += 1
                except OSError:
                    shutil.copyfile(src_file, dst_file)
                    stats['copied_metadata'] += 1
    return stats


def _discover_all_cases() -> list[str]:
    cases_dir = common.BENCHMARK_ROOT / 'cases'
    case_ids = []
    for case_json in sorted(cases_dir.rglob('case.json')):
        data = common.read_json(case_json)
        cid = data.get('case_id')
        if cid:
            case_ids.append(cid)
    return case_ids


def _parse_case_list(cases_arg: str | None, run_all: bool) -> list[str]:
    if run_all:
        return _discover_all_cases()
    if not cases_arg:
        return []
    p = Path(cases_arg)
    if p.is_file():
        return [
            line.strip()
            for line in p.read_text(encoding='utf-8').splitlines()
            if line.strip() and not line.strip().startswith('#')
        ]
    return [c.strip() for c in cases_arg.split(',') if c.strip()]


def _is_already_certified_opt(case_dir: Path, opt_sealed: Path, case: dict[str, Any]) -> bool:
    cert_path = opt_sealed / 'certification.json'
    perf_path = opt_sealed / 'ref_performance.json'
    if not cert_path.is_file() or not perf_path.is_file():
        return False
    try:
        cert = common.read_json(cert_path)
        perf = common.read_json(perf_path)
    except (OSError, ValueError):
        return False
    expected_policy = timing_policy.policy(case)
    expected_comp = common.comparator_sha256(case_dir, case)
    if (
        cert.get('status') != 'ready'
        or perf.get('status') != 'ready'
        or cert.get('timing_policy') != expected_policy
        or perf.get('timing_policy') != expected_policy
        or cert.get('comparator_sha256') != expected_comp
    ):
        return False
    fixtures = perf.get('fixtures') or {}
    for fx_id in common.declared_fixture_ids(case):
        fx = fixtures.get(fx_id)
        if not isinstance(fx, dict) or not fx.get('samples_effective_us'):
            return False
        ec = fx.get('execution_contract')
        if not isinstance(ec, dict) or ec.get('timing_policy') != expected_policy:
            return False
    return True


def _rehash_contract(ec: dict[str, Any], new_policy: dict[str, Any]) -> dict[str, Any]:
    updated = dict(ec)
    updated['timing_policy'] = new_policy
    updated.pop('sha256', None)
    encoded = json.dumps(updated, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    updated['sha256'] = hashlib.sha256(encoded).hexdigest()
    return updated


def _stage_ref_candidate(case_dir: Path, opt_sealed: Path, case: dict[str, Any], ws_dir: Path) -> None:
    """Create a clean temporary workspace whose candidate module is Ref (`sealed/ref/ref_npu.py`)."""
    cand_dir = ws_dir / 'candidate'
    seed_dir = case_dir / case['workspace']
    shutil.copytree(seed_dir, cand_dir, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    ref_dir = opt_sealed / 'ref'
    ref_main = ref_dir / 'ref_npu.py'
    if not ref_main.is_file():
        raise FileNotFoundError(f'missing sealed Ref implementation: {ref_main}')
    # Copy any extra helper modules from sealed/ref/ and place ref_npu.py at candidate/<module>.
    for helper in ref_dir.glob('*.py'):
        if helper.name != 'ref_npu.py':
            shutil.copyfile(helper, cand_dir / helper.name)
    shutil.copyfile(ref_main, cand_dir / case['module'])
    common.write_json(cand_dir / 'tuning.json', common.tuning_defaults(case))


def _stage_temp_sealed(
    opt_sealed: Path,
    case: dict[str, Any],
    rel: Path,
    tmp_sealed_root: Path,
) -> Path:
    """Stage a lightweight hardlinked sealed dir with updated timing_policy so evaluate.py accepts Ref run."""
    dst = tmp_sealed_root / rel
    dst.mkdir(parents=True, exist_ok=True)
    for item in opt_sealed.iterdir():
        if item.name in METADATA_COPY_NAMES or item.name == '__pycache__':
            continue
        target = dst / item.name
        if item.is_dir():
            for dirpath, _, filenames in os.walk(item):
                r = Path(dirpath).relative_to(item)
                (target / r).mkdir(parents=True, exist_ok=True)
                for fn in filenames:
                    sf = Path(dirpath) / fn
                    if sf.is_symlink():
                        continue
                    df = target / r / fn
                    try:
                        os.link(sf, df)
                    except OSError:
                        shutil.copyfile(sf, df)
        elif item.is_file() and not item.is_symlink():
            try:
                os.link(item, target)
            except OSError:
                shutil.copyfile(item, target)

    new_pol = timing_policy.policy(case)
    old_perf = common.read_json(opt_sealed / 'ref_performance.json')
    old_cert = common.read_json(opt_sealed / 'certification.json')
    patched_perf = json.loads(json.dumps(old_perf))
    patched_perf['timing_policy'] = new_pol
    for fx_data in (patched_perf.get('fixtures') or {}).values():
        if isinstance(fx_data, dict) and isinstance(fx_data.get('execution_contract'), dict):
            fx_data['execution_contract'] = _rehash_contract(fx_data['execution_contract'], new_pol)
    patched_cert = json.loads(json.dumps(old_cert))
    patched_cert['status'] = 'ready'
    patched_cert['timing_policy'] = new_pol
    patched_cert['comparator_sha256'] = common.comparator_sha256(
        common.BENCHMARK_ROOT / 'cases' / rel, case
    )
    common.write_json(dst / 'ref_performance.json', patched_perf)
    common.write_json(dst / 'certification.json', patched_cert)
    return dst


def rebuild_case_timing_only(
    case_id: str,
    opt_sealed_root: Path,
    *,
    resume: bool = True,
    sync_repo_metadata: bool = False,
    timeout_s: int = 600,
) -> dict[str, Any]:
    """Re-time and certify one Case's Ref under external referee in `opt_sealed_root`."""
    rel = common.case_relative_path(case_id)
    case_dir = (common.BENCHMARK_ROOT / 'cases' / rel).resolve()
    case = common.read_json(case_dir / 'case.json')
    opt_sealed = (Path(opt_sealed_root).resolve() / rel).resolve()
    if not opt_sealed.is_dir():
        raise FileNotFoundError(f'Case missing under opt_sealed_root (run --init-sealed-root first): {opt_sealed}')

    if resume and _is_already_certified_opt(case_dir, opt_sealed, case):
        perf = common.read_json(opt_sealed / 'ref_performance.json')
        fx0 = next(iter((perf.get('fixtures') or {}).values()), {})
        if sync_repo_metadata:
            _sync_metadata_to_repo(rel, opt_sealed)
        return {
            'case_id': case_id,
            'status': 'skipped_certified',
            'new_referee_median_us': fx0.get('median_effective_us'),
            'old_strace_median_us': fx0.get('legacy_strace_median_us'),
        }

    old_perf = common.read_json(opt_sealed / 'ref_performance.json')
    old_cert = common.read_json(opt_sealed / 'certification.json')
    t0 = time.monotonic()

    with tempfile.TemporaryDirectory(prefix=f'ptobench-opt-ref-{case_id.replace(".", "_")}-') as tmp:
        tmp_path = Path(tmp)
        tmp_sealed_root = tmp_path / 'sealed_stage'
        _stage_temp_sealed(opt_sealed, case, rel, tmp_sealed_root)

        ws = tmp_path / 'workspace'
        _stage_ref_candidate(case_dir, opt_sealed, case, ws)
        result_path = tmp_path / 'eval_result.json'
        exec_rec_path = tmp_path / 'exec_record.json'

        env = dict(os.environ)
        env['PTOBENCH_SEALED_ROOT'] = str(tmp_sealed_root)
        env['PTOBENCH_SANDBOX'] = '1'
        env['PTOBENCH_EXECUTION_RECORD'] = str(exec_rec_path)
        env['PTOBENCH_INTERNAL_REBUILD_REF_CONTRACT'] = '1'
        pp_parts = [str(BENCHMARK_ROOT), str(EVAL_DIR)]
        if env.get('PYTHONPATH'):
            pp_parts.append(env['PYTHONPATH'])
        env['PYTHONPATH'] = os.pathsep.join(pp_parts)

        cmd = [
            sys.executable,
            str(EVAL_DIR / 'evaluate.py'),
            '--case', case_id,
            '--candidate', str(ws),
            '--phase', 'all',
            '--profile-mode', 'clean',
            '--result', str(result_path),
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s, check=False)
        if proc.returncode != 0 or not result_path.is_file():
            raise RuntimeError(
                f'Ref timing evaluation failed for {case_id} (rc={proc.returncode}):\n'
                f'STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}'
            )
        eval_data = common.read_json(result_path)
        if eval_data.get('verdict') != 'PASS':
            raise RuntimeError(f'Ref verdict not PASS for {case_id}: {eval_data.get("verdict")} runs={eval_data.get("runs")}')

    new_pol = timing_policy.policy(case)
    warmup, rounds = common.benchmark_sizes(case)
    new_fixtures: dict[str, Any] = {}
    resolved_by_fixture: dict[str, Any] = {}
    ledger_fixtures: dict[str, Any] = {}

    for run_row in eval_data.get('runs') or []:
        fx_id = run_row['fixture_id']
        if not run_row.get('passed'):
            raise RuntimeError(f'Ref fixture {fx_id} failed for {case_id}: {run_row.get("error")}')
        samples = list(run_row.get('samples_effective_us') or [])
        if not samples:
            raise RuntimeError(f'Ref fixture {fx_id} produced empty samples for {case_id}')
        old_fx = (old_perf.get('fixtures') or {}).get(fx_id) or {}
        mcfg = run_row.get('measurement_config') or {}
        captured_ec = mcfg.get('execution_contract')
        old_ec = old_fx.get('execution_contract') or {}
        new_ec = captured_ec if isinstance(captured_ec, dict) else (_rehash_contract(old_ec, new_pol) if old_ec else {})
        med = float(run_row['median_effective_us'])
        mean = float(run_row['mean_effective_us'])
        stdev = statistics.stdev(samples) if len(samples) >= 2 else 0.0
        cv_pct = round((stdev / mean) * 100.0, 3) if mean > 0 else 0.0
        legacy_med = old_fx.get('legacy_strace_median_us', old_fx.get('median_effective_us'))
        legacy_mean = old_fx.get('legacy_strace_mean_us', old_fx.get('mean_effective_us'))
        if mcfg.get('tuning') is not None:
            resolved_by_fixture[fx_id] = mcfg['tuning']

        ref_diag = (run_row.get('referee') or {}).get('diagnostics')
        new_fixtures[fx_id] = {
            'execution_contract': new_ec,
            'raw_samples_effective_us': run_row.get('raw_samples_effective_us', samples),
            'samples_effective_us': samples,
            'median_effective_us': med,
            'mean_effective_us': mean,
            'cv_pct': cv_pct,
            'pre_staged': mcfg.get('pre_staged'),
            'timer_source': run_row.get('timer_source', 'external_cann_rts_referee_v1'),
            'legacy_strace_median_us': legacy_med,
            'legacy_strace_mean_us': legacy_mean,
            **({'referee_diagnostics': ref_diag} if isinstance(ref_diag, dict) else {}),
        }
        ledger_fixtures[fx_id] = {
            'old_strace_median_us': legacy_med,
            'new_referee_median_us': med,
            'new_referee_mean_us': mean,
            'cv_pct': cv_pct,
            'pre_staged': mcfg.get('pre_staged'),
            'ratio_new_over_old': round(med / legacy_med, 4) if legacy_med else None,
            **({'referee_diagnostics': ref_diag} if isinstance(ref_diag, dict) else {}),
        }

    tuning_id = verify_tuning.identity(case_dir, case)
    evidence_str = f'{rel}/ref_performance.json#fixtures'
    new_perf = {
        'schema_version': 1,
        'status': 'ready',
        'warmup': warmup,
        'iterations': rounds,
        'compiler_tuning': common.tuning_defaults(case),
        'fixtures': new_fixtures,
        'timing_policy': new_pol,
        'tuning_identity': tuning_id,
        'tuning_evidence': evidence_str,
        'resolved_tuning': (
            next(iter(resolved_by_fixture.values()))
            if len(resolved_by_fixture) == 1
            else None
        ),
        'resolved_tuning_by_fixture': resolved_by_fixture,
    }
    new_cert = {
        'schema_version': 1,
        'status': 'ready',
        'case_id': case_id,
        'ref_output_cache': old_cert.get('ref_output_cache', 'ready'),
        'cpu_oracle_role': old_cert.get('cpu_oracle_role', 'one_time_ref_certification'),
        'timing_policy': new_pol,
        'comparator_sha256': common.comparator_sha256(case_dir, case),
        'tuning_identity': tuning_id,
        'tuning_evidence': evidence_str,
    }

    # Atomic replace guarantees independent new inodes in opt_sealed_root.
    common.write_json(opt_sealed / 'ref_performance.json', new_perf)
    common.write_json(opt_sealed / 'certification.json', new_cert)
    if sync_repo_metadata:
        _sync_metadata_to_repo(rel, opt_sealed)

    first_fx = next(iter(ledger_fixtures.values()))
    return {
        'case_id': case_id,
        'status': 'certified',
        'timestamp_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'elapsed_s': round(time.monotonic() - t0, 2),
        'old_strace_median_us': first_fx['old_strace_median_us'],
        'new_referee_median_us': first_fx['new_referee_median_us'],
        'cv_pct': first_fx['cv_pct'],
        'pre_staged': first_fx['pre_staged'],
        'fixtures': ledger_fixtures,
    }


def _sync_metadata_to_repo(rel: Path, opt_sealed: Path) -> None:
    repo_dst = common.BENCHMARK_ROOT / 'sealed_assets' / rel
    repo_dst.mkdir(parents=True, exist_ok=True)
    for fname in METADATA_COPY_NAMES:
        data = common.read_json(opt_sealed / fname)
        common.write_json(repo_dst / fname, data)


def _append_ledger(ledger_path: Path, row: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(row, sort_keys=True) + '\n')


def _default_opt_sealed_root() -> Path:
    env_val = os.environ.get('PTOBENCH_SEALED_ROOT')
    if env_val:
        cand = Path(env_val).expanduser().resolve()
        if cand != DEFAULT_SOURCE_SEALED_ROOT.resolve():
            return cand
    return DEFAULT_OPT_SEALED_ROOT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Initialize and rebuild isolated opt branch baselines.')
    parser.add_argument('--source-sealed-root', type=Path, default=DEFAULT_SOURCE_SEALED_ROOT,
                        help=f'Read-only dev/clean sealed root (default: {DEFAULT_SOURCE_SEALED_ROOT})')
    parser.add_argument('--opt-sealed-root', type=Path,
                        default=_default_opt_sealed_root(),
                        help=f'Isolated opt sealed root (default: non-source $PTOBENCH_SEALED_ROOT or {DEFAULT_OPT_SEALED_ROOT})')
    parser.add_argument('--init-sealed-root', action='store_true',
                        help='Initialize opt sealed root via hardlinks (0 GiB extra .pt usage)')
    parser.add_argument('--cases', default=None, help='Comma-separated case IDs or path to file listing case IDs')
    parser.add_argument('--all', action='store_true', help='Process all Cases under cases/')
    parser.add_argument('--timing-only', action='store_true', default=True,
                        help='Re-time Ref against existing sealed out/*.pt (skip CPU oracle)')
    parser.add_argument('--resume', action='store_true', help='Skip Cases already certified with opt timing policy')
    parser.add_argument('--sync-repo-metadata', action='store_true',
                        help='Copy updated ref_performance.json & certification.json into repo sealed_assets/')
    parser.add_argument('--ledger', type=Path, default=None,
                        help='Path to opt_baseline_ledger.jsonl (default: <opt-sealed-root>/opt_baseline_ledger.jsonl)')
    parser.add_argument('--timeout', type=int, default=600, help='Per-case evaluation timeout in seconds')
    args = parser.parse_args(argv)

    opt_root = args.opt_sealed_root.resolve()
    src_root = args.source_sealed_root.resolve()
    if opt_root == src_root:
        print('ERROR: refusing to write into source sealed_assets root!', file=sys.stderr)
        return 2

    if args.init_sealed_root:
        init_stats = init_sealed_opt_root(src_root, opt_root)
        print(json.dumps({'action': 'init_sealed_root', 'opt_sealed_root': str(opt_root), **init_stats}, indent=2))

    case_ids = _parse_case_list(args.cases, args.all)
    if not case_ids:
        return 0

    ledger_path = args.ledger or (opt_root / 'opt_baseline_ledger.jsonl')
    failures: list[str] = []
    for idx, cid in enumerate(case_ids, 1):
        print(f'[{idx}/{len(case_ids)}] Rebuilding opt baseline: {cid}', flush=True)
        try:
            row = rebuild_case_timing_only(
                cid,
                opt_root,
                resume=args.resume,
                sync_repo_metadata=args.sync_repo_metadata,
                timeout_s=args.timeout,
            )
            _append_ledger(ledger_path, row)
            print(json.dumps(row), flush=True)
        except Exception as exc:
            err_row = {
                'case_id': cid,
                'status': 'failed',
                'error': str(exc),
                'timestamp_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            }
            _append_ledger(ledger_path, err_row)
            print(f'ERROR [{cid}]: {exc}', file=sys.stderr, flush=True)
            failures.append(cid)

    if failures:
        print(f'Completed with {len(failures)} failure(s): {failures}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
