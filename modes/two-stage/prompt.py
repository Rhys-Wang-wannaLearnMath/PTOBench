"""Basic-aligned prompts for the two-stage relay."""
from __future__ import annotations

def make_base_prompt(experiment, context, case, instructions, *, workspace_name='worker_000'):
    return f'''Optimize Case {experiment['case']} for this experiment.
Your initial cwd is the registered workspace {workspace_name}. Entry: {case['module']}::{case['entry']}.
Read .benchmark_context/README.md for the Case contract, editable options, CLI commands and result locations.
Edit Candidate Python files under `candidate/` and supported options in `candidate/tuning.json`.
Do not limit optimization to Python `candidate/` files alone: all 4 Ascend stack layers are open — `candidate/` Python algorithm/schedule, 4-layer `candidate/tuning.json` v2 knobs (`pypto` passes/planner/strategy/runtime, `ptoas_flags`, `ccec_*_flags`, `orch_cxx_flags`, `simpler` ring/AICPU sizing), direct `.pto`/`.cpp` overrides under `candidate/ir_override/` (inspect `.benchmark_outputs/latest_ir/`), and sparse source overlays under `candidate/toolchain/` (`pypto_python`, `pypto_cpp`, `pto_isa`, `simpler`) backed by clean read-only sources at `../../pto_stack_src/` (`$PTOBENCH_STACK_SRC_ROOT`).
Read `.benchmark_context/TOOLCHAIN_GUIDE.md` early to match observed bottlenecks to the right stack layer, and iterate on CPU at 0 hardware-action budget via `ptobench-toolchain` (`compile`, `lock-ir`, `checkout`, `diff`, `build`, `status`) before spending `ptobench evaluate .`.
After changing source or settings, use `ptobench evaluate .` to check correctness and clean latency.
The `ptobench` command is available on PATH and operates on this Session's registered workspace.
{instructions}
Hardware-action budget: {context['budget']['max_hardware_actions']} accepted `ptobench evaluate` or `ptobench profile` actions,
shared by all workspaces and Agent conversations in this Bench Session. A failed
or interrupted accepted action still consumes one; Fork does not consume it.
Stop when `remaining_hardware_actions` reaches 0; the
Launcher ends the optimization run after the current action completes, and all further
Evaluate, Profile and Fork requests are rejected.
Stop when you are finished. No special final message is required.
'''


def make_round1_prompt(experiment, context, case, instructions):
    return make_base_prompt(experiment, context, case, instructions)


def make_round2_prompt(experiment, context, case, instructions, *, workspace_name,
                       prev_outputs_paths, remaining_budget, handoff_source,
                       baseline_latency_us, round1_best_latency_us, current_speedup):
    base = make_base_prompt(experiment, context, case, instructions, workspace_name=workspace_name)
    paths = ', '.join(f'`{path}`' for path in prev_outputs_paths) or 'none available'
    baseline = f'{baseline_latency_us:.3f} us' if baseline_latency_us and baseline_latency_us > 0 else 'unavailable'
    if handoff_source == 'best_valid_snapshot':
        best = f'{round1_best_latency_us:.3f} us' if round1_best_latency_us else 'unavailable'
        speedup = f'{current_speedup:.3f}x' if current_speedup and current_speedup > 0 else 'unavailable'
        first = (f'1. This workspace (`{workspace_name}`) is loaded with the best verified implementation from Round 1. '
                 f'Baseline latency: {baseline}; Round-1 best latency: {best}; Current speedup: {speedup}.')
    else:
        first = (f'1. Round 1 produced no verified valid candidate; this workspace (`{workspace_name}`) is loaded '
                 f'with the clean initial baseline (Baseline latency: {baseline}).')
    return (base + '\n\nRelay handoff context:\n' + first + '\n'
            '2. This is a fresh-context relay optimization pass. Inspect the current `candidate/` and prior '
            f'build/profiling artifacts under {paths}, and explore opportunities that Round 1 may have missed '
            'across the full L1-L4 optimization space and the 0-budget `ptobench-toolchain`.\n'
            f'3. Remaining hardware-action budget: {remaining_budget} accepted actions. You may stop early if no '
            'further gain is expected; optimization terminates when this round ends.')
