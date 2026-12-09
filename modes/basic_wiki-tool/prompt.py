"""Public Optimizer task; management and sealed implementations stay private."""

def make_prompt(experiment, record, case, instructions, wiki_index):
    return f'''Optimize Case {experiment['case']} for this experiment.
Your initial cwd is the registered workspace worker_000. Entry: {case['module']}::{case['entry']}.
Read .benchmark_context/README.md for the Case contract, editable options, CLI commands and result locations.
Edit Candidate Python files under `candidate/` and supported options in `candidate/tuning.json`.
Do not limit optimization to Python `candidate/` files alone: all 4 Ascend stack layers are open — `candidate/` Python algorithm/schedule, 4-layer `candidate/tuning.json` v2 knobs (`pypto` passes/planner/strategy/runtime, `ptoas_flags`, `ccec_*_flags`, `orch_cxx_flags`, `simpler` ring/AICPU sizing), direct `.pto`/`.cpp` overrides under `candidate/ir_override/` (inspect `.benchmark_outputs/latest_ir/`), and sparse source overlays under `candidate/toolchain/` (`pypto_python`, `pypto_cpp`, `pto_isa`, `simpler`) backed by clean read-only sources at `../../pto_stack_src/` (`$PTOBENCH_STACK_SRC_ROOT`).
Read `.benchmark_context/TOOLCHAIN_GUIDE.md` early to match observed bottlenecks to the right stack layer, and iterate on CPU at 0 hardware-action budget via `ptobench-toolchain` (`compile`, `lock-ir`, `checkout`, `diff`, `build`, `status`) before spending `ptobench evaluate .`.
After changing source or settings, use `ptobench evaluate .` to check correctness and clean latency.
The `ptobench` command is available on PATH and operates on this Session's registered workspace.
{instructions}
Hardware-action budget: {record['budget']['max_hardware_actions']} accepted `ptobench evaluate` or `ptobench profile` actions,
shared by all workspaces and Agent conversations in this Bench Session. A failed
or interrupted accepted action still consumes one; Fork does not consume it.
Stop when `remaining_hardware_actions` reaches 0; the
Launcher ends the optimization run after the current action completes, and all further
Evaluate, Profile and Fork requests are rejected.
Stop when you are finished. No special final message is required.
''' + f'''
Read-only optimization reference: `{wiki_index}`. Read or search it as needed.
Nine read-only PTOAnalyzer tools are available as needed: compute_mapping_check,
compute_unit_activity, compute_task_share, tile_access_check, buffer_pressure_check,
tile_memory_allocation_summary, dependency_path_check, dispatch_gap_check,
task_distribution_check. First create a combined Profile with the normal
`ptobench profile .` command. Tools do not collect Profiles or use hardware.
Omit `profile` to read the latest completed valid Profile in this Session.
To inspect an older Candidate or request another page, pass its returned
`profile.event_id` (session_id:event_seq) explicitly as `profile`; use that same
ID with `cursor`. You may read separate results and compare them yourself.
'''
