"""Public Optimizer task; management and sealed implementations stay private."""

def make_prompt(experiment, record, case, instructions, wiki_index):
    return f'''Optimize Case {experiment['case']} for this experiment.
Your initial cwd is the registered workspace worker_000. Entry: {case['module']}::{case['entry']}.
Read .benchmark_context/README.md for the Case contract, editable options, CLI commands and result locations.
Edit Candidate Python files under `candidate/` and supported options in `candidate/tuning.json`.
You also have full-stack control over all 4 compiler/runtime layers (PyPTO passes, PTOAS flags, CCEC/PTO-ISA kernels, Simpler runtime), `.pto`/`.cpp` IR overrides, and sparse source overlays under `candidate/toolchain/` backed by clean read-only sources at `../../pto_stack_src/` (`$PTOBENCH_STACK_SRC_ROOT`).
Read `.benchmark_context/TOOLCHAIN_GUIDE.md` and use `ptobench-toolchain` (`compile`, `lock-ir`, `checkout`, `build`, `status`) on CPU at 0 hardware-action budget before calling `ptobench evaluate .`.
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
'''
