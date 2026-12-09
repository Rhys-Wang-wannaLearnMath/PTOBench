"""Concise full-stack optimization task prompt for PTOmni."""
from __future__ import annotations

from pathlib import Path


def make_prompt(experiment: dict, context: dict, case: dict, instructions: str, wiki_index: Path | str) -> str:
    budget = context["budget"]["max_hardware_actions"]
    return f"""Optimize Case {experiment['case']} for this experiment.
Your initial cwd is the registered workspace worker_000. Entry: {case['module']}::{case['entry']}.
Read `.benchmark_context/README.md` for the Case contract, editable files, CLI commands, and result locations.
Edit Candidate Python files under `candidate/` and supported options in `candidate/tuning.json`.
Do not limit optimization to Python `candidate/` files alone: all 4 Ascend stack layers are open — `candidate/` Python algorithm/schedule, 4-layer `candidate/tuning.json` v2 knobs (`pypto` passes/planner/strategy/runtime, `ptoas_flags`, `ccec_*_flags`, `orch_cxx_flags`, `simpler` ring/AICPU sizing), direct `.pto`/`.cpp` overrides under `candidate/ir_override/` (inspect `.benchmark_outputs/latest_ir/`), and sparse source overlays under `candidate/toolchain/` (`pypto_python`, `pypto_cpp`, `pto_isa`, `simpler`) backed by clean read-only sources at `../../pto_stack_src/` (`$PTOBENCH_STACK_SRC_ROOT`).
Read `.benchmark_context/TOOLCHAIN_GUIDE.md` early to match observed bottlenecks to the right stack layer, and iterate on CPU at 0 hardware-action budget via `ptobench-toolchain` (`compile`, `lock-ir`, `checkout`, `diff`, `build`, `status`) before spending `ptobench evaluate .`.
The `ptobench` CLI is on PATH (`ptobench evaluate .`, `ptobench profile .`, `ptobench fork .`).
An automatic pre-evaluate compile/build gate blocks broken candidates at 0 hardware budget, appends `[PTOmni Scoreboard]` after `evaluate` and `[PTOmni Profile Digest]` after `profile`, and provides the `restore_champion` tool to restore your fastest verified `candidate/` snapshot.

{instructions.strip()}

Read-only PyPTO & Simpler Wiki reference: `{wiki_index}`. Search or read it as needed.
Hardware-action budget: {budget} accepted `ptobench evaluate` or `ptobench profile` actions, shared across all workspaces in this Session. A failed or interrupted accepted action still consumes one; Fork does not.
Stop when `remaining_hardware_actions` reaches 0 or when you are finished. No special final message is required.
"""
