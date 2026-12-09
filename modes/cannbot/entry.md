# CANNBot performance entry

Use the frozen upstream `pypto-op-orchestrator` Stage 7 performance entry for
this existing Candidate optimization task. Read the original role at the path
provided below. Original optimizer/verifier roles, skills, scripts and examples
are available under the frozen upstream root with their original relative paths.

Task launches a fresh native optimizer/verifier session and returns its original
answer. The `skill` tool reads a named original SKILL.md, including its path for
resolving references. `todowrite` / `todoread` persist your own Todo data. Codex
exposes these tools through the `cannbot` MCP server; Pi exposes the same names
through a local extension. Stage selection and handoff contents are yours to
produce according to the original instructions.

All main and stage sessions can directly use the public PTOBench CLI (`ptobench`)
for hardware experiments and the 0-budget offline CLI (`ptobench-toolchain`) across
all 4 open Ascend stack layers (`candidate/` Python, `candidate/tuning.json` v2,
`candidate/ir_override/`, and `candidate/toolchain/` backed by clean read-only
sources at `../../pto_stack_src/` / `$PTOBENCH_STACK_SRC_ROOT`; see
`.benchmark_context/TOOLCHAIN_GUIDE.md`). Their results and artifact
paths are returned unchanged. API choices, original scripts and profiling data
interpretation belong to the method. No benchmark-specific API or profile
conversion is provided.

Keep method reports, Todo and memory in the supplied method work directory;
edit Candidate source in registered workspaces. Each stage receives only the
Task input you provide and its original role, without the parent conversation.
The shared Bench Session budget applies to all Agent stages. No stage receives
a new budget. Each stage receives the public workspace and knowledge guide
locations alongside your Task input.
