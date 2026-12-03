> **Local reading edition:** 910B4 / CANN 9.0.0 / pinned PyPTO 747e1e4b / PTOAS 0.60. See [environment and applicability](../environment-baseline/BASELINE.md).

# PyPTO-Lib

PyPTO-Lib holds PyPTO kernels and end-to-end LLM
models for Ascend NPUs, with the harness that compiles, runs, and validates
them.

Use this documentation to move from a first simulator run to validated model
kernels and systematic precision or performance tuning.

## Choose a path

### Run a kernel

Start with [installation and environment setup](01_pypto_lib--get-started--installation.md),
then [run your first kernel](01_pypto_lib--get-started--first-kernel.md).

### Write a kernel

Use the [PyPTO Coding](01_pypto_lib--pypto-coding--index.md) chapter for the canonical kernel
style and hand-written CCE extern-kernel conventions.

### Examples

Use the [example catalog](01_pypto_lib--examples--index.md) for focused, self-contained
kernels organized by learning level.

### Models

Use the [model pages](../pypto-lib-debug-tuning-and-models/01_pypto_lib--models--index.md) for end-to-end and component-level model
implementations.

### Run and Validate

Read the
[compile and runtime workflow](01_pypto_lib--run-and-validate--compile-runtime-workflow.md)
and the
[Golden Harness overview](01_pypto_lib--run-and-validate--golden-harness.md) to understand
how a script compiles, executes, and checks its result.

### Diagnose and optimize

Begin with the [debugging playbook](../pypto-lib-debug-tuning-and-models/01_pypto_lib--debug-and-tune--debugging.md), then choose
the [precision](../pypto-lib-debug-tuning-and-models/01_pypto_lib--debug-and-tune--precision-tuning.md) or
[performance](../pypto-lib-debug-tuning-and-models/01_pypto_lib--debug-and-tune--performance-tuning.md) workflow for the problem
at hand.
[DeepSeek V4 decode optimization](../pypto-lib-debug-tuning-and-models/01_pypto_lib--models--deepseek_v4_flash_mtp--decode_optimization.md)
follows one model's decode path end to end and records which levers paid.
[Qwen3-14B optimization](../pypto-lib-debug-tuning-and-models/01_pypto_lib--models--qwen3_14b--optimization.md) records how a
single-card dense model's kernels were tuned, in the order the work happened.

## Ecosystem

- PyPTO documentation covers the programming
  model, language semantics, and compiler.
- simpler documentation covers the runtime.
- PyPTO-Lib on GitHub contains
  the source code and issue tracker.
