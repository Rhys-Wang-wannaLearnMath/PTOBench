> **Local reading edition:** 910B4 / CANN 9.0.0 / pinned PyPTO 747e1e4b / PTOAS 0.60. See [environment and applicability](../environment-baseline/BASELINE.md).

# User Manual

How to write, compile, run, and debug PyPTO programs.

## Reading paths

Pick the path that matches what you are trying to do. All four assume
[Installation](02_pypto--en--user--01-installation.md) is done.

### I want to write my first kernel

[Quickstart](02_pypto--en--user--02-quickstart.md) → [Programming Model](02_pypto--en--user--03-programming-model.md) →
[Language Guide](02_pypto--en--user--language--index.md)

Start by getting something to compile, then learn what it was doing, then fill in the
rest of the surface. Keep the [operator catalog](../pypto-user-operations-execution-and-performance/02_pypto--en--user--ops--01-catalog.md) open alongside — you
will be looking up operators constantly at first.

### I have a kernel and the numbers are wrong

[Torch Codegen Debug Guide](../pypto-user-operations-execution-and-performance/02_pypto--en--user--tools--01-torch-codegen.md) →
[Programming Model § execution model](02_pypto--en--user--03-programming-model.md#the-execution-model)

Lower the IR to a PyTorch script and compare tensor by tensor. If the result changes
between runs rather than being consistently wrong, the problem is ordering, not
arithmetic — read the execution-model section, because statement order does not
constrain execution order.

### I have a kernel and it is slow

[Programming Model § memory hierarchy](02_pypto--en--user--03-programming-model.md#memory-hierarchy) →
[Diagnostics](../pypto-compiler-passes/02_pypto--en--dev--passes--92-diagnostics.md) →
[Runtime DFX](../pypto-compiler-language-ir-and-codegen/02_pypto--en--dev--03-runtime-dfx.md)

Check `report/perf_hints.log` from your compile output before measuring anything — the
compiler may already have told you. [Performance](../pypto-user-operations-execution-and-performance/02_pypto--en--user--performance--index.md) is the dedicated
chapter.

### I want to run across multiple devices

[Distributed Programming](../pypto-distributed-programming/02_pypto--en--user--distributed--index.md)

Get a single-device kernel running first — distributed programs compose the same
`pl.*` kernels behind `pld.*` collectives and a HOST orchestrator. Once it runs
correctly, the distributed chapter covers ring vs. mesh trade-offs and
cross-rank overlap.

## Contents

| Page | What it covers |
| ---- | -------------- |
| [Installation](02_pypto--en--user--01-installation.md) | Prerequisites, install from source, build options, verification, a tour of `examples/` |
| [Quickstart](02_pypto--en--user--02-quickstart.md) | Tensor-level kernels with `@pl.jit` — no manual data movement — plus loops, splitting work across functions, compiling and reading the IR |
| [Programming Model](02_pypto--en--user--03-programming-model.md) | Tensor / Tile / Block levels, control vs. execution plane, the pass pipeline, memory hierarchy, execution model |
| [Language Guide](02_pypto--en--user--language--index.md) | The full language, one topic per page: types, functions, control flow, memory, scopes and tasks, directives |
| [Operations](../pypto-user-operations-execution-and-performance/02_pypto--en--user--ops--index.md) | Choosing between the `pl.*`, `pl.tensor.*`, and `pl.tile.*` namespaces, plus the operator catalog |
| [Compiling a Program](../pypto-user-operations-execution-and-performance/02_pypto--en--user--execution--00-compile.md) | `ir.compile()` and `JITFunction.compile()`, and inspecting the result |
| [Running on Device](../pypto-user-operations-execution-and-performance/02_pypto--en--user--execution--01-run.md) | Resident device tensors, explicit dispatch, and the `RunConfig` fields that affect dispatch |
| [Torch Codegen Debug Guide](../pypto-user-operations-execution-and-performance/02_pypto--en--user--tools--01-torch-codegen.md) | Generating a PyTorch reference implementation from the IR to isolate accuracy problems |
| [Distributed Programming](../pypto-distributed-programming/02_pypto--en--user--distributed--index.md) | Symmetric-memory model, collectives, primitives, execution, and debugging for cross-rank programs |

## What PyPTO gives you

| Capability | Where it is documented |
| ---------- | ---------------------- |
| Kernel authoring with `@pl.jit` (and the `@pl.function` / `@pl.program` form it specializes into) | [Quickstart](02_pypto--en--user--02-quickstart.md), [Functions and Programs](02_pypto--en--user--language--01-functions.md) |
| Explicit on-chip memory placement (Vec / Mat / L0A / L0B / L0C) | [Programming Model](02_pypto--en--user--03-programming-model.md#memory-hierarchy) |
| Control flow: loops, carried values, conditionals, while | [Control Flow](02_pypto--en--user--language--02-control-flow.md) |
| Multi-function programs and cross-function calls | [Quickstart](02_pypto--en--user--02-quickstart.md) |
| The full `@pl.jit` family (`.incore`, `.inline`, `.opaque`, `.host`) | [Quickstart](02_pypto--en--user--02-quickstart.md), [Functions and Programs](02_pypto--en--user--language--01-functions.md) |
| Hand-written C++ kernel integration | [External Kernels](../pypto-compiler-language-ir-and-codegen/02_pypto--en--dev--language--04-external-kernels.md) |
| Device-resident tensors, explicit dispatch | [Running on Device](../pypto-user-operations-execution-and-performance/02_pypto--en--user--execution--01-run.md) |
| Distributed (multi-card) programs and collectives | [Distributed Programming](../pypto-distributed-programming/02_pypto--en--user--distributed--index.md) |
| Accuracy debugging against a PyTorch reference | [Torch Codegen Debug Guide](../pypto-user-operations-execution-and-performance/02_pypto--en--user--tools--01-torch-codegen.md) |
| Compile-time diagnostics and performance hints | [Diagnostics](../pypto-compiler-passes/02_pypto--en--dev--passes--92-diagnostics.md) |
| Runtime DFX: swimlane, PMU, dependency graph, scope stats | [Runtime DFX](../pypto-compiler-language-ir-and-codegen/02_pypto--en--dev--03-runtime-dfx.md) |
| On-chip memory map visualization | [Memory Map](../pypto-compiler-language-ir-and-codegen/02_pypto--en--dev--07-memory-map.md) |

## What is not here yet

This manual is being expanded into a full chaptered structure — tutorials,
performance optimization, and accuracy debugging each get their own chapter.
Until those land, the
corresponding material lives in the [developer documentation](../pypto-compiler-language-ir-and-codegen/02_pypto--en--dev--index.md):

| Topic | Current location |
| ----- | ---------------- |
| Mixed kernels (AIC + AIV in one function) | [LowerAutoVectorSplit](../pypto-compiler-passes/02_pypto--en--dev--passes--23-lower_auto_vector_split.md), [ExpandMixedKernel](../pypto-compiler-passes/02_pypto--en--dev--passes--24-expand_mixed_kernel.md), [TPUSH/TPOP](../pypto-compiler-language-ir-and-codegen/02_pypto--en--reference--pto-isa--01-tpush_tpop.md) |
| Performance hints and diagnostics | [Diagnostics](../pypto-compiler-passes/02_pypto--en--dev--passes--92-diagnostics.md), [Compile Profiling](../pypto-compiler-language-ir-and-codegen/02_pypto--en--dev--01-compile-profiling.md) |
| Runtime DFX flags, ring sizing, memory map | [Runtime DFX](../pypto-compiler-language-ir-and-codegen/02_pypto--en--dev--03-runtime-dfx.md), [Per-Task Ring Sizing](../pypto-compiler-language-ir-and-codegen/02_pypto--en--dev--05-runtime-ring-sizing.md), [Memory Map](../pypto-compiler-language-ir-and-codegen/02_pypto--en--dev--07-memory-map.md) |
| External C++ kernels | [Integrating Hand-Written C++ Kernels](../pypto-compiler-language-ir-and-codegen/02_pypto--en--dev--language--04-external-kernels.md) |

## See Also

- [Developer documentation](../pypto-compiler-language-ir-and-codegen/02_pypto--en--dev--index.md) — how the compiler lowers what you write.
- [PTO ISA reference](../pypto-compiler-language-ir-and-codegen/02_pypto--en--reference--index.md) — the instruction semantics behind the generated code.
- Runtime documentation — the scheduler that executes compiled programs.
