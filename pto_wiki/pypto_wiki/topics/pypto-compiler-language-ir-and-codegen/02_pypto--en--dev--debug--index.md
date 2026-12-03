> **Local reading edition:** 910B4 / CANN 9.0.0 / pinned PyPTO 747e1e4b / PTOAS 0.60. See [environment and applicability](../environment-baseline/BASELINE.md).

# Debug

Tools for narrowing down where a compiled program stops matching its reference.

| Page | What it covers |
| ---- | -------------- |
| [Torch Code Generation](02_pypto--en--dev--debug--00-torch_codegen.md) | Lowering PyPTO IR into an executable Python/PyTorch script for numerical validation |

## See Also

- [Torch Codegen Debug Guide](../pypto-user-operations-execution-and-performance/02_pypto--en--user--tools--01-torch-codegen.md) — the same tool from a user's perspective.
- [Error Handling](02_pypto--en--dev--02-error-handling.md) — exception types and IR source locations in failures.
- [Logging](02_pypto--en--dev--03-logging.md) — the two logging subsystems and how to raise their verbosity.
- [Runtime DFX Flags](02_pypto--en--dev--03-runtime-dfx.md) — runtime-side diagnostics, including selective tensor dumps.
- [IR Verifier](../pypto-compiler-passes/02_pypto--en--dev--passes--99-verifier.md) — catching illegal IR between passes.
