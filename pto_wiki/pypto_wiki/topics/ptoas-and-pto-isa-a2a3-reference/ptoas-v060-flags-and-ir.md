# PTOAS v0.60 Flags & IR Reference (Local Ascend 910B4 / `a2a3`)

Verified directly against installed `ptoas` v0.60 (`/data1/home/ziruiwang/ptoas-v0.60/bin/ptoas --help`), PyPTO backend defaults (`pypto/backend/pto_backend.py`), and `evaluator/tuning.py` Schema v2 validation rules.

## 1. PyPTO Default Invocation

By default on local `a2a3` (Ascend 910B4), PyPTO invokes `ptoas` with `--enable-insert-sync` (and `--pto-level=level2`). Any extra flags specified in `candidate/tuning.json` under `"ptoas_flags": [...]` are appended via `tuning.resolve_ptoas_flags(...)`:

- If you pass an alternative synchronization flag (`--enable-graph-sync-solver`, `--enable-inject-barrier-all-sync`, `--no-enable-insert-sync`), PTOBench **automatically strips** the default `--enable-insert-sync` to avoid mutually exclusive flag errors.
- Always run `ptobench-toolchain compile .` (0 hardware budget) to verify flag acceptance and inspect generated `.pto` / `.cpp` output before spending `ptobench evaluate .`.

## 2. Flags Applicable to Local Ascend 910B4 (`a2` / `a3`)

### Synchronization Insertion
| Flag | Effect |
| :--- | :--- |
| `--enable-insert-sync` | Default automatic intra-core synchronization insertion pass. |
| `--enable-graph-sync-solver` | Experimental graph-based intra-core sync solver (mutually exclusive with `--enable-insert-sync` and `--enable-inject-barrier-all-sync`); worth testing when profiling shows excessive `PIPE_*` barrier stalls. |
| `--enable-inject-barrier-all-sync` | Conservative `pto.barrier PIPE_ALL` before memory-effecting pipe ops (diagnostic/correctness fallback, typically slower). |

### Local Memory Planning & Layout
| Flag | Effect |
| :--- | :--- |
| `--plan-memory-impl=modern` / `legacy` | Selects local UB/L1 memory planner implementation (`modern` defaults to ordering larger buffers first). |
| `--plan-memory-order-by-size` | Plans larger local buffers first inside one AddressSpace before `SPEC_LEVEL_0` reuse. |
| `--disable-infer-layout` | Disables static-only PTO layout inference pass. |
| `--disable-i2p-p2i-opt` | Disables `inttoptr`/`ptrtoint` roundtrip optimization. |

### Vector / Codegen / Backend Selection
| Flag | Effect |
| :--- | :--- |
| `--enable-vexpdif-fusion` | Fuses `vsub + vexp` into `vexpdif` (relevant to softmax / attention kernels). |
| `--vmi-prefer-lane-stride-narrowing` | Prefers continuous-to-lane-stride layouts for 2x/4x VMI narrowing. |
| `--pto-backend=emitc` / `vpto` | Selects EmitC C++ output (default `emitc`) or VPTO backend (`vpto`). |
| `--pto-level=level1` / `level2` / `level3` | Selects PTOAS pass pipeline level (default `level2`). |
| `--vpto-scheduler=on` / `off` / `analyze` | Controls VPTO backend scheduler (applies when `--pto-backend=vpto`). |
| `--vpto-lowering-strategy=post-update` / `no-post-update` | Controls VPTO vector lowering strategy (`--pto-backend=vpto`). |
| `--enable-vpto-soft-postupdate` | Enables VPTO soft post-update optimization (`--pto-backend=vpto`). |
| `--bisheng-vf-auto-sync=off` / `fused` / `global` | Controls Bisheng VF auto-sync for VPTO device compilation. |
| `--enable-bisheng-vec-misched` | Enables Bisheng default vector MI scheduler in VPTO device compilation. |
| `--simt-fastmath` | Enables Bisheng SIMT FP contraction / fast math in VPTO compilation (verify numerical tolerance carefully). |

## 3. A5-Only Flags (Do NOT Use on Local 910B4 / `a2a3`)

The local machine is **Ascend 910B4 (`a2`/`a3` family)**, not `a5`. Avoid these `a5`-scoped flags:
- `--enable-bufid_sync` (A5 buffer-id sync pass)
- `--enable-op-fusion`, `--enable-shape-inference` (A5 tile fusion pipeline)
- `--enable-unroll-after-loop-fusion`, `--enable-vfsim-costmodel-optimization` (require `--pto-arch=a5` + `--enable-op-fusion`)

## 4. Forbidden Flags (Rejected by `tuning.json` Validation)

PTOBench rejects file I/O, path-injection, and IR-dump flags inside `ptoas_flags` / `ccec_*_flags`:
- `-o`, `-I`, `-L`, `-l`, `-Wl,`, `-fplugin`, `--sysroot`, `--pto-seam-ir-file`, `--dot-*`, `--mlir-print-ir*`, `--crash-diagnostics-dir`.

To inspect or hand-edit `.pto` MLIR and generated `.cpp` kernels safely:
1. Run `ptobench-toolchain compile .` (0 budget) or inspect `.benchmark_outputs/latest_ir/` after any `evaluate`.
2. Run `ptobench-toolchain lock-ir .` to copy readable IR into `candidate/ir_override/artifact/` and enable `ir_override` in `candidate/tuning.json`.
3. Edit `.pto` (automatically re-runs `ptoas` into `kernels/*.cpp`) or edit `kernels/{aic,aiv}/*.cpp` / `orchestration/*.cpp` directly. Remember that while `ir_override.enabled` is `true`, edits to `candidate/*.py` are ignored until `"enabled": false`.
