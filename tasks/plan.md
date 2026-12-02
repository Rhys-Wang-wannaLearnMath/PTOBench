# Implementation Plan: PTOBench `opt` — Full-Stack Unleashed (一题一全栈特化版)

## Overview

Upgrade the `opt` branch of `PTOBench` into a **Per-Case Full-Stack Customization ("Full-Stack Unleashed")** benchmark for Ascend 910B4 NPUs. While keeping all 311 formal Cases (single-card L2 and multi-card distributed L3) 100% runnable, host `.venv-official` (`environments/LOCK.json`) untouched, Bubblewrap sandboxes leak-free, and referee timing/validation unforgeable, this upgrade opens four full-stack optimization tiers per Case:
1. **Unshackled 4-Layer Magic Switches (`candidate/tuning.json` v2)**: PyPTO compiler/pass options, `PTOAS v0.60` CLI flags, CANN `ccec` / `-mllvm` AICore flags, and `simpler` runtime scheduling/ring parameters.
2. **Intermediate IR Persistence & Hand-Edit Override (`candidate/ir_override/`)**: Automatic `.benchmark_outputs/latest_ir/` mirroring plus SHA-256-stamped `.pto`, `.cce/.cpp` kernel, and orchestration `.cpp`/`host_orch.py` lock-and-override directly into `.elf`/`.so` via `golden.runner.run(..., runtime_dir=...)`.
3. **Per-Case Lazy Toolchain & Runtime Source Overlays (`candidate/toolchain/` + `ptobench-toolchain` CLI)**: Zero-overhead-when-untouched sparse overlays and second-level incremental rebuilds for `pypto` Python compiler/passes (`0.0s`), `pto-isa` C++ headers (`2.1s`), `simpler` C++ runtime (`0.21s–2.21s` incremental, `15.0s` cold), and `pypto_core` C++ nanobind extension (`21.8s` delta object compile + stripped link).
4. **External Trusted Hardware Referee (`libptobench_referee.so` + Host Socket Harness)**: Moves warmup, measured launches, CANN RTS hardware event timing (`rtEventRecord`/`rtEventElapsedTime` + cross-rank `CLOCK_MONOTONIC_RAW` sync floor), launch-count auditing, and output canary poisoning + post-benchmark Host Unix Socket re-validation outside the untrusted Candidate/Runtime trust boundary, paired with isolated `/data2/ziruiwang/ptobench/sealed_assets_opt` baseline storage and a 4-case `E1_basic__deepseek-flash` acceptance study.

---

## 1. Empirical Evidence & Feasibility Probes (Read-Only `/tmp` & 910B4 Silicon Measurements)

All architectural choices below are grounded in direct source audits and read-only `/tmp` benchmarks executed with `/data1/home/ziruiwang/pypto-lib/.venv-official/bin/python` on this 8× Ascend `910B4` (32 GiB HBM, driver `25.5.0`, CANN `9.0.0`, HCCS all-to-all mesh) host:

### 1.1 Codebase Choke-Point Audit
- **Universal Evaluator Entry**: Audited all `322` `sealed_assets/*/*/evaluate.py` files (`311` formal + `11` `profile_validation`). **100% (`322/322`)** delegate to `evaluator/workflow.py` (`prepare_ref` / `evaluate_candidate`) and `/data1/home/ziruiwang/pypto-lib/golden/runner.py:run()`. Zero Case-local `evaluate.py` files need edits.
- **Host Environment Lock (`evaluator/environment_lock.py` + `environments/LOCK.json`)**: Verifies SHA-256 of `.venv-official` packages (`pypto`, `simpler`, `torch`, `PyYAML`), `/data1/home/ziruiwang/pypto-official-747e1e4b` git diff, `simpler_setup/_assets/build/lib`, and `/data1/home/ziruiwang/ptoas-v0.60/bin/ptoas` on the **host** before spawning workers. Keeping host installations read-only and applying per-Case overlays inside the isolated Worker preserves `LOCK.json` compliance 100%.
- **`PTOAS v0.60` Binary Audit**: `/data1/home/ziruiwang/ptoas-v0.60` is a prebuilt wheel venv (`ptoas._core.cpython-310-aarch64-linux-gnu.so`); **no `v0.60` source code exists on disk** (only stale `/data1/home/ziruiwang/PTOAS-src-v0.54`). Downgrading to `v0.54` would break `v0.60` IR contracts (`--pto-level=level2/level3`, `--enable-graph-sync-solver`, A2/A3 sync passes). Therefore, `ptoas v0.60` is opened via **full CLI flag passthrough + `.pto` (upstream) and `.cpp` (downstream) IR hand-edit overrides**.
- **Existing IR Replay Primitives**:
  - `pypto/backend/pto_backend.py:_compile_pto_module` emits `<build_dir>/ptoas/<unit>.pto`, `<build_dir>/ptoas/<unit>.cpp`, `<build_dir>/kernels/{aic,aiv}/<func>.cpp` (bracketed by `PTOAS_BODY_BEGIN` / `PTOAS_BODY_END`), `<build_dir>/orchestration/*`, and `compiled_meta.json` / `distributed_meta.json` (plus `next_levels/<chip>/...` for L3).
  - `golden/runner.py:1695` (`runtime_dir=...`) + `pypto/runtime/debug/pto_rebuild.py` + `pypto/runtime/debug/replay.py:invalidate_binary_cache` already reload persisted L2 and L3 build trees! Two gaps were identified in `pto_rebuild.py`: (1) `_ptoas_flags` (line 71) hardcodes `["--enable-insert-sync", f"--pto-level={level}"]` and drops custom `ptoas_flags`; (2) `_rebuild_one_dir` (line 164) relies on filesystem `st_mtime`, which breaks when `workspace.copy_candidate_tree` copies `candidate/` into `staging/action_*` or `snapshots/`. Both are fixed cleanly in our overlay hooks using SHA-256 content stamps.

### 1.2 Measured Build & Incremental Rebuild Timings (`/tmp` Benchmarks)

| Stack Layer | Source Location & Size | Untouched Cost | Cold Build | 1-File Incremental Rebuild | Artifact Size |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`candidate/*.py` + `tuning.json`** | `candidate/` (`< 50 KiB`) | `0.00s` | `0.38s` (`jit.compile` inc. `ptoas`) | `0.38s` | `~120 KiB` IR |
| **Single `.pto` -> `.cpp` (`ptoas v0.60`)** | `ptoas/<unit>.pto` | `0.00s` | `0.23s` | **`0.23s`** | `~15 KiB` `.cpp` |
| **Single Kernel `.cpp` -> `.elf` (`ccec` + `ld.lld`)** | `kernels/{aic,aiv}/*.cpp` + `pto-isa` headers | `0.00s` | `2.10s` | **`2.10s`** | `75 KiB` `.elf` |
| **Single Orch `.cpp` -> `.so` (`aarch64-g++`)** | `orchestration/*.cpp` | `0.00s` | `2.78s` | **`2.78s`** | `588 KiB` `.so` |
| **`pypto` Python Compiler & Passes** | `pypto-official-747e1e4b/python/pypto` (`4.3 MiB`) | **`0.00s`** | `0.00s` (`PYTHONPATH` overlay) | **`0.00s`** | `0 B` |
| **`pto-isa` C++ Template Headers** | `simpler_setup/_assets/build/pto-isa/{include,pkg_inc}` | **`0.00s`** | `0.00s` (header overlay) | **`2.10s` / kernel** | `0 B` |
| **`simpler` C++ Runtime (`host` / `aicpu` / `aicore`)** | `simpler_setup/_assets/{src,cmake}` (`~4 MiB` src) | **`0.00s`** | **`15.02s`** (parallel CMake) | **`0.21s` (host) / `2.21s` (aicpu)** (`0.21s` noop) | `24.8 MiB` libs (`114.7 MiB` cache) |
| **`pypto_core` C++ Extension (Full Build — Rejected)** | `pypto-official-747e1e4b/{src,include,build}` (`1.8 GiB` build) | `0.00s` | `250.06s` (`.ninja_log`) | `~35s` (`-g2` 410 MiB link) | `410 MiB` `.so` |
| **`pypto_core` C++ Extension (Delta `.o` + Stripped Link — Adopted)** | Sparse overlay + RO `pypto-official-747e1e4b/build/*.o` | **`0.00s`** | `21.84s` (1-file delta) | **`16.69s` compile + `5.11s` link = `21.84s`** | **`12.82 MiB` `.so`** |

### 1.3 Measured Hardware Stream Timing & Multi-Card Calibration (910B4 Silicon Probes)
- **CANN Runtime Boundary (`device_runner.cpp:581-705`, `load_aicpu_op.cpp:410`)**: Every hardware execution dispatches through closed-source CANN `libruntime.so`:
  - AICore worker launch: `rtKernelLaunchWithHandleV2(hdl, tilingKey, blockDim, argsInfo, smDesc, stm, cfgInfo)` (7 args)
  - AICPU scheduler launch: `rtsLaunchCpuKernel(funcHandle, blockDim, stm, cfg, cpuArgs)` (5 args — verified in `load_aicpu_op.cpp:410`)
  - Completion barrier: `sync_stream_pair(aicpu_stream, aicore_stream)` -> `aclrtSynchronizeStreamWithTimeout` / `rtStreamSynchronizeWithTimeout`
- **Live Silicon Probe Results (`LD_PRELOAD=libptobench_referee.so`)**:
  - **Single-Card L2 (`deepseek_v4.moe_combine_pro`, Ref `[STRACE]` = `938.59 us`)**:
    - Pre-staged `DeviceTensor` (`input_upload` outside loop): `aicore=1, aicpu=1` per round; `rtEventElapsedTime` median = **`976.54 us`** (`[967.76, 983.36, 986.56, 966.34, 976.54]`); `launch_to_sync_us` median = **`994.82 us`**; full Python `host_call_us` = `1658.60 us` (vs `3967.01 us` when host `torch.Tensor` H2D is un-staged).
  - **Multi-Card TP2 L3 (`deepseek_v4.lm_head_tp2_pro`, Ref `[STRACE]` = `2475.87 us`, 1.85 GiB weights across 2 forked `ChipWorker` ranks)**:
    - Un-staged `FORK_SHM` host tensors suffered **~64 ms of cross-rank PCIe H2D contention skew** (`67,015 us` spinning in `pld.system.wait(gather_done)` while waiting for the peer card's PCIe H2D!).
    - Pre-staged `StackedDeviceTensor` (`dw.alloc_stacked_tensor` outside timing loop): `aicore=2, aicpu=2` per round across both forked children; `max_rtEvent_aicore_us` median = **`2848.48 us`** (`[2945.78, 2847.32, 2848.48, 2907.44, 2823.20]`, CV `< 1.6%`); `launch_to_sync_us` median = **`2912.44 us`**, while `host_call_us` (`11,517 us`) included `~8.6 ms` of `reset_persistent_windows` host-to-window zeroing **outside** `launch_run` — proving that `libptobench_referee.so` cleanly isolates on-device execution + HCCS inter-chip communication from host setup/window-reset/PCIe copies!

---

## 2. Architecture Diagrams & Security Boundaries

### 2.1 High-SNR Agent Workspace Layout (`worker_000/`)

```text
<session_root>/workspaces/worker_000/                  # Agent initial cwd (writable)
├── candidate/                                         # Frozen & snapshotted on evaluate/profile/fork/finish
│   ├── candidate.py                                   # Standard PyPTO @pl.jit / @pl.program operator entry (100% compatible)
│   ├── tuning.json                                    # Unified 4-layer config (PyPTO, ptoas_flags, ccec_flags, simpler, ir_override)
│   ├── ir_override/                                   # [Optional, created on-demand via `ptobench-toolchain lock-ir`]
│   │   ├── ir_manifest.json                           # SHA-256 stamps distinguishing .pto edits vs direct .cce/.cpp edits
│   │   └── artifact/ (or files/)                      # Editable .pto, kernels/{aic,aiv}/*.cpp, orchestration/*, next_levels/*
│   └── toolchain/                                     # [Optional, sparse Copy-on-Write files only — 0 files by default!]
│       ├── pypto_python/                              # Sparse overlay onto /ptobench/toolchain_src/pypto_python (0s build)
│       ├── pypto_cpp/                                 # Sparse overlay onto /ptobench/toolchain_src/pypto_cpp (~22s delta build)
│       ├── pto_isa/                                   # Sparse overlay onto /ptobench/toolchain_src/pto_isa (~2.1s kernel build)
│       └── simpler/                                   # Sparse overlay onto /ptobench/toolchain_src/simpler (0.2-2.2s incr build)
├── .toolchain_build/                                  # Excluded by CANDIDATE_EXCLUDES (never bloats snapshots!)
│   ├── simpler/{cache,lib}/                           # Incremental CMake cache + custom libhost_runtime.so / libaicpu_kernel.so
│   ├── pypto_core/                                    # Delta .o + custom stripped pypto_core.cpython-310-*.so (12.8 MiB)
│   └── ir_preview/                                    # Local 0-budget CPU compile output (`ptobench-toolchain compile .`)
├── .benchmark_context/                                # Read-only Case & Full-Stack Guide
│   ├── README.md                                      # Concise contract + commands + pointer to TOOLCHAIN_GUIDE.md
│   ├── TOOLCHAIN_GUIDE.md                             # High-SNR cheat sheet: flags, IR override, sparse checkout, local compile
│   ├── case.json / config.py / comparator.json        # Fixed public Case ABI & comparator tolerances
│   ├── reference.json / environment.json              # Certified `opt` baseline latency & 910B4 hardware specs
│   └── tuning_capabilities.json                       # Schema v3 full-stack option catalog & safety bounds
└── .benchmark_outputs/                                # Read-only feedback refreshed after each CLI hardware action
    ├── latest_ir/                                     # Direct mirror of latest compiled ptoas/*.pto, kernels/*/*.cpp, report/
    ├── clean/latest_result.json                       # Trusted referee latency samples, launch counts, speedup
    └── combined/                                      # Swimlane, PMU, compiler reports (from `ptobench profile .`)

/ptobench/toolchain_src/                               # Read-only clean upstream sources mounted in sandbox (NO tests/examples/.git)
├── pypto_python/                                      # Clean pypto Python compiler/passes/backend/runtime
├── pypto_cpp/ + pypto_build/                          # Clean include/ + src/ + python/bindings/ + RO prebuilt .o & compile_commands.json
├── pto_isa/                                           # Clean include/ + pkg_inc/ C++ template headers
└── simpler/                                           # Clean _assets/{src,cmake,pto_isa.pin} + simpler_setup + simpler Python
```

### 2.2 Full-Stack Compilation & Interception/Override Pipeline

```mermaid
flowchart TD
    subgraph Config["1. Unified Per-Case Config (candidate/tuning.json v2)"]
        T_PY["pypto: memory_planner, l0c_db, runtime, pass_options, disabled_passes"]
        T_PA["ptoas_flags: --enable-graph-sync-solver, --plan-memory-impl, --enable-vexpdif-fusion, ..."]
        T_CC["ccec_flags / ccec_aic_flags / ccec_aiv_flags / orch_cxx_flags: -O3, -mllvm -cce-aicore-*, -D*"]
        T_RT["simpler: ring_task_window, ring_heap, ring_dep_pool, aicpu_thread_num, runtime_env"]
    end

    subgraph Overlay["2. Lazy Per-Case Toolchain Loader (evaluator/fullstack_hooks.py)"]
        O_PY["candidate/toolchain/pypto_python + pypto_core.so -> sys.path[0]"]
        O_ISA["candidate/toolchain/pto_isa -> merged pto_isa_root"]
        O_SMP["candidate/toolchain/simpler -> RuntimeBuilder (_LIB_DIR/.toolchain_build)"]
    end

    CAND["candidate/candidate.py (@pl.jit / @pl.program)"] --> MODE{"candidate/ir_override/\nenabled?"}
    T_PY --> CAND
    O_PY --> CAND

    MODE -- "No (Normal or Surgical Patch)" --> PYPTO["PyPTO PassManager + PTO Codegen\n(emits ptoas/*.pto, orchestration/*)"]
    PYPTO --> PATCH_PTO{"Surgical .pto patch in\nir_override/files/ptoas/?"}
    PATCH_PTO -- "Yes" --> SPLICE_PTO["Replace .pto before ptoas"]
    PATCH_PTO -- "No" --> PTOAS["PTOAS v0.60 CLI\n(base flags + tuning.ptoas_flags)"]
    SPLICE_PTO --> PTOAS

    MODE -- "Yes (Locked Artifact Dir)" --> STAMP{"ir_manifest.json SHA-256:\nWas ptoas/<u >.pto edited?"}
    STAMP -- "Yes (.pto edited)" --> PTOAS_REBUILD["pto_rebuild with tuning.ptoas_flags\nsplices body into kernels/{aic,aiv}/*.cpp"]
    STAMP -- "No (.cpp hand-edited)" --> SKIP_PTOAS["Bypass PyPTO & PTOAS!\nKeep hand-edited kernels/*.cpp & orch/*"]

    PTOAS --> PATCH_CPP{"Surgical .cpp patch in\nir_override/files/kernels/?"}
    PATCH_CPP -- "Yes" --> OVERWRITE_CPP["Overwrite kernels/{aic,aiv}/*.cpp"]
    PATCH_CPP -- "No" --> CCEC
    OVERWRITE_CPP --> CCEC
    PTOAS_REBUILD --> CCEC
    SKIP_PTOAS --> CCEC

    T_PA --> PTOAS
    T_PA --> PTOAS_REBUILD
    O_ISA --> CCEC
    T_CC --> CCEC["KernelCompiler: CANN ccec + ld.lld (.elf)\n& aarch64-g++ / host g++ (orch .so)"]
    O_SMP --> EXEC["Simpler Runtime Execution (L2 ChipWorker / L3 DistributedWorker)"]
    T_RT --> EXEC
    CCEC --> MIRROR["Mirror readable IR (.pto, .cpp, report/) -> .benchmark_outputs/latest_ir/"]
    CCEC --> EXEC
```

### 2.3 Trusted Host vs. Untrusted Sandboxed Worker Security Boundary

```mermaid
sequenceDiagram
    participant Host as Trusted Host (candidate_execution.py + referee_host.py)
    participant RefSO as RO Preloaded C++ Referee (/ptobench/trusted/libptobench_referee.so)
    participant Harness as RO Worker Startup (/ptobench/python_startup/trusted_bench.py)
    participant Cand as Untrusted Candidate + Custom PyPTO/Simpler (bwrap Worker + L3 Ranks)
    participant NPU as Ascend 910B4 Driver / CANN libruntime.so

    Note over Host: 1. Verify Host LOCK.json & compile/hash libptobench_referee.so<br/>2. Open /ptobench/validation.sock & /ptobench/referee.sock (SOCK_SEQPACKET)<br/>3. Build/reuse SHA-256 cached toolchain overlay in isolated_worker/<br/>4. Pick CSPRNG secret audit round r_audit in [0, rounds-1]
    Host->>RefSO: Spawn bwrap Worker (candidate RO, NO sealed out/*.pt, LD_PRELOAD=libptobench_referee.so)
    RefSO->>Host: .init_array connects to /ptobench/referee.sock (dup to high fd), verifies CANN libruntime.so map, sends HELLO
    Harness->>Cand: Install toolchain overlays + compile Candidate (or reload ir_override/)

    rect rgb(235, 248, 240)
    Note over Host,NPU: Pass 1: Dedicated Correctness Dispatch (Fast-Fail Gate)
    Harness->>Cand: Run single correctness dispatch
    Cand->>NPU: rtKernelLaunchWithHandleV2 + rtsLaunchCpuKernel + sync
    Harness->>Host: Send D2H outputs via /ptobench/wire + /ptobench/validation.sock (tag="correctness")
    Host->>Host: Run canonical Case comparator vs sealed fixtures/*/out/*.pt
    end

    rect rgb(240, 244, 255)
    Note over Host,NPU: Pass 2: External Trusted Benchmark (Pre-Staged HBM + Anti-Cheat)
    Harness->>NPU: Pre-upload inputs to HBM (L2 DeviceTensor / L3 StackedDeviceTensor) OUTSIDE timing window
    loop r = 0 .. (warmup + rounds - 1)
        Note over Harness,NPU: [OUTSIDE TIMING WINDOW] Restore inout/initial_state; poison pure `out` HBM/host with 0x5A canary; rtDeviceSynchronize()
        Harness->>RefSO: C-ABI begin_round(r, secret_token) -> send ROUND_BEGIN(r) to Host
        Harness->>Cand: handle(*pre_staged_args)
        Cand->>RefSO: rtKernelLaunchWithHandleV2 / rtsLaunchCpuKernel / Hccl* (across all forked L3 ranks)
        RefSO->>NPU: Record rtEventRecord(ev_start, stm) + mono_launch_ns -> forward real CANN launch
        Cand->>RefSO: rtStreamSynchronize* / aclrtSynchronizeStream*
        RefSO->>NPU: Forward sync -> rtEventRecord(ev_end, stm) -> rtEventElapsedTime + mono_sync_ns
        RefSO->>Host: Emit signed LAUNCH & SYNC telemetry packets per (pid, device_id, stream)
        Harness->>RefSO: C-ABI end_round(r, secret_token) -> force-sync any unsynced active streams -> send ROUND_END(r)
        opt Measured round r == r_audit or r == rounds - 1
            Note over Harness,Host: [OUTSIDE TIMING WINDOW] D2H readback of pre-staged `out`/`inout` -> /ptobench/validation.sock (tag="bench_audit")
            Host->>Host: Re-verify canonical Case comparator (proves real computation overwrote 0x5A canary!)
        end
    end
    end

    Note over Host: Compute official samples_effective_us EXCLUSIVELY from Referee socket packets:<br/>- Require >=1 AICore launch/rank/round, matching kernel handles across measured rounds, bimodal skip check<br/>- Ignore any worker-reported timing JSON if tampered; require BOTH "correctness" and "bench_audit" validations PASS
```

---

## 3. Detailed Design of the Five Technical Modules

### Module 1: Maximized Full-Stack Capability Openness

#### 1.1 Operator & Schedule Layer (`candidate/`)
- **100% Backward Compatibility**: Existing `@pl.jit`, `@pl.jit.host`, `@pl.program`, `candidate/candidate.py`, helper modules under `candidate/`, and v1 `candidate/tuning.json` work without modification.

#### 1.2 Unified 4-Layer Magic Switches (`evaluator/tuning.py`, `evaluator/common.py`, `evaluator/fullstack_hooks.py`)
- Upgrade `candidate/tuning.json` to **Schema v2** (accepting both flat v1 keys at top level and grouped keys):
  1. **`pypto` Compile & Pass Layer**:
     - `memory_planner`: `"PYPTO" | "DSA_RP" | "PTOAS"`
     - `enable_pypto_l0c_double_buffer`: `bool` (applied via `pypto.ir.compile._run_pass_pipeline` / `PassContext` wrapper in `fullstack_hooks.py` so both `@pl.jit` and `@pl.program` inherit it even though `RunConfig` omits the field)
     - `analyze_auto_scopes_for_deps`: `bool`
     - `strategy`: `str` (`"Default"` or any custom `OptimizationStrategy` registered by an Agent's `candidate/toolchain/pypto_python/ir/pass_manager.py` overlay)
     - `runtime`: `"tensormap_and_ringbuffer" | "host_build_graph"` (wired to both `PassContext` `RuntimeKind` and `DistributedConfig.runtime`)
     - `verification_level`: `"BASIC" | "NONE" | "ROUNDTRIP"`
     - `emit_source_loc`: `bool`
     - `disabled_passes`: `list[str]` (names of factories in `PassManager._get_pass_factories`, e.g. `"skew_cross_core_pipeline"`, `"optimize_orch_tensors"`, `"auto_tile_matmul_l0"` — filtered via runtime wrapper in `fullstack_hooks.py`).
  2. **`ptoas_flags` (`PTOAS v0.60` CLI Layer)**:
     - Injected into both `pypto.backend.pto_backend._run_ptoas` and `pypto.runtime.debug.pto_rebuild._ptoas_flags`.
     - **Smart Sync-Flag Conflict Resolution**: `ptoas v0.60` makes `--enable-graph-sync-solver`, `--enable-bufid_sync`, and `--enable-inject-barrier-all-sync` mutually exclusive with PyPTO's default `--enable-insert-sync` (verified in `ptoas --help-hidden`). When any alternative sync flag (or `"--no-enable-insert-sync"` sentinel) appears in `ptoas_flags`, `fullstack_hooks.py` automatically strips default `--enable-insert-sync`!
     - **Key Exposed Flags**: `--enable-graph-sync-solver`, `--graph-sync-solver-event-id-max=<int>`, `--plan-memory-impl=<legacy|modern>`, `--plan-memory-order-by-size`, `--enable-vexpdif-fusion`, `--disable-infer-layout`, `--vmi-prefer-lane-stride-narrowing`, `--simt-fastmath`, `--bisheng-vf-auto-sync=<off|fused|global>`, `--enable-bisheng-vec-misched`, `--pto-backend=<emitc|vpto>`, `--vpto-lowering-strategy=<post-update|no-post-update>`, `--pragma-unroll-threshold=<uint>`, `--pragma-unroll-full-max-iterations=<uint>`.
  3. **`ccec_flags` / `ccec_aic_flags` / `ccec_aiv_flags` / `orch_cxx_flags` (`ccec` & Host/AICPU Orchestration Compiler Layer)**:
     - Injected into `simpler_setup.toolchain.CCECToolchain.get_compile_flags(core_type)` (with later flags overriding default `-O3` or `-mllvm` knobs, plus updating `KernelCompiler.incore_compile_cache_token` so compiled caches never serve stale flags!) and `KernelCompiler._orchestration_compile_flags`.
     - **Key Exposed Flags**: `-O0`/`-O1`/`-O2`/`-O3`/`-Ofast`, `-D<MACRO>[=<VAL>]`, `--cce-clone-function[=<mode>]`, `--cce-no-dcache-flush`, `--cce-ftz=<true|false>`, `--cce-prec-div=<true|false>`, `--cce-loopunswitch`, `--cce-mask-opt`, `--cce-peephole-opt`, `--cce-spr-cleanup-opt`, `--cce-ldstp-enhance-opt=<true|false>`, `--cce-simt-maxrregcount=<N>`, and `["-mllvm", "<opt>"]` (`-cce-aicore-misched=<0..3>`, `-cce-aicore-vec-misched=<0..2>`, `-cce-aicore-ra-opt`, `-cce-aicore-sched4reg-experimental`, `-cce-aicore-ls-regalloc`, `-cce-aicore-remat-opt`, `-cce-aicore-stack-size=<16384|32768>`, `-cce-aicore-function-stack-size=<uint>`, `-cce-aicore-dcci-insert-for-scalar=<true|false>`, `-cce-aicore-macro-fusion`, `-cce-aicore-number-of-cluster-loads=<1..8>`).
  4. **`simpler` Runtime Layer**:
     - `ring_task_window`: `int | list[int]` (`256 .. 4,194,304`, scalar or 4-ring tuple)
     - `ring_heap`: `int | list[int]` (`65,536 .. 17,179,869,184` bytes = up to 16 GiB)
     - `ring_dep_pool`: `int | list[int]` (`256 .. 8,388,608`)
     - `aicpu_thread_num`: `int` (`0` or `2 .. 16`) — wired to **both** L2 `RunConfig.aicpu_thread_num` and L3 `DistributedConfig.aicpu_thread_num`!
     - `num_sub_workers`: `int` (`0 .. 16`) — wired to L3 `DistributedConfig.num_sub_workers` for multi-slice / internal pipelining!
     - `reset_persistent_windows`: `bool` (L3 CommDomain reset toggle)
     - `runtime_env`: safe dict allowlisting `PTO2_RING_SMP`, `SIMPLER_OP_EXECUTE_TIMEOUT_US` (`<= 120_000_000`), `SIMPLER_STREAM_SYNC_TIMEOUT_MS` (`<= 120_000`).
- **Strict Injection & Security Validator (`evaluator/tuning.py:validate_opt`)**:
  - `tuning.json` max size `64 KiB`; all compiler flags passed strictly as `list[str]` to `subprocess.run(..., shell=False)`.
  - Token regex `^-[A-Za-z0-9_.,=+-]+$` (max 64 flags/list, max 128 chars/token).
  - Hard denylist on file I/O, include-path escape, and dynamic plugin flags: `-o`, `-c`, `-E`, `-S`, `-x`, `-I*`, `-isystem*`, `-iquote*`, `-include*`, `-imacros*`, `-L*`, `-l*`, `-Wl,*` (except approved math/strip flags if needed), `-B*`, `-specs*`, `-fplugin*`, `-Xclang`, `-MD`, `-MF`, `--sysroot*`, `--crash-diagnostics-dir*`, `--pto-seam-ir-file*`, `--dot-*`, `@*`.
  - Diagnostic switches (`enable_pmu`, `enable_chip_swimlane`, `enable_dep_gen`, `enable_scope_stats`, `enable_dump_args`) remain owned by `ptobench profile` so clean benchmark timing is never perturbed by profiling collectors.

#### 1.3 Intermediate IR Persistence, Viewing & Hand-Edit Override (`evaluator/ir_override.py`, `evaluator/ptobench_toolchain.py`)
- **Automatic Readable IR Mirror**: After every `evaluate` or `profile`, copy non-binary IR & codegen files (`ptoas/*.pto`, `ptoas/*.cpp`, `kernels/{aic,aiv}/*.cpp`, `orchestration/*.cpp`, `orchestration/host_orch.py`, `kernel_config.py`, `compiled_meta.json`, `distributed_meta.json`, `next_levels/**`, `report/*`) from `_build_dir` into `.benchmark_outputs/latest_ir/` so the Agent always has one fixed path to inspect.
- **One-Command Lock & Override (`ptobench-toolchain lock-ir .`)**:
  - Copies `.benchmark_outputs/latest_ir/` (or freshly compiled `.toolchain_build/ir_preview/` if no hardware action was spent yet!) into `candidate/ir_override/artifact/`, writes `candidate/ir_override/ir_manifest.json` recording `{rel_path: sha256}` of every `.pto` and `.cpp` at lock time, and sets `"ir_override": {"enabled": true, "mode": "artifact"}` in `candidate/tuning.json`.
  - **Deterministic SHA-256 Dispatch in Worker (`evaluator/ir_override.py`)**:
    1. Copy `candidate/ir_override/artifact/` into writable `<worker_artifacts>/ir_replay_<fixture>/`.
    2. Compare each `ptoas/<unit>.pto` SHA-256 against `ir_manifest.json`:
       - If `.pto` changed (or `--force-ptoas` is set in `ir_override`): run `ptoas v0.60` with `tuning["ptoas_flags"]` and splice into `kernels/{aic,aiv}/*.cpp` (`PTOAS_BODY_BEGIN`..`PTOAS_BODY_END`).
       - If `.pto` did NOT change (e.g., Agent hand-edited `kernels/aiv/foo.cpp` with custom `pto-isa` C++ templates or raw Ascend intrinsics, or edited `orchestration/*.cpp` / `host_orch.py`): **do NOT run `ptoas`**, preserving hand-edited `.cpp` verbatim!
    3. Call `pypto.runtime.debug.replay.invalidate_binary_cache(work_dir)` and pass `runtime_dir=str(work_dir)` into `golden.runner.run(...)`!
  - **Surgical Single-File Patch Mode (`candidate/ir_override/files/`)**: If an Agent places individual files under `candidate/ir_override/files/` (e.g., `kernels/aiv/my_kernel.cpp`) with `"mode": "patch"`, normal `ir.compile` runs first and `ir_override.py` overlays the patched files before `KernelCompiler` builds `.elf`/`.so`.

#### 1.4 Per-Case Toolchain & Runtime Source Customization (`evaluator/ptobench_toolchain.py`, `evaluator/fullstack_hooks.py`)
- **Sparse Overlay Principle**: `candidate/toolchain/` starts absent (`0` files). Agents inspect clean read-only sources under `/ptobench/toolchain_src/{pypto_python,pypto_cpp,pto_isa,simpler}` and run `ptobench-toolchain checkout <layer> <rel_path>` to copy only the file(s) they want to edit into `candidate/toolchain/<layer>/<rel_path>`, or `ptobench-toolchain status` / `diff` / `build` / `compile`.
- **Materialization & Incremental Build Per Layer**:
  1. **`pypto_python`**: Merge `/ptobench/toolchain_src/pypto_python` + `candidate/toolchain/pypto_python` into `<scratch>/pypto_pkg/pypto` (symlinking unmodified files + copying overlay files; symlink `pypto_core*.so` from custom build or `.venv-official`) and prepend `<scratch>/pypto_pkg` to `PYTHONPATH` (`0.0s` build).
  2. **`pto_isa`**: Merge `/ptobench/toolchain_src/pto_isa` + `candidate/toolchain/pto_isa` into `<scratch>/pto_isa`. Update `worker_startup.py` so when `worker.json` declares `custom_pto_isa_sha256` (computed on the Trusted Host from `candidate/toolchain/pto_isa`), `ensure_pto_isa_root()` resolves to `<scratch>/pto_isa` instead of failing on `pto_isa.pin` mismatch (`2.10s` per-kernel `ccec` build).
  3. **`simpler` C++ Runtime & Python**: Merge `/ptobench/toolchain_src/simpler` + `candidate/toolchain/simpler` into `<scratch>/simpler_root`. Point `simpler_setup.environment.PROJECT_ROOT`, `RuntimeBuilder._CACHE_DIR`, and `RuntimeBuilder._LIB_DIR` to `<build_cache>/simpler/` with a stable source-content stamp (replacing `_get_git_head` when `.git` is absent!), and invoke `RuntimeBuilder(platform="a2a3").get_binaries(runtime_name, build=True)` (`15.02s` cold once, `0.21s–2.21s` incremental!).
  4. **`pypto_core` C++ Extension**: Read `/ptobench/toolchain_src/pypto_build/compile_commands.json` + Ninja link line; recompile **only** `.cpp` translation units whose source or included header under `candidate/toolchain/pypto_cpp/` changed (`-I<merged_include> -O2 -g0`) into `<build_cache>/pypto_core/objs/*.o`, and link `pypto_core.cpython-310-aarch64-linux-gnu.so` with `-Wl,--strip-debug` against unmodified `.o` files in `/ptobench/toolchain_src/pypto_build/` (`21.84s` total, `12.82 MiB` `.so`).
- **Host-Managed Content-SHA256 Build Cache (`<session_root>/.trusted_toolchain_cache/<sha256>/`)**:
  - Keyed by SHA-256 of `(LOCK.json_sha256, layer_name, sorted_overlay_file_sha256s)`.
  - First `evaluate` after modifying `simpler` or `pypto_core` builds into a temporary dir and atomically publishes binaries into `.trusted_toolchain_cache/<sha256>/` (mounted `--ro-bind` into subsequent Eval Workers). Subsequent `evaluate`s and `finish` reuse identical toolchain binaries in **`< 0.05s`**, while `snapshots/` and `final/workspace` store only lightweight source files in `candidate/toolchain/` (`.toolchain_build` added to `workspace.CANDIDATE_EXCLUDES`) so any snapshot can also rebuild cold from source standalone!

---

### Module 2: External Trusted Timing, Anti-Cheat & Multi-Card Compatibility

#### 2.1 Tamper-Proof C++ Preload Referee (`evaluator/native/ptobench_referee.cpp` -> `libptobench_referee.so`)
- Built automatically (if missing/stale) into `evaluator/.build/libptobench_referee.so` by host `g++ -O2 -shared -fPIC -std=c++17 -ldl -pthread` and mounted read-only at `/ptobench/trusted/libptobench_referee.so` in the Eval Worker (`LD_PRELOAD=/ptobench/trusted/libptobench_referee.so` in `clean` evaluate/finish/prepare_ref modes; disabled during `profile` mode when Perfetto/PMU collectors intentionally instrument execution).
- **Direct CANN Symbol Resolution**: On `.init_array` startup, opens `/usr/local/Ascend/cann-9.0.0/cann-9.0.0/lib64/libruntime.so` and `libascendcl.so` directly by canonical path and resolves real function pointers (`rtKernelLaunchWithHandleV2`, `rtKernelLaunch*`, `rtsLaunchCpuKernel`, `rtAicpuKernelLaunch*`, `rtStreamSynchronize*`, `aclrtSynchronizeStream*`, `rtDeviceSynchronize`, `rtEventCreate`, `rtEventRecord`, `rtEventSynchronize`, `rtEventElapsedTime`, `rtMemset`, `rtGetDevice`), preventing symbol-interposition spoofing by user `.so`s.
- **Out-of-Band `SOCK_SEQPACKET` Telemetry (`/ptobench/referee.sock`)**:
  - `.init_array` connects to `/ptobench/referee.sock`, `fcntl(fd, F_DUPFD, 923)` (`FD_CLOEXEC` **unset** across `fork()` so L3 `ChipWorker` rank children inherit the live socket fd, **set** before any untrusted `execve`!), and unlinks/clears the env path.
  - Emits fixed-size binary `RefereePacket` records (`HELLO`, `ROUND_BEGIN`, `KERNEL_LAUNCH`, `STREAM_SYNC`, `ROUND_END`) with OS `getpid()`, `device_id`, `stream_ptr`, `kernel_bin_handle`, `mono_ns` (`CLOCK_MONOTONIC_RAW`), and hardware `rt_event_us` directly to `referee_host.py` in the Trusted Host.

#### 2.2 Pre-Staged Execution Boundary (`ptobench-execution-boundary-opt-v1`) & Multi-Card Support
- **`evaluator/trusted_bench.py`** (mounted read-only in `/ptobench/python_startup/` and activated via `sitecustomize.py` before Candidate import) replaces reliance on untrusted `pypto.runtime.bench` `[STRACE]` stderr logs:
  - **Single-Card (L2)**: Opens `ChipWorker`, pre-allocates `DeviceTensor` in HBM for every `TensorSpec` (`copy_to` for `in`/`inout`, empty HBM buffer for `out`), registers `CompiledProgram` once, runs `warmup` + `rounds` launches on `DeviceTensor` handles (zero PCIe H2D/D2H inside the loop!), and copies `out`/`inout` back D2H **outside** the timing window for post-benchmark audit validation.
  - **Multi-Card Distributed (L3, e.g. TP2 `deepseek_v4.lm_head_tp2_pro` & Resident L3 Cases)**:
    - Opens `compiled.prepare(..., persistent=True)`.
    - For leading-dim rank-sharded tensors (`shape[0] == world_size`, matching `lm_head_tp2_pro`), pre-uploads onto each card's HBM via `dw.alloc_stacked_tensor` (`StackedDeviceTensor`) **outside** the timing window (eliminating both PCIe H2D cost and the 64 ms cross-rank PCIe H2D contention skew proven in our silicon probe!). For non-sharded / irregular L3 tensors, falls back to `inherited_host_tensors` (`FORK_SHM`), where `libptobench_referee.so` still starts per-round timing at `first_kernel_launch` (after `chip.run.bind` H2D) and ends at `last_stream_sync` (before D2H).
  - **Per-Round Authoritative Latency Formula (Computed on Trusted Host `referee_host.py`)**:
    - For each measured round `r in [warmup, warmup + rounds - 1]`:
      - On each active physical device `d`: hardware event span `dev_event_us[r, d]` is measured via `rtEventRecord(ev_start, first_stream)` before the first kernel launch on `d` in round `r`, joined across any additional active streams on `d` via `rtEventRecord` + `rtStreamWaitEvent` (or per-stream event max), to `rtEventRecord(ev_end, stream)` at stream sync.
      - Cross-rank wall floor `launch_to_sync_us[r] = (max_d(last_sync_mono_ns[r, d]) - min_d(first_launch_mono_ns[r, d])) / 1e3` (for single-dispatch / pre-staged runs where all ranks start without host H2D skew).
      - Official sample: `sample_effective_us[r] = max_d(dev_event_us[r, d])` (cross-checked against `launch_to_sync_us[r]`: if an untrusted runtime executes un-timed host-wait or multi-stream work causing `launch_to_sync_us[r]` on pre-staged HBM to exceed `max_d(dev_event_us[r, d]) + 250 us`, `launch_to_sync_us[r]` is taken as the conservative floor so untimed side-streams can never hide work!).

#### 2.3 Anti-Cache, Anti-Noop & Anti-Skip-Launch Defenses
1. **Hardware Launch Count & Handle Invariance (`referee_host.py`)**:
   - Every active physical device (`devices['physical']`) **must** record `aicore_launches[r, d] >= 1` (or `aicpu_launches[r, d] >= 1` for pure-AICPU tasks) with `rc == 0` in every warmup and measured round. Zero launches in any round -> immediate `FAIL (referee_zero_hardware_launch)`.
   - Set of launched `(device_id, aicore_count, aicpu_count)` across all measured rounds `0 .. rounds-1` must match the audited round `r_audit` (unless dynamic data-dependent control flow is impossible on fixed fixture inputs — for fixed fixture inputs, dispatch deterministic launch counts hold across identical rounds!), and no measured round may have latency `< 0.25 * latency[r_audit]` (`FAIL (referee_asymmetric_round_skip)`).
2. **Pre-Round Output Canary Poisoning + Secret-Round & Final-Round Host Socket Re-Validation**:
   - Trusted Host chooses `r_audit = secrets.randbelow(rounds)` per fixture and passes it via `worker.json` / referee handshake.
   - Outside `[ROUND_BEGIN(r), ROUND_END(r)]`:
     - Restore `inout` and `initial_state` tensors whenever `restore_before_each_launch` / `reset_inputs` applies (preserving exact `inout` semantics!).
     - Before **every** measured round `r`, fill pure `out` buffers (`direction == "out"`) with `0x5A` canary bytes via `rtMemset` (on HBM `DeviceTensor` / `StackedDeviceTensor` shards) or `tensor.view(torch.uint8).fill_(0x5A)` (on `FORK_SHM` host buffers) + `rtDeviceSynchronize()`.
   - Immediately after `ROUND_END(warmup + r_audit)` (and/or `ROUND_END(warmup + rounds - 1)`), **outside** the timing window, `trusted_bench.py` reads `out`/`inout` back D2H and submits a `"phase": "bench_audit"` validation request over `/ptobench/validation.sock` to the Trusted Host!
   - `candidate_execution.py` requires `validation.validated_phases[fixture_id] == {"correctness", "bench_audit"}` before accepting `passed=True`, and **overwrites** `runs[0]["samples_effective_us"]`, `median_effective_us`, `mean_effective_us`, and `speedup` in `isolated_evaluate` using the Trusted Host's own `referee_host` measurements — **never trusting latency numbers written by the Worker's `summary.json`**!

---

### Module 3: Clean Sandbox Isolation & Minimal Context Noise

#### 3.1 Bubblewrap Mount Hardening (`evaluator/isolation.py`, `evaluator/agent_launch.py`, `evaluator/candidate_execution.py`, `evaluator/pi_shell_wrapper.py`)
- **Unprivileged `ptobench-agent` Compatibility (`agent_launch.py` & `agent_dispatch.py`)**:
  - Verified host POSIX ACLs via `getfacl`: `/data1/home/ziruiwang` grants `user:ptobench-agent:--x` (traverse-only), while `/data1/home/ziruiwang/pypto-official-747e1e4b`, `/data1/home/ziruiwang/ptoas-v0.60`, and `.venv-official/.../simpler_setup` carry `other::r-x`. Thus `agent_launch.py` and `agent_dispatch.py` retain their strict privilege-drop, `0o2710`/`0o640` `ptobench-share` request validation, and `1 MiB` `MAX_REQUEST_BYTES` cap unchanged (`bwrap` argv stays `< 10 KiB`), and any Broker-staged read-only directory under `<session_root>` that `ptobench-agent` reads inside `bwrap` is chowned to `ptobench-share` (`0o0550`).
- **Strict Non-Exposure Audit (Enforced in BOTH Agent Sandbox and Eval Worker Sandbox)**:
  - **NEVER mounted**:
    1. `sealed_assets/*/fixtures/*/out` (golden `.pt` outputs stay exclusively in Trusted Host memory via `Validation.serve`);
    2. `sealed_assets/*/{ref,oracle,official}` and any other Case directories under `cases/` or `sealed_assets/`;
    3. Referee host control code (`referee_host.py`, `sandbox_supervisor.py`, `modes/*/.env*`), `.git/` directories anywhere;
    4. Upstream cheat-sheet / reference kernel directories:
       - From `/data1/home/ziruiwang/pypto-official-747e1e4b`: mount **ONLY** curated clean subtrees (`python/pypto`, `include`, `src`, `python/bindings`, `CMakeLists.txt`, `pyproject.toml`, `cmake`, and `build/{CMakeFiles,python,3rdparty,compile_commands.json,build.ninja}`) under `/ptobench/toolchain_src/`; **explicitly exclude** `examples/`, `tests/`, `benchmarks/`, `docs/`, `scripts/`, `.git/`, and `runtime/examples|tests`!
       - From `simpler_setup/_assets/build/pto-isa`: keep `isolation.py:468` masking root with `_EMPTY_RUNTIME` and mounting **ONLY** `include/` and `pkg_inc/` (never `kernels/`, `tests/`, `demos/`, `.git/`).
       - From `simpler_setup`: keep `simpler_setup/goldens` masked with `_EMPTY_RUNTIME` (`isolation.py:473`), and mask `_assets/examples` / `_assets/tests` if any exist.
- **CPU-Only Compiler Access Inside Agent Sandbox (`isolation.py:agent_command` + `pi_shell_wrapper.py`)**:
  - Mount read-only compiler binaries/headers (`ptoas_root`, `cann_root/{bin,include,compiler,tools,lib64,aarch64-linux,pkg_inc}`, `miniforge_root/lib`, `/ptobench/toolchain_src/`, `/ptobench/ptobench-toolchain`) into both `agent_command` and nested `ptobench-shell` (`pi_shell_wrapper.py`), while **NEVER mounting `/dev/davinci*`, `/dev/devmm_svm`, or `/dev/hisi_hdc`** in the Agent Sandbox!
  - Result: Agents can read clean compiler/runtime headers, run `ptoas`, `ccec`, `ninja`, `ptobench-toolchain compile .`, and `ptobench-toolchain build simpler|pypto-core` freely on CPU at **0 hardware-action cost**, while every real NPU execution still goes exclusively through Broker-metered `ptobench evaluate` / `ptobench profile`!

#### 3.2 High-SNR Workspace Docs & Minimal `modes/basic` Prompt Adaptation
- Create concise `.benchmark_context/TOOLCHAIN_GUIDE.md` (`~120` lines, zero fluff) generated by `evaluator/workspace.py`:
  1. Quick Decision Matrix (when to tune `candidate.py` vs `tuning.json` flags vs `.pto`/`.cce` hand-edit vs `pto-isa`/`simpler`/`pypto` source overlay).
  2. Exact `candidate/tuning.json` v2 example with high-value `pypto`, `ptoas v0.60`, `ccec -mllvm`, and `simpler` knobs.
  3. 3-command workflow for `.benchmark_outputs/latest_ir/` inspection + `ptobench-toolchain lock-ir .` + hand-editing `.pto` or `.cce/.cpp`.
  4. 2-command workflow for `ptobench-toolchain checkout <layer> <file>` + `ptobench-toolchain build <layer>` + `ptobench-toolchain compile .` (0-budget CPU check).
- Update `evaluator/workspace.py:_readme` and `modes/basic/prompt.py` (2 lines added, preserving single-variable parity with `E1_basic__deepseek-flash` — no Wiki, no Perfetto guide, no PTOAnalyzer injected!) to point the Agent to `.benchmark_context/TOOLCHAIN_GUIDE.md` and `/ptobench/toolchain_src/`.

---

### Module 4: `opt` Branch Baseline Re-Run & Storage Isolation Strategy

1. **Physical & Branch Storage Isolation (Zero Risk to `dev` / `clean`)**:
   - **Timing Policy Version Bump (`evaluator/timing_policy.py`)**: Set `POLICY_VERSION = "ptobench-execution-boundary-opt-v1"` with `"timer_source": "external_cann_rts_referee_v1"` on the `opt` branch only.
   - **External Sealed Asset Tree (`/data2/ziruiwang/ptobench/sealed_assets_opt`)**:
     - `/data2/ziruiwang/ptobench/sealed_assets` (`255 GiB`) remains **untouched and read-only** for `dev` / `clean`.
     - Initialize `/data2/ziruiwang/ptobench/sealed_assets_opt` by hardlinking immutable directories (`fixtures/*/in/*.pt`, `fixtures/*/out/*.pt`, `manifest.json`, `ref/`, `oracle/`, `official/`, `evaluate.py`) from `/data2/ziruiwang/ptobench/sealed_assets` (`0 GiB` duplicate tensor storage on `/data2`, `5.9 TiB` free).
     - `common.write_json` writes new `ref_performance.json` and `certification.json` via `NamedTemporaryFile` + `Path.replace()`, which atomically unlinks the target path and creates a fresh inode — **guaranteed never to mutate `/data2/ziruiwang/ptobench/sealed_assets`**.
     - Sync updated `ref_performance.json` and `certification.json` (`~180 MiB` total if full suite, `< 1 MiB` for 4 cases) into the `opt` git branch's `sealed_assets/` only when explicitly requested (`--sync-repo-metadata`).
2. **Resumable Baseline Runner (`evaluator/rebuild_opt_baselines.py`)**:
   - Uses unmodified default toolchain + Case default `compiler_tuning` + isolated Eval Worker with `libptobench_referee.so` (`warmup=5, iterations=10`).
   - **`--timing-only` Fast Certification Mode (Default for Existing Certified Cases)**: Verifies `Ref` (`sealed/ref/ref_npu.py`) on NPU against the **already-certified sealed `fixtures/*/out/*.pt`** via the Host `Validation` socket (instead of re-executing multi-hour CPU `oracle.py`!), then records the 10 external hardware-timed rounds into `sealed_assets_opt/<case>/ref_performance.json` (preserving `legacy_strace_median_us` in metadata for direct timer-drift auditing!).
   - **Resumable Ledger**: Writes `<output_dir>/opt_baseline_ledger.jsonl`; `--resume` skips any Case whose `sealed_assets_opt/<case>/ref_performance.json` already matches `POLICY_VERSION` + `tuning_identity` + `CV` sanity check.

---

### Module 5: Mandatory Acceptance Loop — 4 Representative Cases Same-Condition Re-Test & Audit

#### 5.1 Target Case Cohort (Selected from `ptobench_40/summary/E1_basic__deepseek-flash_paused_16cases.json`)

| Cohort Role | Order in `E1` | `case_id` | Topology | Old `E1` Baseline (`us`) | Old `E1` Final Verified (`us`) | Old `E1` Speedup | Old Actions Used |
| :--- | :---: | :--- | :---: | ---: | ---: | ---: | :---: |
| **Best #1** | `04` | `deepseek_v4.moe_combine_pro` | Single-card L2 | `938.59` | `21.309` | **`44.047x`** | `20` |
| **Best #2** | `06` | `deepseek_v3_2.deepseek_v3_2_decode_front_scope4_full` | Single-card L2 (4 GiB `ring_heap`) | `16012.519` | `761.27` | **`21.034x`** | `16` |
| **Worst #1** | `08` | `deepseek_v4.lm_head_tp2_pro` | **TP2 Multi-card L3 (`[0, 1]`)** | `2475.87` | `1498.3995` | **`1.652x`** | `39` |
| **Worst #2** | `03` | `deepseek_v4.decode_o_proj_grouped` | Single-card L2 | `398.99` | `218.92` | **`1.823x`** | `25` |

#### 5.2 Execution Protocol
1. **Step A — Re-measure `opt` Baselines on All 4 Cases**:
   - Run `PTOBENCH_SEALED_ROOT=/data2/ziruiwang/ptobench/sealed_assets_opt /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python evaluator/rebuild_opt_baselines.py --cases deepseek_v4.moe_combine_pro,deepseek_v3_2.deepseek_v3_2_decode_front_scope4_full,deepseek_v4.lm_head_tp2_pro,deepseek_v4.decode_o_proj_grouped --sync-repo-metadata`.
   - Verify CV (`stdev / median < 3%`) and tabulate `old_strace_baseline_us` vs `new_referee_baseline_us` across all 4 Cases.
2. **Step B — Strictly Controlled Optimization Re-Test (`E1_opt_basic__deepseek-flash`)**:
   - Config directory: `ptobench_40/configs/E1_opt_basic__deepseek-flash/{03_...,04_...,06_...,08_...}.yaml` + runner script `ptobench_40/run_E1_opt_basic__deepseek-flash.sh`.
   - **Exact Single-Variable Parity with `E1_basic__deepseek-flash`**:
     - `PTOBENCH_SEALED_ROOT=/data2/ziruiwang/ptobench/sealed_assets_opt`
     - `mode: basic` (with minimal `TOOLCHAIN_GUIDE.md` pointer; **NO** `pto_wiki`, **NO** Perfetto guidance, **NO** PTOAnalyzer)
     - `optimizer.backend: pi`, `optimizer.profile: default`
     - `modes/basic/.env` verified via preflight without printing keys: `LLM_MODEL=deepseek-flash`, `LLM_API=openai-responses`, `LLM_REASONING=high`
     - `budget: {max_hardware_actions: 60, finish_actions: 1}`
3. **Step C — Automated Full-Stack Capability Audit & Comparison Report (`evaluator/audit_opt_runs.py` -> `reports/opt_4cases_comparison.md` & `.json`)**:
   - Scans every attempt (`staging/action_*`), `snapshots/snapshot_*`, `final/workspace`, and `agent/native/*.jsonl` tool calls across the 4 sessions to produce:
     - Per-case metric table: Old vs New Baseline (`us`), Old vs New Final Verified Latency (`us`), Old vs New Verified Speedup (`x`), Geomean Speedup across the 4 cases, Hardware Actions Used, and Local 0-Budget `ptobench-toolchain` Invocations.
     - Capability Utilization Audit per Case:
       1. Which `tuning.json` v2 switches were explored vs retained in the winning snapshot (`pypto`, `ptoas_flags`, `ccec_flags`, `simpler`)?
       2. Did the Agent inspect `.benchmark_outputs/latest_ir/` or lock/hand-edit `.pto` / `.cce/.cpp` / `orchestration` in `candidate/ir_override/`?
       3. Did the Agent checkout/modify `candidate/toolchain/{pypto_python,pypto_cpp,pto_isa,simpler}`?
       4. Did `finish` 100% reproduce the winning snapshot's latency & pass both `"correctness"` and `"bench_audit"` referee checks?

---

## 4. Explicit Openness & Trade-Off Matrix

| Stack Component | Opened to What Level? | Build / Override Cost | Rationale (Evidence-Backed) | Alternative / Override Provided for Closed Parts |
| :--- | :--- | :--- | :--- | :--- |
| **Candidate Operator (`candidate/*.py`)** | **100% Full Source (`rw`)** | `0.38s` | Existing `@pl.jit` / `@pl.program` workflow; zero friction. | N/A (fully open). |
| **PyPTO Python Compiler, Passes & Runtime (`pypto/*.py`)** | **100% Full Source via Sparse Overlay** (`candidate/toolchain/pypto_python/`, excluding tests/examples) | **`0.00s`** | `4.3 MiB` pure Python; `PYTHONPATH` overlay gives instant custom passes (`create_function_pass`) & codegen tweaks. | N/A (fully open). |
| **`pypto_core` C++ IR / Passes / Codegen (`include/`, `src/`, `python/bindings/`)** | **On-Demand Sparse Overlay + Delta `.o` Rebuild** (`ptobench-toolchain build pypto-core`) | **`0.00s` default / `21.84s` 1-file delta** (`12.8 MiB` `.so`) | Full CMake build takes `250s` & `1.8 GiB` (`410 MiB` `-g2` `.so`), too heavy to copy by default; delta `.o` + `-Wl,--strip-debug` against RO `build/*.o` cuts it to `21.8s`! | Agents can also write Python passes (`0s`) or edit `.pto`/`.cce` directly (`0.23s–2.1s`) without touching C++. |
| **`PTOAS v0.60` Assembler (`/data1/home/ziruiwang/ptoas-v0.60`)** | **Binary-Only + Full `v0.60` CLI Flags (`ptoas_flags`) + Upstream `.pto` & Downstream `.cpp` Override** | `0.23s` / `.pto` | Confirmed **no `v0.60` source exists on host** (only stale `PTOAS-src-v0.54`, which would break `v0.60` cases). | **100% bypassed when needed**: Agent can hand-edit `.pto` input to `ptoas` OR hand-edit generated `kernels/{aic,aiv}/*.cpp` directly, skipping `ptoas` completely! |
| **`pto-isa` C++ Template Headers (`include/`, `pkg_inc/`)** | **100% Header Source via Sparse Overlay** (`candidate/toolchain/pto_isa/`) | **`0.00s` default / `2.10s` per kernel** | Header-only templates (`TAdd.hpp`, `TMatmul.hpp`, `TPutAsync.hpp`, etc.); only `kernels/demos/tests` are masked to prevent leaks. | Direct inline AscendC / CCE hardware intrinsics in `kernels/{aic,aiv}/*.cpp` also supported. |
| **CANN `ccec` (`bisheng` clang 15.0.5) & `ld.lld`** | **Closed Binary + Full Safe CLI / `-mllvm` AICore Flags (`ccec_flags`)** | `2.10s` / kernel | Vendor closed-source binary in `/usr/local/Ascend/cann-9.0.0`. | Full `-O*`, `--cce-*`, `-mllvm -cce-aicore-*` scheduler/regalloc knobs + inline CCE intrinsics / asm in `.cpp` kernels. |
| **`simpler` C++ & Python Runtime (`host`, `aicpu`, `aicore`, ring scheduler)** | **100% Runtime Source via Sparse Overlay + Incremental `RuntimeBuilder`** (`candidate/toolchain/simpler/`) | **`0.00s` default / `0.21s` host, `2.21s` aicpu incr** (`15.0s` cold) | `_assets/src` is compact (`~4 MiB`) and incremental CMake rebuilds take `< 2.5s` (plus Host SHA-256 build cache makes repeat `evaluate` `< 0.05s`). | External `libptobench_referee.so` ensures custom `simpler` C++ cannot spoof timing or skip launches. |
| **CANN Driver / `libruntime.so` / `libascendcl.so` & `libptobench_referee.so`** | **Strictly Closed & Read-Only (Trust Boundary)** | `0.00s` | Hardware referee & OS isolation boundary; opening this would allow timing forgery or NPU cross-session sabotage. | Intentionally closed (Fairness Redline). |

---

## 5. Dependency Graph & Task List Overview

```text
Phase 1: Trusted Referee & Boundary Foundation
  Task 1 (C++ libptobench_referee.so + unit test)
      │
      └── Task 2 (referee_host.py + trusted_bench.py L2/L3 pre-staging & anti-cheat)
              │
              └── Task 3 (candidate_execution.py + workflow.py + timing_policy.py integration)
                      │
Phase 2: Unshackled Config, IR Override & Per-Case Toolchain Overlays
                      ├── Task 4 (tuning.py v2 schema + injection-safe 4-layer flag validator)
                      │       │
                      │       ├── Task 5 (ir_override.py + latest_ir mirror + SHA-256 .pto/.cce replay)
                      │       │
                      │       └── Task 6 (fullstack_hooks.py: pypto_python + pto_isa + flag plumbing)
                      │               │
                      │               └── Task 7 (simpler incremental builder + pypto_core delta builder + host SHA-256 cache)
                      │
Phase 3: Clean Sandbox Hardening, `ptobench-toolchain` CLI & High-SNR Workspace
                      └── Task 8 (isolation.py + pi_shell_wrapper.py clean /ptobench/toolchain_src mounts & leak audit)
                              │
                              ├── Task 9 (ptobench-toolchain CLI: checkout, diff, lock-ir, compile, build)
                              │
                              └── Task 10 (workspace.py TOOLCHAIN_GUIDE.md + CANDIDATE_EXCLUDES + modes/basic minimal prompt)
                                      │
Phase 4: `opt` Baseline Rebuild Infrastructure
                                      └── Task 11 (rebuild_opt_baselines.py + /data2/ziruiwang/ptobench/sealed_assets_opt init)
                                              │
Phase 5: 4-Case Acceptance Loop & Audit Report
                                              ├── Task 12 (Re-run & verify 4 target Case `opt` baselines)
                                              │       │
                                              │       └── Task 13 (Run 4-case E1_opt_basic__deepseek-flash parity experiment)
                                              │               │
                                              │               └── Task 14 (audit_opt_runs.py + structured comparison & capability audit report)
```

Detailed task specifications with acceptance criteria, verification commands, file lists, sizing, and rollback strategies are recorded in `tasks/todo.md`.

### Task Index (Tracked in `tasks/todo.md`)

#### Phase 1: External Trusted Referee & Anti-Cheat Foundation
- [x] Task 1: Build read-only CANN RTS preload library (`libptobench_referee.so`)
- [x] Task 2: Implement host referee socket server and pre-staged L2/L3 benchmark driver
- [x] Task 3: Wire referee timing and post-poisoning validation into `candidate_execution.py`
- [x] **Checkpoint 1**: Trusted Referee & Multi-Card Anti-Cheat Verified

#### Phase 2: Full-Stack Switches, IR Override & Per-Case Toolchain Overlays
- [x] Task 4: Expand `tuning.py` to Schema v2 across all four compiler/runtime layers
- [x] Task 5: Add `.benchmark_outputs/latest_ir/` mirroring and SHA-256 `.pto`/`.cce` override replay
- [x] Task 6: Wire `ptoas`/`ccec` flags and `pypto_python` + `pto_isa` overlays into worker startup
- [x] Task 7: Add incremental `simpler` C++ and delta `pypto_core` builders with host SHA-256 cache
- [x] **Checkpoint 2**: Full-Stack Openness & Snapshot Reproducibility Verified

#### Phase 3: Clean Bubblewrap Sandbox, Toolchain CLI & High-SNR Workspace
- [x] Task 8: Mount leak-free `/ptobench/toolchain_src` and CPU compilers in Bubblewrap sandboxes
- [x] Task 9: Implement `ptobench-toolchain` CLI (`checkout`, `lock-ir`, `compile`, `build`, `status`)
- [x] Task 10: Add `TOOLCHAIN_GUIDE.md`, update `CANDIDATE_EXCLUDES`, and adapt `modes/basic` prompt
- [x] **Checkpoint 3**: Sandbox Non-Leakage & Agent CLI Ergonomics Verified

#### Phase 4: `opt` Branch Baseline Isolation & Resumable Runner
- [ ] Task 11: Implement `rebuild_opt_baselines.py` and initialize `/data2/ziruiwang/ptobench/sealed_assets_opt`
- [ ] **Checkpoint 4**: Isolated `opt` Baseline Pipeline Verified

#### Phase 5: 4 Representative Cases Same-Condition Re-Test & Capability Audit
- [ ] Task 12: Rebuild and certify `opt` baselines for the 4 representative `E1` target Cases
- [ ] Task 13: Execute same-condition `E1_opt_basic__deepseek-flash` optimization runs on all 4 Cases
- [ ] Task 14: Build `audit_opt_runs.py` and generate the 4-Case comparison and capability-usage report
- [ ] **Checkpoint 5**: Full Acceptance Closed-Loop Complete

---

## 6. Risks and Mitigations

| Risk | Impact | Mitigation |
| :--- | :---: | :--- |
| **L3 Multi-Card PCIe H2D Contention Skew** (`lm_head_tp2_pro` showed `67 ms` vs `2.85 ms` when 1.85 GiB weights were un-staged) | High | `trusted_bench.py` pre-stages `DeviceTensor` (L2) and `StackedDeviceTensor` (leading-dim sharded L3) onto HBM **before** warmup/measured rounds, proven on silicon (`2848.48 us`, CV `< 1.6%`). |
| **Adversarial Runtime Spoofing / Round-Skipping** (custom `simpler` C++ returning early or computing only on round 0) | High | `libptobench_referee.so` resolves CANN `libruntime.so` directly, streams out-of-band `SOCK_SEQPACKET` launch/sync events to Host, forces stream sync at `ROUND_END`, poisons pure `out` buffers with `0x5A` before measured rounds, and re-validates a CSPRNG secret round + final round over `/ptobench/validation.sock`. |
| **Filesystem `mtime` Clobbering on Snapshot Copy** (copying `candidate/` resets `.pto` and `.cpp` mtimes, breaking `pto_rebuild`) | High | `ir_override/ir_manifest.json` tracks **SHA-256 content hashes** at lock time instead of `st_mtime`, guaranteeing 100% deterministic `.pto` vs `.cce/.cpp` override selection in `staging/`, `snapshots/`, and `finish`. |
| **Snapshot Storage Bloat from C++ Build Artifacts** (`simpler` cache `115 MiB`, `pypto_core` `.so` `13 MiB`) | Medium | `.toolchain_build` is stored outside `candidate/` (and listed in `CANDIDATE_EXCLUDES`); `candidate/toolchain/` stores only sparse edited source files (`< 200 KiB`), while Host `.trusted_toolchain_cache/<sha256>/` provides `< 0.05s` binary reuse across `evaluate` & `finish`. |
| **Accidental Pollution of `dev`/`clean` Sealed Baselines** | High | `opt` uses dedicated `PTOBENCH_SEALED_ROOT=/data2/ziruiwang/ptobench/sealed_assets_opt` (hardlinking read-only `fixtures/` tensors; `write_json` atomic rename creates independent `ref_performance.json` inodes) + distinct `POLICY_VERSION = "ptobench-execution-boundary-opt-v1"`. |
| **Hung Custom Kernel / Infinite AICPU Loop in Modified `simpler`** | Medium | Enforce bounded `SIMPLER_OP_EXECUTE_TIMEOUT_US` / `rtStreamSynchronizeWithTimeout` (`<= 120s`) + existing Worker subprocess timeout and `DeviceRunner::force_reset_device()` recovery. |

---

## 7. Confirmed Execution Decisions (Approved by User)

Both execution scope and isolation defaults have been explicitly confirmed and locked in:
1. **`opt` Baseline Isolation Path (`Confirmed`)**: Default `common.sealed_root()` fallback / `opt` scripts to `/data2/ziruiwang/ptobench/sealed_assets_opt` (hardlinking read-only `fixtures/*.pt` for `0 GiB` duplicate tensor storage; `write_json` atomic replacement creates independent inodes for `ref_performance.json` and `certification.json`, NEVER touching `/data2/ziruiwang/ptobench/sealed_assets` used by `dev`/`clean`), **and** sync the 4 acceptance Cases' new metadata into the `opt` branch's `sealed_assets/`.
2. **Initial `opt` Baseline Rebuild Scope (`Confirmed`)**: In Phase 5, run `--timing-only` first on the 4 representative `E1` comparison Cases (`deepseek_v4.moe_combine_pro`, `deepseek_v3_2.deepseek_v3_2_decode_front_scope4_full`, `deepseek_v4.lm_head_tp2_pro`, `deepseek_v4.decode_o_proj_grouped`) plus `profile_validation` smoke Cases (`< 3 minutes`), while keeping `rebuild_opt_baselines.py --all --resume` ready for all 311 formal Cases.
