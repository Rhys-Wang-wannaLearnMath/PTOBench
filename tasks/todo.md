# Task Breakdown: PTOBench `opt` — Full-Stack Unleashed

All Python commands MUST use `/data1/home/ziruiwang/pypto-lib/.venv-official/bin/python` with `PYTHONPATH=.:evaluator:evaluator/tests`. Never print or commit `modes/*/.env*`.

---

## Phase 1: External Trusted Referee & Anti-Cheat Foundation

## Task 1: Build read-only CANN RTS preload library (`libptobench_referee.so`)

**Description:** Create the trusted C++ preload library `evaluator/native/ptobench_referee.cpp` and its Python builder/loader helper `evaluator/referee_build.py`. On `.init_array` startup, `libptobench_referee.so` resolves real CANN symbols directly from `libruntime.so` / `libascendcl.so`, connects to `/ptobench/referee.sock` (`SOCK_SEQPACKET`, duplicated to a high fd inherited across `fork()` for L3 rank children), intercepts `rtKernelLaunchWithHandleV2`, `rtKernelLaunch*`, `rtsLaunchCpuKernel`, `rtAicpuKernelLaunch*`, `Hccl*`, and `rtStreamSynchronize*` / `aclrtSynchronizeStream*`, measures per-device hardware `rtEventRecord` / `rtEventElapsedTime` plus `CLOCK_MONOTONIC_RAW` launch-to-sync timestamps, and exposes C-ABI `ptobench_referee_begin_round` / `ptobench_referee_end_round` (forcing stream sync on any unsynced stream).

**Acceptance criteria:**
- [x] `referee_build.ensure_built()` compiles `libptobench_referee.so` deterministically with `0` warnings and verifies its source-bound SHA-256 stamp.
- [x] Under `LD_PRELOAD`, both single-process (`ChipWorker`) and forked multi-process (`DistributedWorker` TP2) runs deliver `HELLO`, `ROUND_BEGIN`, `KERNEL_LAUNCH`, `STREAM_SYNC`, and `ROUND_END` packets over a `SOCK_SEQPACKET` Unix socket without breaking `rtsLaunchCpuKernel` (5-arg ABI) or `rtKernelLaunchWithHandleV2` (7-arg ABI).
- [x] Attempting to return from a round without syncing an active launched stream triggers forced `rtStreamSynchronizeWithTimeout` inside `end_round` and records the full hardware execution duration.

**Verification:**
- [x] Tests pass: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m unittest evaluator/tests/test_referee_native.py -v`
- [x] Build succeeds: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -c "import referee_build; p = referee_build.ensure_built(); print(p, p.stat().st_size)"`
- [x] Manual check: Run a 3-round smoke probe on `deepseek_v4.moe_combine_pro` confirming `aicore_launches == 1`, `aicpu_launches == 1`, and positive `rt_event_us`.

**Dependencies:** None

**Files likely touched:**
- `evaluator/native/ptobench_referee.cpp`
- `evaluator/referee_build.py`
- `evaluator/tests/test_referee_native.py`

**Estimated scope:** Medium: 3 files

**Rollback strategy:** Remove `evaluator/native/ptobench_referee.cpp`, `evaluator/referee_build.py`, `evaluator/.build/`, and `evaluator/tests/test_referee_native.py`.

---

## Task 2: Implement host referee socket server and pre-staged L2/L3 benchmark driver

**Description:** Create `evaluator/referee_host.py` (Trusted Host `SOCK_SEQPACKET` collector, launch-count/handle-invariance checker, bimodal round-skip detector, and per-round latency aggregator) and `evaluator/trusted_bench.py` (read-only Worker benchmark driver that pre-uploads L2 `DeviceTensor` and L3 leading-dim `StackedDeviceTensor` outside the timing window, restores `inout`/`initial_state` + poisons pure `out` buffers with `0x5A` canary bytes outside `[ROUND_BEGIN, ROUND_END]`, and triggers D2H readback + Host validation after CSPRNG `r_audit` and the final round).

**Acceptance criteria:**
- [x] Pre-staged L2 (`moe_combine_pro`) and L3 TP2 (`lm_head_tp2_pro`) benchmarks execute `warmup + rounds` with input H2D upload, `inout` restore, pure `out` `0x5A` poisoning, and final D2H readback strictly outside `[ROUND_BEGIN, ROUND_END]` (eliminating L3 cross-rank PCIe H2D skew).
- [x] Simulated cheats — (a) forging `[STRACE]` stderr lines, (b) 0-launch round, (c) computing only on Pass 1 correctness and running a 1-us dummy kernel on measured rounds, and (d) computing only on round 9 while skipping rounds 0..8 — are 100% caught and rejected by `referee_host.py` + `bench_audit` validation.
- [x] Cases with `inout` tensors or `restore_before_each_launch: true` preserve exact state restoration semantics and pass validation on both `"correctness"` and `"bench_audit"`.

**Verification:**
- [x] Tests pass: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m unittest evaluator/tests/test_trusted_bench_anticheat.py -v`
- [x] Build succeeds: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m py_compile evaluator/referee_host.py evaluator/trusted_bench.py`
- [x] Manual check: Verify `lm_head_tp2_pro` pre-staged `StackedDeviceTensor` median latency is `~2.85 ms` (`CV < 3%`) with `aicore_launches == 2` per round.

**Dependencies:** Task 1

**Files likely touched:**
- `evaluator/referee_host.py`
- `evaluator/trusted_bench.py`
- `evaluator/tests/test_trusted_bench_anticheat.py`

**Estimated scope:** Medium: 3 files

**Rollback strategy:** Delete `evaluator/referee_host.py`, `evaluator/trusted_bench.py`, and `evaluator/tests/test_trusted_bench_anticheat.py`.

---

## Task 3: Wire referee timing and post-poisoning validation into `candidate_execution.py`

**Description:** Update `evaluator/timing_policy.py` (`POLICY_VERSION = "ptobench-execution-boundary-opt-v1"`), `evaluator/candidate_execution.py` (`Validation` phase-tagged tracking `{"correctness", "bench_audit"}`, mounting `/ptobench/trusted/libptobench_referee.so` RO + `/ptobench/referee.sock`, setting `LD_PRELOAD` in `clean` mode, and overwriting Worker-reported `samples_effective_us`/medians/speedup with `RefereeHost` authoritative samples), and `evaluator/workflow.py` (`prepare_ref` & `evaluate_candidate` integration while keeping `profile` mode clean of referee preload conflicts).

**Acceptance criteria:**
- [x] `isolated_evaluate` ignores spoofed latency values in `/ptobench/result/summary.json` and computes `samples_effective_us`, `median_effective_us`, `mean_effective_us`, and `speedup` exclusively from `RefereeHost`.
- [x] `isolated_evaluate` fails closed (`passed=False`) unless `Validation` receives passing comparisons for both `"correctness"` and `"bench_audit"` phases on every declared `fixture_id` in `clean` mode.
- [x] `ptobench profile` (`runtime`/`pmu`/`compiler`/`combined`) continues to produce swimlane, PMU, and compiler diagnostic artifacts without regressions.

**Verification:**
- [x] Tests pass: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m unittest discover -s evaluator/tests -p "test_*execution*.py" -v`
- [x] Build succeeds: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m py_compile evaluator/timing_policy.py evaluator/candidate_execution.py evaluator/workflow.py`
- [x] Manual check: Run `evaluate.py` in isolated sandbox mode (`PTOBENCH_SANDBOX=1`) on one L2 Case and one L3 Case against a temporary `opt`-certified fixture dir and confirm `filesystem_policy.json` has RO `/ptobench/trusted/libptobench_referee.so` and zero `fixtures/*/out` mounts.

**Dependencies:** Task 1, Task 2

**Files likely touched:**
- `evaluator/timing_policy.py`
- `evaluator/candidate_execution.py`
- `evaluator/workflow.py`
- `evaluator/worker_startup.py`
- `evaluator/tests/test_isolated_referee_integration.py`

**Estimated scope:** Medium: 5 files

**Rollback strategy:** `git checkout -- evaluator/timing_policy.py evaluator/candidate_execution.py evaluator/workflow.py evaluator/worker_startup.py` and remove `evaluator/tests/test_isolated_referee_integration.py`.

---

## Checkpoint 1: After Tasks 1–3 (Trusted Referee & Multi-Card Anti-Cheat Foundation)
- [x] All unit and integration tests in `evaluator/tests/` pass under `.venv-official/bin/python`
- [x] `libptobench_referee.so` builds cleanly and accurately measures both single-card (L2) and TP2 multi-card (L3) hardware execution windows
- [x] All 4 anti-cheat test cases (forged `[STRACE]`, 0-launch, stale round-0 output cache, asymmetric round-skip) fail closed as expected
- [x] Host `environments/LOCK.json` verification (`inspect_environment.py`) passes 100% untouched

---

## Phase 2: Full-Stack Switches, IR Override & Per-Case Toolchain Overlays

## Task 4: Expand `tuning.py` to Schema v2 across all four compiler/runtime layers

**Description:** Upgrade `evaluator/tuning.py` and `evaluator/common.py` on `opt` so `candidate/tuning.json` accepts both legacy v1 flat keys and full-stack Schema v2 controls across PyPTO (`memory_planner`, `enable_pypto_l0c_double_buffer`, `analyze_auto_scopes_for_deps`, `runtime`, `verification_level`, `emit_source_loc`, `disabled_passes`), `ptoas_flags` (`v0.60` CLI flags with automatic `--enable-insert-sync` conflict resolution), `ccec_flags` / `ccec_aic_flags` / `ccec_aiv_flags` / `orch_cxx_flags`, `simpler` (`ring_task_window`, `ring_heap`, `ring_dep_pool`, L2+L3 `aicpu_thread_num`, `reset_persistent_windows`, bounded `runtime_env`), and `ir_override`, guarded by strict argv-token regex & denylist validation.

**Acceptance criteria:**
- [x] Legacy v1 `tuning.json` files validate identically to before (`tuning_defaults(case)` unchanged for baseline certification), while all 4 layers of v2 switches validate and project cleanly onto `RunConfig`, `DistributedConfig`, and `_ptobench_tuning_record`.
- [x] Unsafe flags (`-o`, `-I/etc`, `-fplugin=...`, `-include`, `--crash-diagnostics-dir=...`, shell metacharacters/whitespace, oversized `ring_heap > 16 GiB`, diagnostic profiling flags) raise `ValueError` before Candidate import.
- [x] `aicpu_thread_num` in `tuning.json` overrides both L2 `RunConfig.aicpu_thread_num` and L3 `DistributedConfig.aicpu_thread_num`.

**Verification:**
- [x] Tests pass: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m unittest evaluator/tests/test_tuning_v2.py -v`
- [x] Build succeeds: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m py_compile evaluator/tuning.py evaluator/common.py`
- [x] Manual check: Validate sample `tuning.json` payloads exercising `--enable-graph-sync-solver`, `-mllvm -cce-aicore-misched=3`, `runtime="host_build_graph"`, and `ring_heap` on both L2 and L3 Case configs.

**Dependencies:** Task 3

**Files likely touched:**
- `evaluator/tuning.py`
- `evaluator/common.py`
- `evaluator/tests/test_tuning_v2.py`

**Estimated scope:** Medium: 3 files

**Rollback strategy:** `git checkout -- evaluator/tuning.py evaluator/common.py` and remove `evaluator/tests/test_tuning_v2.py`.

---

## Task 5: Add `.benchmark_outputs/latest_ir/` mirroring and SHA-256 `.pto`/`.cce` override replay

**Description:** Create `evaluator/ir_override.py` and wire it into `evaluator/workflow.py` and `evaluator/session_actions.py`. Every `evaluate`/`profile` mirrors readable compiled IR (`ptoas/*.pto`, `ptoas/*.cpp`, `kernels/{aic,aiv}/*.cpp`, `orchestration/*`, `next_levels/**`, `*_meta.json`, `report/*`) to `.benchmark_outputs/latest_ir/`. When `candidate/ir_override/` is enabled (`artifact` or `patch` mode), `ir_override.py` uses `ir_manifest.json` SHA-256 content hashes (immune to copy `mtime` drift!) to either re-run `ptoas v0.60` (with `tuning.ptoas_flags`) on modified `.pto` files or preserve hand-edited `kernels/{aic,aiv}/*.cpp` & `orchestration/*` directly, invalidating `.o/.so` caches and executing via `golden.runner.run(..., runtime_dir=...)`.

**Acceptance criteria:**
- [x] After `evaluate`, `.benchmark_outputs/latest_ir/` contains readable `.pto` and `.cpp` files without binary `.so`/`.o` clutter.
- [x] Hand-editing `ptoas/<unit>.pto` in `candidate/ir_override/artifact/` triggers `ptoas` regeneration with custom `ptoas_flags`, whereas hand-editing `kernels/aiv/<func>.cpp` (e.g., inserting a comment/intrinsic) skips `ptoas` and compiles the edited `.cpp` straight through `ccec` — even after copying `candidate/` to a fresh directory with reset `mtime`s.
- [x] Both L2 single-card (`moe_combine_pro`) and L3 multi-card (`lm_head_tp2_pro` `next_levels/`) artifact overrides pass correctness and referee timing.

**Verification:**
- [x] Tests pass: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m unittest evaluator/tests/test_ir_override.py -v`
- [x] Build succeeds: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m py_compile evaluator/ir_override.py evaluator/workflow.py evaluator/session_actions.py`
- [x] Manual check: Lock IR on `moe_combine_pro`, hand-edit `kernels/aiv/*.cpp`, copy tree to simulate `snapshot_000001`, run isolated `evaluate`, and verify the edited `.cpp` compiled into the executed `.elf`.

**Dependencies:** Task 3, Task 4

**Files likely touched:**
- `evaluator/ir_override.py`
- `evaluator/workflow.py`
- `evaluator/session_actions.py`
- `evaluator/tests/test_ir_override.py`

**Estimated scope:** Medium: 4 files

**Rollback strategy:** `git checkout -- evaluator/workflow.py evaluator/session_actions.py` and remove `evaluator/ir_override.py` and `evaluator/tests/test_ir_override.py`.

---

## Task 6: Wire `ptoas`/`ccec` flags and `pypto_python` + `pto_isa` overlays into worker startup

**Description:** Implement `evaluator/fullstack_hooks.py` and integrate with `evaluator/worker_startup.py` and `evaluator/candidate_execution.py` to: (1) inject `tuning.ptoas_flags`, `tuning.ccec_flags` / `ccec_aic_flags` / `ccec_aiv_flags` (updating `KernelCompiler.incore_compile_cache_token`!), `orch_cxx_flags`, and `disabled_passes` at Worker startup; (2) materialize sparse overlays for `candidate/toolchain/pypto_python/` (`0.0s` `PYTHONPATH` prepend) and `candidate/toolchain/pto_isa/` (merged header tree with Host-verified SHA-256 stamp in `worker.json`, bypassing `pto_isa.pin` check only when `candidate/toolchain/pto_isa/` is active).

**Acceptance criteria:**
- [x] Unmodified workspaces incur `0.00s` extra startup or compile overhead and keep strict `pto_isa.pin` verification.
- [x] Adding a sparse file under `candidate/toolchain/pypto_python/` or `candidate/toolchain/pto_isa/include/pto/...` takes effect inside isolated `evaluate` (including forked L3 child processes via `sitecustomize.py`) and records overlay SHA-256 provenance in `worker_execution.json`.
- [x] Custom `ptoas_flags` (including `--enable-graph-sync-solver` auto-dropping `--enable-insert-sync`) and `ccec_flags` (`-mllvm -cce-aicore-misched=3`) visibly reach `ptoas` and `ccec` invocations and invalidate stale kernel caches.

**Verification:**
- [x] Tests pass: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m unittest evaluator/tests/test_fullstack_hooks.py -v`
- [x] Build succeeds: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m py_compile evaluator/fullstack_hooks.py evaluator/worker_startup.py evaluator/candidate_execution.py`
- [x] Manual check: Verify `worker_execution.json` logs active `ptoas_flags`, `ccec_flags`, and `toolchain_overlays` SHA-256 digests.

**Dependencies:** Task 4, Task 5

**Files likely touched:**
- `evaluator/fullstack_hooks.py`
- `evaluator/worker_startup.py`
- `evaluator/candidate_execution.py`
- `evaluator/tests/test_fullstack_hooks.py`

**Estimated scope:** Medium: 4 files

**Rollback strategy:** `git checkout -- evaluator/worker_startup.py evaluator/candidate_execution.py` and remove `evaluator/fullstack_hooks.py` and `evaluator/tests/test_fullstack_hooks.py`.

---

## Task 7: Add incremental `simpler` C++ and delta `pypto_core` builders with host SHA-256 cache

**Description:** Create `evaluator/toolchain_builder.py` and wire into `evaluator/candidate_execution.py` and `evaluator/fullstack_hooks.py` to compile sparse C++ overlays in `candidate/toolchain/simpler/` (via redirected `RuntimeBuilder` with content-hash cache stamp; `~0.2–2.2s` incremental / `15s` cold) and `candidate/toolchain/pypto_cpp/` (delta `.cpp -> .o` with `-O2 -g0` + `-Wl,--strip-debug` link against read-only `/ptobench/toolchain_src/pypto_build/*.o`; `~21.8s` 1-file delta). Persist compiled binaries in a Host-owned content-SHA256 cache (`<session_root>/.trusted_toolchain_cache/<sha256>/`) mounted RO into subsequent Eval Workers and `finish` verification.

**Acceptance criteria:**
- [x] Editing 1 C++ file in `candidate/toolchain/simpler/` rebuilds `simpler` in `< 20s` cold (`< 3.5s` incremental in `.toolchain_build`), and the second `evaluate` with unchanged `candidate/toolchain/` hits `.trusted_toolchain_cache/<sha256>/` in `< 0.2s`.
- [x] Editing 1 C++ file in `candidate/toolchain/pypto_cpp/src/...` builds a working `~13 MiB` `pypto_core.cpython-310-aarch64-linux-gnu.so` in `< 30s` without modifying `/data1/home/ziruiwang/pypto-official-747e1e4b`.
- [x] Deleting `.trusted_toolchain_cache/` before `finalize_session` (`finish`) cleanly rebuilds the exact custom toolchain from `snapshots/snapshot_*/source/candidate/toolchain/` and reproduces PASS.

**Verification:**
- [x] Tests pass: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m unittest evaluator/tests/test_toolchain_builder.py -v`
- [x] Build succeeds: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m py_compile evaluator/toolchain_builder.py evaluator/fullstack_hooks.py evaluator/candidate_execution.py`
- [x] Manual check: Run `git -C /data1/home/ziruiwang/pypto-official-747e1e4b status --porcelain` and `inspect_environment.py` after test suite to confirm zero host mutation.

**Dependencies:** Task 6

**Files likely touched:**
- `evaluator/toolchain_builder.py`
- `evaluator/fullstack_hooks.py`
- `evaluator/candidate_execution.py`
- `evaluator/isolation.py`
- `evaluator/tests/test_toolchain_builder.py`

**Estimated scope:** Medium: 5 files

**Rollback strategy:** `git checkout -- evaluator/fullstack_hooks.py evaluator/candidate_execution.py evaluator/isolation.py` and remove `evaluator/toolchain_builder.py` and `evaluator/tests/test_toolchain_builder.py`.

---

## Checkpoint 2: After Tasks 4–7 (Full-Stack Openness & Reproducibility)
- [x] All 4 tuning layers, `.pto`/`.cce` overrides, and all 4 source overlay layers (`pypto_python`, `pto_isa`, `simpler`, `pypto_core`) pass end-to-end isolated evaluation tests
- [x] Untouched default Candidate runs incur `0.00s` extra toolchain build time
- [x] Snapshot creation + `finish` verification reproduces custom flags, IR overrides, and C++ toolchain overlays from `candidate/` alone without bloating snapshots with `.o`/`.so` caches

---

## Phase 3: Clean Bubblewrap Sandbox, Toolchain CLI & High-SNR Workspace

## Task 8: Mount leak-free `/ptobench/toolchain_src` and CPU compilers in Bubblewrap sandboxes

**Description:** Update `evaluator/isolation.py` and `evaluator/pi_shell_wrapper.py` to mount curated, read-only clean toolchain source subtrees at `/ptobench/toolchain_src/{pypto_python,pypto_cpp,pypto_build,pto_isa,simpler}` plus read-only CPU compiler binaries (`ptoas`, `ccec`, `ld.lld`, `aarch64-target-linux-gnu-g++`, `miniforge_root/lib`) in both `agent_command` and `pi_shell_wrapper.py` (`ptobench-shell`), while strictly excluding NPU `/dev/davinci*` in the Agent Sandbox and masking/omitting `sealed_assets/*/fixtures/*/out`, other Cases, `.git`, `pypto-official/{examples,tests,benchmarks,docs,scripts}`, `pto-isa/{kernels,demos,tests}`, and `simpler_setup/goldens`.

**Acceptance criteria:**
- [ ] Inside the Agent Bubblewrap sandbox (`ptobench-shell`), `ptoas --version`, `ccec --version`, and reading `/ptobench/toolchain_src/...` succeed, while `/dev/davinci*` is absent (`ls /dev/davinci*` fails).
- [ ] Automated sandbox leak audit confirms zero visibility of `sealed_assets`, other `cases/*`, `.git`, `modes/*/.env*`, `pypto-official/{examples,tests,benchmarks,docs}`, `pto-isa/{kernels,tests,demos}`, and `simpler_setup/goldens` inside both Agent and Eval Worker sandboxes.
- [ ] `isolation.check_available()` and existing filesystem isolation unit tests pass.

**Verification:**
- [ ] Tests pass: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m unittest evaluator/tests/test_sandbox_leak_audit.py -v`
- [ ] Build succeeds: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m py_compile evaluator/isolation.py evaluator/pi_shell_wrapper.py`
- [ ] Manual check: Inspect generated `filesystem_isolation.json` manifest to verify every mount is minimal and read-only except `workspaces` and `agent-sessions`.

**Dependencies:** Task 7

**Files likely touched:**
- `evaluator/isolation.py`
- `evaluator/pi_shell_wrapper.py`
- `evaluator/pi_file_guard.mjs`
- `evaluator/tests/test_sandbox_leak_audit.py`

**Estimated scope:** Medium: 4 files

**Rollback strategy:** `git checkout -- evaluator/isolation.py evaluator/pi_shell_wrapper.py evaluator/pi_file_guard.mjs` and remove `evaluator/tests/test_sandbox_leak_audit.py`.

---

## Task 9: Implement `ptobench-toolchain` CLI (`checkout`, `lock-ir`, `compile`, `build`, `status`)

**Description:** Create `evaluator/ptobench_toolchain.py` and mount it at `/ptobench/ptobench-toolchain` on `PATH` inside the Agent Sandbox (`isolation.py`). Subcommands: `status` (shows active overlays, IR override state, and `tuning.json` summary), `checkout <layer> <rel_path>` (copies clean upstream file(s) from `/ptobench/toolchain_src/<layer>` into `candidate/toolchain/<layer>/`), `diff [<layer>]` (shows unified diff vs `/ptobench/toolchain_src/`), `compile .` (runs 0-budget CPU-only `ir.compile` + `ptoas` + `ccec` check into `.toolchain_build/ir_preview/`), `lock-ir .` (populates `candidate/ir_override/artifact/` + `ir_manifest.json` from `.benchmark_outputs/latest_ir/` or `.toolchain_build/ir_preview/`), and `build <simpler|pypto-core> .` (runs local incremental C++ build into `.toolchain_build/`).

**Acceptance criteria:**
- [ ] `ptobench-toolchain compile .` compiles both `@pl.jit` (L2/L3) and `@pl.program` Candidates into `.toolchain_build/ir_preview/` inside the Agent Sandbox with `0` hardware-action budget consumed.
- [ ] `ptobench-toolchain checkout` rejects path traversal (`..`), symlinks, or unknown layers, and `ptobench-toolchain build simpler .` achieves `< 3.5s` incremental rebuilds on a 1-file edit.
- [ ] `ptobench-toolchain lock-ir .` produces a ready-to-edit `candidate/ir_override/artifact/` + `ir_manifest.json` that immediately passes `ptobench evaluate .`.

**Verification:**
- [ ] Tests pass: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m unittest evaluator/tests/test_ptobench_toolchain_cli.py -v`
- [ ] Build succeeds: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m py_compile evaluator/ptobench_toolchain.py evaluator/isolation.py`
- [ ] Manual check: Run `ptobench-toolchain --help`, `compile .`, `lock-ir .`, `checkout pto-isa include/pto/npu/a2a3/TAdd.hpp`, and `diff` inside a sandboxed test workspace.

**Dependencies:** Task 7, Task 8

**Files likely touched:**
- `evaluator/ptobench_toolchain.py`
- `evaluator/isolation.py`
- `evaluator/toolchain_builder.py`
- `evaluator/tests/test_ptobench_toolchain_cli.py`

**Estimated scope:** Medium: 4 files

**Rollback strategy:** `git checkout -- evaluator/isolation.py evaluator/toolchain_builder.py` and remove `evaluator/ptobench_toolchain.py` and `evaluator/tests/test_ptobench_toolchain_cli.py`.

---

## Task 10: Add `TOOLCHAIN_GUIDE.md`, update `CANDIDATE_EXCLUDES`, and adapt `modes/basic` prompt

**Description:** Update `evaluator/workspace.py` to: (1) add `.toolchain_build` to `CANDIDATE_EXCLUDES` (preventing local build caches from entering `candidate/` manifests/snapshots even if placed under `candidate/`), (2) write `.benchmark_context/TOOLCHAIN_GUIDE.md` (`~120` lines) with concise recipes for `tuning.json` v2 switches, `.pto`/`.cce` IR overrides, sparse `toolchain/` overlays, and 0-budget `ptobench-toolchain compile/build`, and (3) add a concise full-stack pointer in `.benchmark_context/README.md` and `modes/basic/prompt.py` (keeping `basic` strictly free of Wiki/Perfetto/PTOAnalyzer knowledge).

**Acceptance criteria:**
- [ ] Newly created and forked workspaces contain read-only `.benchmark_context/TOOLCHAIN_GUIDE.md` (`<= 160` lines) and zero extra files in `candidate/` beyond the seed + `tuning.json`.
- [ ] `.toolchain_build` is excluded from `workspace.source_manifest()` and `copy_candidate_tree()`.
- [ ] `modes/basic/prompt.py` informs the Agent of `TOOLCHAIN_GUIDE.md` and `ptobench-toolchain` in `<= 3` concise sentences without altering budget rules or injecting external domain knowledge.

**Verification:**
- [ ] Tests pass: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m unittest discover -s evaluator/tests -p "test_*workspace*.py" -v`
- [ ] Build succeeds: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m py_compile evaluator/workspace.py modes/basic/prompt.py`
- [ ] Manual check: Initialize a session workspace for `deepseek_v4.moe_combine_pro` and inspect `.benchmark_context/README.md`, `.benchmark_context/TOOLCHAIN_GUIDE.md`, and `prompt.txt`.

**Dependencies:** Task 8, Task 9

**Files likely touched:**
- `evaluator/workspace.py`
- `modes/basic/prompt.py`
- `evaluator/tests/test_workspace_fullstack_guide.py`

**Estimated scope:** Small-Medium: 3 files

**Rollback strategy:** `git checkout -- evaluator/workspace.py modes/basic/prompt.py` and remove `evaluator/tests/test_workspace_fullstack_guide.py`.

---

## Checkpoint 3: After Tasks 8–10 (Sandbox Cleanliness & Agent Ergonomics)
- [ ] Full `evaluator/tests/` unit test suite passes (`0` failures)
- [ ] Sandbox leak audit verifies zero exposure of golden outputs, `.git`, other Cases, `.env*`, or upstream examples/tests/benchmarks
- [ ] Agent workspace starts completely clean (`candidate/candidate.py` + `candidate/tuning.json` only) with `TOOLCHAIN_GUIDE.md` and working `ptobench-toolchain` CPU compile/override commands

---

## Phase 4: `opt` Branch Baseline Isolation & Resumable Runner

## Task 11: Implement `rebuild_opt_baselines.py` and initialize `/data2/ziruiwang/ptobench/sealed_assets_opt`

**Description:** Create `evaluator/rebuild_opt_baselines.py` to: (1) `--init-sealed-root`: create `/data2/ziruiwang/ptobench/sealed_assets_opt` by hardlinking immutable `fixtures/*/in/*.pt`, `fixtures/*/out/*.pt`, `manifest.json`, `ref/`, `oracle/`, `official/`, and `evaluate.py` from `/data2/ziruiwang/ptobench/sealed_assets` (`0 GiB` duplicate tensor disk usage; `dev`/`clean` `/data2/ziruiwang/ptobench/sealed_assets` never mutated); (2) run `Ref` (`sealed/ref/ref_npu.py`) with unmodified default toolchain + Case default `compiler_tuning` under the new external `libptobench_referee.so` timer (`warmup=5, iterations=10`), validating against existing sealed `fixtures/*/out/*.pt` (`--timing-only`, skipping multi-hour CPU `oracle.py` recomputation), writing new-inode `ref_performance.json` & `certification.json` into `sealed_assets_opt`, recording `opt_baseline_ledger.jsonl` (`--resume` supported), and optionally syncing metadata JSONs to repo `sealed_assets/` on `opt` (`--sync-repo-metadata`). Update `common.sealed_root()` default fallback if needed while honoring `PTOBENCH_SEALED_ROOT`.

**Acceptance criteria:**
- [ ] `--init-sealed-root` creates `/data2/ziruiwang/ptobench/sealed_assets_opt` sharing hardlinked `.pt` fixture inodes with `/data2/ziruiwang/ptobench/sealed_assets`, while writing `ref_performance.json` / `certification.json` creates distinct inodes (`st_ino` differs from `/data2/ziruiwang/ptobench/sealed_assets`).
- [ ] Re-running `rebuild_opt_baselines.py --resume` skips already-certified `opt` Cases cleanly, and `--cases` runs an explicit comma-separated or file-listed subset.
- [ ] `/data2/ziruiwang/ptobench/sealed_assets` SHA-256 and mtime of `ref_performance.json` remain 100% unchanged after running `rebuild_opt_baselines.py`.

**Verification:**
- [ ] Tests pass: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m unittest evaluator/tests/test_rebuild_opt_baselines.py -v`
- [ ] Build succeeds: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m py_compile evaluator/rebuild_opt_baselines.py`
- [ ] Manual check: Dry-run / smoke-run `rebuild_opt_baselines.py` on 1 `profile_validation` Case and verify inode separation (`stat -c %i`) between `sealed_assets` and `sealed_assets_opt`.

**Dependencies:** Task 3, Task 4

**Files likely touched:**
- `evaluator/rebuild_opt_baselines.py`
- `evaluator/tests/test_rebuild_opt_baselines.py`

**Estimated scope:** Small: 2 files

**Rollback strategy:** Remove `evaluator/rebuild_opt_baselines.py`, `evaluator/tests/test_rebuild_opt_baselines.py`, and `/data2/ziruiwang/ptobench/sealed_assets_opt` if needed (`sealed_assets` is untouched).

---

## Checkpoint 4: After Task 11 (Isolated `opt` Baseline Pipeline)
- [ ] `/data2/ziruiwang/ptobench/sealed_assets_opt` initialized with `0 GiB` duplicate `.pt` overhead
- [ ] Original `/data2/ziruiwang/ptobench/sealed_assets` verified 100% unmodified
- [ ] Resumable `--timing-only` `opt` baseline certification passes Session preflight end-to-end

---

## Phase 5: 4 Representative Cases Same-Condition Re-Test & Capability Audit

## Task 12: Rebuild and certify `opt` baselines for the 4 representative `E1` target Cases

**Description:** Run `evaluator/rebuild_opt_baselines.py` against `/data2/ziruiwang/ptobench/sealed_assets_opt` (and `--sync-repo-metadata` on `opt`) for the 4 mandatory acceptance Cases (`deepseek_v4.moe_combine_pro`, `deepseek_v3_2.deepseek_v3_2_decode_front_scope4_full`, `deepseek_v4.lm_head_tp2_pro`, `deepseek_v4.decode_o_proj_grouped`), verifying correctness against sealed `out/*.pt`, sample stability (`CV`), and `pto-launcher` Session preflight readiness.

**Acceptance criteria:**
- [ ] All 4 target Cases pass `Ref` correctness and external referee timing (`10` measured rounds after `5` warmups, `CV < 5%`) and publish `status: "ready"` in `sealed_assets_opt/<case>/{ref_performance,certification}.json`.
- [ ] Baseline comparison ledger records `old_strace_median_us` vs `new_referee_median_us` for all 4 Cases (`moe_combine_pro`, `deepseek_v3_2_decode_front_scope4_full`, `lm_head_tp2_pro` TP2, `decode_o_proj_grouped`).
- [ ] Session preflight (`launcher.preflight`) passes on all 4 Cases with `PTOBENCH_SEALED_ROOT=/data2/ziruiwang/ptobench/sealed_assets_opt`.

**Verification:**
- [ ] Tests pass: `PTOBENCH_SEALED_ROOT=/data2/ziruiwang/ptobench/sealed_assets_opt PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python evaluator/verify_tuning.py --help` (and custom 4-case preflight check)
- [ ] Build succeeds: `PTOBENCH_SEALED_ROOT=/data2/ziruiwang/ptobench/sealed_assets_opt PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python evaluator/rebuild_opt_baselines.py --cases deepseek_v4.moe_combine_pro,deepseek_v3_2.deepseek_v3_2_decode_front_scope4_full,deepseek_v4.lm_head_tp2_pro,deepseek_v4.decode_o_proj_grouped --resume --sync-repo-metadata`
- [ ] Manual check: Inspect the 4 generated `ref_performance.json` files and confirm `timing_policy.version == "ptobench-execution-boundary-opt-v1"`.

**Dependencies:** Task 10, Task 11

**Files likely touched:**
- `sealed_assets/deepseek_v4/moe_combine_pro/ref_performance.json`
- `sealed_assets/deepseek_v3_2/deepseek_v3_2_decode_front_scope4_full/ref_performance.json`
- `sealed_assets/deepseek_v4/lm_head_tp2_pro/ref_performance.json`
- `sealed_assets/deepseek_v4/decode_o_proj_grouped/ref_performance.json`

**Estimated scope:** Medium: 4 metadata pairs (plus corresponding `certification.json` in `sealed_assets_opt/`)

**Rollback strategy:** `git checkout -- sealed_assets/` to restore pre-`opt` repo JSONs; `/data2/ziruiwang/ptobench/sealed_assets` was never touched.

---

## Task 13: Execute same-condition `E1_opt_basic__deepseek-flash` optimization runs on all 4 Cases

**Description:** Create the 4 experiment YAML configs under `ptobench_40/configs/E1_opt_basic__deepseek-flash/` (`03_deepseek_v4.decode_o_proj_grouped.yaml`, `04_deepseek_v4.moe_combine_pro.yaml`, `06_deepseek_v3_2.deepseek_v3_2_decode_front_scope4_full.yaml`, `08_deepseek_v4.lm_head_tp2_pro.yaml`) and the resumable launcher script `ptobench_40/run_E1_opt_basic__deepseek-flash.sh` strictly matching `E1_basic__deepseek-flash` (`mode: basic`, `backend: pi`, `LLM_MODEL=deepseek-flash`, `LLM_API=openai-responses`, `LLM_REASONING=high`, `max_hardware_actions: 60`, `finish_actions: 1`, `PTOBENCH_SEALED_ROOT=/data2/ziruiwang/ptobench/sealed_assets_opt`, `PTOBENCH_SANDBOX=1`), and execute all 4 Cases sequentially on idle NPUs.

**Acceptance criteria:**
- [ ] Preflight confirms `LLM_MODEL=deepseek-flash`, `LLM_API=openai-responses`, `LLM_REASONING=high` in `modes/basic/.env` without printing any secret/API key.
- [ ] All 4 Cases complete cleanly (`status == "completed"`, `final_integrity_passed == true`, `final_verified_correctness == "passed"`) and record rows in `ptobench_40/logs/E1_opt_basic__deepseek-flash.jsonl`.
- [ ] `finish` final verification passes both `"correctness"` and `"bench_audit"` referee validations on all 4 Cases (including TP2 multi-card `lm_head_tp2_pro`).

**Verification:**
- [ ] Tests pass: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -c "import json, pathlib; rows=[json.loads(l) for l in pathlib.Path('ptobench_40/logs/E1_opt_basic__deepseek-flash.jsonl').read_text().splitlines() if l.strip()]; assert len(rows)==4 and all(r['final_status']=='completed' and r['correctness']=='passed' for r in rows)"`
- [ ] Build succeeds: `bash -n ptobench_40/run_E1_opt_basic__deepseek-flash.sh`
- [ ] Manual check: Verify `final_result.json` and `snapshots/` exist and pass `integrity.check_only` for each of the 4 session roots.

**Dependencies:** Task 10, Task 12

**Files likely touched:**
- `ptobench_40/run_E1_opt_basic__deepseek-flash.sh`
- `ptobench_40/configs/E1_opt_basic__deepseek-flash/03_deepseek_v4.decode_o_proj_grouped.yaml`
- `ptobench_40/configs/E1_opt_basic__deepseek-flash/04_deepseek_v4.moe_combine_pro.yaml`
- `ptobench_40/configs/E1_opt_basic__deepseek-flash/06_deepseek_v3_2.deepseek_v3_2_decode_front_scope4_full.yaml`
- `ptobench_40/configs/E1_opt_basic__deepseek-flash/08_deepseek_v4.lm_head_tp2_pro.yaml`

**Estimated scope:** Medium: 5 gitignored experiment config/runner files

**Rollback strategy:** Remove `ptobench_40/configs/E1_opt_basic__deepseek-flash/` and `ptobench_40/run_E1_opt_basic__deepseek-flash.sh` (original `E1_basic__deepseek-flash` logs/runs remain untouched).

---

## Task 14: Build `audit_opt_runs.py` and generate the 4-Case comparison and capability-usage report

**Description:** Create `evaluator/audit_opt_runs.py` to compare `ptobench_40/summary/E1_basic__deepseek-flash_paused_16cases.json` against `E1_opt_basic__deepseek-flash` across all 4 Cases and inspect every `staging/action_*`, `snapshots/snapshot_*`, `final/workspace`, and `agent/native/*.jsonl` session transcript to audit capability usage, outputting `ptobench_40/summary/E1_opt_vs_E1_basic_4cases.json` and `reports/E1_opt_vs_E1_basic_4cases_report.md`.

**Acceptance criteria:**
- [ ] Report includes a side-by-side table for all 4 Cases comparing Old vs New Baseline (`us`), Old vs New Final Verified Latency (`us`), Old vs New Speedup (`x`), 4-Case Geomean Speedup, and Hardware Actions Used (`<= 60`).
- [ ] Report includes a per-Case Full-Stack Capability Audit detailing: (1) `tuning.json` v2 switches explored vs winning (`pypto`, `ptoas_flags`, `ccec_flags`, `simpler`), (2) `.pto` / `.cce/.cpp` / `orchestration` IR inspection & overrides (`ir_override/`), (3) `toolchain/` source modifications (`pypto_python`, `pypto_cpp`, `pto_isa`, `simpler`), and (4) local 0-budget `ptobench-toolchain` CLI usage counts.
- [ ] Zero API keys or sensitive `.env` values appear anywhere in the generated JSON or Markdown report.

**Verification:**
- [ ] Tests pass: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python -m unittest evaluator/tests/test_audit_opt_runs.py -v`
- [ ] Build succeeds: `PYTHONPATH=.:evaluator:evaluator/tests /data1/home/ziruiwang/pypto-lib/.venv-official/bin/python evaluator/audit_opt_runs.py --old-summary ptobench_40/summary/E1_basic__deepseek-flash_paused_16cases.json --new-ledger ptobench_40/logs/E1_opt_basic__deepseek-flash.jsonl --out-json ptobench_40/summary/E1_opt_vs_E1_basic_4cases.json --out-md reports/E1_opt_vs_E1_basic_4cases_report.md`
- [ ] Manual check: Review `reports/E1_opt_vs_E1_basic_4cases_report.md` for accuracy, completeness, and zero secret leakage.

**Dependencies:** Task 13

**Files likely touched:**
- `evaluator/audit_opt_runs.py`
- `evaluator/tests/test_audit_opt_runs.py`
- `ptobench_40/summary/E1_opt_vs_E1_basic_4cases.json`
- `reports/E1_opt_vs_E1_basic_4cases_report.md`

**Estimated scope:** Medium: 4 files

**Rollback strategy:** Remove `evaluator/audit_opt_runs.py`, `evaluator/tests/test_audit_opt_runs.py`, and the two generated summary/report files.

---

## Checkpoint 5: Complete (After Tasks 12–14)
- [ ] All unit, integration, anti-cheat, and sandbox leak tests pass
- [ ] All 4 representative `E1` Cases (including TP2 multi-card `lm_head_tp2_pro`) have certified `opt` baselines and completed 60-action `basic` (`deepseek-flash` / `high`) optimization runs
- [ ] Structured comparison & capability-usage audit report (`reports/E1_opt_vs_E1_basic_4cases_report.md`) confirms end-to-end closed-loop effectiveness
- [ ] Host `.venv-official` (`LOCK.json`) and `dev`/`clean` `/data2/ziruiwang/ptobench/sealed_assets` remain 100% untouched
