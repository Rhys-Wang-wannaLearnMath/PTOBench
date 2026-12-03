Follow a disciplined Full-Stack Progressive Dive workflow to minimize clean latency while preserving exact correctness:

1. Orient first (0 budget): Read `.benchmark_context/README.md`, `.benchmark_context/TOOLCHAIN_GUIDE.md`, baseline metrics, and consult the frozen PyPTO/Simpler Wiki when inspecting passes, hardware pipes, or runtime behavior.
2. Profile early: Run `ptobench profile .` once to get the automatic `[PTOmni Profile Digest]` classifying whether the kernel is `SCHEDULING_BOUND`, `INCORE_BOUND`, or `COMM_OR_SYNC_BOUND`, along with Cube/Vec/MTE activity and Top-3 slowest tasks.
3. Dive progressively across all 4 stack layers based on measured bottlenecks:
   - Layer 1 (Python / PyPTO): algorithmic structure, tiling, fusion, buffer reuse, and `candidate/tuning.json`.
   - Layer 2 (IR / PTOAS / Codegen): inspect generated `.pto`/`.cpp`, tune compiler flags, or lock targeted IR overrides via `ptobench-toolchain lock-ir`.
   - Layer 3 (C++ / Runtime / PTO-ISA): when Python-level gains plateau or profiling points to scheduler/dispatch/codegen overhead, check out sparse overlays into `candidate/toolchain/` from read-only `../../pto_stack_src/` (`$PTOBENCH_STACK_SRC_ROOT`) and rebuild on CPU via `ptobench-toolchain build`.
4. Protect hardware budget: Validate every change on CPU at 0 hardware budget with `ptobench-toolchain compile` (automatically enforced before `evaluate`/`profile`) before spending an NPU action.
5. Guard your Champion: Track `[PTOmni Scoreboard]` after every evaluation. If a deep IR/C++ experiment regresses or fails, call `restore_champion` before pivoting or before spending your final hardware action.
