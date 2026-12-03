# 04_simpler — Simpler Runtime Documentation (Local Reading Edition)

Verified English technical documentation for the pinned local Simpler runtime
(`4e4d3a4ad1e54c1db3d50e72decc025a9075bfa0`) on Ascend 910B4 (`a2a3`, 20 AIC / 40 AIV, CANN 9.0.0).
A5-only, SIMT, CI/packaging, standalone test-runner, Chinese, historical postmortem, and
unshipped newer-branch pages are excluded. See [BASELINE](../BASELINE.md).

| Document | Local source evidence |
| --- | --- |
| [aicore-kernel-programming.md](aicore-kernel-programming.md) | `simpler_setup/_assets/src/a2a3/platform/onboard/aicore/inner_kernel.h`, `simpler_setup/_assets/src/a2a3/platform/include/aicore` |
| [aicore-task-progress.md](aicore-task-progress.md) | `simpler_setup/_assets/src/a2a3/platform/onboard/aicore/inner_kernel.h`, `simpler_setup/_assets/src/a2a3/runtime/tensormap_and_ringbuffer/runtime/async_wait.h` |
| [aicpu-kernel-launch-mechanisms.md](aicpu-kernel-launch-mechanisms.md) | `simpler_setup/_assets/src/common/aicpu_loader/README.md`, `simpler_setup/_assets/src/a2a3/platform/onboard/aicpu/kernel.cpp` |
| [buffer-abi.md](buffer-abi.md) | `simpler_setup/_assets/src/common/task_interface/buffer.h`, `simpler_setup/_assets/src/common/task_interface/tensor.h` |
| [callable-identity-registration.md](callable-identity-registration.md) | `simpler/callable_identity.py`, `simpler/task_interface.py` |
| [chip-level-arch.md](chip-level-arch.md) | `simpler_setup/_assets/src/a2a3/docs/runtimes.md`, `simpler_setup/_assets/src/a2a3/runtime/tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp` |
| [comm-domain.md](comm-domain.md) | `simpler/global_comm_domain.py`, `simpler/comm_provider.py` |
| [dfx/args-dump.md](dfx/args-dump.md) | `simpler_setup/tools/dump_viewer.py`, `simpler_setup/_assets/src/a2a3/platform/onboard/aicpu/kernel.cpp` |
| [dfx/backpressure-design.md](dfx/backpressure-design.md) | `simpler_setup/_assets/src/a2a3/platform/include/common/pmu_profiling.h`, `simpler_setup/_assets/src/a2a3/platform/include/common/platform_config.h` |
| [dfx/chip-swimlane-profiling.md](dfx/chip-swimlane-profiling.md) | `simpler_setup/tools/swimlane_converter.py`, `simpler_setup/_assets/src/a2a3/platform/include/aicore/aicore_profiling_state.h` |
| [dfx/core-swimlane-profiling.md](dfx/core-swimlane-profiling.md) | `simpler_setup/tools/core_swimlane.py`, `simpler_setup/_assets/src/a2a3/runtime/host_build_graph/docs/device_log_profiling.md` |
| [dfx/dep-gen.md](dfx/dep-gen.md) | `simpler_setup/tools/deps_viewer.py`, `simpler_setup/_assets/src/a2a3/platform/include/common/platform_config.h` |
| [dfx/device-phases.md](dfx/device-phases.md) | `simpler_setup/tools/scheduler_phase_records.py`, `simpler_setup/tools/phase_time_split.py` |
| [dfx/hbg-bind-phases.md](dfx/hbg-bind-phases.md) | `simpler_setup/tools/hbg_bind_phases.py` |
| [dfx/host-trace.md](dfx/host-trace.md) | `simpler_setup/tools/strace_timing.py`, `simpler_setup/_assets/src/a2a3/runtime/tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp` |
| [dfx/l2-timing.md](dfx/l2-timing.md) | `simpler_setup/tools/strace_timing.py`, `simpler_setup/_assets/src/a2a3/platform/include/common/kernel_args.h` |
| [dfx/pmu-profiling.md](dfx/pmu-profiling.md) | `simpler_setup/_assets/src/a2a3/platform/shared/aicpu/pmu_collector_aicpu.cpp`, `simpler_setup/_assets/src/a2a3/platform/include/common/pmu_profiling.h` |
| [dfx/profiling-config-naming.md](dfx/profiling-config-naming.md) | `simpler_setup/_assets/src/common/task_interface/profiling_config.h`, `simpler_setup/_assets/src/a2a3/runtime/tensormap_and_ringbuffer/docs/profiling_levels.md` |
| [dfx/profiling-framework.md](dfx/profiling-framework.md) | `simpler_setup/_assets/src/common/task_interface/profiling_config.h`, `simpler_setup/_assets/src/a2a3/runtime/tensormap_and_ringbuffer/docs/profiling_levels.md` |
| [dfx/profiling-name-map.md](dfx/profiling-name-map.md) | `simpler_setup/tools/deps_viewer.py`, `simpler_setup/tools/critical_path.py` |
| [dfx/sched-overhead-model.md](dfx/sched-overhead-model.md) | `simpler_setup/tools/sched_overhead_analysis.py`, `simpler_setup/_assets/src/a2a3/runtime/tensormap_and_ringbuffer/runtime/scheduler/scheduler_cold_path.cpp` |
| [dfx/scope-stats.md](dfx/scope-stats.md) | `simpler_setup/tools/scope_stats_plot.py`, `simpler_setup/_assets/src/a2a3/platform/include/common/kernel_args.h` |
| [directed-next-level-scheduling.md](directed-next-level-scheduling.md) | `simpler_setup/_assets/src/common/hierarchical/types.h`, `simpler_setup/_assets/src/common/hierarchical/orchestrator.h` |
| [dynamic-linking.md](dynamic-linking.md) | `simpler_setup/_assets/src/common/utils/elf_build_id.h`, `simpler_setup/_assets/src/common/aicpu_loader/README.md` |
| [hardware/cache-coherency.md](hardware/cache-coherency.md) | `simpler_setup/_assets/src/a2a3/docs/hardware.md`, `simpler_setup/_assets/src/a2a3/docs/platform.md` |
| [hardware/chip-architecture.md](hardware/chip-architecture.md) | `simpler_setup/_assets/src/a2a3/docs/hardware.md`, `simpler_setup/_assets/src/a2a3/platform/include/common/platform_config.h` |
| [hardware/mmio-performance.md](hardware/mmio-performance.md) | `simpler_setup/_assets/src/a2a3/platform/shared/aicpu/platform_regs.cpp` |
| [hbg-host-data-access.md](hbg-host-data-access.md) | `simpler_setup/_assets/src/a2a3/runtime/host_build_graph/docs/SCALAR_DATA_ACCESS.md`, `simpler_setup/_assets/src/a2a3/runtime/host_build_graph/docs/RUNTIME_LOGIC.md` |
| [hierarchical-level-runtime.md](hierarchical-level-runtime.md) | `simpler_setup/_assets/src/common/hierarchical`, `simpler/worker_level.py` |
| [l3-l2-message-queue.md](l3-l2-message-queue.md) | `simpler_setup/_assets/src/common/platform/include/aicpu/worker_chip_message_queue.h`, `simpler/worker_chip_message_queue.py` |
| [l3-l2-orch-comm.md](l3-l2-orch-comm.md) | `simpler_setup/_assets/src/common/platform/include/aicpu/worker_chip_orch_endpoint.h`, `simpler/worker_chip_orch_comm.py` |
| [logging.md](logging.md) | `simpler_setup/_assets/src/common/log/include`, `simpler/_log.py` |
| [manual-scope.md](manual-scope.md) | `simpler_setup/_assets/src/a2a3/runtime/tensormap_and_ringbuffer/docs/RUNTIME_LOGIC.md`, `simpler_setup/_assets/src/a2a3/runtime/tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp` |
| [orchestrator.md](orchestrator.md) | `simpler_setup/_assets/src/common/hierarchical/orchestrator.h`, `simpler/orchestrator.py` |
| [run-pipeline.md](run-pipeline.md) | `simpler_setup/_assets/src/common/worker/pipeline_contract.h`, `simpler_setup/_assets/src/common/worker/chip_run_lane.cpp` |
| [scheduler.md](scheduler.md) | `simpler_setup/_assets/src/a2a3/runtime/tensormap_and_ringbuffer/runtime/scheduler/scheduler_dispatch.cpp`, `simpler_setup/_assets/src/common/hierarchical/scheduler.h` |
| [task-flow.md](task-flow.md) | `simpler_setup/_assets/src/common/task_interface/task_args.h`, `simpler_setup/_assets/src/common/task_interface/callable.h` |
| [tensormap-and-ringbuffer-a2a3.md](tensormap-and-ringbuffer-a2a3.md) | `simpler_setup/_assets/src/a2a3/runtime/tensormap_and_ringbuffer/docs/RUNTIME_LOGIC.md`, `simpler_setup/_assets/src/a2a3/runtime/tensormap_and_ringbuffer/runtime/runtime_types.h` |
| [tpush-tpop.md](tpush-tpop.md) | `simpler_setup/_assets/src/a2a3/platform/docs/tpush-tpop-sim.md`, `simpler_setup/_assets/src/a2a3/platform/sim/aicore/kernel.cpp` |
| [troubleshooting/a2a3-507899-aicpu-shared-so-fault.md](troubleshooting/a2a3-507899-aicpu-shared-so-fault.md) | `simpler_setup/_assets/src/a2a3/platform/onboard/host/device_runner.h`, `simpler_setup/_assets/src/common/aicpu_loader/README.md` |
| [troubleshooting/a2a3-scheduling-tails.md](troubleshooting/a2a3-scheduling-tails.md) | `simpler_setup/_assets/src/a2a3/runtime/tensormap_and_ringbuffer/runtime/scheduler/scheduler_dispatch.cpp` |
| [troubleshooting/a2a3-worker-retirement.md](troubleshooting/a2a3-worker-retirement.md) | `simpler_setup/_assets/src/a2a3/platform/shared/aicpu/platform_regs.cpp`, `simpler_setup/_assets/src/common/worker/chip_worker.cpp` |
| [troubleshooting/aicore-retirement-recovery.md](troubleshooting/aicore-retirement-recovery.md) | `simpler_setup/_assets/src/a2a3/platform/include/common/platform_config.h`, `simpler_setup/_assets/src/common/worker/chip_worker.cpp` |
| [troubleshooting/device-error-codes-aicore-fault.md](troubleshooting/device-error-codes-aicore-fault.md) | `simpler_setup/_assets/src/common/runtime_status/error_log.h`, `simpler_setup/_assets/src/common/runtime_status/error_names.h` |
| [troubleshooting/device-error-codes-capacity.md](troubleshooting/device-error-codes-capacity.md) | `simpler_setup/_assets/src/common/runtime_status/error_names.h`, `simpler_setup/_assets/src/common/runtime_status/error_log.h` |
| [troubleshooting/device-error-codes-stall.md](troubleshooting/device-error-codes-stall.md) | `simpler_setup/_assets/src/common/runtime_status/error_names.h`, `simpler_setup/_assets/src/common/runtime_status/error_log.h` |
| [troubleshooting/local-timeout-defaults.md](troubleshooting/local-timeout-defaults.md) | `simpler_setup/_assets/src/common/platform/include/host/acl_error_log.h`, `simpler_setup/_assets/src/common/worker/chip_worker.cpp` |
| [reference/api-orchestrator.md](reference/api-orchestrator.md) | `simpler/orchestrator.py` |
| [reference/api-task-interface.md](reference/api-task-interface.md) | `simpler/task_interface.py` |
| [reference/api-worker.md](reference/api-worker.md) | `simpler/worker.py` |
| [reference/python-api.md](reference/python-api.md) | `simpler/worker.py`, `simpler/orchestrator.py` |
| [war-anti-dependency.md](war-anti-dependency.md) | `simpler_setup/_assets/src/a2a3/runtime/tensormap_and_ringbuffer/docs/RUNTIME_LOGIC.md`, `simpler_setup/_assets/src/a2a3/runtime/tensormap_and_ringbuffer/runtime` |
| [worker-manager.md](worker-manager.md) | `simpler_setup/_assets/src/common/worker/chip_worker.cpp`, `simpler/worker.py` |
