> **Local reading edition:** 910B4 / CANN 9.0.0 / pinned PyPTO 747e1e4b / simpler 4e4d3a4a / PTOAS 0.60. See [environment and applicability](../environment-baseline/BASELINE.md).

# `simpler.worker`

Generated from the source. For the curated view — which `**config` keys `Worker` accepts, `CallConfig` defaults, and the argument-order footguns — see [Python API](04_simpler--reference--python-api.md).

## simpler.worker

Worker — unified factory for all hierarchy levels.

Callable identity is exposed as an opaque `CallableHandle` returned by `Worker.register(callable)`. L2 `Worker.run` and hierarchical `Orchestrator.submit_next_level` / `submit_sub` consume handles, never raw `ChipCallable` objects. L3+ `Worker.run` keeps the existing raw Python orchestration-function entry point; that function captures handles and submits them through the Orchestrator. L≥3 targets resolve the handle's stable SHA-256 digest to a private L2-side slot; later Python registrations are serialized and sent through the mailbox control plane.

Usage::

```
# L2: one NPU chip
w = Worker(level=2, device_id=8, platform="a2a3", runtime="tensormap_and_ringbuffer")
w.init()
chip_handle = w.register(chip_callable)                 # L2 may register pre or post init()
w.run(chip_handle, chip_args, config)
w.close()

# L3: multiple chips + SubWorkers, auto-discovery in init()
w = Worker(level=3, device_ids=[8, 9], num_sub_workers=2,
           platform="a2a3", runtime="tensormap_and_ringbuffer")
chip_handle = w.register(chip_callable)                 # ChipCallable, before init()
sub_handle  = w.register(lambda args: postprocess())    # Python sub, before init()
w.init()

def my_orch(orch, args, cfg):
    r = orch.submit_next_level(chip_handle, chip_args_ptr, cfg, worker=0)
    orch.submit_sub(sub_handle, sub_args)

w.run(my_orch, my_args, my_config)
w.close()

# L4: recursive composition — L3 Workers as children
l3 = Worker(level=3, device_ids=[8, 9], num_sub_workers=1,
            platform="a2a3", runtime="tensormap_and_ringbuffer")
w4 = Worker(level=4, num_sub_workers=1)
l3_handle = w4.register(my_l3_orch)
verify_handle = w4.register(lambda args: verify())
l3_worker_id = w4.add_worker(l3)
w4.init()

def my_l4_orch(orch, args, config):
    orch.submit_next_level(l3_handle, chip_args, config, worker=l3_worker_id)
    orch.submit_sub(verify_handle)

w4.run(my_l4_orch)
w4.close()
```

### RemoteCallable `dataclass`

Import-path descriptor for a parent-facing remote L3 callable.

#### module `property`

```
module: str
```

Module half of the `module:qualname` target.

#### qualname `property`

```
qualname: str
```

Qualified-name half of the `module:qualname` target.

### RemoteWorkerSpec `dataclass`

Describes a remote L3 worker to attach via `Worker.add_remote_worker`.

`transport` selects the data plane. The shipped daemon accepts only the host_tcp profile today.

### MpiL3GroupSpec `dataclass`

Describes L3 workers launched by one parent-owned `mpirun`.

`command_port_base`, `health_port_base`, `session_listen_hosts`, `connect_hosts`, `allow_wildcard_session_bind`, `ready_host`, and `ready_port` are accepted only for source compatibility with PR #1623. MPI groups ignore them and use the local named mailbox plus MPI collectives. Non-MPI `RemoteWorkerSpec` continues to use its TCP fields.

### CleanupJournal

Post-success resource cleanup journal shared by _teardown_ready_tree and _abort_hierarchical. Entries removed only after native free succeeds.

#### drive_kinds

```
drive_kinds(kinds: set[str])
```

Drive every retained entry whose resource kind is in `kinds`.

### InitCancelled

 Bases: `RuntimeError`

Raised from `Worker.init()` when a concurrent `close()` cancelled the startup epoch before it committed READY.

An ordinary `RuntimeError` — the init-owner thread is a normal caller, so the cancellation must be catchable by `except Exception`. Distinct from `_StartupCancelled`, which is signal-delivered inside a forked child.

### RunHandle

Completion handle returned by :meth:`Worker.submit`.

A handle owns the run's Python keepalives and keeps its Worker alive until the native completion fence has fired and run-owned resources are cleaned up. Waiting is idempotent; every waiter observes the same terminal result.

#### done `property`

```
done: bool
```

True after this run's native completion or a terminal error is cached.

A direct L2 query reports physical execution completion without observing errors or delivering Program outputs. Its explicit wait can include later work queued on the same streams. Hierarchical runs report semantic terminal completion. Cleanup finishes separately when wait returns; this property alone does not grant permission to reclaim resources.

#### wait

```
wait(timeout: float | None = None) -> None
```

Wait for completion, raising `TimeoutError` or the run's error.

#### result

```
result(timeout: float | None = None) -> None
```

Alias for :meth:`wait`; successful runs have no return value.

### PreparedSubmission

 Bases: `RunHandle`

One-shot native submission with the ordinary RunHandle completion contract.

Pass `native_handle` to a native adapter on the Python thread. The adapter retains a NativeSubmissionRef and calls submit from its framework queue. Cancel a prepared invocation if enqueue fails. wait()/Worker.close() retire owners; an unsubmitted, uncancelled invocation makes close time out safely. External tensor and stream owners belong in prepare_submission(keepalive=...).

#### safe_to_release `property`

```
safe_to_release: bool
```

Whether existing cleanup has discharged this call's external owner uses.

Independent of success: wait() still raises the original execution error. A timeout or unknown cleanup keeps this false until safe owner recovery.

#### cancel

```
cancel() -> bool
```

Cancel before native submit starts and attempt retirement.

True means submission was cancelled, not that cleanup succeeded. Check safe_to_release before dropping owners; failed retirement retains them for Worker.close(). False means the token was already consumed/cancelled. An exception is not proof that cancellation did not take effect: keep tracking the ticket until safe retirement or successful owner close.

### Worker

Unified worker for all hierarchy levels.

level=2: wraps the C++ ChipWorker (one NPU device). level=3: wraps the C++ Worker composite with ChipWorker×N + SubWorker×M, auto-created in init() from device_ids and num_sub_workers. level=4+: wraps the C++ Worker composite with Worker(level-1)×N as NEXT_LEVEL children + SubWorker×M. Children are added via add_worker() before init().

#### live_domains `property`

```
live_domains: dict[str, CommDomainHandle]
```

Read-only snapshot of currently-live dynamic CommDomain handles.

Useful for debugging. Mutating the returned dict has no effect; use `handle.release()` or `orch.release_domain(handle)` to free.

#### device_location `property`

```
device_location: BufferLocation
```

The current direct L2 device context, valid only in this process and incarnation.

This identifies a source context; obtaining it registers no Buffer. It is not an allocation-ownership grant; close follows this Worker's owned/borrowed policy.

#### aicpu_dlopen_count `property`

```
aicpu_dlopen_count: int
```

L2 only: number of distinct callable identities the AICPU has dlopened for.

Used by tests to assert that `register` + repeated `run(handle)` calls do not retrigger the AICPU dlopen for an already-seen identity. Returns 0 on non-L2 workers.

#### host_dlopen_count `property`

```
host_dlopen_count: int
```

L2 only: number of host-side orch SO dlopens (hbg variants).

Mirrors `aicpu_dlopen_count` for the host_build_graph path. Returns 0 on non-L2 workers or device-orch variants (trb).

#### run_stream_set_create_count `property`

```
run_stream_set_create_count: int
```

L2 only: number of AICore run streams the runner has created.

One AICPU + AICore pair serves every run for the runner's lifetime. The AICPU stream persists; the AICore stream is recreated when a new code upload makes it stale, and destroyed when an unproven completion retires it, so this advances per publication or unproven retirement rather than once per run or per pipeline slot. Returns 0 on non-L2 workers and on platforms whose runs use the persistent bootstrap stream pair (simulation, a5).

#### scheduler_runtime_mode `property`

```
scheduler_runtime_mode: int
```

L2 only: which device-side scheduler the most recent bind selected.

A5 `host_build_graph` publishes 5 for its AICore calendar. A zero value means this runtime has not published a scheduler mode. Pair it with `scheduler_mode_publish_count` to identify a fresh publication.

#### scheduler_mode_publish_count `property`

```
scheduler_mode_publish_count: int
```

L2 only: how many binds have published a scheduler selection.

#### unobserved_completed_run_count `property`

```
unobserved_completed_run_count: int
```

L2 only: recorded-complete calls whose result is not yet delivered.

Each holds its native carrier and, for Program, its staging, so this tracks host footprint where the pipeline depth does not -- the depth bounds concurrent execution, and a retired call leaves it so a slot can refill before its predecessor is waited on. It is deliberately uncapped: every entry is a result a live `RunHandle` still entitles its caller to. A rising value means handles are being held, not that anything leaked. A call a finalization already owns still counts, since that finalization has not returned the carrier yet.

Recorded, not probed: a call whose device work has finished stays uncounted until a poll or wait records it, so this is a lower bound on what the device has actually finished.

#### unobserved_completed_run_high_water `property`

```
unobserved_completed_run_high_water: int
```

L2 only: the largest `unobserved_completed_run_count` sampled.

Sampled when the backlog is counted -- every run preparation and every read of either property -- so a backlog that grows and drains entirely between two samples is not recorded. Monotonic, which is what makes it readable after a drain that has already emptied the live count.

#### add_remote_worker

```
add_remote_worker(spec: RemoteWorkerSpec) -> int
```

Register a remote L3 worker and return its NEXT_LEVEL worker id.

Must be called before `init()` — the topology freezes there — and only on a `level >= 4` parent. `spec.endpoint` is validated here rather than at activation, so a bad address fails before any process is forked; its host must be a numeric IPv4 address or `localhost`. IPv6 is not reachable here: the endpoint is parsed as a single `host:port` pair, so a literal carrying more than one colon is rejected before the numeric check runs (see `RemoteWorkerSpec`).

#### add_mpirun_worker_group

```
add_mpirun_worker_group(spec: MpiL3GroupSpec) -> tuple[int, ...]
```

Register L3 workers that will be launched by one parent-owned `mpirun`.

A single named mailbox is created for the group during `init()`. The returned ids remain exact NEXT_LEVEL targets, but all of them route through that group mailbox and the MPI collective dispatcher.

#### remote_malloc

```
remote_malloc(*, worker: int, nbytes: int) -> RemoteBufferHandle
```

Allocate `nbytes` on a started remote worker and return an owner handle.

`nbytes` must be positive. The target remote worker must already be started, so this is callable only after `init()`.

#### remote_free

```
remote_free(handle: RemoteBufferHandle) -> None
```

Free an owner remote allocation.

Idempotent: freeing an already-released handle is a no-op. Rejects imported handles (use `remote_release_import`) and `HOST_INLINE` handles, which are not remote allocations. If the buffer is still referenced by a live task slot or by an outstanding import, the free is recorded and deferred until those references drop rather than issued now.

#### remote_copy_to

```
remote_copy_to(handle: RemoteBufferHandle, host_ptr: Any, nbytes: int, *, offset: int = 0) -> None
```

Copy `nbytes` from host memory into an owner remote buffer.

Requires an owner handle, not an imported one. `offset + nbytes` must fall within `handle.nbytes`.

#### remote_copy_from

```
remote_copy_from(handle: RemoteBufferHandle, host_ptr: Any, nbytes: int, *, offset: int = 0) -> None
```

Copy `nbytes` out of an owner remote buffer into host memory.

Requires an owner handle, not an imported one. `offset + nbytes` must fall within `handle.nbytes`.

#### remote_export

```
remote_export(handle: RemoteBufferHandle, *, offset: int = 0, nbytes: int | None = None, access: str | int = 'readwrite', transport_profile: str = HOST_TCP_TRANSPORT_PROFILE) -> RemoteBufferExport
```

Export a range of an owner buffer so another worker can import it.

`nbytes=None` exports from `offset` to the end of the buffer. The requested `access` must be a subset of the handle's own access flags — an export can narrow permissions but never widen them.

#### remote_import

```
remote_import(exported: RemoteBufferExport, *, worker: int, access: str | int | None = None) -> RemoteBufferHandle
```

Import an exported buffer on `worker` and return an imported handle.

`access` defaults to the export's own flags. Rejects an export minted by a different `Worker` and one whose owner buffer has been freed.

#### remote_release_import

```
remote_release_import(handle: RemoteBufferHandle) -> None
```

Release an imported remote handle.

Idempotent, and rejects owner handles (use `remote_free`). Deferred while a live task slot still references it. Releasing the last import of a buffer whose owner already called `remote_free` completes that free.

#### register

```
register(target, *, workers: list[int] | None = None) -> CallableHandle
```

Register a callable for dispatch and return an opaque handle.

Integer execution slots remain private to the local target process. Submit APIs consume the returned handle and dispatch by its stable SHA-256 callable identity.

A post-init dynamic register re-validates eligibility against the frozen topology (`_eligible_target_need`), same as init().

#### unregister

```
unregister(handle_or_slot) -> None
```

Drop a `CallableHandle` from the registry and propagate cleanup.

Symmetric to `Worker.register` for the dynamic post-init path. The target-local resources become reusable for the next `register` call — the only practical way to keep a long-running worker under the `MAX_REGISTERED_CALLABLE_IDS` ceiling when JIT or plugin code churns through callables.

At L2, current-context refusal precedes handle/ref-count mutation and leaves the registration valid for retry in the required context.

Failure semantics (docs section 8): unregister is best-effort. If any chip child reports an error, the parent **warns and still pops the registry entry** — orch_so_table_ on the AICPU side will be overwritten on target-local resource reuse, and refusing to release a known-bad entry would just exhaust the resource space faster.

The last L2 registration remains valid while an ordinary run or prepared submission retains its use. Retry after safe retirement; physical device completion alone does not release the registration use.

Raises:

| Type | Description |
| --- | --- |
| `KeyError` | handle was never registered. |
| `RuntimeError` | the last registration still has an unretired L2 use. |

#### add_worker

```
add_worker(worker: Worker) -> int
```

Add a lower-level Worker as a NEXT_LEVEL child. Must be called before init().

The child Worker must NOT be init'd — init happens inside the forked child process (so the child's own children are forked in the right process tree). Returns this child's stable NEXT_LEVEL worker id.

#### init

```
init(prewarm_config: CallConfig | None = None, *, _startup_deadline: float | None = None, borrowed_context_generation: int | None = None) -> None
```

Initialize the worker and bring its whole subtree to READY.

For an L3+ worker `init` is the single startup submission point: it starts every local child (sub / chip / next-level), waits for the whole subtree — recursively, for L4+ — to publish INIT_READY, activates any remote L3 sessions, starts the C++ scheduler, and only then publishes READY in one atomic commit. It returns with the tree ready to run, or raises after a bounded rollback that reaps local children, including exec-mode chips, best-effort. A child wedged in native code past the deadline may be left behind (see the deferred un-reaped-child / nested-shm items). `run` / `create_buffer` / the remote register/memory APIs never trigger startup.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `prewarm_config` | `CallConfig \| None` | Optional CallConfig. When given, its ring sizing (`runtime_env.ring_task_window` / `ring_heap` / `ring_dep_pool`) is built + cached so the first `run` with the same sizing skips the (~800ms) cold prebuilt runtime-arena build. An L2 worker prewarms here; an L3+ worker prewarms each chip child during hierarchy startup, before it publishes INIT_READY. A no-op for runtimes without a prebuilt arena (host_build_graph). `None` (default) disables prewarm. | `None` |
| `borrowed_context_generation` | `int \| None` | Direct onboard L2 only. Nonzero caller-managed generation for the current RTS context. The caller keeps that context alive; close releases runtime resources without resetting the caller's device. | `None` |
| `_startup_deadline` | `float \| None` | Internal. Absolute `time.monotonic()` deadline inherited from a parent's startup epoch so a recursive descendant consumes the parent's remaining budget instead of restarting the timeout. `None` starts a fresh epoch. | `None` |

#### register_ccu_callable

```
register_ccu_callable(callable_handle)
```

Register a callable's CCU kernels in this Worker's comm context.

The operation is independent of any communication window. A later `allocate_domain(..., workspace_engines=("ccu",))` supplies the window used by a particular submission.

#### get_base_addr

```
get_base_addr(memory: str | None = None, *, coreid: int | None = None, worker_id: int = 0) -> FixedMemoryAddress
```

Return the start of an initialized WSE memory window.

Specify a Core ID for local application SRAM or `memory="global"` for configured global memory. At L3, `worker_id` selects the chip. Adding a byte offset produces an address usable with copy_to, copy_from and tensor().

#### malloc

```
malloc(size: int, *, exportable: bool = False) -> Buffer
```

Allocate device memory on this L2 worker's own chip; returns a DEVICE_MALLOC `Buffer`.

Name a task arg with `handle.tensor(shapes, dtype)` and release with `worker.free(handle)`. L3+ allocates child device memory with `alloc_child_tensor(worker_id, ...)` instead — a Worker is the only allocator, the Orchestrator never allocates.

exportable=True opts into onboard VMM storage. Its source allocation remains owned here; every external consumer lease must retire before free() or close().

#### alloc_child_tensor

```
alloc_child_tensor(worker_id: int, shapes: tuple[int, ...], dtype, *, exportable: bool = False) -> Buffer
```

Allocate device memory on next-level `worker_id` sized for `shapes` × `dtype`; returns a DEVICE_MALLOC `Buffer` (successor of `orch.malloc` + `child_memory`).

Called from within an orchestration fn (capture the Worker in the closure). The pointer is private to `worker_id`; name the arg with `handle.tensor(shapes, dtype)`, dispatch it only to that worker, and load host data with `copy_to`. Not auto-freed at end-of-task.

exportable=True opts into onboard VMM storage for a same-host external consumer. The controller retains this Worker until all consumer mappings and export leases retire.

#### export_buffer

```
export_buffer(buffer: Buffer | FixedMemoryAddress) -> BufferExport
```

Retain one consumer lease over a live, exportable allocation.

The controller holds this Worker alive and arranges computation/consumer ordering. A missing control confirmation retains the pending lease and prevents free/close.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `buffer` | `Buffer \| FixedMemoryAddress` | A complete live Buffer allocated by this Worker with exportable=True. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `BufferExport` | Same-host VMM metadata; the consumer maps its own device VA from the shareable handle. |

#### release_export

```
release_export(exported: BufferExport) -> None
```

Confirm consumer retirement and release its source lease.

Call only after external accesses finish, registrations are removed and consumer unmapping succeeds. If the control reply is lost, the lease remains outstanding. For BufferExportError.exported, first confirm the idempotent RETAIN before RELEASE. A timed-out mailbox retains its original payload until the matching reply arrives. Retirement reconciles that reply without replay; computation stays poisoned and the Worker must be closed before replacing it. A still-unresolved command keeps refusing.

#### check_exports_retired

```
check_exports_retired(buffer: Buffer | None = None) -> None
```

Reject release while any export, or an export of the selected buffer, remains live.

#### free

```
free(handle: Buffer | FixedMemoryAddress) -> None
```

Free a device `Buffer` allocated by `malloc` / `alloc_child_tensor`.

Refuses while any in-flight run still names this allocation, on the same terms as :meth:`release_buffer` and for the same reason: a dispatched task may still read or write those bytes, and with a successor's work enqueued early a predecessor's completion no longer bounds how long that stays true. The chip child refuses independently — it owns the address space and knows when the last consumer finished — so this is the early, cheap half of one rule, not the whole of it.

The operation lease is re-entrant, so an in-run `orch.free` that delegates here nests safely. Failed VMM cleanup revokes use but retains a private cleanup target. Retry free with the same Buffer identity, or close the Worker; do not submit/copy/export it again.

#### committed_device_memory

```
committed_device_memory(worker_id: int = 0) -> int
```

Total device HBM (bytes) committed by chip worker *worker_id*'s `MemoryAllocator` (tensors + pooled arenas + runtime buffers; excludes HCCL/VMM comm windows). Useful for downstream runtimes to subtract simpler's own HBM from their cache budget.

Level 2 returns the in-process chip worker's committed bytes directly; level 3 forwards a `CTRL_COMMITTED_DEVICE_MEMORY` query to the forked chip child *worker_id* (sum across worker_ids for a multi-chip total). WSE charges a shared GM window to its lowest participating device ID.

#### device_memory_info

```
device_memory_info(worker_id: int = 0) -> DeviceMemoryInfo
```

Return the target device's ACL_HBM_MEM free/total byte snapshot.

Level 2 queries the in-process chip worker. Level 3 routes by logical *worker_id* to the matching forked chip child. Simulator backends do not synthesize device-wide memory and raise `NotImplementedError`.

#### flush_diagnostics

```
flush_diagnostics(timeout: float | None = None) -> None
```

Publish every diagnostic run this worker's chip children have closed.

Only meaningful with `collect_across_runs=True`: each chip publishes in the background, and this is the barrier that says *the files up to here exist now*. Raises `RuntimeError` when a promised file is missing, when a child reports a failure, or when the wait ran out.

What counts as success is the collector's own rule, and the six that retain runs answer differently:

- the **chip swimlane** artifact carries its own verdict, so a published partial counts as success — the file says it is partial. A fatal collector fails this call even when no epoch carries a verdict yet: a writer that dies before sealing anything leaves no row and no file.
- **PMU** writes a CSV, which has nowhere to record that. So a PMU run whose records or transport cut could not be proved complete fails this call even though its rows were published, and a PMU failure is sticky for the device runner's life: once one is recorded, every later call raises until the worker is closed. `pmu.csv` existing is therefore not a success signal — this call's return is. A run proved to have produced no records writes no file and is still a success, which is why the file's absence does not distinguish an empty run from a failed one either.
- **args dump** publishes a payload file and a manifest per run, and the manifest carries the run's verdict. A published manifest is still a failure for this call when the run lost a record on the host, when the device dropped one, or when its completeness could not be proved — the manifest says so with `counts_unknown`. Its failures are sticky for the device runner's life too, and deleting the evidence files does not clear them. A run's payload file may exist and still be growing; the manifest is what publication produces.
- **scope stats** publishes `scope_stats/scope_stats.jsonl` per run, and is stricter than the swimlane: a lost record, a device fatal or a count it cannot know each fail this call even though the file exists. A run held in quarantine fails it immediately rather than waiting, as no deadline can produce the collector-thread join that run needs.
- **dep_gen** on a device-orchestrating runtime publishes one `deps.json` per run from the records the device produced. One whole graph or no file: an unflushed device buffer, a dropped record or a count it cannot reconcile withholds the file and fails this call, because `deps.json` has nowhere to say it is partial.
- the **host-built graph** on `host_build_graph` publishes that same `deps.json`, from structure the host builds during `submit`. What authorizes it is a completed host orchestration, not a completed run, so the file describes what was going to execute and can exist for a run that never launched or that later failed on the device. A graph of no tasks is published rather than withheld. A capture that did not reach the sealing thread, or a task left open, writes no file and fails this call.

Callable only with no run outstanding, and never from inside a graph callback: it seals whole runs, which is not something a run may do to itself. The admission order is callback rejection, then the operation lease (so a concurrent `close()` drains this call instead of tearing the tree down under it), then the control reservation (so no run is admitted while it runs), then each child's mailbox mutex.

`timeout` bounds the waits it is passed to and is re-checked before each child; it does **not** bound the untimed acquisitions — the two leases and the C++ mailbox mutex — so the call can exceed it. Inside a child every retaining collector is served from that child's single remaining budget rather than from a fresh copy of it, so the bound does not multiply by the number of collectors. Each is attempted even after an earlier one fails, and the error names every collector that failed.

#### copy_to

```
copy_to(dst: Buffer | FixedMemoryAddress, src, *, dst_offset: int = 0, src_offset: int = 0, nbytes: int | None = None) -> None
```

H2D: copy `nbytes` from `src_offset` in host `src` to `dst_offset` in device `dst`.

`src` is a host `Buffer`; the chip child resolves both handles through its `ImportRegistry` and reads the host backing directly. At L2 the chip worker shares this process, so a torch tensor or any writable buffer works too.

`nbytes` defaults to the rest of the host side after `src_offset`, so a plain `copy_to(dst, src)` still transfers the whole host backing. An offset names a range of the allocation `dst` already names; there is no way to name a sub-range with a handle built at an interior address, because such a handle names no allocation at all.

#### copy_from

```
copy_from(dst, src: Buffer | FixedMemoryAddress, *, dst_offset: int = 0, src_offset: int = 0, nbytes: int | None = None) -> None
```

D2H: copy `nbytes` from `src_offset` in device `src` to `dst_offset` in host `dst`.

`dst` is a host `Buffer`; the chip child resolves both handles through its `ImportRegistry` and writes the host backing directly. At L2 the chip worker shares this process, so a torch tensor or any writable buffer works too.

`nbytes` defaults to the rest of the host side after `dst_offset`, so a plain `copy_from(dst, src)` still transfers a whole host backing's worth.

#### create_buffer

```
create_buffer(nbytes: int) -> Buffer
```

Allocate ordinary shared Host storage owned by this Worker.

#### alloc_shared_tensor

```
alloc_shared_tensor(shapes: tuple[int, ...], dtype) -> Buffer
```

Allocate a runtime-managed intermediate buffer (the `Tensor` form of `orch.alloc`).

Called inside an orchestration fn. The backing comes from the orchestrator's HeapRing and is **auto-reclaimed** once every downstream consumer has completed and the scope ends — no manual free. Returns a `Buffer` whose canonical identity is registered in the tensormap so a view of it (`handle.tensor(shapes, dtype)`) dependency-wires to this producer slot. Chip-A→chip-B intermediates: name it as an OUTPUT of the producing task and an INPUT of the consumer.

#### make_tensor_arg

```
make_tensor_arg(tensor, shapes: tuple[int, ...], dtype: int, *, strides: tuple[int, ...] | None = None)
```

Name a **pre-fork** host tensor as a `Tensor` over a memoized `FORK_SHM` handle.

The torch (or buffer-protocol) tensor MUST be allocated before `init()` so its VA is fork-inherited by the children (the mainline "fork-inherited" contract). A `share_memory_()` tensor is MAP_SHARED — read-write across the fork, so usable as an OUTPUT the parent reads back; a plain tensor is COW read-only (input only). The handle is memoized by the tensor's storage base, so every ref over the same storage shares one canonical identity and dependencies key on it; the `byte_offset` this computes is what then separates two views that do not intersect. After direct A5 L2 initialization, top-level A5 tensormap_and_ringbuffer L3 chip children use new interpreters and require an explicit shared Buffer. Direct L2 accepts any host tensor. `dtype` is the `DataType` int value.

#### release_buffer

```
release_buffer(buffer: Buffer) -> None
```

Close + unlink one owner Buffer, drop its registry entry, and tell every descendant to drop its own cached import for the identity.

Rejects outright if any currently in-flight L3+ run (not yet past `_cleanup_published`) sent this identity as a NEXT_LEVEL or SUB Tensor arg, or any in-flight L2 direct-chip run sent it — a Buffer never goes away while a dispatched task still names it. All three dispatch paths retain: a SUB task maps the identity into a sub-worker process just as a NEXT_LEVEL task maps it into a child, so unlinking the backing under either one faults the consumer on a segment that no longer has a name.

The L3+ check takes `_submit_mu` first: a handle is visible in `_accepted_run_handles` before its orchestration callback (where `touched_identities` gets populated) has run, and that callback is what `_submit_mu` already serializes graph construction against, so taking it here means the check only ever runs between callbacks, never mid-callback with a not-yet-complete touched set. `_abandoned_run_handles` is scanned in the same block and without the `_cleanup_published` test: `_publish_abandoned_run` sets that flag and drops the handle from the accepted set while the run itself stays retained until native teardown drains it, so an abandoned run is exactly the case where the flag stops describing whether the device is done with the backing. Such a buffer therefore stops being releasable through this API for the Worker's remaining life, which strands nothing: `close()` reclaims it via `_release_all_buffers` calling `Buffer.close()` directly.

The L2 check is independent (a separate run-id namespace with no callback to serialize against — `_chip_run_touched_identities` is published under `_registry_lock` when the submission is accepted, before it materializes anything, see `_prepare_l2_args`), so the two checks run sequentially rather than under one shared lock. Neither is checked once `buffer` is already closed, matching `Buffer.close()`'s own idempotency.

Owned Host backing has a second fence in `Buffer.close`: acquisition and close share its owner lock, so a first submission cannot register released storage. Busy close leaves admission open. Live Python exports also prevent close before teardown.

The entry survives a failed close, so `_release_all_buffers` can retry it. Import-cache invalidation happens only after close succeeds. Once exports and native registrations retire, unlink is attempted even if local shm close fails. The surviving owner entry retains that mapping for cleanup retry; an already successful unlink is not repeated.

The slot is dropped only when it still holds *this* buffer: a buffer_id minted elsewhere can collide with a registry key, and evicting the live entry it names would strand that backing.

#### teardown_reports

```
teardown_reports() -> dict[int, TeardownReport]
```

What each reaped chip child observed about its own device teardown.

Keyed by the child's pid; the device it held is a field of the record. Valid once `close()` has reaped the children — before that the map is empty, because the record is copied out of a child's mailbox only after that child is reaped and before its shared memory is closed. A child that outlives the close deadline is read by the cleanup journal's retry at the same two points, so a late publication is still collected.

Three answers, deliberately distinct. A missing key is a child this Worker never reaped. A key whose record has `committed` false is a child that was reaped but published nothing valid — it died before or during the write, or its backend records no teardown. Anything else is what that child's teardown did.

Observation only. A confirmed reset invalidates that device generation's allocations rather than making an old device pointer reusable, a reset call that returned 0 on the normal path has no probe behind it, and an unknown record asserts nothing at all.

#### submit

```
submit(callable, args=None, config=None, *, caller_stream: int | None = None) -> RunHandle
```

Submit one task (L2) or one DAG (L3+) and return its completion handle.  Dispatch

- L2: `callable` is a `CallableHandle` returned by `Worker.register(chip_callable)`. Routes to the private slot carried by the handle and returns a live completion handle.
- L3+: `callable` is a Python orch fn invoked with the `Orchestrator` handle. Graph construction completes synchronously; device completion is reported by the returned handle.

`args` : TaskArgs (optional) `config`: CallConfig (optional, default-constructed if None) `caller_stream`: Direct L2 RTS stream handle, required for a borrowed environment. Successful submit enqueues the caller exit dependency before returning. The caller keeps the stream and external allocations alive through explicit wait or close. Graph recording uses `prepare_submission` with a framework adapter that retains the original run through its last model use.

Graph construction remains serialized. A local L3 Worker that owns its startup and uses an onboard a2a3/a5 host_build_graph or tensormap_and_ringbuffer backend automatically sizes admission when `pipeline_depth`, `pending_run_depth`, `launch_depth` and `workspace_budget_bytes` are all omitted. Cold admission starts at one run: a second submission blocks before its Python graph callback until the first whole run physically retires. Endpoint resource proofs then allow more runs to prepare and enqueue, subject to the conservative fold across participating endpoints. Reclaiming storage can reduce that capacity. The startup identity directory bounds the slots that can be named; it does not reserve their device memory or establish admission.

Supplying any of those controls selects explicit behavior. The negotiated `pipeline_depth` bounds native slots; `pending_run_depth` bounds execution admission (zero derives it from the native grant). `launch_depth` defaults to one and bounds early device enqueue. Explicit requests remain subject to backend and topology validation; nested, remote, MPI and simulated workers retain their existing negotiated behavior rather than using local automatic resource proof.

Admission is separate from reaching the device. Automatic mode derives its launch ceiling from the backend capability and resource-set grant; explicit mode needs `launch_depth` above one for early enqueue. Both require runtime support and compatible runs for joined launch. Device execution remains ordered one whole operator at a time. A run must not depend on a later Python graph callback entering while admission is full, including the automatic cold depth of one. Completion and cleanup stay attached to each handle.

#### prepare_submission

```
prepare_submission(callable, args=None, config=None, *, caller_stream: int, keepalive: tuple[Any, ...] = ()) -> PreparedSubmission
```

Reserve a direct L2 submission for a GIL-free native queue callback.

Preparation snapshots arguments/configuration without device launch or waiting for lane capacity. caller_stream and external storage owners must remain alive until wait/close; pass their Python owners in keepalive. Ordinary native submit establishes the caller exit wait. The stock graph adapter registers this same token with the ACL model before submit. The ticket keeps its owners until the model destroy notice and checked native release. Capture supports Kernels on direct L2 Workers.

#### run

```
run(callable, args=None, config=None, *, caller_stream: int | None = None) -> None
```

Execute one task or DAG synchronously as `submit(...).wait()`.

Per-stage run timing (host wall, on-NPU device wall + AICPU phase breakdown) is no longer returned — the platform emits it as `[STRACE]` log markers from each L2 `simpler_run`, so the L3 dispatcher and its L2 children are observed uniformly. Parse the markers with `simpler_setup.tools.strace_timing` (see `docs/dfx/host-trace.md`).

#### close

```
close() -> None
```

Release this worker's resources. Publicly terminal and retryable.

A permanent commitment, not a reversible attempt: CLOSED is published atomically and never reverts to READY, and the leased live-tree APIs are rejected from then on. Put the call in a `finally` — a worker that is never closed keeps its device held.

- Reentrant `close()` from inside a leased operation is rejected.
- Live Host-domain CPU exports reject close with `BufferError` before the claim. Drop arrays and release memoryviews, then retry. If an admitted run leaves a live export during drain, teardown is deferred and close remains retryable with the worker CLOSED.
- `close()` during an in-progress `init()` on another thread cooperatively cancels it: the init epoch unwinds and this call proceeds to teardown. Cancellation is observed only at cooperative points, so an init blocked inside a native segment is not interrupted — this call raises after `_CLOSE_CANCEL_UNWIND_TIMEOUT_S` rather than blocking forever. Closing from the init-owner thread itself is rejected.
- A concurrent `close()` joins the in-flight attempt and observes its result; teardown never runs twice at once.
- A later `close()` retries journaled teardown debt. The journal keeps each resource until its native free succeeds and preserves the child pid/mailbox pair until `waitpid` proves the child is gone.
- Native teardown runs on the `init()`-owner thread, being device-bound.

### attach_exception_note

```
attach_exception_note(error: BaseException, note: str) -> None
```

Mirror `BaseException.add_note` onto `error.__notes__`.

Interpreters without `add_note` still expose the list on `__notes__`.
