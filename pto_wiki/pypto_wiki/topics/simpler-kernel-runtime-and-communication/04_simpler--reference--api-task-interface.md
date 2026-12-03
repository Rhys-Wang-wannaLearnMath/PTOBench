> **Local reading edition:** 910B4 / CANN 9.0.0 / pinned PyPTO 747e1e4b / simpler 4e4d3a4a / PTOAS 0.60. See [environment and applicability](../environment-baseline/BASELINE.md).

# `simpler.task_interface`

Generated from the source. For the curated view — which `**config` keys `Worker` accepts, `CallConfig` defaults, and the argument-order footguns — see [Python API](04_simpler--reference--python-api.md).

## simpler.task_interface

Public Python API for task_interface nanobind bindings.

Re-exports the canonical C++ types (DataType, ChipTensor, ChipStorageTaskArgs, TaskArgs, TaskHandle, TensorArgType) plus `scalar_to_uint64`, and re-exports the address-free `Tensor` — the task argument users build — from `simpler.buffer`. Torch-aware helpers (`make_chip_tensor_arg`, `torch_dtype_to_datatype`) live in `simpler_setup.torch_interop` — this module has no torch dependency.

`ChipTensor` is the chip-only POD the runtime ABI expects, paired with `ChipStorageTaskArgs` internally and at the legacy `ChipWorker` boundary; it carries a materialized address and never crosses a process boundary.  Usage

from simpler.task_interface import DataType, TaskArgs, Tensor, TensorArgType from simpler_setup.torch_interop import make_chip_tensor_arg

### CommDomainRef `dataclass`

Creator identity and generation of an already established domain.

### RemoteAddressSpace

 Bases: `IntEnum`

How a remote buffer's bytes are reached.

`HOST_INLINE` carries the payload in the message itself rather than naming remote memory. `REMOTE_WINDOW` and `UB_LDST` are protocol placeholders: the shipped host_tcp transport uses host-side session buffers.

### RemoteBufferHandle

A reference to memory on a remote worker.

Returned by `Worker.remote_malloc` (an *owner* handle) or by `Worker.remote_import` (an *imported* handle, told apart by `is_imported`). The two are not interchangeable: owner handles are freed with `remote_free`, imported ones with `remote_release_import`. A Direct MPI L2 handle belongs to the creating Worker and its MPI session.

`RemoteTensorRef.host_inline` produces a third form, with `address_space` of `HOST_INLINE`: it carries its bytes in the message and names no remote allocation, so neither release call applies — `remote_free` rejects it outright and it is never `is_imported`.

Construct only through `Worker` or `RemoteTensorRef.host_inline`; the constructor is token-guarded.

#### worker_id `property`

```
worker_id: int
```

Worker holding this reference — the importer, for an imported handle.

#### owner_worker_id `property`

```
owner_worker_id: int
```

Worker that owns the underlying allocation.

#### import_id `property`

```
import_id: int
```

Nonzero on an imported handle; `0` on an owner handle.

#### address_space `property`

```
address_space: RemoteAddressSpace
```

How these bytes are reached; see `RemoteAddressSpace`.

#### nbytes `property`

```
nbytes: int
```

Size of the allocation in bytes, or of the payload for `HOST_INLINE`.

#### released `property`

```
released: bool
```

Whether the handle has been freed or released.

#### access_flags `property`

```
access_flags: int
```

Permitted access as a read/write bitmask; an export may only narrow it.

#### is_imported `property`

```
is_imported: bool
```

Whether this came from `remote_import` rather than `remote_malloc`.

### RemoteBufferExport

Opaque descriptor returned by `Worker.remote_export`.

The transport fields are intentionally kept private so callers cannot forge or log remote keys by accidentally treating the export as a plain dataclass.

#### owner_worker_id `property`

```
owner_worker_id: int
```

Worker that owns the exported allocation.

#### address_space `property`

```
address_space: RemoteAddressSpace
```

How the exported bytes are reached.

#### offset `property`

```
offset: int
```

Start of the exported range within the owner buffer.

#### nbytes `property`

```
nbytes: int
```

Length of the exported range in bytes.

#### access_flags `property`

```
access_flags: int
```

Access granted here; a subset of the owner handle's flags.

#### transport_profile `property`

```
transport_profile: str
```

Transport this export was minted for.

### RemoteTensorRef `dataclass`

A tensor argument that lives on, or travels to, a remote worker.

#### host_inline `classmethod`

```
host_inline(payload: bytes, *, shape: tuple[int, ...], dtype: DataType) -> RemoteTensorRef
```

Build a reference whose payload travels inline, naming no remote memory.

`payload` length must equal the byte size implied by `shape` and `dtype`, and shape entries must be non-negative.

### CommBufferSpec `dataclass`

A named slice of the per-rank communicator window.

Buffers are placed sequentially inside the window in declaration order, without implicit padding. `nbytes` is the caller-padded physical size and must be a positive multiple of 64 bytes. `count` may describe a smaller logical extent. `window_size` must cover all physical sizes and must also be a multiple of 64 bytes. The `CommDomainHandle.contexts[chip_idx].buffers` dict returned by `Orchestrator.allocate_domain` is keyed by `CommBufferSpec.name`.

### ChipDomainContext `dataclass`

Per-domain view handed to a chip worker: its rank within the domain and the local slice of the symmetric window.

### CommDomainHandle

User-facing handle for one dynamically-allocated CommDomain.

Returned by the L3/L4 `Orchestrator.allocate_domain(...)` API. Acts as a context manager: `with` exit *marks* the handle for release and prevents further use; the actual backend free runs **after** `Worker.run` has drained any tasks the orch function submitted using this domain. This is required because `submit_*` only enqueues to the DAG — freeing before drain would create a use-after-free on the chip side.

Lifecycle states::

```
live           — allocated, indexable, can be passed to submit_*
released       — release() called; further indexing raises;
                  backend memory still alive until Worker.run drain
freed          — physical reclamation has been confirmed
```

Most users only see `released`; the `live → released` transition happens at `with` exit (or explicit `release()`), and the `released → freed` transition is the runtime's job at end-of-run.

Callers must treat handle attributes and context/buffer mappings as read-only metadata. Reassignment is unsupported; configure through allocation arguments and end ownership through `release()`. Buffer contents remain writable. Tensor submissions register domain use in the current run, including cached Tensors. Scalar-only use requires explicit lookup. Failed or unconfirmed reclamation remains tracked and reported with `freed=False`. Retained handles may be inspected and released serially after run completion.

#### ref `property`

```
ref: CommDomainRef
```

Return identity; scalar-only use still requires owner lookup in each run.

#### released `property`

```
released: bool
```

True once release has been accepted (including `with` exit).

Backend memory may still be alive — it is freed by the Worker after DAG drain at end-of-run. Use this to gate further indexing / submission, not to assert physical teardown (use `freed` for that). A release refused because of live Host CPU exports leaves this false.

#### freed `property`

```
freed: bool
```

True once the backend `comm_release_domain_windows` has executed.

Flips after the owning run's fence and physical release. Releasing a retained handle after run completion frees it synchronously. An `orch_fn` will never observe `True` for a handle it released within the same run.

#### get_or_register_ccu

```
get_or_register_ccu(callable_handle: CallableHandle, *, ccu_id: int, worker: int)
```

Register a kernel on a domain member without launching it.

`worker` is the L2 Worker ID used for submission, not a logical domain rank. Repeating the same registration returns the cached handle.

#### device_context

```
device_context(worker: int, *, workspace_engines=()) -> int
```

Return a live context requiring the named communication engines.

Engine selection is immutable for the domain's lifetime. A2/A3 SDMA uses the Worker's workspace with the domain's peer mappings. This method records scalar-only context use in the orchestration run.

#### member

```
member(domain_rank: int) -> GlobalDomainMember
```

Return rank-ordered topology and ordinary Buffer slices.

#### local_context

```
local_context(domain_rank: int) -> ChipDomainContext
```

Return this creator's local chip mapping; L4 creators hold no such mappings.

#### release

```
release() -> None
```

Mark this handle for collective release. Idempotent.

Inside an orch function, this is a non-blocking mark — the actual backend `comm_release_domain_windows` runs after the owning run's completion wait so that tasks already submitted with this domain's `device_ctx` see live memory through execution. Serial release after run completion frees a retained domain immediately. Host CPU arrays and memoryviews must be dropped first. Live exports raise `BufferError` without marking the domain released; retry after dropping them. Accepted release prevents new CPU exports immediately.

After this returns, the handle is treated as released for the user's purposes: `__getitem__` raises, repeated `release()` is a no-op, and the orch function must not pass it to further `submit_*` calls.

### GlobalCommDomainView

L3-local imported view and its receiving-node attachment row.

### ChipWorker

Unified execution interface wrapping the host runtime C API.

The runtime library and target device are bound once via init() and cannot be changed. Public dispatch uses opaque `CallableHandle` values. Integer execution slots are private to this wrapper and the runtime ABI.

Usage::

```
worker = ChipWorker()
worker.init(device_id=0, bins=bins)
handle = worker.register_callable(chip_callable)
worker.run(handle, args=orch_args, config=CallConfig())
worker.unregister_callable(handle)
worker.finalize()
```

#### aicpu_dlopen_count `property`

```
aicpu_dlopen_count
```

Number of distinct callable identities the AICPU has dlopened for.

#### host_dlopen_count `property`

```
host_dlopen_count
```

Number of host-side orch SO dlopens (host_build_graph variants).

#### run_stream_set_create_count `property`

```
run_stream_set_create_count
```

Number of AICore run streams the bound runner has created.

#### scheduler_runtime_mode `property`

```
scheduler_runtime_mode: int
```

SCHEDULER_RUNTIME_MODE_* of the most recent bind; 0 if none published.

#### scheduler_mode_publish_count `property`

```
scheduler_mode_publish_count: int
```

How many binds have published a scheduler selection.

#### unobserved_completed_run_count `property`

```
unobserved_completed_run_count: int
```

Recorded-complete calls whose result has not been delivered yet.

#### unobserved_completed_run_high_water `property`

```
unobserved_completed_run_high_water: int
```

Largest unobserved_completed_run_count sampled; monotonic.

#### launch_depth `property`

```
launch_depth
```

How many runs this worker may have launched at once, after its request was resolved.

#### automatic_admission `property`

```
automatic_admission: bool
```

Whether this worker's context sizes its own run concurrency.

#### admissible_run_resource_sets `property`

```
admissible_run_resource_sets: int
```

Run-resource sets this context reports it can hold right now.

A count of identities, never a byte figure: it is one until a run has completed its resource commit, grows with what this context has proved it can hold, and falls when those resources are reclaimed or become unprovable. The granted count on a context that does not size itself.

#### supports_joined_native_launch `property`

```
supports_joined_native_launch
```

Whether one run's native submission may be ordered behind another's right now.

#### runtime_buffer_addrs `property`

```
runtime_buffer_addrs
```

Address of each opaque host native-run storage buffer, in slot order.

#### has_fixed_memory_windows `property`

```
has_fixed_memory_windows: bool
```

Whether this runtime exposes platform-owned device address windows.

#### device_id `property`

```
device_id
```

ACL device ordinal this worker is bound to.

#### initialized `property`

```
initialized
```

Whether the underlying native worker has completed init.

#### committed_device_memory `property`

```
committed_device_memory: int
```

Total device HBM (bytes) committed by this chip worker's MemoryAllocator.

#### init

```
init(device_id: int, bins: Any, log_level: int | None = None, prewarm_config: CallConfig | None = None, enable_sdma: bool = False, collect_across_runs: bool | None = None, dfx_session: bool | None = None, workspace_budget_bytes: int = 0, manage_workspace: bool = False, requested_pipeline_depth: int = 0)
```

Attach the calling thread to `device_id`, load the host runtime library, and cache platform binaries.

Can only be called once — the runtime and device cannot be changed after init.

Seeds the extension-owned HostLogger state before C++ loads any consumer. Each consumer contains its own logger implementation and receives that state pointer during module init. On sim, C++ retains libcpu_sim_context.so in a process-wide RTLD_GLOBAL registry so host_runtime.so can resolve the PTO simulator hooks.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `device_id` | `int` | NPU device ID to attach the calling thread to. | *required* |
| `bins` | `Any` | A `simpler_setup.runtime_builder.RuntimeBinaries` (or any object exposing host_path / aicpu_path / aicore_path / sim_context_path / dispatcher_path / sdma_warmup_path). `dispatcher_path` is required for onboard platforms and ignored on sim (set to None). `sdma_warmup_path` is optional everywhere: without it the first TPREFETCH_ASYNC pays the cold SDMA control path instead of init absorbing it. | *required* |
| `log_level` | `int \| None` | Threshold (10=DEBUG, 20=INFO, 25=TIMING, 30=WARN, 40=ERROR, 60=NUL). Defaults to a snapshot of the simpler logger via `_log.get_current_config()`. | `None` |
| `workspace_budget_bytes` | `int` | Finite byte budget for this context's workspace regions — the per-slot retained temporary buffer and the three pooled arena regions. 0 (the default) enforces no budget; it does not decide whether those regions have an owner, which the onboard program init entry gives them for every caller. A non-zero value on a module without workspace support raises rather than running unmanaged. Partial accounting: external tensors, run-result and diagnostics regions, code and device ELF, RTS and provider memory are outside it, so it is not a device-wide ceiling. | `0` |
| `manage_workspace` | `bool` | Accepted and ignored. Those same four regions are put under one owner by the onboard program init entry, for every caller, so nothing has to request it: a superseded generation is released once its last consumer retires rather than when its replacement is published, a failed growth leaves the previous plan installed, and a failed release is recorded instead of discarded. Kept so existing callers keep working. A simulated backend manages no device workspace and is unchanged. | `False` |
| `requested_pipeline_depth` | `int` | How many native run-resource sets this context may hold at once, or 0 for the standing default of two — which is what every runtime granted before this argument existed, so a caller who asks for nothing keeps that capacity and that footprint however high the runtime's published maximum goes. The granted count is the smaller of what is asked and the runtime's supported maximum, and it is latched here — before any per-slot storage is built or prewarmed — because nothing can resize those pools afterwards. `pipeline_depth` reports what was granted. | `0` |
| `collect_across_runs` | `bool \| None` | Let a run's records outlive its own boundary, so the sealing and the file write happen while the next run executes instead of at the boundary. Off when neither this nor `dfx_session` is given, and off means today's behaviour in every respect — including that a run's swimlane file exists when its `run()` returns. Every collection level is served, orchestrator phases (level 4) included: each run's phases go to its own background file. The level a collector serves is the one its device pools were built for — the first collected run's, or the first run after a shape change rebuilt them — so a device-orchestrated run that would need an orchestrator pool an earlier, lower level did not build is refused before anything is allocated, leaving every earlier run's records intact. Profile at the level you want from the first collected run. `run()` returning does not mean that run's diagnostic files are complete: the sealing and the write it moved off the boundary may still be in flight. `flush_diagnostics()` returning is the statement that every artifact its enabled collectors promised up to that point is published, and it raises rather than returns over one of those that is missing. So wait for every run, then flush, then read what each collector promises — the swimlane, the args dump, scope stats, `deps.json`, PMU's CSV. What a collector promises is its own rule rather than a file per run: a PMU run proved to have produced no records writes no `pmu.csv` and is still a success, so an absent file is not by itself a failure. `Worker.flush_diagnostics` carries each collector's rule. `deps.json` on `host_build_graph` is a further step removed from the run, because the graph is built during `submit`: the file describes what was going to execute, and can be published for a run that never launched or that later failed on the device. With args dump enabled this also moves that run's argument *content*: its payload file and its manifest are finished in the background, so the payload file may still be growing when a reader opens it, and the manifest is what publication produces. Each run owns an exclusive `args.e<epoch>.bin`, the manifest names it through the `bin_file` field readers already use, and nothing is deleted — a reused output prefix accumulates files. A run that dies without an observed device fence is **not** recovered on this path, which the default path does do; see docs/dfx/args-dump.md. | `None` |
| `dfx_session` | `bool \| None` | The name this option shipped under, accepted as an alias. Giving both spellings different values is an error. | `None` |

For tests that need to drive the binding directly with arbitrary path strings (e.g. to assert dlopen failure on `/nonexistent/foo.so`), call `_ChipWorker.init(...)` from `_task_interface` instead of going through this wrapper.

#### flush_diagnostics

```
flush_diagnostics(timeout_ms: int = 30000) -> None
```

Publish every diagnostic run this chip has closed.

A no-op unless `init(collect_across_runs=True)` let runs be retained. Raises RuntimeError when a run that was promised a file did not get one; a published partial carries its verdict in the file and is not a failure.

#### finalize

```
finalize()
```

Tear down everything: device resources and runtime library.

Terminal operation — the object cannot be reused after this.

#### register_callable

```
register_callable(callable)
```

Prepare a `ChipCallable` and return an opaque handle.

The runtime still uses an integer slot internally, but the caller never chooses or observes it.

#### run

```
run(handle: CallableHandle, args: TaskArgs | ChipStorageTaskArgs, config: CallConfig | None = None, **kwargs: Any)
```

Launch a callable previously returned by `register_callable`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `handle` | `CallableHandle` | `CallableHandle` returned by `register_callable`. | *required* |
| `args` | `TaskArgs \| ChipStorageTaskArgs` | TaskArgs with scalar values, HOST/NONE controls (HBG), and contiguous HOST/H2D tensors. DEVICE descriptors require Worker(level=2).submit, which validates their live source registration. ChipStorageTaskArgs is accepted for compatibility with callers supplying resolved addresses. | *required* |
| `config` | `CallConfig \| None` | Optional CallConfig. If None, a default is created. | `None` |
| `**kwargs` | `Any` | Overrides applied to config (e.g. `aicpu_thread_num=2`). A run always takes the whole device; orchestration reads the resulting width back through `rt_available_cluster_count()`. | `{}` |

Returns `None`. Per-stage run timing is emitted as `[STRACE]` log markers by the platform — see `docs/dfx/host-trace.md`.

Keep tensor backing storage alive through return. TaskArgs imports are released after native success; a native-call error retains them and refuses further public runs until finalize() succeeds. This retains mappings, not ownership of the caller's allocation.

#### unregister_callable

```
unregister_callable(handle) -> None
```

Drop one live callable handle and release its private resources when final.

#### enable_automatic_admission

```
enable_automatic_admission() -> bool
```

Let this worker's device context size its own run concurrency.

Asked once, after init, by a caller that specified no depth and no byte budget. Returns False when the loaded module or the context cannot — a simulated backend, a borrowed context, or a module without the entry — and the worker then admits exactly what it was granted, as it did before.

#### configure_launch_depth

```
configure_launch_depth(depth)
```

Ask, before init, for a launch depth.

Depth 1 is the serial path: nothing is ordered behind anything, and no run constructs the boundary that would let it be.

Rejected rather than coerced: `int(1.9)` is 1 and `int(True)` is 1, so coercion would silently pick a device-work capacity the caller did not ask for. `bool` is an `int` subclass, hence the exact type test.

#### set_exported_device_regions_live

```
set_exported_device_regions_live(live)
```

Declare whether this worker's host side still owns exported device regions.

While it does, no run is ordered behind another: those regions are released before the child's device reset.

#### arena_bank_gm_heap_base

```
arena_bank_gm_heap_base(bank_id)
```

Committed GM heap base of one arena bank, or 0 when uncommitted.

#### retained_temp_addr

```
retained_temp_addr(slot_id)
```

Retained temporary-buffer address for one slot, or 0 when unheld.

#### get_fixed_memory_window

```
get_fixed_memory_window(core_id: int) -> tuple[int, int]
```

Return (device address, size in bytes) for local SRAM or global memory (-1).

#### malloc

```
malloc(size)
```

Allocate memory. Returns a pointer (uint64).

#### free

```
free(ptr)
```

Free memory allocated by `malloc()`.

#### copy_to

```
copy_to(dst, src, size)
```

Copy *size* bytes from host *src* to worker *dst*.

#### copy_from

```
copy_from(dst, src, size)
```

Copy *size* bytes from worker *src* to host *dst*.

#### comm_init

```
comm_init(rank: int, nranks: int, rootinfo_path: str) -> int
```

Initialize a distributed communicator for this rank.

ChipWorker owns ACL bring-up and the aclrtStream internally, so callers never touch `aclInit` / `aclrtSetDevice` / stream lifetimes. On sim, ACL / stream are not used. Pair with `comm_destroy` for teardown.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `rank` | `int` | This process's rank (0-based). | *required* |
| `nranks` | `int` | Total number of ranks. | *required* |
| `rootinfo_path` | `str` | Filesystem path used for rank handshake. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | Opaque communicator handle (uint64) for the other `comm_*` calls. |

#### comm_alloc_windows

```
comm_alloc_windows(comm_handle: int, win_size: int) -> int
```

Allocate per-rank windows. Returns a device CommContext pointer (uint64).

#### comm_get_local_window_base

```
comm_get_local_window_base(comm_handle: int) -> int
```

Return this rank's local window base address (uint64).

#### comm_get_window_size

```
comm_get_window_size(comm_handle: int) -> int
```

Return the actual per-rank window size in bytes.

#### comm_derive_context

```
comm_derive_context(comm_handle: int, rank_ids: list[int], domain_rank: int, window_offset: int, window_size: int) -> int
```

Derive a domain-local device CommContext from an allocated base communicator.

#### comm_barrier

```
comm_barrier(comm_handle: int) -> None
```

Synchronize all ranks.

#### comm_destroy

```
comm_destroy(comm_handle: int) -> None
```

Destroy the communicator and release its resources.

#### comm_destroy_all

```
comm_destroy_all() -> None
```

Destroy all communicators owned by this worker.

#### device_memory_info

```
device_memory_info() -> DeviceMemoryInfo
```

Device-wide ACL_HBM_MEM free/total byte snapshot.

### scalar_to_uint64

```
scalar_to_uint64(value) -> int
```

Convert a scalar value to `uint64`.

*value* can be a Python int, float, bool, a numpy integer scalar, an `IntEnum` member, or a ctypes scalar.

The accepted ctypes types are the integer widths (`c_int8` .. `c_uint64`), `c_float`, `c_double` and `c_bool`, and any subclass of one of them. A pointer or character type (`c_void_p`, `c_char_p`, `c_char`, `c_wchar`) is refused: its buffer holds an address or a character rather than a number a slot can carry.

A byte-order-qualified variant (`c_uint32.__ctype_be__` on a little-endian host, and its `__ctype_le__` counterpart on a big-endian one) is also refused. Its bytes are stored in the opposite order, so copying them would encode a different number than the same value written from orchestration, and `to_u64` has no reversed-order form to agree with.

The encoding matches C++ `to_u64()` bit for bit, so a slot written from Python and one written from orchestration read back identically.

A ctypes scalar is read at its own width and **zero-extended**, never sign-extended: `c_int8(-1)` is `0xFF`, matching `to_u64(int8_t{-1})`. Reading it back with the matching width (`scalar<int8_t>`) still yields `-1`.

Python float values (and `numpy.float64`, which is itself a `float` subclass) are converted to IEEE 754 single precision (32-bit) and their bit pattern is zero-extended to uint64. This may cause a loss of precision. A finite value outside single-precision range (`1e100`) raises rather than being stored as an infinity; `inf` and `nan` pass through as themselves. For double precision, use `ctypes.c_double` -- a bare Python float carries no width, so this is the one encoding that cannot align with its C++ counterpart, where `to_u64(1.5)` is a double. A narrower numpy float (e.g. `numpy.float32`) is rejected rather than silently coerced through `int()` -- wrap it in `float(...)` first if that narrowing is what you want.

An integer outside the 64-bit two's-complement range raises rather than truncating to its low 64 bits.
