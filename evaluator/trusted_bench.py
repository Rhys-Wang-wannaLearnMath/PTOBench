"""Read-only Worker pre-staged L2/L3 benchmark driver with canary poisoning & audit.

Replaces reliance on untrusted runtime [STRACE] stderr logs when libptobench_referee.so
is active:
- Pre-stages HBM tensors outside the timing window (L2 DeviceTensor; L3 StackedDeviceTensor
  for leading-dim rank-sharded tensors, FORK_SHM fallback otherwise).
- Restores inout/initial_state and poisons pure `out` buffers with 0x5A canary bytes
  strictly outside [ROUND_BEGIN, ROUND_END].
- Triggers D2H readback and host-socket validation ("bench_audit") on CSPRNG r_audit
  and the final measured round.
"""
from __future__ import annotations

import ast
import contextlib
import ctypes
from dataclasses import dataclass, field
import os
from pathlib import Path
import time
from typing import Any, Callable

import torch

import common  # noqa: F401 - ensures REPO_ROOT (golden/) is on sys.path


CANARY_BYTE = 0x5A


class _RefereeBridge:
    """Thin ctypes wrapper around libptobench_referee.so C-ABI controls."""

    def __init__(self) -> None:
        self._token: int = 0
        self._lib: ctypes.CDLL | None = None
        self._rt_lib: ctypes.CDLL | None = None
        self._initialized = False

    def bootstrap(self) -> bool:
        if self._initialized:
            return self.active
        self._initialized = True
        try:
            lib = ctypes.CDLL(None)
            is_active = lib.ptobench_referee_is_active
            is_active.restype = ctypes.c_int
            if is_active() != 1:
                return False
            claim = lib.ptobench_referee_claim_token
            claim.restype = ctypes.c_uint64
            token = int(claim())
            if token == 0:
                return False
            lib.ptobench_referee_begin_round.argtypes = [ctypes.c_int32, ctypes.c_uint64]
            lib.ptobench_referee_begin_round.restype = ctypes.c_int
            lib.ptobench_referee_end_round.argtypes = [ctypes.c_int32, ctypes.c_uint64]
            lib.ptobench_referee_end_round.restype = ctypes.c_int
            self._lib = lib
            self._token = token
            return True
        except (OSError, AttributeError):
            return False

    @property
    def active(self) -> bool:
        return self._lib is not None and self._token != 0

    def begin_round(self, round_id: int) -> None:
        if not self.active:
            raise RuntimeError("trusted_bench requires active libptobench_referee.so")
        rc = self._lib.ptobench_referee_begin_round(int(round_id), self._token)
        if rc != 0:
            raise RuntimeError(f"ptobench_referee_begin_round({round_id}) failed: {rc}")

    def end_round(self, round_id: int) -> None:
        if not self.active:
            raise RuntimeError("trusted_bench requires active libptobench_referee.so")
        rc = self._lib.ptobench_referee_end_round(int(round_id), self._token)
        if rc != 0:
            raise RuntimeError(f"ptobench_referee_end_round({round_id}) failed: {rc}")

    def _ensure_rt_lib(self) -> ctypes.CDLL | None:
        if self._rt_lib is not None:
            return self._rt_lib
        for candidate in (
            "/usr/local/Ascend/cann-9.0.0/cann-9.0.0/lib64/libruntime.so",
            "libruntime.so",
        ):
            try:
                lib = ctypes.CDLL(candidate)
                lib.rtMemset.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint64]
                lib.rtMemset.restype = ctypes.c_int
                lib.rtDeviceSynchronize.argtypes = []
                lib.rtDeviceSynchronize.restype = ctypes.c_int
                self._rt_lib = lib
                return lib
            except (OSError, AttributeError):
                continue
        return None

    def device_memset(self, dev_ptr: int, nbytes: int, value: int = CANARY_BYTE) -> bool:
        if nbytes <= 0:
            return True
        lib = self._ensure_rt_lib()
        if lib is None:
            return False
        rc = lib.rtMemset(ctypes.c_void_p(dev_ptr), ctypes.c_uint64(nbytes), ctypes.c_uint32(value), ctypes.c_uint64(nbytes))
        return rc == 0

    def device_sync(self) -> None:
        lib = self._ensure_rt_lib()
        if lib is not None:
            lib.rtDeviceSynchronize()


_BRIDGE = _RefereeBridge()


def bootstrap() -> bool:
    """Claim the one-shot referee token before Candidate code executes."""
    return _BRIDGE.bootstrap()


def is_active() -> bool:
    return _BRIDGE.active


@dataclass
class TrustedBenchStats:
    """Minimal BenchmarkStats-compatible container returned by trusted_bench.

    Note: In isolated evaluation, the Trusted Host unconditionally overwrites
    latency samples from RefereeHost rather than trusting worker-side numbers.
    """

    warmup: int
    rounds: int
    effective_us: list[float] = field(default_factory=list)
    device_us: list[float] = field(default_factory=list)
    pre_staged: bool = True
    audit_rounds_validated: list[int] = field(default_factory=list)

    @property
    def host_wall_us(self) -> list[float]:
        return list(self.effective_us)

    @property
    def device_wall_us(self) -> list[float]:
        return list(self.device_us)

    def per_round(self, metric: str = "effective") -> list[float]:
        if metric == "device":
            return list(self.device_us)
        return list(self.effective_us)


def _poison_host_tensor(tensor: torch.Tensor, byte_val: int = CANARY_BYTE) -> None:
    if tensor.numel() == 0:
        return
    tensor.reshape(-1).view(torch.uint8).fill_(byte_val & 0xFF)


def _strip_ssa(name: str) -> str:
    idx = name.rfind("__ssa_v")
    if idx != -1 and name[idx + 7 :].isdigit():
        return name[:idx]
    return name


def _resolve_bound(node: ast.AST, dim_bindings: dict[str, int] | None) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.Name) and dim_bindings and node.id in dim_bindings:
        return int(dim_bindings[node.id])
    return None


def _is_full_tail_slices(
    slc: ast.AST,
    tail_shape: tuple[int, ...],
    dim_bindings: dict[str, int] | None = None,
) -> bool:
    """Check that indexing is `[rank_idx]` or `[rank_idx, 0:d1, 0:d2, ...]`."""
    if isinstance(slc, ast.Tuple):
        if not slc.elts:
            return False
        first, rest = slc.elts[0], slc.elts[1:]
    else:
        first, rest = slc, []
    if isinstance(first, ast.Slice):
        return False
    if not rest:
        return True
    if len(rest) == 1 and isinstance(rest[0], ast.Constant) and rest[0].value is Ellipsis:
        return True
    if len(rest) != len(tail_shape):
        return False
    for elem, dim in zip(rest, tail_shape):
        if not isinstance(elem, ast.Slice):
            return False
        if elem.step is not None:
            return False
        if elem.lower is not None and not (isinstance(elem.lower, ast.Constant) and elem.lower.value == 0):
            return False
        if elem.upper is not None and _resolve_bound(elem.upper, dim_bindings) != dim:
            return False
    return True


def _extract_shape_dim_bindings(entry_fn: ast.FunctionDef, spec_by_name: dict[str, Any]) -> dict[str, int]:
    """Extract `SYM = tensors["name__ssa_v0"].shape[k]` integer bindings from host_orch.py."""
    bindings: dict[str, int] = {}
    for stmt in ast.walk(entry_fn):
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
            continue
        val = stmt.value
        if (
            isinstance(val, ast.Subscript)
            and isinstance(val.value, ast.Attribute)
            and val.value.attr == "shape"
            and isinstance(val.slice, ast.Constant)
            and isinstance(val.slice.value, int)
            and not isinstance(val.slice.value, bool)
        ):
            axis = int(val.slice.value)
            base_expr = val.value.value
            base_name: str | None = None
            if (
                isinstance(base_expr, ast.Subscript)
                and isinstance(base_expr.value, ast.Name)
                and base_expr.value.id == "tensors"
                and isinstance(base_expr.slice, ast.Constant)
                and isinstance(base_expr.slice.value, str)
            ):
                base_name = _strip_ssa(base_expr.slice.value)
            elif isinstance(base_expr, ast.Name):
                base_name = base_expr.id
            if base_name and base_name in spec_by_name:
                shape = spec_by_name[base_name].shape
                if 0 <= axis < len(shape):
                    bindings[stmt.targets[0].id] = int(shape[axis])
    return bindings


def _rank_sliced_param_names(compiled: Any, specs: list[Any], world_size: int) -> set[str]:
    """Return tensor spec names that host_orch.py always slices whole-shard along dim 0."""
    if world_size <= 1:
        return set()
    orch_path = Path(compiled.output_dir) / "orchestration" / "host_orch.py"
    if not orch_path.is_file():
        return set()
    try:
        tree = ast.parse(orch_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return set()

    # Locate the entry function marked with `_pypto_distributed_entry = True`.
    entry_name: str | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and target.attr == "_pypto_distributed_entry"
                    and isinstance(target.value, ast.Name)
                ):
                    entry_name = target.value.id
                    break
    entry_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and (entry_name is None or node.name == entry_name):
            entry_fn = node
            if node.name == entry_name:
                break
    if entry_fn is None:
        return set()

    spec_by_name = {
        spec.name: spec
        for spec in specs
        if hasattr(spec, "shape") and len(spec.shape) >= 2 and int(spec.shape[0]) == world_size
    }
    if not spec_by_name:
        return set()

    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(entry_fn):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent

    dim_bindings = _extract_shape_dim_bindings(entry_fn, spec_by_name)
    referenced: set[str] = set()
    disqualified: set[str] = set()

    # Pattern 1 (PyPTO generated host_orch.py): tensors["name__ssa_v0"][r, 0:N, ...]
    for node in ast.walk(entry_fn):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "tensors"
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            base = _strip_ssa(node.slice.value)
            if base not in spec_by_name:
                continue
            parent = parents.get(id(node))
            # Reading `.shape` on a StackedDeviceTensor is valid and does not disqualify stacking.
            if isinstance(parent, ast.Attribute) and parent.value is node and parent.attr == "shape":
                continue
            referenced.add(base)
            tail = tuple(int(d) for d in spec_by_name[base].shape[1:])
            if not (isinstance(parent, ast.Subscript) and parent.value is node and _is_full_tail_slices(parent.slice, tail, dim_bindings)):
                disqualified.add(base)

    # Pattern 2 (direct function-param style): param[r] / param[r, 0:N, ...]
    if not referenced and len(entry_fn.args.args) == len(specs):
        param_to_name = {
            arg.arg: spec.name
            for arg, spec in zip(entry_fn.args.args, specs)
            if hasattr(spec, "shape") and spec.name in spec_by_name
        }
        for node in ast.walk(entry_fn):
            if isinstance(node, ast.Name) and node.id in param_to_name:
                base = param_to_name[node.id]
                parent = parents.get(id(node))
                if isinstance(parent, ast.Attribute) and parent.value is node and parent.attr == "shape":
                    continue
                referenced.add(base)
                tail = tuple(int(d) for d in spec_by_name[base].shape[1:])
                if not (isinstance(parent, ast.Subscript) and parent.value is node and _is_full_tail_slices(parent.slice, tail, dim_bindings)):
                    disqualified.add(base)

    return referenced - disqualified


def _replicated_input_param_names(
    compiled: Any,
    specs: list[Any],
    world_size: int,
    excluded_names: set[str],
) -> set[str]:
    """Return read-only L3 input names passed whole (un-sliced) into every per-rank dispatch.

    These tensors (e.g. 670 MB shared weights in CP2/CP4/CP8 cases) lack a leading
    ``world_size`` dimension, so ``_rank_sliced_param_names`` skips them. Without
    per-rank HBM pre-staging, ``simpler`` re-uploads them over PCIe inside
    ``chip.run.bind.args`` on every round, causing massive cross-rank launch skew.
    """
    if world_size <= 1:
        return set()
    orch_path = Path(compiled.output_dir) / "orchestration" / "host_orch.py"
    if not orch_path.is_file():
        return set()
    try:
        tree = ast.parse(orch_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return set()

    entry_name: str | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and target.attr == "_pypto_distributed_entry"
                    and isinstance(target.value, ast.Name)
                ):
                    entry_name = target.value.id
                    break
    entry_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and (entry_name is None or node.name == entry_name):
            entry_fn = node
            if node.name == entry_name:
                break
    if entry_fn is None:
        return set()

    # Locate the unique `for <rank_var> in range(...):` loop containing a single `_submit_chip(..., <rank_var>)`.
    submit_loops: list[ast.For] = []
    for node in ast.walk(entry_fn):
        if not (isinstance(node, ast.For) and isinstance(node.target, ast.Name)):
            continue
        if not (
            isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id == "range"
        ):
            continue
        rank_var = node.target.id
        submits = [
            call
            for call in ast.walk(node)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "_submit_chip"
        ]
        if (
            len(submits) == 1
            and len(submits[0].args) >= 5
            and isinstance(submits[0].args[4], ast.Name)
            and submits[0].args[4].id == rank_var
        ):
            submit_loops.append(node)
    if len(submit_loops) != 1:
        return set()
    rank_loop = submit_loops[0]
    loop_nodes = set(ast.walk(rank_loop))

    candidate_names = {
        spec.name
        for spec in specs
        if hasattr(spec, "shape")
        and getattr(spec, "direction", None) == "in"
        and spec.name not in excluded_names
    }
    if not candidate_names:
        return set()

    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(entry_fn):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent

    referenced: set[str] = set()
    disqualified: set[str] = set()
    for node in ast.walk(entry_fn):
        if not (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "tensors"
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            continue
        base = _strip_ssa(node.slice.value)
        if base not in candidate_names:
            continue
        parent = parents.get(id(node))
        if isinstance(parent, ast.Attribute) and parent.value is node and parent.attr == "shape":
            continue
        referenced.add(base)
        # Must be strictly inside rank_loop as the direct 2nd arg of `make_tensor_arg(orch._worker, tensors[...])`.
        is_direct_make_arg = (
            node in loop_nodes
            and isinstance(parent, ast.Call)
            and isinstance(parent.func, ast.Name)
            and parent.func.id == "make_tensor_arg"
            and len(parent.args) == 2
            and parent.args[1] is node
        )
        if not is_direct_make_arg:
            disqualified.add(base)

    return referenced - disqualified


def _audit_round_set(rounds: int, audit_round: int | None) -> set[int]:
    targets = {rounds - 1}
    if audit_round is not None and 0 <= int(audit_round) < rounds:
        targets.add(int(audit_round))
    return targets


def _run_l2_prestaged(
    compiled: Any,
    specs: list[Any],
    tensors: dict[str, torch.Tensor],
    scalar_specs_eff: dict[str, Any],
    cfg: Any,
    rounds: int,
    warmup: int,
    *,
    before_launch: Callable[[], None] | None = None,
    reset_input_names: set[str] | None = None,
    audit_round: int | None = None,
    audit_validate: Callable[[list[Any], dict[str, torch.Tensor], dict[str, Any], int], None] | None = None,
    output_canary_bytes: dict[str, int] | None = None,
) -> TrustedBenchStats:
    import golden.runner as gr
    from pypto.runtime import ChipWorker

    tensor_specs = [s for s in specs if hasattr(s, "shape")]
    reset_names = set(reset_input_names or ())
    canary_map = dict(output_canary_bytes or {})
    enable_sdma = bool(getattr(compiled, "runtime_config", {}).get("enable_sdma", False))
    audit_targets = _audit_round_set(rounds, audit_round)
    audit_validated: list[int] = []
    eff_samples: list[float] = []

    with ChipWorker(cfg, runtime=compiled.runtime_name, enable_sdma=enable_sdma) as worker:
        dev_tensors: dict[str, Any] = {}
        canary_cache: dict[str, torch.Tensor] = {}
        try:
            # Pre-stage all tensors in HBM strictly outside the timing loop.
            for spec in tensor_specs:
                init = (
                    tensors[spec.name]
                    if (spec.direction in ("in", "inout") or spec.name in reset_names)
                    else None
                )
                dev_tensors[spec.name] = worker.alloc_tensor(tuple(spec.shape), spec.dtype, init=init)

            ordered = gr._ordered_args(
                specs, tensors, scalar_specs_eff, ctypes_scalars=True, overrides=dev_tensors
            )
            handle = worker.register(compiled)

            for r in range(warmup + rounds):
                is_measured = r >= warmup
                # Outside timing window: restore mutable inputs/state & wipe/poison pure `out` HBM.
                if before_launch is not None:
                    before_launch()
                    for spec in tensor_specs:
                        if spec.direction in ("in", "inout") or spec.name in reset_names:
                            host = tensors[spec.name].contiguous()
                            dt = dev_tensors[spec.name]
                            worker.copy_to(dt.data_ptr, host.data_ptr(), dt.nbytes)

                for spec in tensor_specs:
                    if spec.direction == "out" and spec.name not in reset_names:
                        dt = dev_tensors[spec.name]
                        byte_val = int(canary_map.get(spec.name, CANARY_BYTE)) & 0xFF
                        if not _BRIDGE.device_memset(dt.data_ptr, dt.nbytes, byte_val):
                            buf = canary_cache.get(spec.name)
                            if buf is None:
                                buf = torch.empty(spec.shape, dtype=spec.dtype)
                                _poison_host_tensor(buf, byte_val)
                                canary_cache[spec.name] = buf
                            worker.copy_to(dt.data_ptr, buf.data_ptr(), dt.nbytes)

                _BRIDGE.device_sync()

                t0 = time.perf_counter_ns()
                _BRIDGE.begin_round(r)
                try:
                    handle(*ordered, config=cfg)
                finally:
                    _BRIDGE.end_round(r)
                t1 = time.perf_counter_ns()

                if is_measured:
                    m_idx = r - warmup
                    eff_samples.append(max(0.001, (t1 - t0) / 1000.0))
                    if m_idx in audit_targets and audit_validate is not None:
                        # D2H readback strictly outside timing window.
                        audit_tensors = dict(tensors)
                        for spec in tensor_specs:
                            if spec.is_output:
                                dt = dev_tensors[spec.name]
                                dst = torch.empty(spec.shape, dtype=spec.dtype)
                                worker.copy_from(dst.data_ptr(), dt.data_ptr, dt.nbytes)
                                audit_tensors[spec.name] = dst
                        audit_validate(tensor_specs, audit_tensors, scalar_specs_eff, m_idx)
                        audit_validated.append(m_idx)
        finally:
            for dt in dev_tensors.values():
                try:
                    worker.free_tensor(dt)
                except Exception:
                    pass

    return TrustedBenchStats(
        warmup=warmup,
        rounds=rounds,
        effective_us=eff_samples,
        device_us=list(eff_samples),
        pre_staged=True,
        audit_rounds_validated=audit_validated,
    )


def _run_l3_prestaged(
    compiled: Any,
    specs: list[Any],
    tensors: dict[str, torch.Tensor],
    scalar_specs_eff: dict[str, Any],
    cfg: Any,
    rounds: int,
    warmup: int,
    *,
    before_launch: Callable[[], None] | None = None,
    reset_input_names: set[str] | None = None,
    reset_persistent_windows: bool = False,
    audit_round: int | None = None,
    audit_validate: Callable[[list[Any], dict[str, torch.Tensor], dict[str, Any], int], None] | None = None,
    output_canary_bytes: dict[str, int] | None = None,
) -> TrustedBenchStats:
    import golden.runner as gr

    gr._share_in_place(tensors)
    tensor_specs = [s for s in specs if hasattr(s, "shape")]
    reset_names = set(reset_input_names or ())
    canary_map = dict(output_canary_bytes or {})
    dist_cfg = getattr(cfg, "distributed_config", None)
    world_size = len(dist_cfg.device_ids) if dist_cfg is not None else 1
    stackable_names = _rank_sliced_param_names(compiled, specs, world_size)
    replicated_names = _replicated_input_param_names(compiled, specs, world_size, stackable_names | reset_names)
    audit_targets = _audit_round_set(rounds, audit_round)
    audit_validated: list[int] = []
    eff_samples: list[float] = []
    pre_staged = False

    # Every PTOBench benchmark round is an independent single-step execution; retain
    # CommDomains across rounds while resetting persistent signal/comm windows so
    # single-step AtomicAdd/WaitGe sync signals never leak across rounds.
    with compiled.prepare(
        cfg,
        persistent=True,
        reset_persistent_windows=True,
    ) as rt:
        stacked_handles: dict[str, Any] = {}
        replicated_allocs: list[tuple[int, Any]] = []
        replicated_by_id: dict[int, tuple[Any, ...]] = {}
        patched_globals: dict[str, Any] | None = None
        orig_make_tensor_arg: Any = None
        orig_submit_chip: Any = None
        rank_state = [0]
        canary_hosts: dict[str, torch.Tensor] = {}
        try:
            can_stack = hasattr(rt, "alloc_stacked_tensor") and hasattr(rt, "copy_stacked_from")
            if can_stack and stackable_names:
                for spec in tensor_specs:
                    if spec.name not in stackable_names:
                        continue
                    if spec.direction == "out" and spec.name not in reset_names:
                        stacked_handles[spec.name] = gr._alloc_empty_stacked_tensor(rt, spec)
                    else:
                        stacked_handles[spec.name] = rt.alloc_stacked_tensor(tensors[spec.name])

            # Pre-stage read-only replicated inputs per rank so multi-card CP cases
            # never re-upload hundreds of MB over PCIe inside `chip.run.bind.args`.
            entry_fn = getattr(rt, "_states", {}).get(compiled, {}).get("entry_fn")
            can_replicate = (
                bool(replicated_names)
                and hasattr(rt, "alloc_tensor")
                and hasattr(rt, "free_tensor")
                and entry_fn is not None
                and isinstance(getattr(entry_fn, "__globals__", None), dict)
                and "make_tensor_arg" in entry_fn.__globals__
                and "_submit_chip" in entry_fn.__globals__
            )
            if can_replicate:
                for spec in tensor_specs:
                    if spec.name not in replicated_names:
                        continue
                    host_orig = tensors[spec.name]
                    host_init = host_orig.contiguous()
                    shards = []
                    for wid in range(world_size):
                        dt = rt.alloc_tensor(spec.shape, spec.dtype, init=host_init, worker_id=wid)
                        replicated_allocs.append((wid, dt))
                        shards.append(dt)
                    replicated_by_id[id(host_orig)] = tuple(shards)
                if replicated_by_id:
                    patched_globals = entry_fn.__globals__
                    orig_make_tensor_arg = patched_globals["make_tensor_arg"]
                    orig_submit_chip = patched_globals["_submit_chip"]

                    def _wrapped_make_tensor_arg(worker: Any, arg: Any) -> Any:
                        if isinstance(arg, torch.Tensor):
                            shards_t = replicated_by_id.get(id(arg))
                            if shards_t is not None:
                                r_idx = rank_state[0]
                                if not (0 <= r_idx < len(shards_t)):
                                    raise RuntimeError(
                                        f"Replicated pre-staged rank index {r_idx} out of range [0, {len(shards_t)})"
                                    )
                                arg = shards_t[r_idx]
                        return orig_make_tensor_arg(worker, arg)

                    def _wrapped_submit_chip(orch: Any, callable_id: Any, task_args: Any, config: Any, worker: Any) -> Any:
                        if worker != rank_state[0]:
                            raise RuntimeError(
                                f"Replicated pre-staged rank mismatch: expected worker={rank_state[0]}, got {worker!r}"
                            )
                        rank_state[0] += 1
                        return orig_submit_chip(orch, callable_id, task_args, config, worker)

                    patched_globals["make_tensor_arg"] = _wrapped_make_tensor_arg
                    patched_globals["_submit_chip"] = _wrapped_submit_chip

            pre_staged = bool(stacked_handles or replicated_by_id)

            ordered = gr._ordered_args(
                specs, tensors, scalar_specs_eff, ctypes_scalars=False, overrides=stacked_handles
            )
            handle = rt.register(compiled)

            for r in range(warmup + rounds):
                is_measured = r >= warmup
                if before_launch is not None:
                    before_launch()
                    for spec in tensor_specs:
                        if (spec.direction == "inout" or spec.name in reset_names) and spec.name in stacked_handles:
                            st = stacked_handles[spec.name]
                            host = tensors[spec.name].contiguous()
                            for rank, (shard, wid) in enumerate(zip(st.shards, st.worker_ids, strict=True)):
                                rt.copy_to(shard.data_ptr, host[rank].data_ptr(), shard.nbytes, worker_id=wid)

                for spec in tensor_specs:
                    if spec.direction != "out" or spec.name in reset_names:
                        continue
                    byte_val = int(canary_map.get(spec.name, CANARY_BYTE)) & 0xFF
                    if spec.name in stacked_handles:
                        st = stacked_handles[spec.name]
                        buf = canary_hosts.get(spec.name)
                        if buf is None:
                            buf = torch.empty(spec.shape, dtype=spec.dtype)
                            _poison_host_tensor(buf, byte_val)
                            canary_hosts[spec.name] = buf
                        for rank, (shard, wid) in enumerate(zip(st.shards, st.worker_ids, strict=True)):
                            rt.copy_to(shard.data_ptr, buf[rank].data_ptr(), shard.nbytes, worker_id=wid)
                    else:
                        _poison_host_tensor(tensors[spec.name], byte_val)

                rank_state[0] = 0
                t0 = time.perf_counter_ns()
                _BRIDGE.begin_round(r)
                try:
                    handle(*ordered, config=cfg)
                finally:
                    _BRIDGE.end_round(r)
                t1 = time.perf_counter_ns()

                if is_measured:
                    m_idx = r - warmup
                    eff_samples.append(max(0.001, (t1 - t0) / 1000.0))
                    if m_idx in audit_targets and audit_validate is not None:
                        audit_tensors = dict(tensors)
                        for spec in tensor_specs:
                            if not spec.is_output:
                                continue
                            if spec.name in stacked_handles:
                                dst = torch.empty(spec.shape, dtype=spec.dtype)
                                rt.copy_stacked_from(stacked_handles[spec.name], dst)
                                audit_tensors[spec.name] = dst
                        audit_validate(tensor_specs, audit_tensors, scalar_specs_eff, m_idx)
                        audit_validated.append(m_idx)
        finally:
            if patched_globals is not None:
                patched_globals["make_tensor_arg"] = orig_make_tensor_arg
                patched_globals["_submit_chip"] = orig_submit_chip
            for wid, dt in replicated_allocs:
                try:
                    rt.free_tensor(dt, worker_id=wid)
                except Exception:
                    pass
            for name, st in stacked_handles.items():
                try:
                    rt.free_stacked_tensor(st)
                except Exception:
                    pass

    return TrustedBenchStats(
        warmup=warmup,
        rounds=rounds,
        effective_us=eff_samples,
        device_us=list(eff_samples),
        pre_staged=pre_staged,
        audit_rounds_validated=audit_validated,
    )


def _run_l3_resident_trusted(
    compiled: Any,
    specs: list[Any],
    tensors: dict[str, torch.Tensor],
    scalar_specs_eff: dict[str, Any],
    cfg: Any,
    golden_outputs: dict[str, torch.Tensor] | None,
    rtol: float,
    atol: float,
    compare_fn: dict[str, Callable],
    *,
    benchmark_enabled: bool | None = None,
    before_launch: Callable[[], None] | None = None,
    capture_outputs: bool = False,
    reset_input_names: list[str] | tuple[str, ...] | None = None,
    reset_persistent_windows: bool = False,
    audit_round: int | None = None,
    audit_validate: Callable[[list[Any], dict[str, torch.Tensor], dict[str, Any], int], None] | None = None,
    output_canary_bytes: dict[str, int] | None = None,
) -> TrustedBenchStats | None:
    """Resident L3 path instrumented with Referee rounds, canary poisoning & bench_audit."""
    import golden.runner as gr

    bench = gr._bench_enabled() if benchmark_enabled is None else benchmark_enabled
    if not bench:
        return gr._orig_run_l3_resident(
            compiled, specs, tensors, scalar_specs_eff, cfg, golden_outputs, rtol, atol, compare_fn,
            benchmark_enabled=False, before_launch=before_launch, capture_outputs=capture_outputs,
            reset_input_names=reset_input_names, reset_persistent_windows=reset_persistent_windows,
        )

    gr._share_in_place(tensors)
    pure_out_names = gr._l3_pure_out_names(compiled)
    tensor_specs = [s for s in specs if hasattr(s, "shape")]
    resident_specs = [s for s in tensor_specs if s.is_resident]
    resident_names = {s.name for s in resident_specs}
    reset_names_set = set(reset_input_names or ())
    dist_cfg = getattr(cfg, "distributed_config", None)
    world_size = len(dist_cfg.device_ids) if dist_cfg is not None else 1
    stackable_names = _rank_sliced_param_names(compiled, specs, world_size)
    rounds, warmup = gr._resident_loop_sizes()
    audit_targets = _audit_round_set(rounds, audit_round)
    audit_validated: list[int] = []
    eff_samples: list[float] = []
    canary_hosts: dict[str, torch.Tensor] = {}
    canary_map = dict(output_canary_bytes or {})

    with compiled.prepare(
        cfg, persistent=True, reset_persistent_windows=reset_persistent_windows
    ) as rt:
        staged_specs: list[Any] = list(resident_specs)
        resident_handles: list[tuple[str, Any, bool, int]] = []
        try:
            for s in resident_specs:
                if s.resident == "stacked":
                    if s.name in pure_out_names and s.name not in reset_names_set:
                        h = gr._alloc_empty_stacked_tensor(rt, s)
                    else:
                        h = rt.alloc_stacked_tensor(tensors[s.name])
                    resident_handles.append((s.name, h, True, 0))
                else:
                    wid = int(s.resident)
                    init = None if (s.name in pure_out_names and s.name not in reset_names_set) else tensors[s.name]
                    h = rt.alloc_tensor(tuple(s.shape), s.dtype, init=init, worker_id=wid)
                    resident_handles.append((s.name, h, False, wid))

            # Also pre-stage non-resident rank-sliced IO tensors in HBM so PCIe H2D/D2H
            # stays strictly outside [ROUND_BEGIN, ROUND_END] (e.g. multi-stage prefill layers).
            can_stack = hasattr(rt, "alloc_stacked_tensor") and hasattr(rt, "copy_stacked_from")
            if can_stack and stackable_names:
                for s in tensor_specs:
                    if s.name in resident_names or s.name not in stackable_names:
                        continue
                    if (s.direction == "out" or s.name in pure_out_names) and s.name not in reset_names_set:
                        h = gr._alloc_empty_stacked_tensor(rt, s)
                    else:
                        h = rt.alloc_stacked_tensor(tensors[s.name])
                    staged_specs.append(s)
                    resident_handles.append((s.name, h, True, 0))

            resident_map = {name: (h, is_stacked, wid) for name, h, is_stacked, wid in resident_handles}
            resident_args = {name: h for name, h, _, _ in resident_handles}

            def _args(dispatch_idx: int | None) -> list[Any]:
                return gr._ordered_args(
                    specs, tensors, scalar_specs_eff, ctypes_scalars=False,
                    benchmark_dispatch_index=dispatch_idx, overrides=resident_args,
                )

            def _poison_outs() -> None:
                for spec in tensor_specs:
                    if spec.direction != "out" or spec.name in reset_names_set:
                        continue
                    byte_val = int(canary_map.get(spec.name, CANARY_BYTE)) & 0xFF
                    if spec.name in resident_map:
                        h, is_stacked, wid = resident_map[spec.name]
                        buf = canary_hosts.get(spec.name)
                        if buf is None:
                            buf = torch.empty(spec.shape, dtype=spec.dtype)
                            _poison_host_tensor(buf, byte_val)
                            canary_hosts[spec.name] = buf
                        if is_stacked:
                            for rank, (shard, swid) in enumerate(zip(h.shards, h.worker_ids, strict=True)):
                                rt.copy_to(shard.data_ptr, buf[rank].data_ptr(), shard.nbytes, worker_id=swid)
                        else:
                            rt.copy_to(h.data_ptr, buf.data_ptr(), h.nbytes, worker_id=wid)
                    else:
                        _poison_host_tensor(tensors[spec.name], byte_val)

            def _reset_l3_pass() -> None:
                if before_launch is not None:
                    before_launch()
                gr._restore_resident_inout(
                    rt, staged_specs, resident_handles, tensors,
                    tuple(reset_names_set) if reset_names_set else reset_input_names,
                )

            with gr.l3_pass_reset(_reset_l3_pass):
                # Pass 1 correctness dispatch (outside measured rounds, matches warmup[0] semantics).
                if before_launch is not None:
                    _reset_l3_pass()
                rt(*_args(None), config=cfg)
                if golden_outputs is not None or capture_outputs:
                    gr._readback_resident_outputs(rt, staged_specs, resident_handles, tensors)
                    if golden_outputs is not None:
                        gr._validate(tensor_specs, tensors, golden_outputs, rtol, atol, compare_fn, scalar_specs_eff)
                correctness_outputs = (
                    {s.name: tensors[s.name].detach().clone() for s in tensor_specs if s.is_output}
                    if capture_outputs
                    else {}
                )

                # Pass 2: warmup + rounds strictly bracketed by RefereeHost.
                for r in range(warmup + rounds):
                    is_measured = r >= warmup
                    if before_launch is not None:
                        _reset_l3_pass()
                    _poison_outs()
                    t0 = time.perf_counter_ns()
                    _BRIDGE.begin_round(r)
                    try:
                        rt(*_args(r), config=cfg)
                    finally:
                        _BRIDGE.end_round(r)
                    t1 = time.perf_counter_ns()

                    if is_measured:
                        m_idx = r - warmup
                        eff_samples.append(max(0.001, (t1 - t0) / 1000.0))
                        if m_idx in audit_targets and audit_validate is not None:
                            gr._readback_resident_outputs(rt, staged_specs, resident_handles, tensors)
                            audit_validate(tensor_specs, tensors, scalar_specs_eff, m_idx)
                            audit_validated.append(m_idx)

                for name, val in correctness_outputs.items():
                    tensors[name].copy_(val)
        finally:
            for _, h, is_stacked, wid in resident_handles:
                try:
                    if is_stacked:
                        rt.free_stacked_tensor(h)
                    else:
                        rt.free_tensor(h, worker_id=wid)
                except Exception:
                    pass

    return TrustedBenchStats(
        warmup=warmup,
        rounds=rounds,
        effective_us=eff_samples,
        device_us=list(eff_samples),
        pre_staged=True,
        audit_rounds_validated=audit_validated,
    )


@contextlib.contextmanager
def install_runner_hooks(
    *,
    audit_round: int | None = None,
    audit_validate: Callable[[list[Any], dict[str, torch.Tensor], dict[str, Any], int], None] | None = None,
    reset_input_names: list[str] | tuple[str, ...] | set[str] | None = None,
    output_canary_bytes: dict[str, int] | None = None,
):
    """Patch golden.runner's L2, L3, and L3-resident benchmark hooks while active."""
    if not bootstrap():
        yield
        return

    import golden.runner as gr

    orig_l2 = gr._run_benchmark
    orig_l3 = gr._run_benchmark_l3
    orig_res = gr._run_l3_resident
    orig_snap = getattr(gr, "_launch_reset_snapshot", None)
    gr._orig_run_l3_resident = orig_res
    reset_set = set(reset_input_names or ())

    def hook_snap(tensor_specs, tensors, *, reset_input_names=None):
        if reset_input_names:
            reset_set.update(reset_input_names)
        snap = orig_snap(tensor_specs, tensors, reset_input_names=reset_input_names)
        # Snapshot case-declared initial_state tensors even when compiler-stamped `in`/`out` (0 `inout` params).
        if os.environ.get("PYPTO_BENCH_RESET_INPUTS", "").strip() == "each_launch" and reset_set:
            snap = dict(snap) if snap else {}
            for spec in tensor_specs:
                if spec.name in reset_set and spec.name in tensors and spec.name not in snap:
                    snap[spec.name] = tensors[spec.name].detach().clone()
            snap = snap or None
        if snap:
            reset_set.update(snap.keys())
        return snap

    def hook_l2(compiled, specs, tensors, scalar_specs_eff, cfg, rounds, warmup, before_launch=None):
        gr._reject_stepped(
            scalar_specs_eff.values(),
            "L2 benchmark does not support ScalarSpec benchmark_step",
        )
        return _run_l2_prestaged(
            compiled, specs, tensors, scalar_specs_eff, cfg, rounds, warmup,
            before_launch=before_launch, reset_input_names=reset_set,
            audit_round=audit_round, audit_validate=audit_validate,
            output_canary_bytes=output_canary_bytes,
        )

    def hook_l3(
        compiled, specs, tensors, scalar_specs_eff, cfg, rounds, warmup,
        before_launch=None, reset_persistent_windows=False,
    ):
        gr._reject_stepped(
            scalar_specs_eff.values(),
            "non-resident L3 benchmark does not support ScalarSpec benchmark_step "
            "(mark the program's weights resident)",
        )
        return _run_l3_prestaged(
            compiled, specs, tensors, scalar_specs_eff, cfg, rounds, warmup,
            before_launch=before_launch, reset_input_names=reset_set,
            reset_persistent_windows=reset_persistent_windows,
            audit_round=audit_round, audit_validate=audit_validate,
            output_canary_bytes=output_canary_bytes,
        )

    def hook_res(
        compiled, specs, tensors, scalar_specs_eff, cfg, golden_outputs, rtol, atol, compare_fn,
        benchmark_enabled=None, before_launch=None, capture_outputs=False,
        reset_input_names=None, reset_persistent_windows=False,
    ):
        merged_reset = tuple(sorted(reset_set | set(reset_input_names or ()))) or None
        return _run_l3_resident_trusted(
            compiled, specs, tensors, scalar_specs_eff, cfg, golden_outputs, rtol, atol, compare_fn,
            benchmark_enabled=benchmark_enabled, before_launch=before_launch,
            capture_outputs=capture_outputs, reset_input_names=merged_reset,
            reset_persistent_windows=reset_persistent_windows,
            audit_round=audit_round, audit_validate=audit_validate,
            output_canary_bytes=output_canary_bytes,
        )

    gr._run_benchmark = hook_l2
    gr._run_benchmark_l3 = hook_l3
    gr._run_l3_resident = hook_res
    if orig_snap is not None:
        gr._launch_reset_snapshot = hook_snap
    try:
        yield
    finally:
        gr._run_benchmark = orig_l2
        gr._run_benchmark_l3 = orig_l3
        gr._run_l3_resident = orig_res
        if orig_snap is not None:
            gr._launch_reset_snapshot = orig_snap
        if hasattr(gr, "_orig_run_l3_resident"):
            delattr(gr, "_orig_run_l3_resident")
