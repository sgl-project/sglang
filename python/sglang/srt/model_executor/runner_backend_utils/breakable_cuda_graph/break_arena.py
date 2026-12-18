# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""External scratch arena for bridging tensors across breakable CUDA graph breaks.

When multiple bucket graphs are captured into a shared CUDA graph memory pool,
eager break closures must not hold weak references to pool-allocated blocks:
PyTorch's caching allocator treats unreferenced pool blocks as inactive once a
bucket's capture ends, so a later bucket can split, reassign, or overwrite them.
Conversely, retaining strong Python references to every pool intermediate pins
O(buckets * layers) of VRAM.

``SharedBreakArena`` breaks this tradeoff by bridging pool-allocated break
arguments through a single external ``uint8`` slab allocated outside the graph
pool:

- Segment ``i`` copies required pool storages into aligned arena slices before
  ending.
- The eager break operates on strongly-referenced arena views (with storage
  aliasing, strides, and non-dim-0 shapes preserved) and strongly-referenced
  external tensors (weights, static inputs), holding zero weak references and
  zero pointers into the graph pool.
- Segment ``i + 1`` copies written arena slices back into the original pool
  storages right after starting.

Because segments and breaks execute sequentially on one stream, all breaks
across all layers and all buckets share one scratch slab of size
``O(peak single break)``.
"""

from __future__ import annotations

import inspect
from bisect import bisect_right
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Optional

import torch

ARENA_ALIGNMENT_BYTES = 512

_current_arena_sizer_var: ContextVar[Optional[BreakArenaSizer]] = ContextVar(
    "current_arena_sizer", default=None
)


def _align_up(nbytes: int, alignment: int = ARENA_ALIGNMENT_BYTES) -> int:
    return (nbytes + alignment - 1) & ~(alignment - 1)


def _iter_device_tensors(value: Any) -> Iterator[torch.Tensor]:
    if torch.is_tensor(value):
        if value.device.type not in ("cpu", "meta"):
            yield value
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            yield from _iter_device_tensors(item)
        return
    if isinstance(value, dict):
        for item in value.values():
            yield from _iter_device_tensors(item)


def collect_excluded_storage_ptrs(*objs: Any) -> frozenset[int]:
    """Collect accelerator storage pointers for static objects (e.g. model
    parameters/buffers or shared output buffers) so ``BreakArenaSizer`` does not
    reserve scratch space for tensors that never live in the graph pool."""
    ptrs: set[int] = set()

    def _visit(obj: Any) -> None:
        if obj is None:
            return
        if isinstance(obj, torch.nn.Module):
            for tensor in obj.parameters():
                if tensor.device.type not in ("cpu", "meta") and tensor.numel() > 0:
                    ptrs.add(tensor.untyped_storage().data_ptr())
            for tensor in obj.buffers():
                if tensor.device.type not in ("cpu", "meta") and tensor.numel() > 0:
                    ptrs.add(tensor.untyped_storage().data_ptr())
            return
        if torch.is_tensor(obj):
            if obj.device.type not in ("cpu", "meta") and obj.numel() > 0:
                ptrs.add(obj.untyped_storage().data_ptr())
            return
        if isinstance(obj, (tuple, list)):
            for item in obj:
                _visit(item)
            return
        if isinstance(obj, dict):
            for item in obj.values():
                _visit(item)
            return
        tensors_attr = getattr(obj, "tensors", None)
        if isinstance(tensors_attr, dict):
            _visit(tensors_attr)

    for obj in objs:
        _visit(obj)
    return frozenset(ptrs)


def _normalize_param_names(
    names: Optional[Iterable[str]], label: str
) -> frozenset[str]:
    if names is None:
        return frozenset()
    if isinstance(names, str):
        raise TypeError(f"{label} must be an iterable of parameter names, not a str")
    return frozenset(names)


@dataclass(frozen=True)
class BreakDirectionSpec:
    """Validated per-parameter copy direction hints for an ``eager_on_graph`` break."""

    pos_names: tuple[str, ...]
    var_pos_name: Optional[str]
    read_only: frozenset[str]
    write_only: frozenset[str]
    scratch: frozenset[str]

    @classmethod
    def from_callable(
        cls,
        fn: Callable[..., Any],
        *,
        read_only: Optional[Iterable[str]] = None,
        write_only: Optional[Iterable[str]] = None,
        scratch: Optional[Iterable[str]] = None,
    ) -> BreakDirectionSpec:
        ro = _normalize_param_names(read_only, "read_only")
        wo = _normalize_param_names(write_only, "write_only")
        sc = _normalize_param_names(scratch, "scratch")

        overlap = (ro & wo) | (ro & sc) | (wo & sc)
        if overlap:
            raise ValueError(
                f"Overlapping eager_on_graph direction hints for {fn.__qualname__}: "
                f"{sorted(overlap)}"
            )

        sig = inspect.signature(fn)
        pos_names: list[str] = []
        var_pos_name: Optional[str] = None
        has_var_kw = False
        for param in sig.parameters.values():
            if param.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ):
                pos_names.append(param.name)
            elif param.kind == inspect.Parameter.VAR_POSITIONAL:
                var_pos_name = param.name
            elif param.kind == inspect.Parameter.VAR_KEYWORD:
                has_var_kw = True

        if not has_var_kw:
            unknown = (ro | wo | sc) - set(sig.parameters)
            if unknown:
                raise ValueError(
                    f"Unknown eager_on_graph direction hint parameter(s) for "
                    f"{fn.__qualname__}: {sorted(unknown)}"
                )

        return cls(
            pos_names=tuple(pos_names),
            var_pos_name=var_pos_name,
            read_only=ro,
            write_only=wo,
            scratch=sc,
        )

    def direction_for(self, param_name: Optional[str]) -> tuple[bool, bool]:
        if param_name is None:
            return True, True
        if param_name in self.scratch:
            return False, False
        if param_name in self.read_only:
            return True, False
        if param_name in self.write_only:
            return False, True
        return True, True

    def pos_param_name(self, index: int) -> Optional[str]:
        if index < len(self.pos_names):
            return self.pos_names[index]
        return self.var_pos_name


class PoolSegmentTracker:
    """Track virtual address ranges belonging to a CUDA graph memory pool.

    Uses ``torch.cuda.memory_snapshot(pool_id, include_traces=False)``, which
    reads host-side caching-allocator metadata and is safe during global stream
    capture. Cached segments are refreshed at most once per break on cache miss.
    """

    def __init__(self, pool_id: tuple[int, int]) -> None:
        self._pool_id = pool_id
        self._starts: list[int] = []
        self._ends: list[int] = []
        self._refreshed_this_break = False

    def begin_break(self) -> None:
        self._refreshed_this_break = False

    def _refresh(self) -> None:
        segments = torch.cuda.memory_snapshot(self._pool_id, include_traces=False)
        ranges = sorted(
            (seg["address"], seg["address"] + seg["total_size"])
            for seg in segments
            if seg["total_size"] > 0
        )
        self._starts = [start for start, _ in ranges]
        self._ends = [end for _, end in ranges]
        self._refreshed_this_break = True

    def _contains(self, ptr: int) -> bool:
        idx = bisect_right(self._starts, ptr) - 1
        return idx >= 0 and ptr < self._ends[idx]

    def is_in_pool(self, ptr: int) -> bool:
        if ptr == 0:
            return False
        if self._contains(ptr):
            return True
        if not self._refreshed_this_break:
            self._refresh()
            return self._contains(ptr)
        return False


class BreakArenaSizer:
    """Measure aligned storage bytes crossing ``eager_on_graph`` breaks during warmup."""

    def __init__(self, exclude_ptrs: Optional[Iterable[int]] = None) -> None:
        self._exclude_ptrs: frozenset[int] = (
            frozenset(exclude_ptrs) if exclude_ptrs is not None else frozenset()
        )
        self.peak_break_bytes: int = 0
        self.total_break_bytes: int = 0
        self.num_breaks: int = 0

    def record_break(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any = None,
    ) -> None:
        seen: dict[int, int] = {}

        def _visit(value: Any) -> None:
            for tensor in _iter_device_tensors(value):
                if tensor.numel() == 0:
                    continue
                storage = tensor.untyped_storage()
                sptr = storage.data_ptr()
                nbytes = storage.nbytes()
                if nbytes == 0 or sptr in self._exclude_ptrs or sptr in seen:
                    continue
                seen[sptr] = nbytes

        _visit(args)
        _visit(kwargs)
        if output is not None:
            _visit(output)

        break_bytes = sum(_align_up(nbytes) for nbytes in seen.values())
        if break_bytes > self.peak_break_bytes:
            self.peak_break_bytes = break_bytes
        self.total_break_bytes += break_bytes
        self.num_breaks += 1

    def required_bytes(self, mode: str = "per_break") -> int:
        if mode == "per_break":
            return self.peak_break_bytes
        if mode == "per_bucket":
            return self.total_break_bytes
        raise ValueError(f"Unsupported SharedBreakArena mode: {mode!r}")


def get_break_arena_sizer() -> Optional[BreakArenaSizer]:
    return _current_arena_sizer_var.get()


@contextmanager
def measure_break_arena(sizer: BreakArenaSizer) -> Iterator[BreakArenaSizer]:
    """Install ``sizer`` during eager warmup to size a ``SharedBreakArena``."""
    token = _current_arena_sizer_var.set(sizer)
    try:
        yield sizer
    finally:
        _current_arena_sizer_var.reset(token)


@dataclass
class _StoragePlan:
    orig_storage: torch.UntypedStorage
    nbytes: int
    device: torch.device
    needs_in: bool
    needs_out: bool


class BreakBridge:
    """Bridged arguments and segment-boundary D2D copies for one graph break."""

    __slots__ = (
        "bridged_args",
        "bridged_kwargs",
        "bridged_output",
        "in_copies",
        "out_copies",
    )

    def __init__(
        self,
        bridged_args: tuple[Any, ...],
        bridged_kwargs: dict[str, Any],
        bridged_output: Any,
        in_copies: list[tuple[torch.Tensor, torch.Tensor]],
        out_copies: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        self.bridged_args = bridged_args
        self.bridged_kwargs = bridged_kwargs
        self.bridged_output = bridged_output
        self.in_copies = in_copies
        self.out_copies = out_copies

    def record_in_copies(self) -> None:
        if not self.in_copies:
            return
        with torch.no_grad():
            for dst, src in self.in_copies:
                dst.copy_(src)

    def record_out_copies(self) -> None:
        if not self.out_copies:
            return
        with torch.no_grad():
            for dst, src in self.out_copies:
                dst.copy_(src)


class SharedBreakArena:
    """External scratch arena shared across breakable CUDA graph buckets.

    Must be sized via :meth:`ensure_capacity` outside CUDA stream capture (for
    example after the eager warmup pass) so capture performs zero external
    allocations.
    """

    def __init__(
        self,
        device: torch.device | str,
        *,
        mode: str = "per_break",
    ) -> None:
        if mode not in ("per_break", "per_bucket"):
            raise ValueError(
                f"SharedBreakArena mode must be 'per_break' or 'per_bucket', got {mode!r}"
            )
        self._device = torch.device(device)
        self._mode = mode
        self._slabs: list[torch.Tensor] = []
        self._active_slab: Optional[torch.Tensor] = None
        self._bucket_offset: int = 0

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def capacity_bytes(self) -> int:
        return 0 if self._active_slab is None else self._active_slab.numel()

    @property
    def total_allocated_bytes(self) -> int:
        return sum(slab.numel() for slab in self._slabs)

    @property
    def num_slabs(self) -> int:
        return len(self._slabs)

    def ensure_capacity(
        self,
        required_bytes: int,
        *,
        memory_saver_region: Optional[Callable[[], AbstractContextManager]] = None,
    ) -> None:
        """Ensure the active slab holds at least ``required_bytes``.

        Previously allocated slabs remain strongly referenced so graphs captured
        against an earlier smaller slab stay valid when buckets are captured in
        ascending order.
        """
        aligned = _align_up(required_bytes)
        if aligned == 0 or aligned <= self.capacity_bytes:
            return
        region_ctx = (
            memory_saver_region() if memory_saver_region is not None else nullcontext()
        )
        # Allocate outside inference_mode so the scratch slab remains mutable in
        # both inference_mode and regular no_grad/eager execution.
        with region_ctx, torch.inference_mode(False), torch.no_grad():
            slab = torch.empty(aligned, dtype=torch.uint8, device=self._device)
        self._slabs.append(slab)
        self._active_slab = slab

    def begin_capture(self) -> None:
        self._bucket_offset = 0

    def clear(self) -> None:
        self._slabs.clear()
        self._active_slab = None
        self._bucket_offset = 0

    def bridge_break(
        self,
        pool_tracker: PoolSegmentTracker,
        *,
        raw_args: tuple[Any, ...],
        raw_kwargs: dict[str, Any],
        raw_output: Any,
        has_output: bool,
        pass_output: bool,
        direction_spec: BreakDirectionSpec,
    ) -> BreakBridge:
        pool_tracker.begin_break()
        plans: dict[int, _StoragePlan] = {}

        def _register(value: Any, needs_in: bool, needs_out: bool) -> None:
            for tensor in _iter_device_tensors(value):
                if tensor.numel() == 0:
                    continue
                storage = tensor.untyped_storage()
                sptr = storage.data_ptr()
                nbytes = storage.nbytes()
                if nbytes == 0 or not pool_tracker.is_in_pool(sptr):
                    continue
                plan = plans.get(sptr)
                if plan is None:
                    plans[sptr] = _StoragePlan(
                        orig_storage=storage,
                        nbytes=nbytes,
                        device=tensor.device,
                        needs_in=needs_in,
                        needs_out=needs_out,
                    )
                else:
                    plan.needs_in = plan.needs_in or needs_in
                    plan.needs_out = plan.needs_out or needs_out

        for idx, arg in enumerate(raw_args):
            needs_in, needs_out = direction_spec.direction_for(
                direction_spec.pos_param_name(idx)
            )
            _register(arg, needs_in, needs_out)
        for key, val in raw_kwargs.items():
            needs_in, needs_out = direction_spec.direction_for(key)
            _register(val, needs_in, needs_out)
        if has_output:
            _register(raw_output, needs_in=False, needs_out=True)

        slab_offsets: dict[int, int] = {}
        in_copies: list[tuple[torch.Tensor, torch.Tensor]] = []
        out_copies: list[tuple[torch.Tensor, torch.Tensor]] = []

        if plans:
            offset = 0 if self._mode == "per_break" else self._bucket_offset
            needed = sum(_align_up(plan.nbytes) for plan in plans.values())
            if self._active_slab is None or offset + needed > self.capacity_bytes:
                raise RuntimeError(
                    "SharedBreakArena capacity exceeded during graph capture: "
                    f"need {offset + needed} bytes (offset={offset}, break={needed}), "
                    f"capacity={self.capacity_bytes} bytes (mode={self._mode!r}). "
                    "Ensure BreakArenaSizer measured an equivalent warmup pass "
                    "and called ensure_capacity() before capture."
                )
            slab = self._active_slab
            slab_storage = slab.untyped_storage()
            with torch.inference_mode(False), torch.no_grad():
                for sptr, plan in plans.items():
                    slab_offsets[sptr] = offset
                    if plan.needs_in or plan.needs_out:
                        arena_u8 = slab[offset : offset + plan.nbytes]
                        pool_u8 = torch.empty(
                            0, dtype=torch.uint8, device=plan.device
                        ).set_(plan.orig_storage, 0, (plan.nbytes,), (1,))
                        if plan.needs_in:
                            in_copies.append((arena_u8, pool_u8))
                        if plan.needs_out:
                            out_copies.append((pool_u8, arena_u8))
                    offset += _align_up(plan.nbytes)
            if self._mode == "per_bucket":
                self._bucket_offset = offset
        else:
            slab_storage = None

        def _rewrite(value: Any) -> Any:
            if torch.is_tensor(value):
                if value.device.type in ("cpu", "meta"):
                    return value
                if value.numel() == 0:
                    # Detach zero-element views from nonempty projection bases.
                    return torch.empty_strided(
                        value.shape,
                        value.stride(),
                        dtype=value.dtype,
                        device=value.device,
                    )
                sptr = value.untyped_storage().data_ptr()
                base_byte = slab_offsets.get(sptr)
                if base_byte is None:
                    # External (non-pool) tensor: retain a strong reference directly.
                    return value
                elem_size = value.element_size()
                assert base_byte % elem_size == 0
                assert slab_storage is not None
                with torch.inference_mode(False), torch.no_grad():
                    view = torch.empty(0, dtype=value.dtype, device=value.device)
                    view.set_(
                        slab_storage,
                        base_byte // elem_size + value.storage_offset(),
                        value.shape,
                        value.stride(),
                    )
                return view
            if isinstance(value, tuple):
                return tuple(_rewrite(item) for item in value)
            if isinstance(value, list):
                return [_rewrite(item) for item in value]
            if isinstance(value, dict):
                return {k: _rewrite(v) for k, v in value.items()}
            return value

        bridged_args = tuple(_rewrite(arg) for arg in raw_args)
        bridged_kwargs = {k: _rewrite(v) for k, v in raw_kwargs.items()}
        bridged_output = _rewrite(raw_output) if has_output else None
        if has_output and pass_output:
            bridged_kwargs["out"] = bridged_output

        return BreakBridge(
            bridged_args=bridged_args,
            bridged_kwargs=bridged_kwargs,
            bridged_output=bridged_output,
            in_copies=in_copies,
            out_copies=out_copies,
        )
