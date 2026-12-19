from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from enum import Enum
from typing import TYPE_CHECKING, TypeVar

import msgspec
import torch

if TYPE_CHECKING:
    from sglang.kernels.ops.lora.common.route_view import RouteView

logger = logging.getLogger(__name__)

_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)

# PyTorch's CUDA allocator granularity; CuTeDSL assumes 16-byte tensor bases.
_STAGE_ALIGNMENT = 512

# An eager forward keeps a small buffer up to this size and frees a larger one.
# Arbitrary; a decode batch's small buffers stay below it, a long prefill's do not.
_EAGER_KEEP_BYTES = 8 << 20

_T = TypeVar("_T")


class MoeStageGroup(Enum):
    """When a stage buffer of one MoE layer forward is live. Neighbours in this
    order overlap in time and never share bytes; every other pair may."""

    INPUT = 0  # gate/up GEMM input rows: fill to gate/up GEMM
    GATE_UP = 1  # gate/up output, LoRA bridge and delta: gate/up to activation
    ACT = 2  # activation output and its quantized copy: activation to down
    DOWN = 3  # down output, LoRA bridge and delta: down to finalize
    TAIL = 4  # written after the down stage has joined: to finalize


class MoeStageSpec(msgspec.Struct, frozen=True, kw_only=True):
    group: MoeStageGroup
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype


class _StageSlot(msgspec.Struct, frozen=True, kw_only=True):
    offset: int  # bytes
    nbytes: int
    shape: tuple[int, ...]
    dtype: torch.dtype


class MoeStageLayout(msgspec.Struct, frozen=True, kw_only=True):
    """Byte offsets of one MoE layer's stage buffers inside a slab of nbytes."""

    nbytes: int
    slots: dict[str, _StageSlot]


def _align_up(nbytes: int) -> int:
    return -(-nbytes // _STAGE_ALIGNMENT) * _STAGE_ALIGNMENT


def plan_moe_stage_layout(specs: Sequence[MoeStageSpec]) -> MoeStageLayout:
    """Pack GATE_UP and DOWN from the low end, INPUT, ACT and TAIL from the high end."""
    sizes = [math.prod(spec.shape) * spec.dtype.itemsize for spec in specs]
    group_bytes = [0] * len(MoeStageGroup)
    for spec, nbytes in zip(specs, sizes):
        group_bytes[spec.group.value] += _align_up(nbytes)
    total = max(first + second for first, second in zip(group_bytes, group_bytes[1:]))
    cursors = [0] * len(MoeStageGroup)
    slots: dict[str, _StageSlot] = {}
    for spec, nbytes in zip(specs, sizes):
        if spec.name in slots:
            raise ValueError(f"stage buffer {spec.name!r} is declared twice")
        group = spec.group.value
        aligned = _align_up(nbytes)
        offset = cursors[group] if group % 2 else total - cursors[group] - aligned
        cursors[group] += aligned
        slots[spec.name] = _StageSlot(
            offset=offset, nbytes=nbytes, shape=spec.shape, dtype=spec.dtype
        )
    return MoeStageLayout(nbytes=total, slots=slots)


class _StageLayer:
    """The slab and layout serving stage() during one MoE layer forward."""

    def __init__(self, layout: MoeStageLayout, slab: torch.Tensor) -> None:
        self.layout = layout
        self._slab = slab
        self._typed: dict[torch.dtype, torch.Tensor] = {}

    def view(self, slot: _StageSlot) -> torch.Tensor:
        typed = self._typed.get(slot.dtype)
        if typed is None:
            typed = self._typed[slot.dtype] = self._slab.view(slot.dtype)
        itemsize = slot.dtype.itemsize
        start = slot.offset // itemsize
        return typed[start : start + slot.nbytes // itemsize].view(slot.shape)


class LoraWorkspace:
    """Reusable, stream-local scratch for LoRA runners.

    Warm up on the streams used during capture. Graph phases use separate
    buffers; outgrown graph storage stays alive for existing captures.
    A MoE layer's stage buffers come from one slab per stream that both phases
    share; an eager forward keeps only zero-at-rest and small buffers.
    """

    def __init__(self) -> None:
        self._graph_storage: dict[
            tuple[str, torch.dtype, torch.device, int, bool], torch.Tensor
        ] = {}
        self._retired: list[torch.Tensor] = []
        self._eager_buffers: dict[
            tuple[str, torch.dtype, torch.device, int], torch.Tensor
        ] = {}
        # Stage slabs and the ones a capture baked in, by device and calling stream.
        self._slabs: dict[tuple[torch.device, int], torch.Tensor] = {}
        self._captured_slabs: set[tuple[torch.device, int]] = set()
        self._layer: _StageLayer | None = None
        self._streams: dict[tuple[torch.device, int], torch.cuda.Stream] = {}
        self._events: dict[tuple[torch.device, int, str], torch.cuda.Event] = {}
        self._graph_mode = False
        self._is_prefill_graph = False
        self.routes: dict[tuple, dict[tuple, RouteView]] = {}

    def route(
        self, mapping: torch.Tensor, key: tuple, build: Callable[[], RouteView]
    ) -> RouteView:
        stream = self._caller(mapping.device) if mapping.is_cuda else 0
        routes = self.routes.setdefault((mapping.device, stream), {})
        key = (
            self._graph_mode,
            self._is_prefill_graph if self._graph_mode else False,
            mapping.dtype,
            mapping.data_ptr(),
            mapping.numel(),
            mapping.stride(),
            *key,
        )
        route = routes.get(key)
        if route is None:
            route = build()
            routes[key] = route
        return route

    def begin_forward(
        self, *, graph_mode: bool, is_prefill_graph: bool = False
    ) -> None:
        self._graph_mode = bool(graph_mode)
        self._is_prefill_graph = bool(is_prefill_graph)

    @staticmethod
    def _capturing(device: torch.device) -> bool:
        return device.type == "cuda" and torch.cuda.is_current_stream_capturing()

    def tensor(
        self,
        name: str,
        shape: Sequence[int],
        *,
        dtype: torch.dtype,
        device: torch.device | str,
        zero_on_first_allocation: bool = False,
    ) -> torch.Tensor:
        # Per-forward clears belong to the caller so graphs replay them.
        resolved_device = torch.device(device)
        resolved_shape = tuple(int(dim) for dim in shape)
        elements = 1
        for dimension in resolved_shape:
            elements *= dimension
        if (
            not self._graph_mode
            and not zero_on_first_allocation
            and elements * dtype.itemsize > _EAGER_KEEP_BYTES
        ):
            # Nothing large an eager forward allocates outlives it.
            return torch.empty(resolved_shape, dtype=dtype, device=resolved_device)
        stream = self._caller(resolved_device) if resolved_device.type == "cuda" else 0
        key = (name, dtype, resolved_device, stream)
        if self._graph_mode:
            key = (*key, self._is_prefill_graph)
            storage = self._graph_storage.get(key)
            if storage is None or storage.numel() < elements:
                if self._capturing(resolved_device):
                    raise RuntimeError(
                        "MoE LoRA workspace was not warmed before CUDA capture: "
                        f"missing {name!r} {resolved_shape} {dtype} on "
                        f"{resolved_device}"
                    )
                if storage is not None:
                    self._retired.append(storage)
                factory = torch.zeros if zero_on_first_allocation else torch.empty
                storage = factory((elements,), dtype=dtype, device=resolved_device)
                self._graph_storage[key] = storage
            tensor = storage[:elements].view(resolved_shape)
        else:
            storage = self._eager_buffers.get(key)
            if storage is None or storage.numel() < elements:
                if self._capturing(resolved_device):
                    raise RuntimeError(
                        "an eager MoE LoRA workspace cannot grow inside CUDA capture"
                    )
                factory = torch.zeros if zero_on_first_allocation else torch.empty
                storage = factory((elements,), dtype=dtype, device=resolved_device)
                self._eager_buffers[key] = storage
            tensor = storage[:elements].view(resolved_shape)
        return tensor

    def _grow_slab(self, key: tuple[torch.device, int], nbytes: int) -> torch.Tensor:
        device = key[0]
        if self._capturing(device):
            raise RuntimeError(
                "MoE LoRA stage slab was not warmed before CUDA capture: "
                f"needs {nbytes} bytes on {device}"
            )
        if key in self._captured_slabs:
            old = self._slabs[key]
            logger.info(
                "MoE LoRA stage slab grows from %d to %d bytes after a CUDA graph "
                "captured it: the old slab stays allocated for that graph",
                old.numel(),
                nbytes,
            )
            self._retired.append(old)
            self._captured_slabs.discard(key)
        # A slab no capture uses is freed before its replacement is allocated.
        self._slabs.pop(key, None)
        slab = torch.empty((_align_up(nbytes),), dtype=torch.uint8, device=device)
        self._slabs[key] = slab
        logger.info("MoE LoRA stage slab: %.0f MiB on %s", nbytes / 2**20, device)
        return slab

    @contextmanager
    def stage_layer(
        self, layout: MoeStageLayout, device: torch.device | str, *, reserve: int = 0
    ) -> Iterator[None]:
        """Serve stage() from one slab for the duration of one MoE layer forward.

        A slab belongs to the calling stream: two MoE layers can run at once on two
        streams. A graph-mode forward keeps the slab, sized for ``reserve``: the
        largest graph that will share it. An eager forward borrows the slab when
        its layout fits and otherwise uses one of its own for this layer.
        """
        resolved = torch.device(device)
        key = (resolved, self._caller(resolved) if resolved.type == "cuda" else 0)
        slab = self._slabs.get(key)
        target = layout.nbytes
        # The reserve sizes a slab before a capture bakes it in; after that the old
        # slab stays allocated, so growing for the reserve would only add one.
        if (
            self._graph_mode
            and key not in self._captured_slabs
            and not self._capturing(resolved)
        ):
            target = max(target, reserve)
        if slab is not None and slab.numel() < target:
            slab = None
        if slab is None and self._graph_mode:
            slab = self._grow_slab(key, target)
        if slab is None:
            slab = torch.empty((layout.nbytes,), dtype=torch.uint8, device=resolved)
        elif self._capturing(resolved):
            self._captured_slabs.add(key)
        outer = self._layer
        self._layer = _StageLayer(layout, slab)
        try:
            yield
        finally:
            self._layer = outer

    def stage(
        self,
        name: str,
        shape: Sequence[int],
        *,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> torch.Tensor:
        """A declared stage buffer of the active layer; outside a layer, a small buffer."""
        layer = self._layer
        if layer is None:
            return self.tensor(name, shape, dtype=dtype, device=device)
        slot = layer.layout.slots.get(name)
        resolved_shape = tuple(int(dim) for dim in shape)
        if slot is None or slot.shape != resolved_shape or slot.dtype != dtype:
            raise RuntimeError(
                f"stage buffer {name!r} {resolved_shape} {dtype} does not match this "
                f"layer's layout: {slot}"
            )
        return layer.view(slot)

    @staticmethod
    def _caller(device: torch.device) -> int:
        # Read the raw handle without constructing a Python Stream wrapper.
        if _raw_stream is not None and device.type == "cuda":
            index = device.index
            return _raw_stream(
                index if index is not None else torch.cuda.current_device()
            )
        return torch.cuda.current_stream(device).cuda_stream

    def side_stream(self, device: torch.device | str) -> torch.cuda.Stream:
        resolved_device = torch.device(device)
        if resolved_device.index is None and resolved_device.type == "cuda":
            resolved_device = torch.device("cuda", torch.cuda.current_device())
        caller = self._caller(resolved_device)
        key = (resolved_device, caller)
        stream = self._streams.get(key)
        if stream is None:
            # Keep nested forks and independently active callers on distinct handles.
            used = {caller}
            for (stream_device, outer), side in self._streams.items():
                if stream_device == resolved_device:
                    used.update((outer, side.cuda_stream))
            for _ in range(len(used) + 1):
                stream = torch.cuda.Stream(device=resolved_device)
                if stream.cuda_stream not in used:
                    break
            else:
                # A full stream pool can still serve this caller in serial order.
                stream = torch.cuda.current_stream(resolved_device)
            self._streams[key] = stream
        return stream

    def event(self, device: torch.device | str, name: str) -> torch.cuda.Event:
        resolved_device = torch.device(device)
        key = (resolved_device, self._caller(resolved_device), name)
        event = self._events.get(key)
        if event is None:
            event = torch.cuda.Event()
            self._events[key] = event
        return event

    def run_parallel(
        self,
        *,
        name: str,
        device: torch.device,
        compute: Callable[[], _T],
        side: Callable[[], object],
        compute_first: bool = False,
        current: torch.cuda.Stream | None = None,
    ) -> _T:
        """Enqueue work on two CUDA streams and join on the caller stream."""
        if current is None and device.type == "cuda":
            current = torch.cuda.current_stream(device)
        side_stream = self.side_stream(device) if current is not None else None
        if side_stream == current:
            if compute_first:
                result = compute()
                side()
                return result
            side()
            return compute()

        ready = self.event(device, f"{name}:ready")
        done = self.event(device, f"{name}:done")

        ready.record(current)
        caller_routes = self.routes.setdefault(
            (current.device, current.cuda_stream), {}
        )
        side_routes = self.routes.setdefault(
            (side_stream.device, side_stream.cuda_stream), {}
        )
        # Routes become visible across streams at the existing event waits.
        side_routes.update(caller_routes)
        if compute_first:
            result = compute()
        side_stream.wait_event(ready)
        with torch.cuda.stream(side_stream):
            side()
            done.record(side_stream)
        completed_routes = side_routes.copy()
        if not compute_first:
            result = compute()
        current.wait_event(done)
        caller_routes.update(completed_routes)
        return result
