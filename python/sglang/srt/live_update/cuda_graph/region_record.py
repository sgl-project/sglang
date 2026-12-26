"""Record tensor regions and validate their boundaries against the finished CUDA graph."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import math
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.live_update.cuda_graph import arguments, driver, rank, topology
from sglang.srt.live_update.cuda_graph.recording import (
    OpSite,
    TensorMeta,
    _freeze_value,
    _TableUpload,
    _Unfreezable,
)
from sglang.srt.live_update.cuda_graph.spec import is_collective, is_random

_UPLOADS: ContextVar[Optional[list[_TableUpload]]] = ContextVar(
    "region_uploads", default=None
)


def map_region_copies(fn: Callable) -> Callable:
    """Track private D2D copies in the original region during capture only.

    The fresh pad/clone/masked_fill results must not escape this function.
    Both operands stay live through its return to prevent graph-pool reuse.
    """

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        return fn(*args, **kwargs)

    wrapped.__region_copy_mapping__ = True
    return wrapped


class _RegionCopies(TorchDispatchMode):
    """Observe only out-of-place ATen operations with a fresh destination."""

    def __init__(self):
        super().__init__()
        self.pairs = []
        self._keep = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        aten = torch.ops.aten
        if func in (
            aten.pad.default,
            aten.constant_pad_nd.default,
            aten.masked_fill.Scalar,
            aten.clone.default,
        ):
            src = args[0]
            if (
                src.is_cuda
                and src.layout == result.layout == torch.strided
                and result.device == src.device
                and src.dtype == result.dtype
                and src.is_contiguous()
                and result.is_contiguous()
                and 0 < src.nbytes <= result.nbytes
                and result.storage_offset() == 0
                and result.nbytes == result.untyped_storage().nbytes()
                and (
                    src.data_ptr() + src.nbytes <= result.data_ptr()
                    or result.data_ptr() + result.nbytes <= src.data_ptr()
                )
            ):
                # Freeze at the operation, not at return (metadata can change
                # in-place). The mode, never the site, owns the storage refs.
                self.pairs.append(_freeze_value((src, result)))
                self._keep.extend((src.untyped_storage(), result.untyped_storage()))
        return result


@contextlib.contextmanager
def _capture_region(fn):
    uploads = []
    mode = (
        _RegionCopies()
        if getattr(fn, "__region_copy_mapping__", False) is True
        else None
    )
    token = _UPLOADS.set(uploads)
    try:
        with mode if mode is not None else contextlib.nullcontext():
            yield uploads, mode.pairs if mode is not None else ()
    finally:
        _UPLOADS.reset(token)


def upload_region_table(
    host: torch.Tensor, device: torch.device, *, as_output: bool = False
) -> torch.Tensor:
    """Upload a fixed, packed CPU lookup table in the reference region.

    By default the buffer is private: do not return it, mutate it or use it
    outside the region. With as_output=True the upload must be the entire
    region and its sole output. Never infer constants from arbitrary H2D nodes.
    """
    if (
        type(as_output) is not bool
        or host.device.type != "cpu"
        or host.layout != torch.strided
        or host.is_quantized
        or host.ndim != 1
        or not host.is_contiguous()
        or not host.numel()
        or host.requires_grad
        or device.type != "cuda"
        or host.is_conj()
        or host.is_neg()
    ):
        raise ValueError("expected a packed nonempty CPU table and a CUDA device")
    uploads = _UPLOADS.get()
    if uploads is None:
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("table upload must be inside a recorded region")
        return host.to(device)
    if uploads:
        raise ValueError("pack region tables into a single upload")
    # Own an immutable snapshot even if the caller supplied pinned memory.
    snapshot = torch.empty_like(host, pin_memory=True).copy_(host)
    buf = snapshot.to(device, non_blocking=True)
    uploads.append(_TableUpload(snapshot, buf.data_ptr(), buf.device.index, as_output))
    return buf


def region_signature(
    args: tuple[TensorMeta, ...], outputs: tuple[TensorMeta, ...]
) -> str:
    """Check the frozen boundary, including sites which will not be relaunched."""
    if not args or not outputs:
        raise ValueError("empty region boundary")
    spans = []
    layout = []
    for t in (*args, *outputs):
        start = t.ptr
        if not start:
            raise ValueError("null region tensor")
        end = start + math.prod(t.shape) * t.dtype.itemsize
        if any(start < hi and end > lo for lo, hi in spans):
            raise ValueError("aliasing region inputs or outputs")
        spans.append((start, end))
        shape, stride, dtype, device = t.layout_key()
        layout.append((device, str(dtype), shape, stride, start % 16))
    return repr((len(args), layout))


def _region_tensors(tensors: tuple) -> tuple[TensorMeta, ...]:
    for t in tensors:
        if not (
            isinstance(t, torch.Tensor)
            and t.is_cuda
            and t.layout == torch.strided
            and t.is_contiguous()
            and t.numel()
            and not t.is_conj()
            and not t.is_neg()
        ):
            raise ValueError("expected nonempty contiguous CUDA tensors on one device")
    return _freeze_value(tensors)


def _frozen_region_site(name, nodes, inputs, out):
    if len({t.device_index for t in (*inputs, *out)}) > 1:
        raise ValueError("expected region tensors on one device")
    return OpSite(
        op=name,
        nodes=nodes,
        args=inputs,
        kwargs={"out": out},
        region_signature=region_signature(inputs, out),
    )


def region_site(
    name: str, nodes: tuple, args: tuple, result: Any, *, copies=()
) -> OpSite:
    """Freeze a static tensor region. No argument or return storage is retained."""
    outputs = result if isinstance(result, tuple) else (result,)
    site = _frozen_region_site(
        name, nodes, _region_tensors(args), _region_tensors(outputs)
    )
    if copies:
        site.private_copies = tuple(_private_copies(site, copies))
    return site


def _private_copies(site, copies):
    def overlaps(a, b):
        return a.ptr < b.ptr + b.span_bytes and b.ptr < a.ptr + a.span_bytes

    # A returned clone (including a narrow view) is not private. Sources
    # must be private or wholly within a single declared input.
    outputs = site.kwargs["out"]
    for src, dst in copies:
        if src.device_index != site.args[0].device_index:
            continue
        if any(overlaps(dst, t) for t in (*site.args, *outputs)):
            continue
        if any(overlaps(src, t) for t in outputs) or any(
            overlaps(src, t)
            and not 0 <= src.ptr - t.ptr <= t.span_bytes - src.span_bytes
            for t in site.args
        ):
            continue
        yield src, dst


def _host_boundaries(nodes, buffers, handoffs, barriers=()):
    """Only retain exact, declared host transfers at their original graph positions."""
    if not buffers:
        return {}
    declared = {}
    for t in buffers:
        if (
            t.device.type != "cpu"
            or t.layout != torch.strided
            or not t.is_pinned()
            or not t.is_contiguous()
            or not t.numel()
            or t.is_conj()
            or t.is_neg()
            or t.is_quantized
        ):
            raise ValueError("expected a contiguous pinned CPU buffer")
        if any(
            t.data_ptr() < ptr + size and ptr < t.data_ptr() + t.nbytes
            for ptr, size in declared
        ):
            raise ValueError("overlapping host buffers")
        declared[t.data_ptr(), t.nbytes] = t.dtype
    interior = {n: handoffs[i + 1] for i, gap in enumerate(barriers) for n in gap}
    result, used = {}, set()
    for node in nodes:
        if driver.node_kind(node) != "memcpy":
            continue
        transfer = driver.host_transfer(driver.memcpy_params(node))
        if transfer is None:
            continue
        direction, host, device, size = transfer
        boundary = interior.get(int(node), handoffs[0 if direction == "h2d" else -1])
        dtype = declared.get((host, size))
        if dtype is None or not any(
            t.ptr == device
            and t.span_bytes == size
            and t.dtype == dtype
            and t.device_index == torch.cuda.current_device()
            for t in boundary
        ):
            raise ValueError(
                "host transfer must match a declared buffer and region boundary"
            )
        result[int(node)] = direction
        used.add((host, size))
    if used != declared.keys():
        raise ValueError("unused declared host buffer")
    return result


@dataclass
class _SegmentedRegion:
    names: tuple[str, ...]
    graph: object
    preserve_host_callbacks: bool
    preserve_batch_mem_ops: bool
    host_buffers: tuple[torch.Tensor, ...] = ()
    nodes: tuple = ()
    barriers: list[set[int]] = field(default_factory=list)
    handoffs: list[tuple[TensorMeta, ...]] = field(default_factory=list)
    error: str = ""

    def resolve(self, raw) -> list[OpSite]:
        if self.error:
            raise ValueError(self.error)
        if (
            len(self.names) < 2
            or len(self.barriers) != len(self.names) - 1
            or len(self.handoffs) != len(self.names) + 1
        ):
            raise ValueError(
                "expected one region barrier between each pair of segments"
            )
        if len(set(self.names)) != len(self.names) or not all(self.names):
            raise ValueError("expected distinct nonempty region segment names")
        parts = topology.region_segments(
            raw,
            self.nodes,
            self.barriers,
            preserve_host_callbacks=self.preserve_host_callbacks,
            preserve_batch_mem_ops=self.preserve_batch_mem_ops,
            preserved_copies=_host_boundaries(
                self.nodes, self.host_buffers, self.handoffs, self.barriers
            ),
        )
        sites = []
        for i, (name, nodes) in enumerate(zip(self.names, parts, strict=True)):
            site = _frozen_region_site(
                name, nodes, self.handoffs[i], self.handoffs[i + 1]
            )
            # Each part has its own canary and frozen out= buffers. No handles
            # from a barrier are ever passed to either splicer.
            _check_region_body(nodes, site)
            sites.append(site)
        return sites


_SEGMENTS: ContextVar[Optional[_SegmentedRegion]] = ContextVar(
    "region_segments", default=None
)


@contextlib.contextmanager
def region_barrier(*handoff: torch.Tensor):
    """Keep the enclosed synchronization/callbacks between two named segments.

    The producer returns exactly these tensors and the consumer takes them
    as positional inputs. Outside segmented recording, run the block normally.
    """
    capture = _SEGMENTS.get()
    if capture is None:
        yield
        return
    before = {int(n) for n in driver.nodes(capture.graph)}
    try:
        capture.handoffs.append(_region_tensors(handoff))
    except (ValueError, _Unfreezable) as exc:
        capture.error = str(exc) or "unsupported region handoff"
    yield
    capture.barriers.append({int(n) for n in driver.nodes(capture.graph)} - before)


def region_copy_binding(site: OpSite, params, *, removing=False) -> tuple:
    """Bind a D2D copy, including both pitches and origins for rectangular copies."""
    copy = driver.device_copy(params)
    src, dst, size = copy.src, copy.dst, copy.width
    read = copy.extent(copy.source)
    write = copy.extent(copy.target)
    if src < dst + write and dst < src + read:
        raise ValueError("overlapping region memcpy")
    if removing and not site.replaced and not copy.source:
        # Only the exact captured source and a bounded slice of its fresh
        # destination can be discarded. Never import these pointers.
        for before, after in site.private_copies:
            if (
                src == before.ptr
                and size == before.span_bytes
                and 0 <= dst - after.ptr <= after.span_bytes - size
                and before.device_index
                == after.device_index
                == torch.cuda.current_device()
            ):
                return None, None, size
    tensors = (*site.args, *site.kwargs["out"])
    if "scratch" in site.kwargs:
        tensors += (site.kwargs["scratch"],)

    def resolve(ptr, first, size):
        for slot in range(first, len(tensors)):
            t = tensors[slot]
            offset = ptr - t.ptr
            length = math.prod(t.shape) * t.dtype.itemsize
            if 0 <= offset and offset + size <= length:
                if t.device_index != torch.cuda.current_device():
                    raise ValueError("region memcpy must use the current CUDA device")
                return slot, offset
            if offset < length and offset + size > 0:
                raise ValueError("region memcpy crosses a buffer boundary")
        if removing and first == 0 and not copy.source:
            # A removed copy may read a graph-pool intermediate, e.g. clone
            # before masked_fill. Its source is never imported by the new graph.
            driver.check_local_allocation(ptr, size)
            return None
        raise ValueError("region memcpy outside allowed buffers")

    # Inputs are never copy destinations, even for stateful regions.
    target = resolve(dst, len(site.args), write)
    source = resolve(src, 0, read)
    if copy.source:
        return source, target, (size, copy.rows, copy.depth, copy.source, copy.target)
    return source, target, size


def _child_signature(site: OpSite, node) -> str:
    """Match the actual embedded launches, not just the parent's I/O layout."""
    slots = {t.ptr: i for i, t in enumerate((*site.args, *site.kwargs["out"]))}
    bound = set()

    def describe(k):
        if is_random(k.name) or is_collective(k.name):
            raise ValueError("child graph contains a collective or RNG kernel")
        args = arguments.OwnedArgs(k).flat_arguments(slots)
        for arg in args:
            if isinstance(arg, int):
                bound.add(arg)
            elif len(arg) == 8 and any(arg):
                raise ValueError("unbound 64-bit argument in child graph")
        return k.func, k.launch, args

    def describe_memory(kind, n):
        # Child verification actually replays the original graph. It must
        # never touch host storage or unbound graph-pool temporaries.
        if kind == "memcpy":
            src, dst, geometry = region_copy_binding(site, driver.memcpy_params(n))
            bound.update((src[0], dst[0]))
            return src, dst, geometry
        p = driver.memset_params(n)
        width = p.width * p.elementSize
        if (
            p.elementSize not in (1, 2, 4)
            or not width
            or not p.height
            or int(p.dst) % p.elementSize
            or (p.height > 1 and (p.pitch < width or p.pitch % p.elementSize))
        ):
            raise ValueError("invalid child memset geometry")
        size = (p.height - 1) * p.pitch + width
        for i, t in enumerate(site.kwargs["out"], len(site.args)):
            offset = int(p.dst) - t.ptr
            if (
                0 <= offset <= t.span_bytes - size
                and t.device_index == torch.cuda.current_device()
            ):
                bound.add(i)
                return i, offset, p.elementSize, p.width, p.height, p.pitch, p.value
        raise ValueError("child memset must fit a declared output")

    digest = topology.child_fingerprint(node, describe, describe_memory=describe_memory)
    if len(bound) != len(slots):
        raise ValueError("child graph must bind every region input and output")
    return digest


def region_nodes(
    graph,
    nodes: tuple,
    *,
    incident=None,
    site=None,
    preserve_boundaries=False,
) -> tuple:
    """Validate against the *finished* graph: later launches can add outgoing dependencies."""
    if site is not None and len(nodes) == 1 and driver.node_kind(nodes[0]) == "child":
        if site.upload is not None or site.host_buffers:
            raise ValueError("a child cannot hide a region table upload")
        try:
            digest = _child_signature(site, nodes[0])
        except RuntimeError as exc:
            raise ValueError(f"cannot inspect child graph: {exc}") from exc
        if site.child_signature and site.child_signature != digest:
            raise ValueError("child graph changed since capture")
        site.child_signature = digest
        # Splice the parent node as a unit. Embedded handles belong to the
        # borrowed child and become invalid when the parent node is deleted.
        return tuple(nodes)
    ordered = topology.ordered_subgraph_nodes(
        graph,
        nodes,
        incident=incident,
        region=site is not None,
        preserve_boundaries=preserve_boundaries,
        preserve_host_callbacks=site is not None and site.preserve_host_callbacks,
        preserve_batch_mem_ops=site is not None and site.preserve_batch_mem_ops,
        preserved_copies=(
            _host_boundaries(nodes, site.host_buffers, (site.args, site.kwargs["out"]))
            if preserve_boundaries and site is not None and site.host_buffers
            else None
        ),
    )
    if not ordered:
        raise ValueError("empty region")
    _check_region_body(ordered, site)
    return tuple(ordered)


def _check_region_body(ordered, site):
    """Validate the payload after checking the complete chain's edges once."""
    upload = site.upload if site is not None else None
    if upload is not None and not site.replaced:
        if driver.node_kind(ordered[0]) != "memcpy" or (
            not upload.as_output and len(ordered) < 2
        ):
            raise ValueError("expected a leading region table upload")
        if (
            upload.device != site.args[0].device_index
            or upload.device != torch.cuda.current_device()
        ):
            raise ValueError("table upload must use the region device")
        size = upload.host.nbytes
        outputs = site.kwargs["out"]
        if upload.as_output:
            if (
                len(ordered) != 1
                or len(outputs) != 1
                or outputs[0].ptr != upload.dst
                or outputs[0].dtype != upload.host.dtype
                or outputs[0].shape != tuple(upload.host.shape)
            ):
                raise ValueError("fixed upload must be the sole region output")
            # region_signature already checks that inputs and outputs do not overlap.
            outputs = ()
        for t in (*site.args, *outputs):
            if (
                upload.dst < t.ptr + math.prod(t.shape) * t.dtype.itemsize
                and t.ptr < upload.dst + size
            ):
                raise ValueError("region table aliases an input or output")
        driver.check_table_upload(
            driver.memcpy_params(ordered[0]), upload.host.data_ptr(), upload.dst, size
        )
    for i, node in enumerate(ordered):
        kind = driver.node_kind(node)
        if upload is not None:
            if not site.replaced and i == 0:
                continue
            if kind != "kernel":
                raise ValueError("expected only kernels after the region table upload")
        if kind == "memcpy":
            region_copy_binding(site, driver.memcpy_params(node), removing=True)
        elif kind == "kernel":
            name = driver.kernel_node_at(node).name
            if is_collective(name) or is_random(name):
                raise ValueError("region contains a collective or RNG kernel")


def schedule_trace(graph, site: OpSite) -> tuple:
    """Fingerprint the actual DAG and the same launches without the extra waits."""
    if rank.world_size() != 1:
        raise ValueError("schedule verification requires a single rank")
    ordered, chain, extra = topology.ordered_schedule(graph, site.nodes)
    positions = {int(node): i for i, node in enumerate(ordered)}
    slots = {t.ptr: i for i, t in enumerate((*site.args, *site.kwargs["out"]))}
    launches = []
    for node in ordered:
        k = driver.kernel_node_at(node)
        if is_collective(k.name) or is_random(k.name):
            raise ValueError("schedule contains a collective or RNG kernel")
        launches.append((k.func, k.launch, arguments.OwnedArgs(k).normalized(slots)))

    def signature(edges):
        return sorted(
            (
                positions[int(f)],
                positions[int(t)],
                int(d.type),
                int(d.from_port),
                int(d.to_port),
            )
            for f, t, d in edges
        )

    base = hashlib.sha256(
        repr((site.region_signature, launches, signature(chain))).encode()
    )
    target = "schedule:" + base.hexdigest()
    if extra:
        base.update(repr(signature(extra)).encode())
    return "schedule:" + base.hexdigest(), target, extra
