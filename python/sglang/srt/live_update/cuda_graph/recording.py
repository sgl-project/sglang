"""Rank-local call sites and frozen launcher arguments, not planning or wire types.

TensorMeta borrows graph addresses. OpSite binds the call to concrete nodes;
the registry attaches host storage needed for replay to the torch graph.
"""

from __future__ import annotations

import functools
import hashlib
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional

import torch

from sglang.srt.live_update.cuda_graph import arguments, driver
from sglang.srt.live_update.cuda_graph.spec import is_collective, is_random


class _Unfreezable(Exception):
    pass


class _CudaBuf:
    """Non-owning view. Reuse the type, never the per-view pointer description."""

    __slots__ = ("__cuda_array_interface__",)

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


@dataclass(frozen=True)
class TensorMeta:
    """Non-owning description of a CUDA tensor captured into a graph.

    Holds no reference to the tensor or its storage, so temporary activations return to PyTorch's graph
    memory pool as usual during capture. ``materialize`` creates a zero-allocation, non-owning view at the
    exact same GPU pointer for re-running a new host launcher inside a throwaway stream capture.
    """

    ptr: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    device_index: int

    def layout_key(self) -> tuple:
        """Tensor layout without its recorded address."""
        return self.shape, self.stride, self.dtype, self.device_index

    def storage_numel(self) -> int:
        """Elements spanned from the first address, including gaps between rows."""
        if 0 in self.shape:
            return 0
        return 1 + sum((n - 1) * st for n, st in zip(self.shape, self.stride))

    @property
    def span_bytes(self) -> int:
        return self.storage_numel() * self.dtype.itemsize

    def make_scratch(self) -> torch.Tensor:
        """Warm up on independent storage, even for in-place launchers."""
        device = f"cuda:{self.device_index}"
        if 0 in self.shape:
            return torch.empty(self.shape, dtype=self.dtype, device=device)
        buf = torch.zeros(self.storage_numel(), dtype=self.dtype, device=device)
        return buf.as_strided(self.shape, self.stride)

    def materialize(self) -> torch.Tensor:
        device = f"cuda:{self.device_index}"
        if self.ptr == 0 or 0 in self.shape:
            return torch.empty(self.shape, dtype=self.dtype, device=device)
        # Zero-copy non-owning uint8 view at ``self.ptr`` -> reinterpreted as ``self.dtype`` with exact strides.
        raw = torch.as_tensor(_CudaBuf(self.ptr, self.span_bytes), device=device)
        return raw.view(self.dtype).as_strided(self.shape, self.stride)


def _map_argument(v: Any, leaf: Callable[[Any], Any]) -> Any:
    """Transform argument leaves without changing the launcher's tuple/list structure."""
    if isinstance(v, tuple):
        return tuple(_map_argument(x, leaf) for x in v)
    if isinstance(v, list):
        return [_map_argument(x, leaf) for x in v]
    return leaf(v)


def _freeze_leaf(v: Any) -> Any:
    if v is None or isinstance(v, (bool, int, float, str, torch.dtype)):
        return v
    if isinstance(v, torch.Tensor):
        if v.device.type != "cuda" or any(st < 0 for st in v.stride()):
            raise _Unfreezable
        return TensorMeta(
            ptr=int(v.data_ptr()),
            shape=tuple(v.shape),
            stride=tuple(v.stride()),
            dtype=v.dtype,
            device_index=v.device.index if v.device.index is not None else 0,
        )
    raise _Unfreezable


def _freeze_value(v: Any) -> Any:
    return _map_argument(v, _freeze_leaf)


def materialize_value(v: Any) -> Any:
    return _map_argument(
        v, lambda x: x.materialize() if isinstance(x, TensorMeta) else x
    )


def scratch_value(v: Any) -> Any:
    return _map_argument(
        v, lambda x: x.make_scratch() if isinstance(x, TensorMeta) else x
    )


def _argument_signature(v: Any) -> Any:
    """Hashable layout and scalar values of a frozen argument, ignoring pointers."""
    if isinstance(v, TensorMeta):
        return v.layout_key()
    if isinstance(v, (tuple, list)):
        return tuple(_argument_signature(x) for x in v)
    return v


@dataclass(frozen=True)
class RegionDispatch:
    """An adapter's frozen specialization, shared by reference and out launcher.

    By default each call must be reproducible from the recorded tensors and
    this specialization. Only opt into static reuse when the I/O signature
    and key fully determine dispatch, attributes and literal arguments.
    Do not annotate a launcher that depends on unrecorded mutable state.
    """

    key: str
    static: bool = False

    def __post_init__(self):
        if type(self.key) is not str or not self.key or type(self.static) is not bool:
            raise ValueError("expected a nonempty dispatch key and boolean reuse mode")

    def __call__(self, fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            return fn(*args, **kwargs)

        wrapped.__region_dispatch__ = self
        return wrapped


def region_dispatch(fn: Callable) -> Optional[RegionDispatch]:
    dispatch = getattr(fn, "__region_dispatch__", None)
    return dispatch if isinstance(dispatch, RegionDispatch) else None


@dataclass(frozen=True, eq=False)
class _TableUpload:
    host: torch.Tensor
    dst: int
    device: int
    as_output: bool = False

    @property
    def signature(self):
        digest = hashlib.sha256(self.host.view(torch.uint8).numpy()).hexdigest()
        return self.as_output, str(self.host.dtype), self.host.numel(), digest


@dataclass
class OpSite:
    """One recorded op call bound to its ordered ``CUgraphNode`` chain in a ``GraphEntry.template``."""

    op: str
    nodes: tuple  # ordered CUgraphNode handles (length >= 1) inside GraphEntry.template
    args: tuple
    kwargs: dict
    # Only regions record the original return buffers (as the launcher's out= tuple).
    region_signature: str = ""
    schedule_only: bool = False
    dispatch: Optional[RegionDispatch] = None
    upload: Optional[_TableUpload] = field(default=None, repr=False)
    child_signature: str = ""
    preserve_host_callbacks: bool = False
    preserve_batch_mem_ops: bool = False
    host_buffers: tuple[torch.Tensor, ...] = field(default=(), repr=False)
    replaced: bool = False
    private_copies: tuple[tuple[TensorMeta, TensorMeta], ...] = ()

    @property
    def node(self):
        """Entry node of this site's chain."""
        return self.nodes[0]

    def verification_signature(self, *, templated: bool) -> str:
        """Include the frozen dispatch in the rank's vote, not just in the late apply check."""
        if self.child_signature:
            if templated:
                raise ValueError("child graph replacement requires per-site capture")
            return repr(("child", self.region_signature, self.child_signature))
        if self.upload is not None:
            if templated:
                raise ValueError("region tables require per-site capture")
            return repr((self.region_signature, self.upload.signature))
        if templated and self.dispatch is not None:
            return repr(
                (self.dispatch.key, self.dispatch.static, self.region_signature)
            )
        return self.region_signature

    def with_scratch(self, buf: torch.Tensor) -> OpSite:
        """Transient launcher arguments only. The graph generation owns the slab."""
        return replace(self, kwargs={**self.kwargs, "scratch": _freeze_value(buf)})

    @property
    def table_bytes(self) -> int:
        if self.upload is None or self.upload.as_output:
            return 0
        return (self.upload.host.nbytes + 255) // 256 * 256

    def bind_workspace(self, row: torch.Tensor, scratch_bytes: int) -> OpSite:
        """Initialize the immutable tail once, outside capture, before any replay."""
        site = self.with_scratch(row[:scratch_bytes]) if scratch_bytes else self
        if not self.table_bytes:
            return site
        host = self.upload.host
        table = row[scratch_bytes : scratch_bytes + host.nbytes].view(host.dtype)
        table.copy_(host)
        return replace(site, kwargs={**site.kwargs, "table": _freeze_value(table)})


def stage_signature(
    site: OpSite, k: driver.KernelNode, args: arguments.OwnedArgs
) -> str:
    """Identify one local specialization without relying on the kernel's symbol alone.

    A host dispatcher can select different constexprs for the same old CUfunction.
    Include the recorded call layout, scalars and the actual launch and argument order.
    """
    if is_collective(k.name) or is_random(k.name):
        raise ValueError("collective or RNG stage")
    slots, layout, spans = {}, [], []
    for i, arg in enumerate((*site.args, *site.kwargs.values())):
        if isinstance(arg, TensorMeta):
            numel = 1
            for n, stride in zip(reversed(arg.shape), reversed(arg.stride)):
                if n == 0 or (n > 1 and stride != numel):
                    raise ValueError("stage requires dense contiguous tensors")
                numel *= n
            start, end = arg.ptr, arg.ptr + numel * arg.dtype.itemsize
            if not start or any(start < hi and end > lo for lo, hi in spans):
                raise ValueError("null or aliased stage tensor")
            spans.append((start, end))
            slots[start] = i
            layout.append((start % 16, *arg.layout_key()))
        elif isinstance(arg, (tuple, list)):
            raise ValueError("stage requires flat arguments")
        else:
            layout.append(arg)
    params = args.flat_arguments(slots)
    key = (site.op, tuple(site.kwargs), layout, k.func, k.launch, params)
    return hashlib.sha256(repr(key).encode()).hexdigest()
