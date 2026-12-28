"""Frozen operator arguments borrow addresses, never storage from the graph pool."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch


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


def _argument_signature(v: Any) -> Any:
    """Hashable layout and scalar values of a frozen argument, ignoring pointers."""
    if isinstance(v, TensorMeta):
        return v.layout_key()
    if isinstance(v, (tuple, list)):
        return tuple(_argument_signature(x) for x in v)
    return v


@dataclass
class OpSite:
    """One recorded op call bound to its ordered ``CUgraphNode`` chain in a ``GraphEntry.template``."""

    op: str
    nodes: tuple  # ordered CUgraphNode handles (length >= 1) inside GraphEntry.template
    args: tuple
    kwargs: dict

    @property
    def node(self):
        """Entry node of this site's chain."""
        return self.nodes[0]
