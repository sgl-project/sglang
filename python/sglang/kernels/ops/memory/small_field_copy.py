"""One-launch copy of several small fields (JIT CUDA).

Same contract as ``small_copy.try_small_copy``: every ``dsts[i]`` receives
``srcs[i]`` (same shape; equal dtypes, or an int32/int64 width cast), and the
call returns False without touching anything when a field is not supported or
two different fields overlap. Validation is a handful of attribute reads per
field plus a C++ range check, so the per-call host cost stays small.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import TYPE_CHECKING, List, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

_MAX_FIELDS = 16
_ENTRIES = 7
_RAW_KIND = {1: 0, 2: 1, 4: 2, 8: 3}
# (dst dtype, src dtype) -> width-cast kind
_CAST_KIND = {(torch.int64, torch.int32): 4, (torch.int32, torch.int64): 5}
# The 16-byte launch with a block per field (SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED), else the
# per-element launch, its bitwise reference; read once, fixed per process.
_VEC = envs.SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED.get()


@cache_once
def _jit_small_field_copy_module() -> Module:
    return load_jit(
        "small_field_copy",
        cuda_files=["elementwise/small_field_copy.cuh"],
        cuda_wrappers=[
            ("small_field_copy_host_desc", "SmallFieldCopy::run_host_desc"),
            ("small_field_copy_host_desc_vec", "SmallFieldCopy::run_host_desc_vec"),
        ],
    )


def _describe(
    dsts: List[torch.Tensor],
    srcs: List[torch.Tensor],
    allow_pinned_src: bool = False,
) -> Optional[List[int]]:
    """Per field: src_ptr, dst_ptr, rows, cols, src_stride, dst_stride, kind; None
    when a field is not supported."""
    n = len(dsts)
    if n == 0 or n != len(srcs) or n > _MAX_FIELDS:
        return None
    device = dsts[0].get_device()
    if device < 0:
        return None
    desc: List[int] = []
    for dst, src in zip(dsts, srcs):
        shape = dst.shape
        src_device = src.get_device()
        if allow_pinned_src and src_device < 0 and src.is_pinned():
            # Page-locked host memory from cudaHostAlloc is mapped; kernels read it by its host pointer.
            src_device = device
        if src.shape != shape or src_device != device or dst.get_device() != device:
            return None
        ndim = len(shape)
        if ndim == 1:
            n = shape[0]
            if n <= 1 or (dst.stride(0) == 1 and src.stride(0) == 1):
                rows, cols, src_stride, dst_stride = 1, n, n, n
            else:
                rows, cols, src_stride, dst_stride = n, 1, src.stride(0), dst.stride(0)
        elif ndim == 2:
            rows, cols = shape
            if cols > 1 and (dst.stride(1) != 1 or src.stride(1) != 1):
                return None
            src_stride, dst_stride = src.stride(0), dst.stride(0)
            if rows > 1 and dst_stride < cols:
                return None
        else:
            return None
        # The kernel copies raw storage (or casts ints by pointer), so a neg/conj
        # view would silently copy the un-negated/un-conjugated bytes.
        if dst.is_neg() or src.is_neg() or dst.is_conj() or src.is_conj():
            return None
        if dst.dtype == src.dtype:
            kind = _RAW_KIND.get(dst.element_size())
            if kind is None:
                return None
        else:
            kind = _CAST_KIND.get((dst.dtype, src.dtype))
            if kind is None:
                return None
        if dst.requires_grad or src.requires_grad:
            return None
        desc += (
            src.data_ptr(),
            dst.data_ptr(),
            rows,
            cols,
            src_stride,
            dst_stride,
            kind,
        )
    return desc


class SmallFieldCopyPlan:
    """One-launch copy for a caller whose destinations are the same views on
    every call (the caller keys one plan per destination layout).

    The first call validates every field and keeps the descriptor in a host
    tensor; later calls only check each source's dtype, shape, strides, device
    and view flags against the first call, refresh the source pointers and hand
    the descriptor over as one tensor. The C++ overlap check still runs on
    every call."""

    def __init__(self, allow_pinned_src: bool = False):
        self._sigs = None
        self._desc = None
        self._desc_view = None
        # Sources may also be page-locked host tensors; later calls must pass pinned ones there too.
        self._allow_pinned_src = allow_pinned_src

    def __call__(self, dsts: List[torch.Tensor], srcs: List[torch.Tensor]) -> bool:
        sigs = self._sigs
        if sigs is not None and len(srcs) == len(sigs):
            view = self._desc_view
            for i, src in enumerate(srcs):
                dtype, shape, stride, device = sigs[i]
                if (
                    src.dtype is not dtype
                    or src.shape != shape
                    or src.stride() != stride
                    or src.get_device() != device
                    or src.requires_grad
                    or src.is_neg()
                    or src.is_conj()
                    # Pinned and pageable host tensors both report device -1;
                    # only the pinned one's pointer is readable by the kernel.
                    or (device < 0 and not src.is_pinned())
                ):
                    break
                view[_ENTRIES * i] = src.data_ptr()
            else:
                return _run_host_desc(dsts[0], self._desc)
        desc = _describe(dsts, srcs, self._allow_pinned_src)
        if desc is None:
            self._sigs = None
            return False
        self._desc = torch.tensor(desc, dtype=torch.int64, device="cpu")
        self._desc_view = self._desc.numpy()
        self._sigs = [(s.dtype, s.shape, s.stride(), s.get_device()) for s in srcs]
        return _run_host_desc(dsts[0], self._desc)


# The kernel is CUDA C++; ROCm builds keep the caller's stock copy.
_CUDA_BUILD = torch.version.cuda is not None
_KERNEL_OK: Optional[bool] = None
_PLANS: OrderedDict = OrderedDict()
_MAX_PLANS = 256
# try_small_copy's per-field bound: a larger field copies faster through torch._foreach_copy_.
_MAX_PLAN_FIELD_NUMEL = 8192


def small_field_copy_available() -> bool:
    """Builds the kernel once (the graph-input registry calls this at startup); after a
    failed build every caller keeps its stock copy instead of raising on replay."""
    global _KERNEL_OK
    if _KERNEL_OK is None:
        _KERNEL_OK = _CUDA_BUILD
        if _KERNEL_OK:
            try:
                _jit_small_field_copy_module()
            except Exception as exc:  # noqa: BLE001 - any build failure keeps the stock copy
                logger.warning(
                    "Small-field copy kernel not built, using the stock copy: %s", exc
                )
                _KERNEL_OK = False
    return _KERNEL_OK


def cached_small_field_copy(dsts: List[torch.Tensor], srcs: List[torch.Tensor]) -> bool:
    """One-launch copy through a SmallFieldCopyPlan per destination layout (pointer,
    shape, stride, dtype and device of every destination; least recently used
    evicted first); False when a field is not supported or the kernel is
    unavailable."""
    if len(dsts) > _MAX_FIELDS or not small_field_copy_available():
        return False
    for d in dsts:
        # A cached plan skips _describe, so the destination view flags it
        # rejects must be re-checked before the cache lookup.
        if (
            d.numel() > _MAX_PLAN_FIELD_NUMEL
            or d.requires_grad
            or d.is_neg()
            or d.is_conj()
        ):
            return False
    key = tuple(
        (d.data_ptr(), d.shape, d.stride(), d.dtype, d.get_device()) for d in dsts
    )
    plan = _PLANS.get(key)
    if plan is None:
        if len(_PLANS) >= _MAX_PLANS:
            _PLANS.popitem(last=False)
        plan = _PLANS[key] = SmallFieldCopyPlan()
    else:
        _PLANS.move_to_end(key)
    return plan(dsts, srcs)


def _run_host_desc(anchor: torch.Tensor, desc: torch.Tensor) -> bool:
    module = _jit_small_field_copy_module()
    run = (
        module.small_field_copy_host_desc_vec
        if _VEC
        else module.small_field_copy_host_desc
    )
    return run(anchor, desc) == 0


__all__ = [
    "SmallFieldCopyPlan",
    "cached_small_field_copy",
    "small_field_copy_available",
]
