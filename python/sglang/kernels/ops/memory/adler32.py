"""Adler-32 checksum for GPU tensors.

adler32_strided_checksum(data_ptrs, strides, indices) -> int checksums selected
items across multiple tensors, with one item kernel launch and one reduce.

adler32_items_checksum(ptrs, lens) -> int checksums the bytes at item pointers
and lengths, in order, with one item kernel launch and one reduce.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_adler32_module() -> Module:
    return load_jit(
        "adler32_checksum",
        cuda_files=["elementwise/adler32_checksum.cuh"],
        cuda_wrappers=[
            ("adler32_strided", "Adler32StridedKernel::run"),
            ("adler32_reduce", "Adler32ReduceKernel::run"),
        ],
    )


_BLOCK_SIZE = 256


def _alloc_states(num_blocks: int, device: torch.device) -> torch.Tensor:
    state_bytes = num_blocks * (4 + 4 + 8)
    return torch.empty((state_bytes + 7) // 8, dtype=torch.int64, device=device)


def _reduce_states(module: Module, states: torch.Tensor, num_blocks: int) -> int:
    result = torch.empty(1, dtype=torch.int64, device=states.device)
    module.adler32_reduce(states, result, num_blocks)
    return result.item()


def adler32_strided_checksum(
    data_ptrs: list[int],
    strides: list[int],
    indices: list[torch.Tensor],
) -> int:
    """Compute Adler-32 checksum of selected items across multiple tensors.

    Args:
        data_ptrs: list of raw device pointers (int), one per tensor
        strides: list of ints, bytes per item for each tensor
        indices: list of 1D index tensors (one per tensor, on GPU)
    """
    device = indices[0].device

    all_ptrs = []
    all_lens = []
    total_items = 0
    for base, idx, stride in zip(data_ptrs, indices, strides):
        assert idx.is_contiguous(), "index tensor must be contiguous"
        if idx.numel() == 0:
            continue
        offsets = idx.to(torch.int64) * stride + base
        # An index of any shape hands its items over in flattened order.
        if offsets.dim() != 1:
            offsets = offsets.reshape(-1)
        all_ptrs.append(offsets)
        all_lens.append(
            torch.full((idx.numel(),), stride, dtype=torch.int32, device=device)
        )
        total_items += idx.numel()

    if total_items == 0:
        return 1
    return adler32_items_checksum(torch.cat(all_ptrs), torch.cat(all_lens))


def _check_item_args(ptrs: torch.Tensor, lens: torch.Tensor) -> None:
    """Refuses anything but strided, 1-D, contiguous int64 ``ptrs`` and int32 ``lens`` with no negative bit, of one length on one device."""
    for name, tensor, dtype in (
        ("ptrs", ptrs, torch.int64),
        ("lens", lens, torch.int32),
    ):
        if tensor.layout != torch.strided:
            raise ValueError(
                f"adler32_items_checksum: {name} must be a strided tensor, "
                f"got {tensor.layout}"
            )
        if tensor.dim() != 1 or not tensor.is_contiguous():
            # A nested tensor has no sizes or strides to print.
            kind = "" if tensor.is_contiguous() else "non-contiguous "
            raise ValueError(
                f"adler32_items_checksum: {name} must be 1-D and contiguous, "
                f"got a {kind}{tensor.dim()}-D tensor"
            )
        if tensor.dtype != dtype:
            raise ValueError(
                f"adler32_items_checksum: {name} must be {dtype}, got {tensor.dtype}"
            )
        # The kernel reads the storage, which a lazily negated view holds negated.
        if tensor.is_neg():
            raise ValueError(
                f"adler32_items_checksum: {name} must not be a lazily negated view, "
                "call resolve_neg() first"
            )
    if ptrs.numel() != lens.numel():
        raise ValueError(
            f"adler32_items_checksum: ptrs and lens must have equal lengths, "
            f"got {ptrs.numel()} and {lens.numel()}"
        )
    if ptrs.device != lens.device:
        raise ValueError(
            f"adler32_items_checksum: ptrs and lens must be on one device, "
            f"got {ptrs.device} and {lens.device}"
        )


def adler32_items_checksum(ptrs: torch.Tensor, lens: torch.Tensor) -> int:
    """Adler-32 of the ``lens[i]`` readable device bytes at each ``ptrs[i]``, in order; int64 ``ptrs`` and non-negative int32 ``lens``, both 1-D and contiguous, of equal length and on one CUDA device."""
    _check_item_args(ptrs, lens)
    total_items = ptrs.numel()
    if total_items == 0:
        return 1
    # The kernel launches on the GPU of the tensors' device index, whatever its type.
    if ptrs.device.type != "cuda":
        raise ValueError(
            f"adler32_items_checksum: ptrs and lens must be on a CUDA device, "
            f"got {ptrs.device}"
        )
    module = _jit_adler32_module()
    num_blocks = (total_items + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    states = _alloc_states(num_blocks, ptrs.device)
    module.adler32_strided(ptrs, lens, states, total_items)
    return _reduce_states(module, states, num_blocks)
