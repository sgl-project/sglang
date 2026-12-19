# Adapt from
# https://github.com/mlc-ai/xgrammar/blob/v0.1.17/python/xgrammar/kernels/apply_token_bitmask_inplace_triton.py

from typing import List, Optional, Union

import torch
import triton
import triton.language as tl

from sglang.srt.utils import get_device_core_count


@triton.jit(do_not_specialize=("num_rows",))
def apply_token_bitmask_inplace_kernel(
    logits_ptr,
    bitmask_ptr,
    indices_ptr,
    num_rows,
    vocab_size,
    logits_strides,
    bitmask_strides,
    NUM_SMS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    COMPACT_BITMASK: tl.constexpr,
):
    """Apply a bitmask to logits in-place using Triton. The bitmask is a 01 bitwise compressed tensor,
    where 0 means the token is masked and 1 means the token is not masked. After applying the bitmask,
    the masked logits will be set to -inf.

    Parameters
    ----------
    logits_ptr : tl.tensor
        Pointer to the logits tensor to apply the bitmask to.

    bitmask_ptr : tl.tensor
        Pointer to the bitmask tensor to apply.

    indices_ptr : Optional[tl.tensor]
        Optional pointer to indices tensor specifying which rows to apply the mask to.

    num_rows : int
        Number of rows to process. If indices_ptr is provided, this is the number of unique indices.

    vocab_size : int
        Size of the vocabulary dimension. If the logits does not have a vocab padding, this is the
        same as the logits's second dimension. Otherwise, this is the actual size of the vocabulary.

    logits_strides : int
        Stride between rows in the logits tensor.

    bitmask_strides : int
        Stride between rows in the bitmask tensor.

    NUM_SMS : int
        Number of streaming multiprocessors to use.

    BLOCK_SIZE : int
        Size of processing blocks.

    COMPACT_BITMASK : bool
        When True, ``bitmask_ptr`` has ``num_rows`` compact rows indexed by
        ``row_id`` (0 .. num_rows - 1), while ``logits_ptr`` is indexed by
        ``indices_ptr[row_id]``. When False, both tensors are indexed by
        ``batch_id``.
    """

    pid = tl.program_id(0)
    num_blocks = tl.cdiv(vocab_size, BLOCK_SIZE)
    bitmask_width = tl.cdiv(vocab_size, 32)
    logits_strides_i64 = tl.cast(logits_strides, tl.int64)
    bitmask_strides_i64 = tl.cast(bitmask_strides, tl.int64)
    neg_inf = tl.full((BLOCK_SIZE,), -float("inf"), dtype=logits_ptr.dtype.element_ty)
    for work_id in tl.range(pid, num_rows * num_blocks, NUM_SMS):
        row_id = work_id // num_blocks
        block_offset = (work_id % num_blocks) * BLOCK_SIZE
        batch_id = (
            tl.cast(row_id, tl.int64)
            if indices_ptr is None
            else tl.load(indices_ptr + row_id).to(tl.int64)
        )
        bitmask_row = tl.cast(row_id, tl.int64) if COMPACT_BITMASK else batch_id
        bitmask_offsets = block_offset // 32 + tl.arange(0, BLOCK_SIZE // 32)
        packed_bitmask_mask = bitmask_offsets < bitmask_width
        packed_bitmask = tl.load(
            bitmask_ptr + bitmask_row * bitmask_strides_i64 + bitmask_offsets,
            mask=packed_bitmask_mask,
            other=-1,
        )
        # Fast path 1: every token in this block is allowed (all words == -1).
        if tl.max((packed_bitmask != -1).to(tl.int32), axis=0) != 0:
            offsets = block_offset + tl.arange(0, BLOCK_SIZE)
            vocab_mask = offsets < vocab_size
            in_bounds_words = tl.where(packed_bitmask_mask, packed_bitmask, 0)
            # Fast path 2: every in-bounds token in this block is masked (all words == 0).
            # Unconditional vectorized store avoids scalar predicated writes.
            if tl.max((in_bounds_words != 0).to(tl.int32), axis=0) == 0:
                tl.store(
                    logits_ptr + batch_id * logits_strides_i64 + offsets,
                    neg_inf,
                    mask=vocab_mask,
                )
            else:
                bitmask = (
                    (packed_bitmask[:, None] >> (tl.arange(0, 32)[None, :])) & 1
                ) == 0
                bitmask = bitmask.reshape(BLOCK_SIZE)
                vals = tl.load(
                    logits_ptr + batch_id * logits_strides_i64 + offsets,
                    mask=vocab_mask,
                )
                tl.store(
                    logits_ptr + batch_id * logits_strides_i64 + offsets,
                    tl.where(bitmask, neg_inf, vals),
                    mask=vocab_mask,
                )


def apply_token_bitmask_inplace_triton(
    logits: torch.Tensor,
    bitmask: torch.Tensor,
    indices: Optional[Union[List[int], torch.Tensor]] = None,
    *,
    compact_bitmask: bool = False,
):
    NUM_SMS = get_device_core_count()
    BLOCK_SIZE = 4096
    BITS_PER_BLOCK = 32

    # Check input dtype and inner contiguity
    assert bitmask.dtype == torch.int32, "bitmask must be of type int32"
    assert logits.stride(-1) == 1, (
        f"logits must be contiguous on last dim, got stride {logits.stride()}"
    )
    assert bitmask.stride(-1) == 1, (
        f"bitmask must be contiguous on last dim, got stride {bitmask.stride()}"
    )

    # Check input tensor shapes.
    logits_shape = logits.shape
    bitmask_shape = bitmask.shape
    if logits.ndim == 1:
        logits_shape = (1, logits_shape[0])
    if bitmask.ndim == 1:
        bitmask_shape = (1, bitmask_shape[0])

    required_bitmask_width = (logits_shape[1] + BITS_PER_BLOCK - 1) // BITS_PER_BLOCK
    assert required_bitmask_width >= bitmask_shape[1], (
        f"Bitmask width too large: allow at most {required_bitmask_width} int32s for "
        f"logits' width {logits_shape[1]}, but got {bitmask_shape[1]}"
    )

    vocab_size = min(logits_shape[1], bitmask_shape[1] * BITS_PER_BLOCK)

    if indices is not None:
        if isinstance(indices, torch.Tensor):
            if (
                indices.dtype != torch.int32
                or indices.device != logits.device
                or not indices.is_contiguous()
            ):
                indices = indices.to(
                    device=logits.device, dtype=torch.int32
                ).contiguous()
        else:
            indices = torch.tensor(indices, dtype=torch.int32, device=logits.device)
        assert indices.ndim == 1, f"indices must be 1D, got shape {indices.shape}"
        num_rows = indices.shape[0]
        if num_rows == 0:
            return
        if compact_bitmask:
            assert bitmask_shape[0] >= num_rows, (
                f"compact bitmask rows {bitmask_shape[0]} < indices {num_rows}"
            )
    else:
        assert not compact_bitmask, "compact_bitmask=True requires indices"
        assert logits_shape[0] == bitmask_shape[0], (
            f"batch size mismatch: logits {logits_shape[0]} vs bitmask {bitmask_shape[0]}"
        )
        num_rows = logits_shape[0]
        if num_rows == 0:
            return

    num_blocks = triton.cdiv(vocab_size, BLOCK_SIZE)
    total_work = num_rows * num_blocks
    if NUM_SMS > 0:
        grid = (min(NUM_SMS, total_work),)
    else:
        grid = (total_work,)
        NUM_SMS = triton.next_power_of_2(total_work)

    apply_token_bitmask_inplace_kernel[grid](
        logits,
        bitmask,
        indices,
        num_rows,
        vocab_size,
        logits.stride(0) if logits.ndim == 2 else logits_shape[1],
        bitmask.stride(0) if bitmask.ndim == 2 else bitmask_shape[1],
        NUM_SMS,
        BLOCK_SIZE,
        compact_bitmask,
        num_warps=8,
        num_stages=3,
    )
