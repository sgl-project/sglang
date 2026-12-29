from typing import Optional, Sequence

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.memory.ptr_table import make_ptr_table


@triton.jit
def _copy_mla_rows_into_pack_kernel(
    src_metadata,
    row_indices,
    pack,
    num_rows,
    BLOCK_SIZE: tl.constexpr,
):
    layer_id = tl.program_id(0)
    block_id = tl.program_id(1)
    metadata_offset = layer_id * 4
    src_address = tl.load(src_metadata + metadata_offset)
    src = src_address.to(pack.dtype)
    row_nbytes = tl.load(src_metadata + metadata_offset + 1)
    pack_offset = tl.load(src_metadata + metadata_offset + 2) * num_rows.to(tl.int64)
    src_row_stride = tl.load(src_metadata + metadata_offset + 3)

    # Byte data with an 8-byte-aligned source, destination, width, and
    # stride copies as int64 words. Other layers keep the byte path below.
    if pack.dtype.element_ty == tl.uint8:
        dst = pack + pack_offset
        if ((src_address | dst.to(tl.int64) | row_nbytes | src_row_stride) & 7) == 0:
            words = row_nbytes // 8
            positions = block_id * (BLOCK_SIZE // 8) + tl.arange(0, BLOCK_SIZE // 8)
            mask = positions < num_rows * words
            src_row = tl.load(row_indices + positions // words, mask=mask, other=0)
            src_words = src_address.to(tl.pointer_type(tl.int64))
            dst_words = dst.to(tl.pointer_type(tl.int64))
            values = tl.load(
                src_words + src_row * (src_row_stride // 8) + positions % words,
                mask=mask,
            )
            tl.store(dst_words + positions, values, mask=mask)
            return

    offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    layer_nbytes = num_rows * row_nbytes
    mask = offsets < layer_nbytes
    row = offsets // row_nbytes
    byte = offsets % row_nbytes
    src_row = tl.load(row_indices + row, mask=mask, other=0)
    values = tl.load(src + src_row * src_row_stride + byte, mask=mask)
    tl.store(pack + pack_offset + offsets, values, mask=mask)


def build_mla_pack_metadata(
    kv_data_ptrs: Sequence[int],
    token_item_lens: Sequence[int],
    src_token_item_lens: Optional[Sequence[int]] = None,
) -> list[int]:
    if src_token_item_lens is None:
        src_token_item_lens = token_item_lens
    if not (len(kv_data_ptrs) == len(token_item_lens) == len(src_token_item_lens)):
        raise ValueError(
            "KV pointers, copy widths, and source strides length mismatch: "
            f"{len(kv_data_ptrs)}, {len(token_item_lens)}, {len(src_token_item_lens)}"
        )
    metadata: list[int] = []
    unit_offset = 0
    for ptr, item_len, src_item_len in zip(
        kv_data_ptrs, token_item_lens, src_token_item_lens
    ):
        item_len = int(item_len)
        if item_len <= 0:
            raise ValueError(f"MLA token item length must be positive, got {item_len}")
        metadata.extend((int(ptr), item_len, unit_offset, int(src_item_len)))
        unit_offset += item_len
    return metadata


def copy_mla_rows_into_pack(
    kv_data_ptrs: Sequence[int],
    row_indices: torch.Tensor,
    pack: torch.Tensor,
    token_item_lens: Sequence[int],
    src_token_item_lens: Optional[Sequence[int]] = None,
    *,
    src_metadata: Optional[torch.Tensor] = None,
) -> None:
    if src_metadata is None:
        metadata = build_mla_pack_metadata(
            kv_data_ptrs, token_item_lens, src_token_item_lens
        )
        if not metadata:
            return
        # Pack through uint64: an XPU USM pointer sets bit 63, which int64 rejects.
        src_metadata = make_ptr_table(metadata, device=pack.device)
    elif not kv_data_ptrs:
        return
    else:
        if len(kv_data_ptrs) != len(token_item_lens):
            raise ValueError(
                f"MLA pack metadata length mismatch: {len(kv_data_ptrs)} pointers "
                f"vs {len(token_item_lens)} item lengths"
            )
        if src_metadata.device != pack.device:
            raise ValueError(
                f"src_metadata device {src_metadata.device} != pack device {pack.device}"
            )
        if not src_metadata.is_contiguous():
            raise ValueError("src_metadata must be contiguous")
        expected_numel = 4 * len(kv_data_ptrs)
        if src_metadata.numel() != expected_numel:
            raise ValueError(
                f"src_metadata numel {src_metadata.numel()} != expected {expected_numel}"
            )

    n = int(row_indices.numel())
    max_item_len = max(int(item_len) for item_len in token_item_lens)
    grid = (len(kv_data_ptrs), triton.cdiv(n * max_item_len, 1024))
    _copy_mla_rows_into_pack_kernel[grid](
        src_metadata,
        row_indices,
        pack,
        n,
        BLOCK_SIZE=1024,
    )
