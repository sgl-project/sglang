from typing import Optional, Sequence

import torch
import triton
import triton.language as tl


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
    src = tl.load(src_metadata + metadata_offset).to(pack.dtype)
    row_nbytes = tl.load(src_metadata + metadata_offset + 1)
    pack_offset = tl.load(src_metadata + metadata_offset + 2)
    src_row_stride = tl.load(src_metadata + metadata_offset + 3)

    offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    layer_nbytes = num_rows * row_nbytes
    mask = offsets < layer_nbytes
    row = offsets // row_nbytes
    byte = offsets % row_nbytes
    src_row = tl.load(row_indices + row, mask=mask, other=0)
    values = tl.load(src + src_row * src_row_stride + byte, mask=mask)
    tl.store(pack + pack_offset + offsets, values, mask=mask)


def copy_mla_rows_into_pack(
    kv_data_ptrs: Sequence[int],
    row_indices: torch.Tensor,
    pack: torch.Tensor,
    token_item_lens: Sequence[int],
    src_token_item_lens: Optional[Sequence[int]] = None,
) -> None:
    if src_token_item_lens is None:
        src_token_item_lens = token_item_lens
    if not (len(kv_data_ptrs) == len(token_item_lens) == len(src_token_item_lens)):
        raise ValueError(
            "KV pointers, copy widths, and source strides length mismatch: "
            f"{len(kv_data_ptrs)}, {len(token_item_lens)}, {len(src_token_item_lens)}"
        )
    if not kv_data_ptrs:
        return

    n = int(row_indices.numel())
    metadata = []
    offset = 0
    for ptr, item_len, src_item_len in zip(
        kv_data_ptrs, token_item_lens, src_token_item_lens
    ):
        item_len = int(item_len)
        if item_len <= 0:
            raise ValueError(f"MLA token item length must be positive, got {item_len}")
        metadata.extend((int(ptr), item_len, offset, int(src_item_len)))
        offset += n * item_len

    src_metadata = torch.tensor(metadata, dtype=torch.int64, device=pack.device)
    max_item_len = max(int(item_len) for item_len in token_item_lens)
    grid = (len(kv_data_ptrs), triton.cdiv(n * max_item_len, 1024))
    _copy_mla_rows_into_pack_kernel[grid](
        src_metadata,
        row_indices,
        pack,
        n,
        BLOCK_SIZE=1024,
    )


# Per-entry metadata of the paged-row pack (PD DCP fan-out batched send):
# source pointer, row length, pack offset, row stride, page stride and rows per
# page, all in copy units.
PAGED_PACK_META_FIELDS = 6
_PAGED_PACK_BLOCK_ROWS = 16
_PAGED_PACK_BLOCK_UNITS = 64


# num_rows is not specialized, so one compiled variant per pack dtype serves
# every chunk size (it is compiled ahead of the first send).
@triton.jit(do_not_specialize=["num_rows"])
def _copy_paged_rows_into_pack_kernel(
    src_metadata,
    row_indices,
    pack,
    num_rows,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_UNITS: tl.constexpr,
):
    entry_id = tl.program_id(0)
    row_block = tl.program_id(1)
    meta = src_metadata + entry_id * 6
    src = tl.load(meta).to(pack.dtype)
    row_units = tl.load(meta + 1)
    pack_offset = tl.load(meta + 2)
    row_stride = tl.load(meta + 3)
    page_stride = tl.load(meta + 4)
    page_rows = tl.load(meta + 5)

    rows = row_block.to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    row_mask = rows < num_rows
    src_row = tl.load(row_indices + rows, mask=row_mask, other=0)
    src_base = (src_row // page_rows) * page_stride + (src_row % page_rows) * row_stride
    pack_base = pack_offset + rows * row_units
    for u0 in range(0, row_units, BLOCK_UNITS):
        units = u0 + tl.arange(0, BLOCK_UNITS)
        mask = row_mask[:, None] & (units[None, :] < row_units)
        values = tl.load(src + (src_base[:, None] + units[None, :]), mask=mask)
        tl.store(pack + (pack_base[:, None] + units[None, :]), values, mask=mask)


def paged_pack_unit_bytes(byte_fields: Sequence[int]) -> int:
    """4 when every pointer, offset and length divides into 4-byte words, else 1."""
    return 4 if all(int(x) % 4 == 0 for x in byte_fields) else 1


def copy_paged_rows_into_pack(
    metadata: torch.Tensor,
    row_indices: torch.Tensor,
    pack: torch.Tensor,
    num_rows: int,
) -> None:
    """Gather ``num_rows`` rows of every entry into ``pack`` in one launch.

    ``metadata`` is an int64 device tensor of ``PAGED_PACK_META_FIELDS`` values
    per entry (see ``_copy_paged_rows_into_pack_kernel``), in units of
    ``pack``'s element size. Row ``r`` of an entry starts at ``src + (r //
    page_rows) * page_stride + (r % page_rows) * row_stride``; the rows land
    back to back at the entry's pack offset in ``row_indices`` order. Byte
    copies only: the pack is bit-identical to the source rows.
    """
    num_entries = int(metadata.numel()) // PAGED_PACK_META_FIELDS
    if num_entries == 0 or num_rows == 0:
        return
    grid = (num_entries, triton.cdiv(int(num_rows), _PAGED_PACK_BLOCK_ROWS))
    _copy_paged_rows_into_pack_kernel[grid](
        metadata,
        row_indices,
        pack,
        int(num_rows),
        BLOCK_ROWS=_PAGED_PACK_BLOCK_ROWS,
        BLOCK_UNITS=_PAGED_PACK_BLOCK_UNITS,
    )
