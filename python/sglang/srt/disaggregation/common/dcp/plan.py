"""Token rows and pack windows for DCP transfers."""

import dataclasses
from typing import List, Optional, Tuple

import numpy as np
import numpy.typing as npt


@dataclasses.dataclass(frozen=True)
class DCPTokenTransferPlan:
    target_src_token_indices: npt.NDArray[np.int64]
    target_dst_token_indices: npt.NDArray[np.int64]
    draft_src_token_indices: npt.NDArray[np.int64]
    draft_dst_token_indices: npt.NDArray[np.int64]

    def empty(self) -> bool:
        return (
            self.target_src_token_indices.size == 0
            and self.draft_src_token_indices.size == 0
        )


def build_dcp_token_transfer_plan(
    src_page_indices: npt.NDArray[np.int32],
    dst_page_indices: npt.NDArray[np.int32],
    *,
    physical_page_size: int,
    dcp_size: int,
    dcp_rank: int,
    src_page_offset: int = 0,
    decode_prefix_len: int = 0,
    num_kv_tokens: Optional[int] = None,
    draft_rows_collapsed: bool = False,
) -> DCPTokenTransferPlan:
    src_pages = np.asarray(src_page_indices, dtype=np.int64)
    dst_pages = np.asarray(dst_page_indices, dtype=np.int64)
    virtual_page_size = physical_page_size * dcp_size
    if decode_prefix_len % virtual_page_size != 0:
        raise ValueError(
            "PD DCP transfer requires decode_prefix_len to align to the virtual "
            f"DCP page size ({virtual_page_size}), got {decode_prefix_len}"
        )
    if num_kv_tokens is None:
        num_kv_tokens = src_pages.size * physical_page_size
    if num_kv_tokens == 0:
        empty = np.empty((0,), dtype=np.int64)
        return DCPTokenTransferPlan(empty, empty.copy(), empty.copy(), empty.copy())

    def rows(offsets, dst_page_size, dst_local):
        return (
            src_pages[offsets // physical_page_size] * physical_page_size
            + offsets % physical_page_size,
            dst_pages[dst_local // dst_page_size] * dst_page_size
            + dst_local % dst_page_size,
        )

    draft_offsets = np.arange(num_kv_tokens, dtype=np.int64)
    draft_local = src_page_offset * physical_page_size + draft_offsets
    chunk_start = decode_prefix_len + src_page_offset * physical_page_size
    target_offsets = np.arange(
        (dcp_rank - chunk_start) % dcp_size,
        num_kv_tokens,
        dcp_size,
        dtype=np.int64,
    )
    target_local = (src_page_offset * physical_page_size + target_offsets) // dcp_size
    target_src, target_dst = rows(target_offsets, physical_page_size, target_local)
    if draft_rows_collapsed:
        return DCPTokenTransferPlan(
            target_src, target_dst, target_src.copy(), target_dst.copy()
        )
    draft_src, draft_dst = rows(draft_offsets, virtual_page_size, draft_local)
    return DCPTokenTransferPlan(target_src, target_dst, draft_src, draft_dst)


def dcp_pack_windows(
    src_page_offset: int,
    num_kv_tokens: int,
    *,
    page_size: int,
    max_tokens: Optional[int],
) -> List[Tuple[slice, int, int]]:
    """Split a chunk's KV into windows of max_tokens (page aligned) from its
    first token; None means one window. Each window is its slice of the
    chunk's pages, its src_page_offset, and its num_kv_tokens."""
    if max_tokens is None or num_kv_tokens <= max_tokens:
        return [(slice(None), src_page_offset, num_kv_tokens)]
    windows = []
    for start in range(0, num_kv_tokens, max_tokens):
        first_page = start // page_size
        num_tokens = min(max_tokens, num_kv_tokens - start)
        end_page = first_page + -(-num_tokens // page_size)
        windows.append(
            (slice(first_page, end_page), src_page_offset + first_page, num_tokens)
        )
    return windows


def build_glm_dcp_token_transfer_plan(
    src_page_indices,
    dst_page_indices,
    *,
    physical_page_size: int,
    dcp_size: int,
    dcp_rank: int,
    src_page_offset: int = 0,
    decode_prefix_len: int = 0,
    num_kv_tokens: Optional[int] = None,
    draft_rows_collapsed: bool = False,
) -> DCPTokenTransferPlan:
    """GLM hybrid pools keep global allocator pages, independent of DCP width.

    The target full pool collapses each global destination slot; window and
    index-K payloads use their own existing state-transfer path. A replicated
    draft receives all rows in the global slot space.
    """
    if physical_page_size < 1 or dcp_size < 1 or not 0 <= dcp_rank < dcp_size:
        raise ValueError("invalid GLM PD page size or DCP topology")
    if decode_prefix_len % physical_page_size:
        raise ValueError("GLM PD prefix must align to its allocator page")
    src = np.asarray(src_page_indices, dtype=np.int64)
    dst = np.asarray(dst_page_indices, dtype=np.int64)
    count = src.size * physical_page_size if num_kv_tokens is None else num_kv_tokens
    offsets = np.arange(count, dtype=np.int64)
    positions = decode_prefix_len + src_page_offset * physical_page_size + offsets
    if (
        count < 0
        or count > src.size * physical_page_size
        or (count and positions[-1] // physical_page_size >= dst.size)
    ):
        raise ValueError("GLM PD transfer extends outside source/destination pages")
    source = (
        src[offsets // physical_page_size] * physical_page_size
        + offsets % physical_page_size
    )
    destination = (
        dst[positions // physical_page_size] * physical_page_size
        + positions % physical_page_size
    )
    owned = destination % dcp_size == dcp_rank
    target_src, target_dst = source[owned], destination[owned] // dcp_size
    return DCPTokenTransferPlan(
        target_src,
        target_dst,
        target_src.copy() if draft_rows_collapsed else source,
        target_dst.copy() if draft_rows_collapsed else destination,
    )
