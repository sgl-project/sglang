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
    src_dcp_size: int = 1,
    src_dcp_rank: int = 0,
    src_draft_rows_collapsed: bool = False,
    send_target_kv: bool = True,
    send_replicated_draft: bool = True,
) -> DCPTokenTransferPlan:
    if src_dcp_size < 1 or dcp_size < 1:
        raise ValueError(
            f"PD DCP sizes must be >= 1, got src={src_dcp_size}, dst={dcp_size}"
        )
    if not (0 <= src_dcp_rank < src_dcp_size) or not (0 <= dcp_rank < dcp_size):
        raise ValueError(
            f"PD DCP rank out of range: src={src_dcp_rank}/{src_dcp_size}, "
            f"dst={dcp_rank}/{dcp_size}"
        )
    if dcp_size % src_dcp_size != 0 and src_dcp_size % dcp_size != 0:
        raise ValueError(
            f"PD DCP sizes must divide each other, got src={src_dcp_size}, dst={dcp_size}"
        )

    src_virtual_page_size = physical_page_size * src_dcp_size
    dst_virtual_page_size = physical_page_size * dcp_size
    prefix_align = max(src_virtual_page_size, dst_virtual_page_size)
    if decode_prefix_len % prefix_align != 0:
        raise ValueError(
            "PD DCP transfer requires decode_prefix_len to align to the virtual "
            f"DCP page size ({prefix_align}), got {decode_prefix_len}"
        )
    empty = np.empty(0, dtype=np.int64)
    if num_kv_tokens == 0 or (not send_target_kv and not send_replicated_draft):
        return DCPTokenTransferPlan(empty, empty, empty, empty)
    src_pages = np.asarray(src_page_indices, dtype=np.int64)
    dst_pages = np.asarray(dst_page_indices, dtype=np.int64)
    if num_kv_tokens is None:
        num_kv_tokens = src_pages.size * src_virtual_page_size

    def rows(
        pages: npt.NDArray[np.int64], page_size: int, local: npt.NDArray[np.int64]
    ):
        return pages[local // page_size] * page_size + local % page_size

    chunk_token_offset = src_page_offset * src_virtual_page_size
    chunk_start = decode_prefix_len + chunk_token_offset
    gcd_dcp = min(src_dcp_size, dcp_size)
    if not send_target_kv or src_dcp_rank % gcd_dcp != dcp_rank % gcd_dcp:
        target_offsets = empty
    else:
        stride = max(src_dcp_size, dcp_size)
        owner_mod = dcp_rank if dcp_size >= src_dcp_size else src_dcp_rank
        target_offsets = np.arange(
            (owner_mod - chunk_start) % stride,
            num_kv_tokens,
            stride,
            dtype=np.int64,
        )

    target_src = rows(src_pages, physical_page_size, target_offsets // src_dcp_size)
    target_dst = rows(
        dst_pages, physical_page_size, (chunk_token_offset + target_offsets) // dcp_size
    )

    # A collapsed draft shares the target shard on that side of the transfer.
    if src_draft_rows_collapsed or draft_rows_collapsed:
        draft_src = (
            target_src
            if src_draft_rows_collapsed
            else rows(src_pages, src_virtual_page_size, target_offsets)
        )
        draft_dst = (
            target_dst
            if draft_rows_collapsed
            else rows(
                dst_pages, dst_virtual_page_size, chunk_token_offset + target_offsets
            )
        )
        return DCPTokenTransferPlan(target_src, target_dst, draft_src, draft_dst)
    if not send_replicated_draft:
        return DCPTokenTransferPlan(target_src, target_dst, empty, empty)
    draft_offsets = np.arange(num_kv_tokens, dtype=np.int64)
    draft_src = rows(src_pages, src_virtual_page_size, draft_offsets)
    draft_dst = rows(
        dst_pages, dst_virtual_page_size, chunk_token_offset + draft_offsets
    )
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
