"""Rank ownership, token rows and pack windows for DCP transfers."""

from __future__ import annotations

import dataclasses
from collections import Counter
from typing import Dict, List, Optional, Tuple

import msgspec
import numpy as np
import numpy.typing as npt


def tp_head_owners(src_attn_tp: int, dst_attn_tp: int, dst_tp: int) -> range:
    """Contiguous prefill head shards intersecting a decode rank's heads."""
    first = dst_tp * src_attn_tp // dst_attn_tp
    return range(first, first + max(1, src_attn_tp // dst_attn_tp))


class PeerRoles(msgspec.Struct, frozen=True):
    """Transfer responsibilities of one (src_tp_rank -> dst_tp_rank) link."""

    sends_kv: bool
    sends_state: bool
    sends_replicated_kv: bool
    sends_replicated_state: bool


class DcpRankMapping(msgspec.Struct, frozen=True):
    """Decode-side TP rank mapping produced by :meth:`DcpTopology.decode_mapping`."""

    target_tp_ranks: Tuple[int, ...]
    real_tp_ranks: Tuple[int, ...]
    required_dst_info_num_by_tp: Dict[int, int]

    @property
    def target_tp_rank(self) -> Optional[int]:
        return self.real_tp_ranks[0] if len(self.real_tp_ranks) == 1 else None

    @property
    def required_prefill_response_num(self) -> int:
        return len(self.real_tp_ranks)


class DcpTopology(msgspec.Struct, frozen=True):
    """KV, TP-state, and single-writer ownership for divisible DCP-M -> DCP-N PD."""

    src_attn_tp: int
    src_dcp: int
    dst_attn_tp: int
    dst_dcp: int
    has_tp_state: bool = False

    def validate(self) -> None:
        if min(self.src_attn_tp, self.dst_attn_tp, self.src_dcp, self.dst_dcp) < 1:
            raise RuntimeError(f"PD DCP sizes must be positive: {self}")
        if max(self.src_dcp, self.dst_dcp) % min(self.src_dcp, self.dst_dcp):
            raise RuntimeError(
                f"Unsupported PD DCP topology: {self.src_dcp} -> {self.dst_dcp}"
            )
        if max(self.src_attn_tp, self.dst_attn_tp) % min(
            self.src_attn_tp, self.dst_attn_tp
        ):
            raise RuntimeError(f"PD DCP requires divisible attention TP sizes: {self}")
        if self.src_attn_tp % self.src_dcp or self.dst_attn_tp % self.dst_dcp:
            raise RuntimeError(f"DCP size must divide attention TP size: {self}")

    def state_owners(self, dst_tp: int) -> range:
        return tp_head_owners(self.src_attn_tp, self.dst_attn_tp, dst_tp)

    def kv_owners(self, dst_tp: int) -> Tuple[int, ...]:
        group_base = (self.state_owners(dst_tp)[0] // self.src_dcp) * self.src_dcp
        # Logical token t belongs to t % dcp on each side. Only ranks
        # congruent modulo the smaller DCP size have rows in common.
        first = dst_tp % min(self.src_dcp, self.dst_dcp)
        return tuple(range(group_base + first, group_base + self.src_dcp, self.dst_dcp))

    def real_owners(self, dst_tp: int) -> Tuple[int, ...]:
        kv = self.kv_owners(dst_tp)
        if not self.has_tp_state:
            return kv
        return tuple(sorted(set(kv) | set(self.state_owners(dst_tp))))

    def roles(self, src_tp: int, dst_tp: int) -> PeerRoles:
        kv = self.kv_owners(dst_tp)
        state = self.state_owners(dst_tp) if self.has_tp_state else ()
        rep_state_owner = state[0] if state else kv[0]
        return PeerRoles(
            sends_kv=src_tp in kv,
            sends_state=src_tp in state,
            sends_replicated_kv=src_tp == kv[0],
            sends_replicated_state=src_tp == rep_state_owner,
        )

    def decode_mapping(self, dst_tp: int) -> DcpRankMapping:
        # Every prefill rank waits for its own number of decode registrations.
        counts = Counter(
            p for d in range(self.dst_attn_tp) for p in self.real_owners(d)
        )
        real = self.real_owners(dst_tp)
        # Unused MLA replicas still need one dummy registration for progress.
        # Match DCP ranks even for dummies because they register before the
        # receiver marks the transfer as a dummy.
        dummy = [
            p
            for p in range(dst_tp, self.src_attn_tp, self.dst_attn_tp)
            if p not in counts
        ]
        targets = tuple(sorted((*real, *dummy)))
        return DcpRankMapping(
            target_tp_ranks=targets,
            real_tp_ranks=real,
            required_dst_info_num_by_tp={p: counts.get(p, 1) for p in targets},
        )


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

    # Collapsed draft rows follow the target shard on that side. Otherwise
    # the draft contains every token, so only the elected writer needs rows.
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
