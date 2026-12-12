"""Bipartite KV and state ownership for DCP-M -> DCP-N PD disaggregation."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import msgspec


def tp_head_owners(src_attn_tp: int, dst_attn_tp: int, dst_tp: int) -> Tuple[int, ...]:
    """Prefill attention-TP ranks owning contiguous head slices for ``dst_tp``."""
    if dst_attn_tp >= src_attn_tp:
        return (dst_tp // (dst_attn_tp // src_attn_tp),)
    ratio = src_attn_tp // dst_attn_tp
    return tuple(range(dst_tp * ratio, (dst_tp + 1) * ratio))


def is_tp_head_owner(
    *,
    src_attn_tp_size: int,
    dst_attn_tp_size: int,
    local_tp_rank_in_group: int,
    dst_tp_rank_in_group: int,
) -> bool:
    """Whether ``local_tp_rank_in_group`` owns any contiguous TP head slice for
    ``dst_tp_rank_in_group`` (Mamba/KDA state or head-sliced draft KV)."""
    if src_attn_tp_size == dst_attn_tp_size:
        return local_tp_rank_in_group == dst_tp_rank_in_group
    if src_attn_tp_size < dst_attn_tp_size:
        return local_tp_rank_in_group == dst_tp_rank_in_group // (
            dst_attn_tp_size // src_attn_tp_size
        )
    writers_per_decode = src_attn_tp_size // dst_attn_tp_size
    return local_tp_rank_in_group // writers_per_decode == dst_tp_rank_in_group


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
    is_hybrid_mla: bool = False

    def validate(self) -> None:
        if (
            self.src_attn_tp < 1
            or self.dst_attn_tp < 1
            or self.src_dcp < 1
            or self.dst_dcp < 1
        ):
            raise RuntimeError(
                "PD DCP sizes must be positive, got "
                f"src=({self.src_attn_tp}, {self.src_dcp}), "
                f"dst=({self.dst_attn_tp}, {self.dst_dcp})"
            )
        if self.src_dcp != self.dst_dcp and (
            max(self.src_dcp, self.dst_dcp) % min(self.src_dcp, self.dst_dcp) != 0
        ):
            raise RuntimeError(
                f"Unsupported PD DCP topology: {self.src_dcp} -> {self.dst_dcp}"
            )
        if (
            max(self.src_attn_tp, self.dst_attn_tp)
            % min(self.src_attn_tp, self.dst_attn_tp)
            != 0
        ):
            raise RuntimeError(
                "PD DCP requires divisible prefill/decode attention TP sizes, got "
                f"prefill={self.src_attn_tp}, decode={self.dst_attn_tp}"
            )
        if self.src_attn_tp % self.src_dcp != 0 or self.dst_attn_tp % self.dst_dcp != 0:
            raise RuntimeError(
                "PD DCP size must divide attention TP size, got "
                f"prefill={self.src_dcp}/{self.src_attn_tp}, "
                f"decode={self.dst_dcp}/{self.dst_attn_tp}"
            )

    def decode_prefix_align(self, page_size: int) -> int:
        return page_size * self.src_dcp if self.src_dcp > self.dst_dcp else 1

    def state_owners(self, dst_tp: int) -> Tuple[int, ...]:
        return tp_head_owners(self.src_attn_tp, self.dst_attn_tp, dst_tp)

    def kv_owners(self, dst_tp: int) -> Tuple[int, ...]:
        group_base = (self.state_owners(dst_tp)[0] // self.src_dcp) * self.src_dcp
        r_d = dst_tp % self.dst_dcp
        if self.src_dcp <= self.dst_dcp:
            return (group_base + (r_d % self.src_dcp),)
        return tuple(group_base + r_s for r_s in range(r_d, self.src_dcp, self.dst_dcp))

    def real_owners(self, dst_tp: int) -> Tuple[int, ...]:
        kv = self.kv_owners(dst_tp)
        if not self.is_hybrid_mla:
            return kv
        return tuple(sorted(set(kv) | set(self.state_owners(dst_tp))))

    def roles(self, src_tp: int, dst_tp: int) -> PeerRoles:
        kv = self.kv_owners(dst_tp)
        state = self.state_owners(dst_tp) if self.is_hybrid_mla else ()
        rep_state_owner = state[0] if state else kv[0]
        return PeerRoles(
            sends_kv=src_tp in kv,
            sends_state=src_tp in state,
            sends_replicated_kv=src_tp == kv[0],
            sends_replicated_state=src_tp == rep_state_owner,
        )

    def decode_mapping(self, dst_tp: int) -> DcpRankMapping:
        self.validate()
        real_by_dst = {d: self.real_owners(d) for d in range(self.dst_attn_tp)}
        used_src = {p for ranks in real_by_dst.values() for p in ranks}

        dummy_by_dst: Dict[int, list[int]] = {d: [] for d in range(self.dst_attn_tp)}
        for p in range(self.src_attn_tp):
            if p not in used_src:
                owner_d = (p * self.dst_attn_tp) // self.src_attn_tp
                dummy_by_dst[owner_d].append(p)

        required_dst_by_tp = {p: 0 for p in range(self.src_attn_tp)}
        for d in range(self.dst_attn_tp):
            for p in real_by_dst[d]:
                required_dst_by_tp[p] += 1
            for p in dummy_by_dst[d]:
                required_dst_by_tp[p] += 1

        real_ranks = real_by_dst[dst_tp]
        target_ranks = tuple(sorted(set(real_ranks) | set(dummy_by_dst[dst_tp])))
        return DcpRankMapping(
            target_tp_ranks=target_ranks,
            real_tp_ranks=real_ranks,
            required_dst_info_num_by_tp={
                p: required_dst_by_tp[p] for p in target_ranks
            },
        )
