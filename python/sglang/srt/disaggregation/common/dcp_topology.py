"""Bipartite KV and state ownership for DCP-M -> DCP-N PD disaggregation."""

from __future__ import annotations

from collections import Counter
from typing import Dict, Optional, Tuple

import msgspec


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
