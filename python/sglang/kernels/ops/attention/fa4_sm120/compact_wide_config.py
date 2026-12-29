# Copyright (c) 2026, SGLang Team.
"""Host-side scheduling policy for single-M-tile SM120 verify graphs."""

from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class CompactWideConfig:
    """Geometry and Split-KV capacity for length-aware SM120 verify scheduling.

    Head counts are local to the attention TP rank.
    """

    num_q_heads: int
    num_kv_heads: int
    max_q_len: int = 8
    target_ctas: int = 96
    min_blocks: int = 4

    # Fixed kernel geometry shared by the planner and the SM120 FA4 forward kernel.
    tile_m: ClassVar[int] = 64
    tile_n: ClassVar[int] = 64
    max_slots: ClassVar[int] = 128

    def __post_init__(self) -> None:
        if (
            self.num_kv_heads <= 0
            or self.num_q_heads <= 0
            or self.num_q_heads % self.num_kv_heads
        ):
            raise ValueError("Expected positive head counts and integral Q/KV ratio")
        if self.max_q_len <= 0:
            raise ValueError("Expected positive max_q_len")
        if self.target_ctas <= 0 or self.min_blocks <= 0:
            raise ValueError("Expected positive CTA target and minimum block count")

    @property
    def num_m_blocks(self) -> int:
        packed_rows = self.max_q_len * (self.num_q_heads // self.num_kv_heads)
        return (packed_rows + self.tile_m - 1) // self.tile_m

    @property
    def split_capacity(self) -> int:
        return max(1, self.target_ctas // (self.num_kv_heads * self.num_m_blocks))

    @property
    def supported(self) -> bool:
        # The task table omits an M index (single M tile). Per-token combine
        # requires Split-KV (including zero-fill of padded tokens) and caps splits at 256.
        return self.num_m_blocks == 1 and 2 <= self.split_capacity <= 256

    def grid_size(self, slots: int) -> int:
        if not 1 <= slots <= self.max_slots:
            raise ValueError(f"Expected 1 <= slots <= {self.max_slots}, got {slots}")
        # Rounding each row up adds at most slots - 1 tasks per KV head.
        # Floor to 16 slots so small buckets share one compiled grid shape.
        return self.num_kv_heads * (self.split_capacity - 1 + max(16, slots))
