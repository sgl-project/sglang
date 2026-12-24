# SPDX-License-Identifier: Apache-2.0
"""Single-slab MiniMax TP4 attention, with scratch scoped to one verify step."""

from __future__ import annotations

import torch

from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache
from sglang.kernels.ops.attention.minimax_sparse.common.utils import unit_scale
from sglang.kernels.plugin_kernels.amd import minimax_m31 as mono


class SparseDecode:
    """All layers of a captured forward share one mapping and one scratch pair."""

    def __init__(self, req_to_token, lengths, slot_ids):
        self.req_to_token = req_to_token
        self.lengths = lengths.int().contiguous()
        self.slot_ids = slot_ids.int().contiguous()
        self.plan = mono.attention().SparseDecodePlan(lengths.numel())

    def try_launch(
        self,
        q: torch.Tensor,
        k_cache: Nvfp4Cache,
        v_cache: Nvfp4Cache,
        top: torch.Tensor,
        out_quant: str,
        q_scale: float | None,
        k_scale: float | None,
        v_scale: float | None,
        *,
        index_score: torch.Tensor | None = None,
        final_lengths: torch.Tensor | None = None,
        bound: int | None = None,
    ):
        rows = q.size(0)
        if not (
            self.req_to_token.dtype == top.dtype == torch.int32
            and self.req_to_token.stride(1) == 1
            and top.shape == (1, rows, 16)
            and self.lengths.numel() == self.slot_ids.numel() == rows
            and self.req_to_token.device
            == q.device
            == top.device
            == self.lengths.device
            == self.slot_ids.device
            and self.plan.is_contiguous_slab(k_cache, v_cache)
            and self.plan.can_use_sparse_decode(
                q, k_cache, v_cache, top, 128, out_quant
            )
        ):
            return None

        args = (
            q,
            k_cache,
            v_cache,
            self.req_to_token,
            self.lengths,
            self.slot_ids,
            128,
            top,
            128**-0.5 * unit_scale(q_scale) * unit_scale(k_scale),
            unit_scale(v_scale),
            out_quant,
        )
        return self.plan(
            *args, index_score=index_score, final_lengths=final_lengths, bound=bound
        )


def warmup(device: torch.device) -> None:
    """Compile both local top-16 prologues before the first capture."""
    plan = mono.attention().SparseDecodePlan
    raw = torch.zeros((2, 18432), dtype=torch.uint8, device=device)

    def cache(offset):
        return Nvfp4Cache(
            raw[:, offset : offset + 8192].view(2, 1, 128, 64),
            raw[:, offset + 8192 : offset + 9216].view(2, 1, 128, 8),
        )

    k, v = cache(0), cache(9216)
    q = torch.zeros((8, 16, 128), dtype=torch.bfloat16, device=device)
    table = torch.zeros((1, 128), dtype=torch.int32, device=device)
    lengths = torch.ones(8, dtype=torch.int32, device=device)
    slots = torch.zeros_like(lengths)
    ids = torch.zeros((1, 8, 16), dtype=torch.int32, device=device)
    scores = torch.zeros((1, 8, 64), dtype=torch.float32, device=device)
    plan.warmup(q, k, v, table, lengths, slots, ids, scores)
