# SPDX-License-Identifier: Apache-2.0
"""Single-slab MiniMax TP4 attention, with scratch scoped to one verify step."""

from __future__ import annotations

import torch

from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache
from sglang.kernels.ops.attention.minimax_sparse.common.utils import unit_scale


def _decode_op(name: str):
    from sglang.kernels.plugin_kernels.amd.ops import require_op

    return require_op(f"attention.minimax_m31.nvfp4.sparse_decode_{name}")


class SparseDecode:
    """All layers of a captured forward share one mapping and one scratch pair."""

    def __init__(self, req_to_token, lengths, slot_ids):
        self.req_to_token = req_to_token
        self.lengths = lengths.int().contiguous()
        self.slot_ids = slot_ids.int().contiguous()
        self.fused = _decode_op("fused")
        self.single = _decode_op("frozen")
        self.chunks = self.fused.stock_chunks_for(lengths.numel())
        self.fp8 = None
        self.scratch = None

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
            and self.single.is_contiguous_slab(k_cache, v_cache)
            and self.single.can_use_sparse_decode(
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
        if self.chunks == 1:
            # The FP8 path is tuned for the second half of a 256-row tile.
            if rows >= 257:
                if self.fp8 is None:
                    fp8 = _decode_op("fp8")
                    self.scratch = fp8.maybe_alloc_fp8_scratch(rows, q.device)
                    self.fp8 = fp8
                return self.fp8.flash_decode_nvfp4_fp8(*args, scratch_bufs=self.scratch)
            return self.single.flash_decode_nvfp4(*args)

        splits = min(8, self.chunks)
        if self.scratch is None:
            self.scratch = self.fused.alloc_fused_scratch(rows, splits, q.device)
        return self.fused.flash_decode_nvfp4_fused(
            *args,
            scratch_bufs=self.scratch,
            splits=splits,
            index_score=index_score,
            final_seq_lens=final_lengths,
            index_max_seq_len=bound,
        )


def warmup(device: torch.device) -> None:
    """Compile both local top-16 prologues before the first capture."""
    fused = _decode_op("fused")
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
    for splits in (4, 8):
        for out_quant in ("", "mxfp8_o"):
            fused.flash_decode_nvfp4_fused(
                q,
                k,
                v,
                table,
                lengths,
                slots,
                128,
                ids,
                128**-0.5,
                1.0,
                out_quant,
                splits=splits,
                index_score=scores,
                final_seq_lens=lengths[-1:],
                index_max_seq_len=128,
            )
