"""Triton DFlash MLA window attention shared by SM90 and gfx950."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.attention.mla_window_indices import mla_window_sparse_indices

if TYPE_CHECKING:
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing


class MlaDcpWindowVerify:
    """Attend to this rank's keys in [p - window, p] and return partials for DCP.

    Read window rows from req_to_token or the draft ring, without a global prefix rail.
    """

    def __init__(self, backend: TritonAttnBackend):
        self.backend = backend
        # The DFLASH worker hands the ring over (set_draft_kv_ring) after the backends exist.
        self.draft_kv_ring: Optional[DFlashDraftKVRing] = None
        # Built at the first sliding layer of a forward and reused by the next ones:
        # (forward_batch, layer_id, window, indices, counts).
        self._index_cache = None

    def window_sparse_indices(
        self, layer: RadixAttention, forward_batch: ForwardBatch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reuse rank-local window indices across consecutive matching draft layers."""
        cache = self._index_cache
        if (
            cache is not None
            and cache[0] is forward_batch
            and cache[1] == layer.layer_id - 1
            and cache[2] == layer.sliding_window_size
        ):
            indices, counts = cache[3], cache[4]
        else:
            backend = self.backend
            ring = self.draft_kv_ring
            indices, counts = mla_window_sparse_indices(
                req_to_token=backend.req_to_token,
                req_pool_indices=forward_batch.req_pool_indices,
                positions=forward_batch.positions,
                window_left=layer.sliding_window_size,
                dcp_size=backend.dcp_size,
                dcp_rank=backend.dcp_rank,
                page_size=backend.page_size,
                v2p=None if ring else backend.runner_ids.full_v2p_table,
                ring_rows_per_req=ring.rows_per_req if ring else 0,
                min_pos=ring.min_pos if ring else None,
            )
        self._index_cache = (
            forward_batch,
            layer.layer_id,
            layer.sliding_window_size,
            indices,
            counts,
        )
        return indices, counts

    def forward(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        causal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rank-local (out, base-2 lse) of one layer; the window's own keys are
        read back from the cache, where the caller wrote them."""
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla import (
            triton_sparse_mla_fwd,
        )

        if not (causal and forward_batch.forward_mode.is_target_verify()):
            raise NotImplementedError(
                "DCP Triton extend applies a sliding window only to causal MLA "
                "target-verify forwards"
            )
        indices, _ = self.window_sparse_indices(layer, forward_batch)
        q = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        out, lse = triton_sparse_mla_fwd(
            q_nope=q[..., : layer.v_head_dim],
            q_rope=q[..., layer.v_head_dim :],
            kv=self.backend.token_to_kv_pool.get_key_buffer(layer.layer_id),
            indices=indices.unsqueeze(1),
            sm_scale=layer.scaling,
            d_v=layer.v_head_dim,
            return_lse=True,
            # A raw FP8 cache is upcast; q stays BF16.
            bf16_dot=True,
        )
        # The kernel's LSE is natural log and the merge of Triton partials is base 2
        # (is_mla_dcp_lse_base_on_e); -inf rows (no owned key) stay -inf.
        return out.squeeze(0).flatten(1), lse * math.log2(math.e)
