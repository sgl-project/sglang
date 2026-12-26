"""The four UE8M0 key exponents occupy the four bytes used for one FP32 scale
by the ordinary indexer. Such caches must never be read by scalar-scale
logits kernels or transferred to a server with a different encoding.
"""

import torch

from sglang.srt.layers.attention.ling.csa_indexer import LingCSAIndexer
from sglang.srt.layers.attention.ling.csa_mxfp8_reference import (
    group32_logits,
    group32_logits_scratch_bytes,
    pack_key_scales,
)
from sglang.srt.layers.attention.ling.indexer_policy import project_ling_head_gate


class LingCSAMXFP8Indexer(LingCSAIndexer):
    def _store_projected_keys(
        self,
        raw_key,
        raw_gate,
        positions,
        metadata,
        layer_id,
        act_quant,
    ):
        def quantize_key(key, _legacy_block, _legacy_fmt):
            values, scales = act_quant(key.contiguous(), 32, "ue8m0")
            return values, pack_key_scales(scales)

        return super()._store_projected_keys(
            raw_key,
            raw_gate,
            positions,
            metadata,
            layer_id,
            quantize_key,
        )

    def _use_paged_decode_logits(self):
        return False

    def _scoring_workspace_options(self):
        return {"logits_scratch_bytes": group32_logits_scratch_bytes}

    def _query_and_weights(self, q_input, gate_input, positions, act_quant):
        query = (
            self.wq_b(q_input)[0]
            .view(-1, self.n_heads, self.head_dim)
            .to(torch.bfloat16)
        )
        query = self._rotate_activation(
            self.rotary_emb.apply_query_rotary(query, positions)
        )
        values, scales = act_quant(query.contiguous(), 32, "ue8m0")
        # Quanta times powers of two fit BF16 exactly for ordinary activations.
        query = (values.float().unflatten(-1, (4, 32)) * scales.unsqueeze(-1)).flatten(
            -2
        )
        gate = project_ling_head_gate(
            gate_input, self.weights_proj.weight, round_to_bf16=False
        )
        weights = (gate * self.n_heads**-0.5 * self.softmax_scale).to(torch.bfloat16)
        return query.to(torch.bfloat16), weights

    _mqa_block_logits = staticmethod(group32_logits)
