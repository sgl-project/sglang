"""Independent Ling compressed sparse indexer execution with token/block RoPE."""

from functools import partial
from typing import Optional

import torch

from sglang.kernels.fused_op import BaseFusedOp
from sglang.srt.configs.ling import LingSparseConfig
from sglang.srt.layers.attention.ling.csa_metadata import metadata_for_batch
from sglang.srt.layers.attention.ling.csa_ops import (
    prepare_verify_blocks,
    update_decode_pending,
    update_extend_pending,
)
from sglang.srt.layers.attention.ling.csa_scoring import LingCSAScoring
from sglang.srt.layers.attention.ling.indexer_policy import (
    build_ling_k_norm,
    prepare_csa_inputs,
    project_ling_head_gate,
)
from sglang.srt.layers.attention.ling.rotary import LingCSARotary, build_ling_rotary
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_executor.forward_context import (
    get_req_to_token_pool,
    get_token_to_kv_pool,
)


class LingCSAIndexer(LingCSAScoring, BaseFusedOp):
    def __init__(
        self,
        hidden_size: int,
        index_n_heads: int,
        index_head_dim: int,
        rope_head_dim: int,
        index_topk: int,
        q_lora_rank: Optional[int],
        max_position_embeddings: int,
        rope_theta: float,
        layer_id: int,
        scale_fmt: Optional[str],
        ling_sparse_config: LingSparseConfig,
        block_size: int = 128,
        rope_scaling=None,
        prefix: str = "",
        quant_config=None,
    ):
        super().__init__()
        self.ling_sparse_config = csa = ling_sparse_config
        if csa is None or not csa.is_csa:
            raise ValueError("LingCSAIndexer requires index_compress_ratio > 1")
        if (index_head_dim, index_n_heads, rope_head_dim, index_topk) != (
            csa.index_head_dim,
            csa.index_n_heads,
            csa.rotary_dim,
            csa.token_budget,
        ):
            raise ValueError(
                "Ling CSA constructor dimensions disagree with resolved configuration"
            )
        if block_size != 128:
            raise ValueError(
                "Ling CSA requires one 128-channel FP8 scale per index key"
            )
        self.hidden_size = hidden_size
        self.n_heads = index_n_heads
        self.head_dim = index_head_dim
        self.rope_head_dim = rope_head_dim
        self.index_topk = self.token_budget = csa.token_budget
        self.block_budget = csa.block_budget
        self.index_width = csa.index_width
        self.compress_ratio = csa.compress_ratio
        self.weighted_pooling = csa.weighted_pooling
        self.q_lora_rank = q_lora_rank or hidden_size
        self.layer_id = layer_id
        self.block_size = block_size
        self.scale_fmt = scale_fmt
        self.softmax_scale = index_head_dim**-0.5
        # Use the model's quantization policy for weights, layouts and GEMM.
        self.wq_b = ReplicatedLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            params_dtype=torch.bfloat16,
            prefix=add_prefix("wq_b", prefix),
        )
        self.wk = ReplicatedLinear(
            hidden_size,
            self.head_dim,
            bias=False,
            quant_config=quant_config,
            params_dtype=torch.bfloat16,
            prefix=add_prefix("wk", prefix),
        )
        self.weights_proj = ReplicatedLinear(
            hidden_size,
            self.n_heads,
            bias=False,
            params_dtype=torch.bfloat16,
            prefix=add_prefix("weights_proj", prefix),
        )
        self.norm_type, self.k_norm = build_ling_k_norm(
            self.head_dim,
            csa.k_norm_type,
            csa.k_norm_eps,
            rms_weight_dtype=torch.float32,
            layer_dtype=torch.float32,
        )
        if self.weighted_pooling:
            self.wk_gate = ReplicatedLinear(
                hidden_size,
                self.head_dim,
                bias=False,
                params_dtype=torch.bfloat16,
                prefix=add_prefix("wk_gate", prefix),
            )
            # Weighted pooling requires both the gate and its position bias.
            self.wk_gate_ape = torch.nn.Parameter(
                torch.empty(self.compress_ratio, self.head_dim, dtype=torch.float32)
            )
        self.rotary_emb = LingCSARotary(
            build_ling_rotary(
                head_size=rope_head_dim,
                rotary_dim=rope_head_dim,
                max_position=max_position_embeddings,
                base=rope_theta,
                rope_scaling=rope_scaling,
                is_neox_style=True,
            ),
            rope_head_dim,
            csa.rope_input_layout,
        )

    def forward_native(self, *args, **kwargs):
        raise NotImplementedError("Ling CSA execution requires CUDA")

    def _rotate_activation(self, x):
        from sglang.kernels.ops.quantization.hadamard import hadamard_transform

        if x.dtype != torch.bfloat16:
            raise TypeError("Ling CSA Hadamard input must be BF16")
        return hadamard_transform(x.contiguous(), scale=self.head_dim**-0.5)

    def _project_keys(self, projection_input, gate_input):
        raw_key = self.wk(projection_input)[0].to(torch.bfloat16)
        raw_gate = self.wk_gate(gate_input)[0] if self.weighted_pooling else None
        return raw_key, raw_gate

    def _store_projected_keys(
        self,
        raw_key,
        raw_gate,
        positions,
        metadata,
        layer_id,
        act_quant,
    ):
        # Inputs are in original token order, including blocks spanning chunks.
        pool = get_token_to_kv_pool()
        # CSA scores the restored prefix before MLA reads its KV.
        pool._wait_for_layer(layer_id)
        cache = pool.ling_csa_cache
        pending = cache.get_pending(layer_id)
        if metadata.is_target_verify:
            # Preserve raw members for post-accept tail consolidation. Pool
            # provisional complete blocks too, so each verify row can use the
            # same causal block scores and full top-k budget as ordinary decode.
            update = partial(
                prepare_verify_blocks,
                workspace=cache.get_verify_workspace(layer_id),
            )
        elif metadata.is_decode:
            update = update_decode_pending
        else:
            update = update_extend_pending
        completed = update(
            raw_key,
            raw_gate,
            self.wk_gate_ape if self.weighted_pooling else None,
            positions,
            metadata,
            pending,
            get_req_to_token_pool().req_to_token,
            self.compress_ratio,
        )
        self.store_completed_blocks(completed, cache, layer_id, act_quant)
        return cache, layer_id

    def store_completed_blocks(self, completed, cache, layer_id, act_quant):
        if completed.raw_key.shape[0]:
            # Use native RMSNorm to keep FP32 weights with BF16 inputs. Some
            # fused kernels interpret the weights using the input dtype.
            key = (
                self.k_norm.forward_native(completed.raw_key)
                if self.norm_type == "RMSNorm"
                else self.k_norm(completed.raw_key)
            )
            key = self.rotary_emb.apply_key_rotary(key, completed.rope_positions)
            key = self._rotate_activation(key)
            key_fp8, key_scale = act_quant(key, self.block_size, self.scale_fmt)
            cache.store_completed(
                layer_id,
                cache.token_to_compressed_slot(completed.token_slots),
                key_fp8,
                key_scale,
                completed.active_mask,
            )

    def _get_logits_head_gate(self, gate_input, query_scale):
        weights = project_ling_head_gate(
            gate_input, self.weights_proj.weight, round_to_bf16=False
        )
        weights = weights * self.n_heads**-0.5
        return weights.unsqueeze(-1) * query_scale * self.softmax_scale

    def forward_cuda(
        self, x, q_lora, positions, forward_batch, layer_id, return_indices=True
    ):
        from sglang.kernels.ops.quantization.act_quant_triton import act_quant

        # Restore BF16 once for projections and gates. The linear method owns
        # activation quantization and its backend-specific scale layout.
        projection_input, gate_input = prepare_csa_inputs(x)
        rows = gate_input.shape[0]
        axes = self.ling_sparse_config.position_axes
        expected = (rows,) if axes == 1 else (3, rows)
        if axes not in (1, 3) or tuple(positions.shape) != expected:
            raise ValueError(
                f"Ling CSA positions must have shape {expected} "
                f"for {axes} position axes; "
                f"got {tuple(positions.shape)}"
            )
        if axes == 3:
            if positions.dtype != torch.int64:
                raise ValueError("Ling CSA mRoPE positions must use signed int64")
            # Both query rotary and pooled block anchors require token stride 1.
            # Leave native text positions on their original allocation/path.
            positions = positions.contiguous()
        if rows == 0:
            return (
                torch.empty(
                    (0, self.index_width), device=gate_input.device, dtype=torch.int32
                )
                if return_indices
                else None
            )
        metadata = metadata_for_batch(
            forward_batch,
            get_token_to_kv_pool().ling_csa_cache,
            get_req_to_token_pool().req_to_token,
            layer_id,
            rows,
        )
        raw_key, raw_gate = self._project_keys(projection_input, gate_input)
        cache, mapped_layer = self._store_projected_keys(
            raw_key,
            raw_gate,
            positions,
            metadata,
            layer_id,
            act_quant,
        )
        if not return_indices:
            return None
        # Skip Q projection and scoring when every causal prefix fits the budget.
        if (
            not metadata.is_decode
            and not metadata.is_target_verify
            and metadata.max_seq_len <= self.token_budget
        ):
            return self._all_visible_indices(metadata, gate_input.device, rows)
        q_input, _ = prepare_csa_inputs(q_lora)
        row_split = metadata.row_split
        if (
            row_split is not None
            and row_split.num_out_rows == rows
            and not torch.cuda.is_current_stream_capturing()
        ):
            return self._forward_row_split(
                q_input, gate_input, positions, metadata, cache, mapped_layer, act_quant
            )
        query_fp8, weights = self._query_and_weights(
            q_input, gate_input, positions, act_quant
        )
        return self._select(query_fp8, weights, metadata, cache, mapped_layer)

    def _query_and_weights(self, q_input, gate_input, positions, act_quant):
        """FP8 index queries [rows, heads, dim] and their FP32 head gates [rows, heads]."""
        query = (
            self.wq_b(q_input)[0]
            .view(-1, self.n_heads, self.head_dim)
            .to(torch.bfloat16)
        )
        query = self.rotary_emb.apply_query_rotary(query, positions)
        query = self._rotate_activation(query)
        query_fp8, query_scale = act_quant(query, self.block_size, self.scale_fmt)
        weights = self._get_logits_head_gate(gate_input, query_scale)
        return query_fp8, weights.squeeze(-1)

    def _forward_row_split(
        self, q_input, gate_input, positions, metadata, cache, layer, act_quant
    ):
        # Q, head gates, block logits and top-k cover this rank's rows only; the
        # compressed keys were stored for every row by _update_cache.
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.ling.csa_row_split import (
            gather_row_split_topk,
        )

        row_split = metadata.row_split
        rows = row_split.row_indices
        # index_select on the last dim also covers [3, T] mRoPE positions.
        query_fp8, weights = self._query_and_weights(
            q_input.index_select(0, rows),
            gate_input.index_select(0, rows),
            positions.index_select(-1, rows),
            act_quant,
        )
        # This is a wire-format choice: base it only on rank-invariant
        # configuration, never on this rank's row count or selected values.
        compact = (
            envs.SGLANG_ENABLE_LING_CSA_BLOCK_ID_GATHER.get() and self._fused_select()
        )
        local = self._select(
            query_fp8,
            weights,
            metadata,
            cache,
            layer,
            row_split=row_split,
            block_ids_only=compact,
        )
        if compact:
            from sglang.srt.layers.attention.ling.csa_row_split import (
                gather_row_split_blocks,
            )

            return gather_row_split_blocks(
                local,
                metadata.visible_lengths,
                row_split.size,
                self.compress_ratio,
                self.index_width,
            )
        return gather_row_split_topk(
            local, size=row_split.size, num_out_rows=row_split.num_out_rows
        )
