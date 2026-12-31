# SPDX-License-Identifier: Apache-2.0
"""Step5 text backbone and the Step5 VL checkpoint wrapper."""

from __future__ import annotations

import copy
from array import array
from collections.abc import Iterable
from functools import partial
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import (
    fused_qk_gemma_rmsnorm_rope_gate,
)
from sglang.kernels.ops.attention.step5_dsa_indexer import (
    step5_dsa_append_ring,
    step5_dsa_indexer_norm_rope,
    step5_dsa_select_blocks,
)
from sglang.kernels.ops.layernorm.minimax_m3_rmsnorm import (
    gemma_rmsnorm as mixed_dtype_gemma_rmsnorm,
)
from sglang.kernels.spec import KernelBackend
from sglang.srt.configs.step5 import (
    Step5Config,
    Step5VLConfig,
    parse_step5_attention_profile,
)
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.layers.attention.step5_backend import Step5IndexerMetadata
from sglang.srt.layers.layer_boundary import append_stages, declare_attn, declare_ffn
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layernorm import GemmaRMSNorm, LayerNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    ReplicatedParallelGroup,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopK, TopKOutputFormat
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.layer_list import make_pp_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import (
    pad_mm_tokens,
    prepare_mm_inputs,
    require_vision_tower,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.step3_vl import embed_step3_image_items
from sglang.srt.models.step3p7 import (
    build_step_vision_modules,
    step3p7_vision_weight_name,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import (
    get_parallel,
    get_platform,
    get_spec,
    should_skip_vision_tower,
)


class Step5RMSNorm(GemmaRMSNorm):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        *,
        weight_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(hidden_size, eps=eps)
        if weight_dtype is not None:
            self.weight.data = self.weight.data.to(weight_dtype)
            self.gemma_weight = self.gemma_weight.to(weight_dtype)

    def _forward_impl(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        post_residual_addition: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # Idle DP ranks must not launch a zero-grid CUDA norm.
        if x.numel() == 0:
            if residual is not None:
                if post_residual_addition is not None:
                    residual = residual + post_residual_addition
                return x, residual
            return x
        if (
            residual is None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and self.weight.dtype == torch.float32
        ):
            # Add one before rounding the checkpoint's FP32 weights.
            original_shape = x.shape
            if x.dim() != 2:
                x = x.contiguous().reshape(-1, original_shape[-1])
            out = mixed_dtype_gemma_rmsnorm(x, self.weight, self.variance_epsilon)
            return out.reshape(original_shape) if len(original_shape) != 2 else out
        return super()._forward_impl(x, residual, post_residual_addition)


class Step5Indexer(nn.Module):
    """Provider-sharded Q/W, replicated K/Z, compression and block selection."""

    def __init__(
        self,
        *,
        layer_id: int,
        hidden_size: int,
        index_head_dim: int,
        num_index_heads: int,
        index_tp_size: int,
        tp_size: int,
        rotary_dim: int,
        rope_theta: float,
        rope_scaling: dict[str, Any] | None,
        max_position_embeddings: int,
        eps: float,
        region_size: int,
        topk: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.region_size = region_size
        self.topk = topk
        self.index_head_dim = index_head_dim
        self.num_heads = num_index_heads // index_tp_size
        self.weight_scale = self.num_heads**-0.5
        self.sparse_indexer_q = ColumnParallelLinear(
            input_size=hidden_size,
            output_size=num_index_heads * index_head_dim,
            bias=False,
            gather_output=False,
            parallel_group=ReplicatedParallelGroup("attn_tp", tp_size // index_tp_size),
            params_dtype=torch.bfloat16,
            quant_config=None,
            prefix=add_prefix("sparse_indexer_q", prefix),
        )
        self.sparse_indexer_k = ReplicatedLinear(
            input_size=hidden_size,
            output_size=index_head_dim,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=None,
            prefix=add_prefix("sparse_indexer_k", prefix),
        )
        self.sparse_indexer_z = ReplicatedLinear(
            input_size=hidden_size,
            output_size=index_head_dim,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=None,
            prefix=add_prefix("sparse_indexer_z", prefix),
        )
        self.sparse_indexer_w = ColumnParallelLinear(
            input_size=hidden_size,
            output_size=num_index_heads,
            bias=False,
            gather_output=False,
            parallel_group=ReplicatedParallelGroup("attn_tp", tp_size // index_tp_size),
            params_dtype=torch.bfloat16,
            quant_config=None,
            prefix=add_prefix("sparse_indexer_w", prefix),
        )
        self.rotary_emb = get_rope(
            head_size=index_head_dim,
            rotary_dim=rotary_dim,
            max_position=max_position_embeddings,
            base=rope_theta,
            rope_scaling=rope_scaling,
            is_neox_style=True,
            dtype=torch.bfloat16,
        )
        self.eps = eps
        self.sparse_indexer_q_norm = Step5RMSNorm(
            index_head_dim, eps=eps, weight_dtype=torch.bfloat16
        )
        self.sparse_indexer_k_norm = LayerNorm(
            index_head_dim, eps=eps, dtype=torch.bfloat16
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        metadata: Step5IndexerMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens = hidden_states.shape[0]
        index_q, _ = self.sparse_indexer_q(hidden_states)
        index_key, _ = self.sparse_indexer_k(hidden_states)
        compression_logits, _ = self.sparse_indexer_z(hidden_states)
        index_weights, _ = self.sparse_indexer_w(hidden_states)
        index_weights = index_weights.float() * self.weight_scale
        index_q = index_q.view(tokens, self.num_heads, self.index_head_dim)
        index_key = index_key.view(tokens, 1, self.index_head_dim)
        compression_logits = compression_logits.view(tokens, 1, self.index_head_dim)
        index_q, index_key = step5_dsa_indexer_norm_rope(
            index_q,
            index_key,
            q_weight=self.sparse_indexer_q_norm.weight,
            k_weight=self.sparse_indexer_k_norm.weight,
            k_bias=self.sparse_indexer_k_norm.bias,
            cache=self.rotary_emb.cos_sin_cache_as(torch.bfloat16),
            positions=positions,
            eps=self.eps,
        )
        state = metadata.layer_states[self.layer_id]
        # Read the old ring before publishing this forward's pending inputs.
        step5_dsa_append_ring(
            slots=metadata.compression.request_slots,
            bases=metadata.compression.input_start_positions,
            sources=metadata.compression.input_start_rows,
            lengths=metadata.compression.input_lengths,
            active=metadata.compression.request_active,
            admitted=metadata.compression.request_mapping_valid,
            count_valid=metadata.compression.request_count_valid,
            physical_blocks=metadata.compression.compressed_key_write_indices,
            enabled=metadata.compression_enabled,
            success=metadata.compression_success,
            index_key=index_key,
            compression_logits=compression_logits,
            index_key_ring=state.index_key_ring,
            compression_logits_ring=state.compression_logits_ring,
            ring_positions=state.index_positions,
            compressed_index_keys=state.compressed_index_keys,
            region_size=self.region_size,
        )
        workspace = metadata.selection_workspace
        step5_dsa_select_blocks(
            index_q=index_q,
            index_weights=index_weights,
            compressed_index_keys=state.compressed_index_keys,
            req_to_token=metadata.req_to_token,
            row_to_req=metadata.query_request_slots,
            positions=metadata.query_positions,
            tiles=workspace.tiles,
            indexer_logits=workspace.indexer_logits,
            ids=workspace.ids,
            packed=workspace.packed,
            counts=workspace.counts,
            lengths=workspace.lengths,
            use_deepselect=workspace.use_deepselect,
            topk_lengths=workspace.topk_lengths,
            topk_ids=workspace.topk_ids,
            topk_size=self.topk,
            region_size=self.region_size,
        )
        return workspace.packed, workspace.counts, workspace.lengths


class Step5MLP(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        swiglu_limit: float,
        prefix: str,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=None,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=None,
            reduce_results=False,
            prefix=add_prefix("down_proj", prefix),
        )
        self.limit = swiglu_limit

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(hidden_states)
        gate, up = gate_up.float().chunk(2, dim=-1)
        activation = F.silu(gate).clamp(max=self.limit) * up.clamp(
            min=-self.limit, max=self.limit
        )
        output, _ = self.down_proj(activation.to(hidden_states.dtype))
        return output


def _local_mega_moe():
    if get_platform().is_sail and get_moe_a2a_backend().is_megamoe():
        from sglang.srt.hardware_backend.sail.moe import step5

        return step5
    return None


class Step5MoE(nn.Module):
    def __init__(
        self,
        *,
        config: Step5Config,
        layer_id: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.routed_scaling_factor = config.moe_router_scaling_factor
        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.moe_num_experts,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=None,
            prefix=add_prefix("gate", prefix),
        )
        self.router_bias = nn.Parameter(
            torch.zeros(config.moe_num_experts, dtype=torch.float32),
            requires_grad=False,
        )
        self.topk = TopK(
            top_k=config.moe_top_k,
            renormalize=True,
            use_grouped_topk=False,
            scoring_func="sigmoid",
            correction_bias=self.router_bias,
            apply_routed_scaling_factor_on_output=False,
            output_format=TopKOutputFormat.STANDARD,
            layer_id=layer_id,
        )
        if local := _local_mega_moe():
            experts_cls, keep_bf16 = local.select_experts(quant_config, prefix)
        else:
            experts_cls = FusedMoE
            keep_bf16 = quant_config is None or is_layer_skipped(
                add_prefix("experts.w13_weight", prefix), quant_config.ignored_layers
            )
        self.experts = experts_cls(
            num_experts=config.moe_num_experts,
            top_k=config.moe_top_k,
            layer_id=layer_id,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            params_dtype=torch.bfloat16,
            reduce_results=False,
            inplace=False,
            quant_config=quant_config,
            quant_method=UnquantizedFusedMoEMethod() if keep_bf16 else None,
            gemm1_clamp_limit=config.swiglu_limits[layer_id],
            gate_up_interleaved=False,
            prefix=add_prefix("experts", prefix),
        )
        self.topk.bind_runner_backend(
            self.experts.runner_backend,
            routing_method_type=self.experts.routing_method_type,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        router_logits = torch.mm(
            hidden_states, self.gate.weight.t(), out_dtype=torch.float32
        )
        topk_output = self.topk(hidden_states, router_logits)
        topk_output = StandardTopKOutput(
            topk_weights=topk_output.topk_weights * self.routed_scaling_factor,
            topk_ids=topk_output.topk_ids,
            router_logits=topk_output.router_logits,
        )
        return self.experts(hidden_states, topk_output)


class Step5Attention(nn.Module):
    def __init__(
        self,
        *,
        config: Step5Config,
        layer_id: int,
        attn_layer_id: int,
        prefix: str,
    ) -> None:
        super().__init__()
        profile = parse_step5_attention_profile(config)
        parallel = get_parallel()
        self.is_dsa = config.layer_types[layer_id] == "full_attention"
        attn_tp_size = parallel.attn_tp_size
        if (
            profile.num_heads % attn_tp_size
            or attn_tp_size % profile.num_kv_heads
            or attn_tp_size % profile.provider_groups
        ):
            raise ValueError(
                "Step5 requires an attention TP size that is a multiple of "
                f"{profile.num_kv_heads}, got {attn_tp_size}"
            )
        self.head_dim = profile.head_dim
        self.num_heads = profile.num_heads // attn_tp_size
        self.eps = config.rms_norm_eps
        self.rotary_emb = get_rope(
            head_size=profile.head_dim,
            rotary_dim=profile.head_dim,
            max_position=config.max_position_embeddings,
            base=config.rope_theta[layer_id],
            is_neox_style=True,
            rope_scaling=config.rope_scaling if self.is_dsa else None,
            dtype=torch.bfloat16,
            partial_rotary_factor=config.partial_rotary_factors[layer_id],
        )
        self.qkv_proj = QKVParallelLinear(
            profile.hidden_size,
            profile.head_dim,
            profile.num_heads,
            profile.num_kv_heads,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=None,
            parallel_group="attn_tp",
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.g_proj = ColumnParallelLinear(
            profile.hidden_size,
            profile.num_heads,
            bias=False,
            gather_output=False,
            params_dtype=torch.bfloat16,
            quant_config=None,
            parallel_group="attn_tp",
            prefix=add_prefix("g_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            profile.num_heads * profile.head_dim,
            profile.hidden_size,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=None,
            parallel_group="attn_tp",
            reduce_results=False,
            prefix=add_prefix("o_proj", prefix),
        )
        self.q_norm = Step5RMSNorm(
            profile.head_dim, eps=self.eps, weight_dtype=torch.float32
        )
        self.k_norm = Step5RMSNorm(
            profile.head_dim, eps=self.eps, weight_dtype=torch.float32
        )
        self.attn = RadixAttention(
            num_heads=self.num_heads,
            head_dim=profile.head_dim,
            scaling=profile.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            layer_id=attn_layer_id,
            quant_config=None,
            prefix=add_prefix("attn", prefix),
            sliding_window_size=-1 if self.is_dsa else config.sliding_window - 1,
        )
        if self.is_dsa:
            self.indexer = Step5Indexer(
                layer_id=layer_id,
                hidden_size=profile.hidden_size,
                index_head_dim=profile.index_head_dim,
                num_index_heads=profile.index_num_heads,
                index_tp_size=profile.provider_groups,
                tp_size=attn_tp_size,
                rotary_dim=profile.index_rope_dim,
                rope_theta=config.rope_theta[layer_id],
                rope_scaling=config.rope_scaling,
                max_position_embeddings=config.max_position_embeddings,
                eps=self.eps,
                region_size=profile.region_size,
                topk=profile.topk,
                prefix=prefix,
            )

    def forward(
        self,
        *,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        gate, _ = self.g_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k, _ = fused_qk_gemma_rmsnorm_rope_gate(
            q,
            k,
            q_weight=self.q_norm.weight,
            k_weight=self.k_norm.weight,
            cos_sin_cache=self.rotary_emb.cos_sin_cache_as(torch.bfloat16),
            positions=positions,
            eps=self.eps,
            num_q_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            rotary_dim=self.rotary_emb.rotary_dim,
            has_gate=False,
        )
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.contiguous().view(-1, self.num_kv_heads, self.head_dim)
        if is_in_breakable_cuda_graph() and forward_batch.forward_mode.is_extend():
            output = q.new_empty((q.shape[0], self.num_heads * self.head_dim))
            self._eager_attention(
                q=q,
                k=k,
                v=v,
                hidden_states=hidden_states,
                positions=positions,
                output=output,
            )
        elif self.is_dsa:
            output = q.new_empty((q.shape[0], self.num_heads * self.head_dim))
            self._attention(
                q=q,
                k=k,
                v=v,
                hidden_states=hidden_states,
                positions=positions,
                output=output,
                forward_batch=forward_batch,
            )
        else:
            output = self.attn(q, k, v, forward_batch)
        output = output.view(-1, self.num_heads, self.head_dim)
        output = output * gate.sigmoid().unsqueeze(-1)
        output, _ = self.o_proj(output.flatten(1))
        return output

    @eager_on_graph
    def _eager_attention(
        self,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        self._attention(
            q=q,
            k=k,
            v=v,
            hidden_states=hidden_states,
            positions=positions,
            output=output,
            forward_batch=get_forward_batch(),
        )

    def _attention(
        self,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> None:
        backend = get_attn_backend()
        num_tokens = forward_batch.global_num_token_non_padded_cpu
        kwargs = {}
        if self.is_dsa:
            metadata = backend.get_indexer_metadata(self.attn.layer_id, forward_batch)
            if metadata is None:
                output.zero_()
                return
            num_tokens = metadata.compression.num_input_tokens
            kwargs["index_selection"] = self.indexer(
                hidden_states[:num_tokens], positions[:num_tokens], metadata
            )
            live_q = q[:num_tokens]
            kwargs["out"] = output[:num_tokens].view_as(live_q)
        else:
            live_q = q[:num_tokens]
        batch_view = copy.copy(forward_batch)
        batch_view.out_cache_loc = forward_batch.out_cache_loc[:num_tokens]
        result = backend.forward(
            live_q,
            k[:num_tokens],
            v[:num_tokens],
            self.attn,
            batch_view,
            save_kv_cache=True,
            **kwargs,
        )
        if not self.is_dsa:
            output[:num_tokens].copy_(result.reshape(num_tokens, -1))
        output[num_tokens:].zero_()


def final_norm_with_pre_norm(
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
    norm: Step5RMSNorm,
    *,
    keep_pre_norm: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    mode = forward_batch.capture_hidden_mode
    if not keep_pre_norm or mode is None or not mode.need_capture():
        return (
            residual_batch.final_norm(
                hidden_states, forward_batch, norm, backend=KernelBackend.TORCH
            ),
            None,
        )
    captured = []
    hidden_states = residual_batch.final_norm(
        hidden_states,
        forward_batch,
        norm,
        capture=lambda residual: captured.append(residual.clone()),
        backend=KernelBackend.TORCH,
    )
    return hidden_states, captured[0]


def _step5_stage_facts(config: Step5Config, layer_id: int):
    # Both local MXFP4 and ignored BF16 experts consume all rows. The BF16
    # StandardDispatcher also drops nonlocal routes, so the FFN boundary sums
    # either partial together with the TP-sharded shared expert exactly once.
    sparse_layers = () if _local_mega_moe() else config.moe_layer_list
    return (
        declare_attn(),
        declare_ffn(
            sparse=layer_id in sparse_layers,
            next_layer_sparse=layer_id + 1 in sparse_layers,
        ),
    )


class Step5DecoderLayer(nn.Module):
    def __init__(
        self,
        *,
        config: Step5Config,
        layer_id: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
        attn_layer_id: int | None = None,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.self_attn = Step5Attention(
            config=config,
            layer_id=layer_id,
            attn_layer_id=layer_id if attn_layer_id is None else attn_layer_id,
            prefix=add_prefix("self_attn", prefix),
        )
        self.use_moe = layer_id in config.moe_layer_list
        limit_shared = config.swiglu_limits_shared[layer_id]
        if self.use_moe:
            self.moe = Step5MoE(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=add_prefix("moe", prefix),
            )
            self.share_expert = Step5MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.share_expert_dim,
                swiglu_limit=limit_shared,
                prefix=add_prefix("share_expert", prefix),
            )
        else:
            self.mlp = Step5MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                swiglu_limit=limit_shared,
                prefix=add_prefix("mlp", prefix),
            )
        self.input_layernorm = Step5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, weight_dtype=torch.bfloat16
        )
        self.post_attention_layernorm = Step5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, weight_dtype=torch.bfloat16
        )
        attn, ffn = _step5_stage_facts(config, layer_id)
        self.attn_boundary, self.ffn_boundary = append_stages(
            (attn, self.input_layernorm),
            (ffn, self.post_attention_layernorm),
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        hidden_states = self.attn_boundary.prepare(hidden_states, forward_batch)
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
        )
        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
        if self.use_moe:
            shared_output = self.share_expert(hidden_states)
            hidden_states = self.moe(hidden_states) + shared_output
        else:
            hidden_states = self.mlp(hidden_states)
        return self.ffn_boundary.finish(hidden_states, forward_batch)


class Step5Model(nn.Module):
    def __init__(
        self,
        config: Step5Config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            params_dtype=torch.bfloat16,
            quant_config=None,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            lambda idx, prefix: Step5DecoderLayer(
                config=config,
                layer_id=idx,
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=add_prefix("layers", prefix),
            stage_facts=partial(_step5_stage_facts, config),
        )
        self.norm = Step5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, weight_dtype=torch.float32
        )
        self.feeds_mtp_draft = get_spec().speculative_algorithm is not None

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden_states = (
            self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        residual_batch.start(forward_batch)
        for layer in self.layers[self.start_layer : self.end_layer]:
            hidden_states = layer(positions, hidden_states, forward_batch)
        return final_norm_with_pre_norm(
            hidden_states,
            forward_batch,
            self.norm,
            keep_pre_norm=self.feeds_mtp_draft,
        )


_STACKED_PARAMS_MAPPING = (
    ("qkv_proj", "q_proj", "q"),
    ("qkv_proj", "k_proj", "k"),
    ("qkv_proj", "v_proj", "v"),
    ("gate_up_proj", "gate_proj", 0),
    ("gate_up_proj", "up_proj", 1),
)
_EXPERT_PARAMS_MAPPING = (
    ("w13_weight", "gate_proj.weight", "w1"),
    ("w13_weight", "up_proj.weight", "w3"),
    ("w2_weight", "down_proj.weight", "w2"),
    ("w13_weight_scale_inv", "gate_proj.weight_scale_inv", "w1"),
    ("w13_weight_scale_inv", "up_proj.weight_scale_inv", "w3"),
    ("w2_weight_scale_inv", "down_proj.weight_scale_inv", "w2"),
)


def _expert_params_mapping():
    if local := _local_mega_moe():
        return _EXPERT_PARAMS_MAPPING + local.MXFP4_SCALES
    return _EXPERT_PARAMS_MAPPING


def _required_shards(name: str) -> frozenset:
    for mapping, matches in (
        (_expert_params_mapping(), lambda param: name.endswith(f".experts.{param}")),
        (_STACKED_PARAMS_MAPPING, lambda param: f".{param}." in name),
    ):
        shards = frozenset(shard for param, _, shard in mapping if matches(param))
        if shards:
            return shards
    return frozenset({None})


class Step5ForCausalLM(nn.Module):
    @classmethod
    def get_model_config_for_expert_location(
        cls, config: Step5Config
    ) -> ModelConfigForExpertLocation:
        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.moe_num_experts,
        )

    def __init__(
        self,
        config: Step5Config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.model = Step5Model(
            config, quant_config=quant_config, prefix=add_prefix("model", prefix)
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            params_dtype=torch.bfloat16,
            quant_config=None,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(config)
        self._checkpoint_loaded = False

    @property
    def start_layer(self) -> int:
        return self.model.start_layer

    @property
    def end_layer(self) -> int:
        return self.model.end_layer

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.model.get_input_embeddings()

    def get_embed_and_head(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.embed_tokens.weight, self.lm_head.weight

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
    ):
        hidden_states, hidden_states_before_norm = self.model(
            input_ids, positions, forward_batch, input_embeds
        )
        return self.logits_processor(
            input_ids,
            hidden_states,
            self.lm_head,
            forward_batch,
            hidden_states_before_norm=hidden_states_before_norm,
        )

    def _target_name(self, name: str) -> tuple[str, str | int | None]:
        if ".self_attn.sparse_indexer_" in name:
            return name.replace(".self_attn.", ".self_attn.indexer."), None
        if ".moe." not in name:
            for param, source, shard in _STACKED_PARAMS_MAPPING:
                if f".{source}." in name:
                    return name.replace(f".{source}.", f".{param}."), shard
        return name, None

    def _load_experts(
        self, params_dict: dict[str, nn.Parameter], name: str, weight: torch.Tensor
    ) -> tuple[str, str] | None:
        head, marker, tail = name.rpartition(".moe.")
        if not marker:
            return None
        for param_name, source, shard in _expert_params_mapping():
            if tail != source:
                continue
            target = f"{head}.moe.experts.{param_name}"
            param = params_dict[target]
            for expert_id in range(self.config.moe_num_experts):
                param.weight_loader(
                    param,
                    weight[expert_id],
                    target,
                    shard_id=shard,
                    expert_id=expert_id,
                )
            return target, shard
        return None

    def _is_skipped(self, name: str) -> bool:
        if name.startswith(("vision_model.", "vit_large_projector.")):
            return True
        if name.endswith(".self_attn.ssmax_s"):
            return True
        if not name.startswith("model.layers."):
            return False
        return int(name.split(".")[2]) >= self.config.num_hidden_layers

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_shards: dict[str, set] = {}
        for name, weight in weights:
            if self._is_skipped(name):
                continue
            expert_shard = self._load_experts(params_dict, name, weight)
            if expert_shard is not None:
                target, shard = expert_shard
                loaded_shards.setdefault(target, set()).add(shard)
                continue
            target, shard = self._target_name(name)
            if target not in params_dict:
                raise ValueError(f"Unknown Step5 weight: {name}")
            param = params_dict[target]
            if shard is None:
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, weight)
                loaded_shards.setdefault(target, set()).update(_required_shards(target))
            else:
                param.weight_loader(param, weight, shard)
                loaded_shards.setdefault(target, set()).add(shard)
        if not self._checkpoint_loaded:
            missing = []
            for name in params_dict:
                absent = _required_shards(name) - loaded_shards.get(name, set())
                if absent:
                    missing.append(f"{name} {sorted(map(str, absent))}")
            if missing:
                raise ValueError(f"Step5 weights not loaded: {sorted(missing)[:16]}")
        self.post_load_weights()
        return set(loaded_shards)

    def post_load_weights(self) -> None:
        self._checkpoint_loaded = True


class Step5ForConditionalGeneration(nn.Module):
    vision_weight_prefixes = ("vision_model.", "vit_large_projector.")

    @classmethod
    def get_model_config_for_expert_location(
        cls, config: Step5VLConfig
    ) -> ModelConfigForExpertLocation:
        return Step5ForCausalLM.get_model_config_for_expert_location(config.text_config)

    def __init__(
        self,
        config: Step5VLConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.language_model = Step5ForCausalLM(
            config.text_config, quant_config=quant_config, prefix=prefix
        )
        self.vision_model = None
        self.vit_large_projector = None
        if not should_skip_vision_tower(config):
            self.vision_model, self.vit_large_projector = build_step_vision_modules(
                config, prefix=prefix
            )

    @property
    def start_layer(self) -> int:
        return self.language_model.start_layer

    @property
    def end_layer(self) -> int:
        return self.language_model.end_layer

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.language_model.get_input_embeddings()

    def get_embed_and_head(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.language_model.get_embed_and_head()

    def get_image_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        vision_model = require_vision_tower(self.vision_model, type(self).__name__)

        def encode(pixels: torch.Tensor) -> torch.Tensor:
            features, _ = self.vit_large_projector(vision_model(pixels))
            return features

        return embed_step3_image_items(
            items,
            dtype=vision_model.dtype,
            device=self.vit_large_projector.weight.device,
            encode=encode,
        )

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
    ):
        if self.vision_model is not None and forward_batch.contains_mm_inputs():
            mm_embeds = prepare_mm_inputs(
                input_ids,
                forward_batch,
                self.language_model,
                {"positions": positions},
                None,
                {Modality.IMAGE: self.get_image_feature},
            )
            if mm_embeds is not None:
                if (
                    forward_batch.replace_embeds is not None
                    and forward_batch.replace_positions is not None
                ):
                    mm_embeds[forward_batch.replace_positions] = (
                        forward_batch.replace_embeds.to(mm_embeds.dtype)
                    )
                    if (
                        forward_batch.mm_input_embeds is not None
                        and forward_batch.mm_input_embeds is not mm_embeds
                    ):
                        forward_batch.mm_input_embeds[
                            forward_batch.replace_positions
                        ] = forward_batch.replace_embeds.to(
                            forward_batch.mm_input_embeds.dtype
                        )
                input_embeds = mm_embeds
        return self.language_model(input_ids, positions, forward_batch, input_embeds)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        vision_params = (
            {
                name: param
                for name, param in self.named_parameters()
                if not name.startswith("language_model.")
            }
            if self.vision_model is not None
            else {}
        )
        loaded = set()
        cold_load = not self.language_model._checkpoint_loaded

        def iter_language_weights():
            for name, weight in weights:
                if not name.removeprefix("model.").startswith(
                    self.vision_weight_prefixes
                ):
                    yield name, weight
                    continue
                if self.vision_model is None:
                    continue
                target = step3p7_vision_weight_name(name)
                if target not in vision_params:
                    raise ValueError(f"Unknown Step5 vision weight: {name}")
                param = vision_params[target]
                getattr(param, "weight_loader", default_weight_loader)(param, weight)
                loaded.add(target)

        loaded_language = self.language_model.load_weights(iter_language_weights())
        if self.vision_model is not None and cold_load:
            missing = sorted(set(vision_params) - loaded)
            if missing:
                raise ValueError(f"Step5 vision weights not loaded: {missing[:16]}")
        return loaded | {f"language_model.{name}" for name in loaded_language}

    def post_load_weights(self) -> None:
        self.language_model.post_load_weights()


EntryClass = [Step5ForCausalLM, Step5ForConditionalGeneration]
