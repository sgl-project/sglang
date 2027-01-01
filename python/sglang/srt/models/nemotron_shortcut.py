# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Nemotron Shortcut: the GDP / SDSA hybrid text stack and the Pixtral vision tower.

Tensor parallel shards GDP and attention by head and the experts by intermediate
size, or by expert under --ep-size; the SDSA indexer, the MoE router and latent
projections are replicated. Under attention DP, GDP, attention and the dense MLPs
shard over the attention-TP group, and the MoE gathers every DP rank's tokens.
"""

from __future__ import annotations

import functools
import logging
from array import array
from collections.abc import Iterable
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm as RMSNormGated
from sglang.kernels.ops.communication import fused_all_reduce
from sglang.kernels.ops.elementwise.wide_residual import wide_residual_norm
from sglang.kernels.ops.gemm.tiny_gemm import (
    can_use_tiny_gemm,
    tiny_gemm_bf16,
    tiny_router_gemm_max_tokens,
)
from sglang.kernels.ops.moe.shortcut import fused_clamped_relu2, fused_sigmoid_bias_topk
from sglang.srt.configs.mistral_large_5 import (
    is_mistral_large_5_text_config,
)
from sglang.srt.configs.nemotron_shortcut import (
    GDP_LAYER_TYPES,
    MOE_LAYER_TYPES,
    gdp_conv_dim,
    gdp_key_dim,
    gdp_value_dim,
    resolve_sdsa_indexer_dtype,
)
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.layers.dp_attention import (
    dp_gather_replicate,
    dp_scatter,
    get_global_dp_buffer,
    get_local_dp_buffer,
    is_dp_attention_enabled,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (
    override_cutedsl_clc,
    override_cutedsl_sm_count,
)
from sglang.srt.layers.moe.topk import TopK
from sglang.srt.layers.moe.utils import (
    RoutingMethodType,
    get_moe_a2a_backend,
    get_moe_runner_backend,
)
from sglang.srt.layers.quantization import QuantizationConfig
from sglang.srt.layers.quantization.mistral5_mx import Mistral5MxConfig
from sglang.srt.layers.quantization.mxfp8_input import batch_invariant_or_deterministic
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import (
    general_mm_embed_routine,
    pad_mm_tokens,
    require_vision_tower,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.mistral_large_5_indexer import MistralLarge5Indexer
from sglang.srt.models.nemotron_shortcut_overlap import (
    ShortcutMoEOverlapController,
    resolve_w4a8_overlap_policy,
)
from sglang.srt.models.nemotron_shortcut_vision import (
    NemotronShortcutMultiModalProjector,
    nemotron_shortcut_image_features,
)
from sglang.srt.models.pixtral import PixtralHFVisionModel
from sglang.srt.runtime_context import (
    get_model,
    get_parallel,
    get_stream,
    should_skip_vision_tower,
)

logger = logging.getLogger(__name__)


def clamped_relu2(x: torch.Tensor, clamp_value: float) -> torch.Tensor:
    """Soft-clamped squared ReLU, relu(c * tanh(x / c))^2, with the soft clamp
    taken in FP32 as in the reference."""
    x = (clamp_value * torch.tanh(x.float() / clamp_value)).to(x.dtype)
    return torch.square(F.relu(x))


# ---------------------------------------------------------------------------
# Wide (multi-stream) residual
# ---------------------------------------------------------------------------


def _split_streams(streams: torch.Tensor, num_streams: int) -> torch.Tensor:
    # Explicit width: an idle attention-DP rank passes zero rows.
    return streams.view(streams.shape[0], num_streams, streams.shape[1] // num_streams)


def _read_streams(streams, logits, out_dtype):
    factors = torch.sigmoid(logits).to(streams.dtype)
    return torch.matmul(factors, _split_streams(streams, logits.numel())).to(out_dtype)


class NemotronShortcutWideResidualRead(nn.Module):
    """sum_k sigmoid(logit_k) * stream_k; the shortcut-MoE routed read and
    the final readout."""

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.num_streams = config.wide_residual_num_streams
        self.logit = nn.Parameter(torch.empty(self.num_streams, dtype=torch.float32))
        self.register_buffer("read_weight", None, persistent=False)
        # Branches run in the model dtype also when the streams are FP32.
        self.out_dtype = torch.get_default_dtype()

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        return _read_streams(streams, self.logit, self.out_dtype)


class NemotronShortcutWideResidualConnection(nn.Module):
    """Branch read with its own coefficients; write Y_k = gamma_k X_k + 2 sigmoid(w_k) U."""

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.num_streams = config.wide_residual_num_streams
        self.max_forget = config.wide_residual_retention_max_forget
        shape = (self.num_streams,)
        self.read_logit = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        self.write_logit = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        self.retention_logit = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        self.register_buffer("read_weight", None, persistent=False)
        self.register_buffer("write_scale", None, persistent=False)
        self.register_buffer("retention", None, persistent=False)
        self.out_dtype = torch.get_default_dtype()

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        return _read_streams(streams, self.read_logit, self.out_dtype)

    def write(self, streams: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        split = _split_streams(streams, self.num_streams)
        write = (2.0 * torch.sigmoid(self.write_logit)).to(streams.dtype)
        retention = 1.0 - self.max_forget * torch.sigmoid(-self.retention_logit)
        split = split * retention.to(streams.dtype).view(1, -1, 1)
        out = torch.addcmul(
            split, update.to(streams.dtype).unsqueeze(1), write.view(1, -1, 1)
        )
        return out.view(streams.shape)


# ---------------------------------------------------------------------------
# Branches
# ---------------------------------------------------------------------------


class NemotronShortcutMLP(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        intermediate_size: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        parallel_group: Optional[str] = None,
    ):
        super().__init__()
        self.fuse_activation = is_mistral_large_5_text_config(config)
        self.clamp_value = config.activation_clamp_value
        self.up_proj = ColumnParallelLinear(
            input_size=config.hidden_size,
            output_size=intermediate_size,
            bias=False,
            quant_config=quant_config,
            parallel_group=parallel_group,
            prefix=add_prefix("up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            parallel_group=parallel_group,
            use_dp_attention_reduce=(
                parallel_group == "attn_tp" and is_dp_attention_enabled()
            ),
            prefix=add_prefix("down_proj", prefix),
        )

    def forward(
        self, x: torch.Tensor, *, skip_all_reduce: bool = False
    ) -> torch.Tensor:
        x, _ = self.up_proj(x)
        activation = (
            fused_clamped_relu2
            if self.fuse_activation and x.is_cuda and x.is_contiguous()
            else clamped_relu2
        )
        x, _ = self.down_proj(
            activation(x, self.clamp_value), skip_all_reduce=skip_all_reduce
        )
        return x


class _Conv1dWeight(nn.Module):
    """Holds the depthwise conv weight under the checkpoint's `conv1d.weight` name."""

    def __init__(self, conv_dim: int, kernel: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(conv_dim, 1, kernel))


class NemotronShortcutGDPMixer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        n = config.gdp_num_householder
        tp_size = get_parallel().attn_tp_size
        # This rank's heads; every per-head block of in_proj and conv1d is
        # sharded on its own (gdp_in_proj_blocks).
        self.num_heads = config.gdp_num_heads // tp_size
        self.value_dim = gdp_value_dim(config) // tp_size
        self.conv_dim = gdp_conv_dim(config) // tp_size
        self.g_clamp_value = config.gdp_g_clamp_value
        self.fused_gdp = (
            is_mistral_large_5_text_config(config) and config.gdp_conv_kernel == 4
        )
        # in_proj rows: [z, V_0..V_{n-1}, K_0..K_{n-1}, Q, b_0..b_{n-1}, a].
        self.split_sizes = [
            self.value_dim,
            self.conv_dim,
            n * self.num_heads,
            self.num_heads,
        ]
        self.in_proj = ColumnParallelLinear(
            input_size=config.hidden_size,
            output_size=sum(rows for rows, _ in gdp_in_proj_blocks(config)),
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            prefix=add_prefix("in_proj", prefix),
        )
        self.conv1d = _Conv1dWeight(self.conv_dim, config.gdp_conv_kernel)
        # FP32 so FlashInfer's decode kernel reads them in place.
        self.A_log = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32))
        self.norm = RMSNormGated(
            self.value_dim,
            eps=config.gdp_norm_eps,
            group_size=config.gdp_head_dim,
            norm_before_gate=False,
            activation="swish",
        )
        self.out_proj = RowParallelLinear(
            input_size=gdp_value_dim(config),
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            use_dp_attention_reduce=is_dp_attention_enabled(),
            prefix=add_prefix("out_proj", prefix),
        )
        self.attn = RadixLinearAttention(
            layer_id=layer_id,
            num_q_heads=self.num_heads,
            num_k_heads=self.num_heads,
            num_v_heads=self.num_heads,
            head_q_dim=config.gdp_key_head_dim,
            head_k_dim=config.gdp_key_head_dim,
            head_v_dim=config.gdp_head_dim,
            conv_weights=self.conv1d.weight.view(self.conv_dim, -1),
            bias=None,
            activation="silu",
            A_log=self.A_log,
            dt_bias=self.dt_bias,
        )
        self.attn.register_buffer("decay_upper", None, persistent=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        skip_all_reduce: bool = False,
    ) -> torch.Tensor:
        projected, _ = self.in_proj(hidden_states)
        z, mixed_vkq, b, a = projected.split(self.split_sizes, dim=-1)
        if not self.fused_gdp:
            mixed_vkq = mixed_vkq.contiguous()
            z = z.contiguous()
            if self.g_clamp_value is not None:
                a = torch.minimum(a.float(), self.decay_upper()).to(a.dtype)
        core = self.attn(forward_batch, mixed_qkv=mixed_vkq, a=a, b=b)
        core = core.reshape(-1, self.value_dim)
        core = self.norm(core, z)
        out, _ = self.out_proj(core, skip_all_reduce=skip_all_reduce)
        return out

    def decay_upper(self) -> torch.Tensor:
        """g.clamp_min(-c) applied through a: the kernels form
        g = -exp(A_log) * softplus(a + dt_bias), so g >= -c is exactly
        a <= log(expm1(c * exp(-A_log))) - dt_bias."""
        bound = torch.expm1(self.g_clamp_value * torch.exp(-self.A_log))
        upper = torch.log(bound.clamp_min(torch.finfo(torch.float32).tiny))
        return upper - self.dt_bias


def gdp_in_proj_blocks(config: PretrainedConfig) -> list[tuple[int, int]]:
    """in_proj's full-size row blocks as (rows, num_householder): each
    householder slot of a block is head-major and sharded on its own."""
    n = config.gdp_num_householder
    heads = config.gdp_num_heads
    return [
        (gdp_value_dim(config), 1),
        (n * gdp_value_dim(config), n),
        (n * gdp_key_dim(config), n),
        (gdp_key_dim(config), 1),
        (n * heads, n),
        (heads, 1),
    ]


def shard_gdp_rows(
    loaded_weight: torch.Tensor, blocks: list[tuple[int, int]], rank: int, size: int
) -> torch.Tensor:
    """This rank's heads from every householder slot of every block."""
    shards = []
    offset = 0
    for rows, householder in blocks:
        per_slot = rows // householder
        shard = per_slot // size
        for slot in range(householder):
            start = offset + slot * per_slot + rank * shard
            shards.append(loaded_weight[start : start + shard])
        offset += rows
    return torch.cat(shards, dim=0)


class NemotronShortcutAttention(nn.Module):
    """NoPE attention: position information only enters the model through the
    GDP mixers."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        use_indexer: bool = True,
    ):
        super().__init__()
        tp_size = get_parallel().attn_tp_size
        self.head_dim = config.head_dim
        # This rank's query heads; the one KV head is replicated.
        self.num_heads = config.num_attention_heads // tp_size
        self.num_kv_heads = max(1, config.num_key_value_heads // tp_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            input_size=config.num_attention_heads * self.head_dim,
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            use_dp_attention_reduce=is_dp_attention_enabled(),
            prefix=add_prefix("o_proj", prefix),
        )
        indexer_cls = (
            MistralLarge5Indexer
            if is_mistral_large_5_text_config(config)
            else NemotronShortcutIndexer
        )
        self.indexer = (
            indexer_cls(
                config, quant_config=quant_config, prefix=add_prefix("indexer", prefix)
            )
            if use_indexer
            else None
        )
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            prefix=add_prefix("attn", prefix),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        skip_all_reduce: bool = False,
        output_rows: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if self.indexer is None:
            out = self.attn(q, k, v, forward_batch)
        else:
            out = self.attn(q, k, v, forward_batch, **self.indexer(hidden_states))
        if output_rows is not None:
            out = out[output_rows]
        out, _ = self.o_proj(out, skip_all_reduce=skip_all_reduce)
        return out


class NemotronShortcutIndexer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.q_proj = ReplicatedLinear(
            config.hidden_size,
            config.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("q_proj", prefix),
        )
        self.k_proj = ReplicatedLinear(
            config.hidden_size,
            config.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("k_proj", prefix),
        )
        resolve_sdsa_indexer_dtype(
            config,
            k_proj_quantized=not isinstance(
                self.k_proj.quant_method, UnquantizedLinearMethod
            ),
        )

    def forward(self, hidden_states: torch.Tensor) -> dict[str, torch.Tensor]:
        index_q, _ = self.q_proj(hidden_states)
        index_k, _ = self.k_proj(hidden_states)
        return {"sdsa_index_q": index_q, "sdsa_index_k": index_k}


def route_logit_space(
    *,
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select topk(logits + bias), weight by the unbiased sigmoid scores
    (routed_scaling_factor is applied by the caller)."""
    logits = gating_output.float()
    topk_ids = torch.topk(logits + bias, k=topk, dim=-1, sorted=False)[1]
    topk_weights = logits.gather(1, topk_ids).sigmoid()
    if renormalize:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    return topk_weights, topk_ids.to(torch.int32)


def route_score_space(
    *,
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select topk(sigmoid(logits) + bias), weight by the unbiased sigmoid
    scores (routed_scaling_factor is applied by the caller)."""
    scores = gating_output.float().sigmoid()
    topk_ids = torch.topk(scores + bias, k=topk, dim=-1, sorted=False)[1]
    topk_weights = scores.gather(1, topk_ids)
    if renormalize:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    return topk_weights, topk_ids.to(torch.int32)


_ROUTE_BY_BIAS_SPACE = {"logit": route_logit_space, "score": route_score_space}


def route_mistral5(
    *, hidden_states, gating_output, topk, renormalize, bias, bias_space, routed_scale
):
    # Selection includes the correction bias, but weights always use the unbiased sigmoid.
    if gating_output.is_cuda:
        return fused_sigmoid_bias_topk(
            gating_output, bias, topk, renormalize, bias_space == "logit", routed_scale
        )
    weights, ids = _ROUTE_BY_BIAS_SPACE[bias_space](
        hidden_states=hidden_states,
        gating_output=gating_output,
        topk=topk,
        renormalize=renormalize,
        bias=bias,
    )
    return weights * routed_scale, ids


def _check_clamped_relu2_backend(quant_config: Optional[QuantizationConfig]) -> None:
    backend = get_moe_runner_backend()
    if backend.is_flashinfer_cutedsl() or backend.is_triton():
        return
    if isinstance(quant_config, Mistral5MxConfig) and quant_config.use_marlin():
        return
    raise ValueError(
        "Nemotron Shortcut experts use a soft-clamped squared ReLU. Set "
        "--moe-runner-backend to flashinfer_cutedsl for quantized experts, triton for BF16 "
        "or marlin for Mistral 5 MXFP4 experts on SM12x."
    )


class NemotronShortcutMoE(nn.Module):
    """Latent MoE: route at model width, run the experts in the latent space,
    RMSNorm the latent sum, project back; the shared expert reads its own input."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.routed_scaling_factor = config.routed_scaling_factor
        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.n_routed_experts,
            bias=False,
            quant_config=None,
            prefix=add_prefix("gate", prefix),
        )
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(config.n_routed_experts, dtype=torch.float32)
        )
        _check_clamped_relu2_backend(quant_config)
        self.experts = get_moe_impl_class(quant_config)(
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.moe_latent_size,
            intermediate_size=config.moe_intermediate_size,
            reduce_results=False,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
            activation="relu2",
            gemm1_clamp_limit=config.activation_clamp_value,
            layer_id=layer_id,
            is_gated=False,
            routing_method_type=RoutingMethodType.DeepSeekV3,
            routed_scaling_factor=self.routed_scaling_factor,
        )
        route = _ROUTE_BY_BIAS_SPACE[config.moe_router_bias_space]
        scale_in_topk = self.experts.should_fuse_routed_scaling_factor_in_topk
        self.tiny_gate_max_tokens = 0
        if is_mistral_large_5_text_config(config):
            route = functools.partial(
                route_mistral5,
                bias_space=config.moe_router_bias_space,
                routed_scale=self.routed_scaling_factor if scale_in_topk else 1.0,
            )
            # The custom router has already applied the factor when required.
            scale_in_topk = False
            if (
                tiny_router_gemm_max_tokens(
                    num_experts=config.n_routed_experts,
                    hidden_size=config.hidden_size,
                    weight_dtype=self.gate.weight.dtype,
                )
                > 0
                and torch.cuda.get_device_capability()[0] == 10
            ):
                self.tiny_gate_max_tokens = 128 if config.hidden_size <= 4096 else 64
        self.topk = TopK(
            top_k=config.num_experts_per_tok,
            layer_id=layer_id,
            renormalize=config.num_experts_per_tok > 1,
            scoring_func="sigmoid",
            custom_routing_function=functools.partial(
                route,
                bias=self.gate.e_score_correction_bias,
            ),
            routed_scaling_factor=self.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=scale_in_topk,
        )
        self.topk.bind_runner_backend(
            self.experts.runner_backend,
            routing_method_type=self.experts.routing_method_type,
        )
        self.fc1_latent_proj = ReplicatedLinear(
            config.hidden_size,
            config.moe_latent_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("fc1_latent_proj", prefix),
        )
        self.tiny_fc1 = (
            self.tiny_gate_max_tokens > 0
            and config.moe_latent_size <= 768
            and can_use_tiny_gemm(config.moe_latent_size, config.hidden_size)
        )
        self.fc2_norm = RMSNorm(config.moe_latent_size, eps=config.rms_norm_eps)
        self.fc2_latent_proj = ReplicatedLinear(
            config.moe_latent_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("fc2_latent_proj", prefix),
        )
        self.shared_experts = NemotronShortcutMLP(
            config,
            intermediate_size=config.moe_shared_expert_intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("shared_experts", prefix),
        )
        # Each rank's experts give a partial latent sum, reduced before fc2_norm.
        self.reduce_routed = get_parallel().tp_size > 1
        # The experts and shared expert span the whole TP group, so under
        # attention DP every DP rank's tokens are gathered around them.
        self.gather_tokens = get_parallel().attn_dp_size > 1

    def forward(
        self,
        routed_input: torch.Tensor,
        shared_input: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if not self.gather_tokens:
            return self._forward(routed_input, shared_input)
        same_input = shared_input is routed_input
        routed_input = _gather_dp_tokens(routed_input, forward_batch)
        shared_input = (
            routed_input
            if same_input
            else _gather_dp_tokens(shared_input, forward_batch)
        )
        out = self._forward(routed_input, shared_input)
        local = get_local_dp_buffer(get_parallel().tp_group)
        dp_scatter(local_tokens=local, global_tokens=out, forward_batch=forward_batch)
        return local

    def _forward(
        self, routed_input: torch.Tensor, shared_input: torch.Tensor
    ) -> torch.Tensor:
        local = self.routed_local(routed_input)
        return self.finish_routed(local) + self.shared_experts(shared_input)

    def routed_local(self, routed_input: torch.Tensor) -> torch.Tensor:
        if (
            0 < routed_input.shape[0] <= self.tiny_gate_max_tokens
            and routed_input.is_cuda
            and routed_input.dtype == torch.bfloat16
            and not batch_invariant_or_deterministic()
        ):
            router_logits = tiny_gemm_bf16(
                routed_input, self.gate.weight, out_dtype=torch.float32
            )
        else:
            router_logits = torch.mm(
                routed_input, self.gate.weight.t(), out_dtype=torch.float32
            )
        topk_output = self.topk(routed_input, router_logits)
        if (
            self.tiny_fc1
            and 16 < routed_input.shape[0] <= 64
            and routed_input.is_cuda
            and routed_input.dtype
            == self.fc1_latent_proj.weight.dtype
            == torch.bfloat16
            and not batch_invariant_or_deterministic()
        ):
            latent = tiny_gemm_bf16(
                routed_input.contiguous(), self.fc1_latent_proj.weight
            )
        else:
            latent, _ = self.fc1_latent_proj(routed_input)
        return self.experts(latent, topk_output)

    def finish_routed(self, routed: torch.Tensor) -> torch.Tensor:
        if self.reduce_routed:
            routed = tensor_model_parallel_all_reduce(routed)
        out, _ = self.fc2_latent_proj(self.fc2_norm(routed))
        return out


def _gather_dp_tokens(
    local_tokens: torch.Tensor, forward_batch: ForwardBatch
) -> torch.Tensor:
    global_tokens = get_global_dp_buffer(get_parallel().tp_group)
    dp_gather_replicate(
        global_tokens=global_tokens,
        local_tokens=local_tokens,
        forward_batch=forward_batch,
    )
    return global_tokens


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


def _build_mixer(config, layer_type, layer_id, quant_config, prefix) -> nn.Module:
    if layer_type in GDP_LAYER_TYPES:
        return NemotronShortcutGDPMixer(
            config, layer_id, quant_config, prefix=add_prefix("mixer", prefix)
        )
    return NemotronShortcutAttention(
        config, layer_id, quant_config, prefix=add_prefix("self_attn", prefix)
    )


class NemotronShortcutSingleBranchLayer(nn.Module):
    """linear_attention and mlp blocks: read, norm, branch, write."""

    def __init__(self, config, layer_type, layer_id, quant_config, prefix):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.residual_connection = NemotronShortcutWideResidualConnection(config)
        self.is_mlp = layer_type == "mlp"
        if self.is_mlp:
            # Local tokens: no DP gather, so the MLP shards over attention TP.
            self.mlp = NemotronShortcutMLP(
                config,
                intermediate_size=config.intermediate_size,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
                parallel_group="attn_tp",
            )
        else:
            self.mixer = NemotronShortcutGDPMixer(
                config, layer_id, quant_config, prefix=add_prefix("mixer", prefix)
            )

    def forward(
        self, streams: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_idle():
            return streams
        branch_input = self.input_layernorm(self.residual_connection.read(streams))
        if self.is_mlp:
            update = self.mlp(branch_input)
        else:
            update = self.mixer(branch_input, forward_batch)
        return self.residual_connection.write(streams, update)


_MISTRAL5_AR_MAX_TOKENS = 1280


def _wide_ar_cluster_size(hidden_size: int) -> int:
    """Whole-warp CTA cluster size for fused push all-reduce + wide residual."""
    if hidden_size <= 0 or hidden_size % 8 != 0:
        return 0
    row_vecs = hidden_size // 8
    for c in (4, 2, 1):
        if row_vecs % c == 0:
            threads = row_vecs // c
            if threads % 32 == 0 and threads <= 1024:
                return c
    return 0


def _wide_ar_two_shot(world_size: int, hidden_size: int, num_tokens: int) -> bool:
    """Empirical 1-shot multicast vs 2-shot push crossover on Blackwell NVLink."""
    if world_size >= 8:
        return num_tokens >= 17
    if world_size == 4:
        return num_tokens >= (44 if hidden_size >= 4096 else 64)
    return num_tokens >= 64


def _request_mistral5_ar_workspace(hidden_size: int):
    """Lease TP symmetric push slots for fused AR + wide-residual boundaries."""
    if not torch.cuda.is_available() or _wide_ar_cluster_size(hidden_size) == 0:
        return None
    parallel = get_parallel()
    if parallel.tp_size not in (2, 4, 8) or parallel.attn_dp_size != 1:
        return None
    if torch.cuda.get_device_capability()[0] < 9:
        return None
    from sglang.srt.distributed.device_communicators.symm_workspace import (
        WorkspaceRequest,
        request_group_workspace,
    )

    return request_group_workspace(
        parallel.tp_group,
        WorkspaceRequest(
            owner="mistral5_wide_residual_ar",
            push_slot_bytes=_MISTRAL5_AR_MAX_TOKENS * hidden_size * 2,
        ),
    )


class ShortcutMoELayer(nn.Module):
    """Mixer + latent MoE. The routed branch reads the block input (before the
    mixer); the shared branch reads the post-mixer streams."""

    def __init__(self, config, layer_type, layer_id, quant_config, prefix):
        super().__init__()
        self.shortcut_read = NemotronShortcutWideResidualRead(config)
        self.shortcut_input_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer_residual_connection = NemotronShortcutWideResidualConnection(config)
        self.pre_moe_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.moe = NemotronShortcutMoE(
            config, layer_id, quant_config, prefix=add_prefix("moe", prefix)
        )
        self.moe_residual_connection = NemotronShortcutWideResidualConnection(config)
        self.uses_gdp = layer_type == "shortcut_moe_gdp"
        # Checkpoint names: `mixer` for GDP, `self_attn` for attention.
        mixer = _build_mixer(config, layer_type, layer_id, quant_config, prefix)
        if self.uses_gdp:
            self.mixer = mixer
        else:
            self.self_attn = mixer

    def forward(
        self, streams: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        routed_input = self.shortcut_input_layernorm(self.shortcut_read(streams))
        mixer_input = self.input_layernorm(self.mixer_residual_connection.read(streams))
        mixer = self.mixer if self.uses_gdp else self.self_attn
        # An idle attention-DP rank has no tokens, but joins the MoE gather.
        if not forward_batch.forward_mode.is_idle():
            streams = self.mixer_residual_connection.write(
                streams, mixer(mixer_input, forward_batch)
            )
        shared_input = self.pre_moe_layernorm(
            self.moe_residual_connection.read(streams)
        )
        update = self.moe(routed_input, shared_input, forward_batch)
        return self.moe_residual_connection.write(streams, update)

    def forward_wide(self, streams, first, routed, forward_batch, comm, overlap):
        fork_stream, clc_override, sm_count, run_epilogue_on_side = (
            overlap.resolve_step(
                num_tokens=routed.shape[0],
                has_tp_reduce=self.moe.reduce_routed,
                has_push_comm=comm is not None,
            )
        )
        # A breakable graph can end a segment inside the mixer. Fork after
        # that boundary so the reduction and both expert branches still overlap.
        defer_route = fork_stream is not None and is_in_breakable_cuda_graph()
        if fork_stream is not None and not defer_route:
            local = _route_async(
                self.moe,
                routed,
                fork_stream,
                clc_override=clc_override,
                sm_count=sm_count,
            )

        mixer = self.mixer if self.uses_gdp else self.self_attn
        partial = mixer(first, forward_batch, skip_all_reduce=comm is not None)
        if defer_route:
            local = _route_async(
                self.moe,
                routed,
                fork_stream,
                clc_override=clc_override,
                sm_count=sm_count,
            )
        shared, _ = _wide_step(
            streams,
            (self.moe_residual_connection.read_weight, self.pre_moe_layernorm),
            comm=comm,
            update=partial,
            connection=self.mixer_residual_connection,
        )
        if fork_stream is None:
            extra = self.moe.finish_routed(self.moe.routed_local(routed))
            return self.moe.shared_experts(
                shared, skip_all_reduce=comm is not None
            ), extra

        # Mixer, latent and shared reductions reuse the same push plane. Only
        # the latent reduction waits here, so it can run alongside shared GEMMs.
        main = torch.cuda.current_stream()
        mixer_done = (
            main.record_event() if (comm is not None and run_epilogue_on_side) else None
        )
        update = self.moe.shared_experts(shared, skip_all_reduce=comm is not None)
        if not run_epilogue_on_side:
            main.wait_stream(fork_stream)
            local.record_stream(main)
            extra = self.moe.finish_routed(local)
        else:
            with torch.cuda.stream(fork_stream):
                if mixer_done is not None:
                    fork_stream.wait_event(mixer_done)
                extra = self.moe.finish_routed(local)
            main.wait_stream(fork_stream)
            extra.record_stream(main)
        return update, extra


class NemotronShortcutMoEAttentionLayer(nn.Module):
    """MTP block: attention + latent MoE on a plain residual (routed reads block input when ``shortcut``)."""

    def __init__(self, config, layer_id, quant_config, prefix, shortcut=False):
        super().__init__()
        self.shortcut_input_layernorm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps) if shortcut else None
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = NemotronShortcutAttention(
            config,
            layer_id,
            quant_config,
            prefix=add_prefix("self_attn", prefix),
            use_indexer=is_mistral_large_5_text_config(config),
        )
        self.pre_moe_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.moe = NemotronShortcutMoE(
            config, layer_id, quant_config, prefix=add_prefix("moe", prefix)
        )

        self._alt_stream = (
            get_stream("mistral5_mtp")
            if is_mistral_large_5_text_config(config)
            and torch.cuda.is_available()
            and not self.moe.gather_tokens
            and get_moe_a2a_backend().is_none()
            and not batch_invariant_or_deterministic()
            else None
        )
        self._moe_overlap = _make_moe_overlap_controller(
            self._alt_stream, self.moe, quant_config
        )

    def cuda_graph_capture_context(
        self,
        *,
        num_tokens: int,
        is_full_graph: bool,
        default_stream: torch.cuda.Stream,
    ):
        return self._moe_overlap.cuda_graph_capture_context(
            num_tokens=num_tokens,
            is_full_graph=is_full_graph,
            default_stream=default_stream,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        output_rows: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = hidden_states if output_rows is None else hidden_states[output_rows]
        routed_input = (
            None
            if self.shortcut_input_layernorm is None
            else self.shortcut_input_layernorm(residual)
        )
        mode = forward_batch.forward_mode
        if not mode.is_idle() and not is_in_breakable_cuda_graph():
            fork_stream, clc_override, sm_count, _ = self._moe_overlap.resolve_step(
                num_tokens=residual.shape[0],
                has_tp_reduce=self.moe.reduce_routed,
                has_push_comm=False,
            )
        else:
            fork_stream, clc_override, sm_count = None, None, None
        # Nano routes the pre-attention residual. Flash must wait for attention
        # and can only overlap the two expert branches.
        if fork_stream is not None and routed_input is not None:
            local = _route_async(
                self.moe,
                routed_input,
                fork_stream,
                clc_override=clc_override,
                sm_count=sm_count,
            )
        if not mode.is_idle():
            residual = residual + self.self_attn(
                self.input_layernorm(hidden_states),
                forward_batch,
                output_rows=output_rows,
            )
        shared = self.pre_moe_layernorm(residual)
        if fork_stream is None:
            return residual + self.moe(
                shared if routed_input is None else routed_input, shared, forward_batch
            )
        if routed_input is None:
            local = _route_async(
                self.moe,
                shared,
                fork_stream,
                clc_override=clc_override,
                sm_count=sm_count,
            )
        # All TP collectives stay on the main stream in the same order on every rank.
        update = self.moe.shared_experts(shared)
        main = torch.cuda.current_stream()
        main.wait_stream(fork_stream)
        local.record_stream(main)
        return residual + (self.moe.finish_routed(local) + update)


def _make_moe_overlap_controller(
    alt_stream: Optional[torch.cuda.Stream],
    moe: Optional[NemotronShortcutMoE],
    quant_config: Optional[QuantizationConfig],
) -> ShortcutMoEOverlapController:
    policy = None
    if (
        alt_stream is not None
        and moe is not None
        and get_moe_runner_backend().is_flashinfer_cutedsl()
        and isinstance(quant_config, Mistral5MxConfig)
        and not quant_config.use_marlin()
        and not batch_invariant_or_deterministic()
    ):
        experts = moe.experts
        top_k = (
            experts.top_k
            if getattr(experts, "top_k", None) is not None
            else experts.moe_runner_config.top_k
        )
        policy = resolve_w4a8_overlap_policy(
            num_experts=experts.num_experts,
            top_k=top_k,
            hidden_size=experts.hidden_size,
            intermediate_size_per_partition=experts.intermediate_size_per_partition,
        )
    return ShortcutMoEOverlapController(alt_stream=alt_stream, policy=policy)


def _route_async(
    moe,
    x,
    alt,
    *,
    clc_override: Optional[bool] = None,
    sm_count: Optional[int] = None,
):
    x.record_stream(alt)
    alt.wait_stream(torch.cuda.current_stream())
    with (
        torch.cuda.stream(alt),
        override_cutedsl_clc(clc_override),
        override_cutedsl_sm_count(sm_count),
    ):
        return moe.routed_local(x)


def _wide_step(
    streams, next_layer, *, comm=None, update=None, connection=None, extra=None
):
    """Fold the current write into the next read(s), optionally reducing a TP partial."""
    read2 = norm2 = None
    eps2 = 0.0
    if isinstance(next_layer, ShortcutMoELayer):
        read = next_layer.mixer_residual_connection.read_weight
        norm = next_layer.input_layernorm
        read2 = next_layer.shortcut_read.read_weight
        norm2 = next_layer.shortcut_input_layernorm.weight
        eps2 = next_layer.shortcut_input_layernorm.variance_epsilon
    elif isinstance(next_layer, NemotronShortcutSingleBranchLayer):
        read = next_layer.residual_connection.read_weight
        norm = next_layer.input_layernorm
    else:
        read, norm = next_layer

    if comm is not None:
        tokens, hidden = update.shape
        first, second = fused_all_reduce.push.all_reduce_wide_residual(
            comm,
            update,
            streams,
            connection.write_scale,
            connection.retention,
            read,
            norm.weight,
            norm.variance_epsilon,
            extra_update=extra,
            read_weight2=read2,
            norm_weight2=norm2,
            eps2=eps2,
            cluster_size=_wide_ar_cluster_size(hidden),
            two_shot=_wide_ar_two_shot(comm.world_size, hidden, tokens),
        )
        return first, second
    return wide_residual_norm(
        streams,
        read,
        norm.weight,
        norm.variance_epsilon,
        update=update,
        extra=extra,
        write=connection.write_scale if connection is not None else None,
        retain=connection.retention if connection is not None else None,
        read2=read2,
        norm2=norm2,
        eps2=eps2,
    )


class NemotronShortcutTextModel(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.config = config
        self.num_streams = config.wide_residual_num_streams
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            use_attn_tp_group=is_dp_attention_enabled(),
            prefix=add_prefix("embed_tokens", prefix),
        )
        layers = []
        for layer_id, layer_type in enumerate(config.layer_types):
            layer_cls = (
                ShortcutMoELayer
                if layer_type in MOE_LAYER_TYPES
                else NemotronShortcutSingleBranchLayer
            )
            layers.append(
                layer_cls(
                    config,
                    layer_type,
                    layer_id,
                    quant_config,
                    prefix=add_prefix(f"layers.{layer_id}", prefix),
                )
            )
        self.layers = nn.ModuleList(layers)
        self.residual_readout = NemotronShortcutWideResidualRead(config)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.residual_dtype = (
            torch.float32 if config.residual_in_fp32 else torch.get_default_dtype()
        )

        self._ar_lease = (
            _request_mistral5_ar_workspace(config.hidden_size)
            if is_mistral_large_5_text_config(config)
            and self.num_streams == 3
            and self.residual_dtype == torch.float32
            else None
        )
        self._ar_comm = None
        self._alt_stream = (
            torch.cuda.Stream()
            if is_mistral_large_5_text_config(config)
            and torch.cuda.is_available()
            and get_parallel().attn_dp_size == 1
            and get_moe_a2a_backend().is_none()
            else None
        )
        first_moe = next(
            (layer.moe for layer in self.layers if isinstance(layer, ShortcutMoELayer)),
            None,
        )
        self._moe_overlap = _make_moe_overlap_controller(
            self._alt_stream, first_moe, quant_config
        )

    def cuda_graph_capture_context(
        self,
        *,
        num_tokens: int,
        is_full_graph: bool,
        default_stream: torch.cuda.Stream,
    ):
        return self._moe_overlap.cuda_graph_capture_context(
            num_tokens=num_tokens,
            is_full_graph=is_full_graph,
            default_stream=default_stream,
        )

    @torch.no_grad()
    def prepare_inference_gates(self):
        # Recompute the constant gates after every checkpoint load.
        for module in self.modules():
            if (
                isinstance(module, NemotronShortcutGDPMixer)
                and module.g_clamp_value is not None
            ):
                module.attn.decay_upper = module.decay_upper()
            elif isinstance(module, NemotronShortcutWideResidualConnection):
                module.read_weight = module.read_logit.sigmoid()
                module.write_scale = 2.0 * module.write_logit.sigmoid()
                module.retention = (
                    1.0 - module.max_forget * (-module.retention_logit).sigmoid()
                )
            elif isinstance(module, NemotronShortcutWideResidualRead):
                module.read_weight = module.logit.sigmoid()

    def _forward_wide(self, streams, forward_batch, comm):
        first, routed = _wide_step(streams, self.layers[0])
        for i, layer in enumerate(self.layers):
            extra = None
            if isinstance(layer, ShortcutMoELayer):
                update, extra = layer.forward_wide(
                    streams, first, routed, forward_batch, comm, self._moe_overlap
                )
                connection = layer.moe_residual_connection
            else:
                update = (
                    layer.mlp(first, skip_all_reduce=comm is not None)
                    if layer.is_mlp
                    else layer.mixer(
                        first, forward_batch, skip_all_reduce=comm is not None
                    )
                )
                connection = layer.residual_connection
            following = (
                self.layers[i + 1]
                if i + 1 < len(self.layers)
                else (self.residual_readout.read_weight, self.norm)
            )
            first, routed = _wide_step(
                streams,
                following,
                comm=comm,
                update=update,
                connection=connection,
                extra=extra,
            )
        return first

    def _prepare_ar_comm(self, input_embeds: torch.Tensor):
        """Return the TP push communicator when fused AR + wide-residual is eligible."""
        lease = self._ar_lease
        if (
            lease is None
            or not input_embeds.is_cuda
            or input_embeds.dtype != torch.bfloat16
            or not input_embeds.is_contiguous()
            or input_embeds.data_ptr() % 16 != 0
            or torch.compiler.is_compiling()
            or batch_invariant_or_deterministic()
        ):
            return None
        # Check the collective policy on one push, not the entire prefill.
        # The kernel wrapper slices larger batches to the plane's capacity.
        chunk = input_embeds[:_MISTRAL5_AR_MAX_TOKENS]
        if not chunk.numel() or chunk.nbytes > lease.request.push_slot_bytes:
            return None
        tp_group = get_parallel().tp_group
        if (
            tp_group.ca_comm is None
            or tp_group.ca_comm.disabled
            or tp_group._can_use_flashinfer_allreduce(chunk)
            or tp_group._resolve_outplace_all_reduce_method(chunk) != "ca"
        ):
            return None
        if self._ar_comm is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            self._ar_comm = lease.get_communicator()
        return self._ar_comm

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if input_embeds is None:
            input_embeds = self.embed_tokens(input_ids)
        streams = input_embeds.repeat(1, self.num_streams).to(self.residual_dtype)
        if (
            self.residual_readout.read_weight is not None
            and self.num_streams == 3
            and streams.is_cuda
            and streams.dtype == torch.float32
            and streams.shape[0]
            and not is_dp_attention_enabled()
            and not forward_batch.forward_mode.is_idle()
            and not batch_invariant_or_deterministic()
        ):
            return self._forward_wide(
                streams, forward_batch, self._prepare_ar_comm(input_embeds)
            )
        for layer in self.layers:
            streams = layer(streams, forward_batch)
        return self.norm(self.residual_readout(streams))


def _load_kv_cache_scale(
    model: nn.Module, name: str, loaded_weight: torch.Tensor
) -> None:
    """The checkpoint's NVFP4 KV-cache global scales (`self_attn.k_proj.k_scale`,
    `self_attn.v_proj.v_scale`), which NVFP4KVCacheMethod reads off the
    attention layers. Other KV caches run at scale 1."""
    if get_model().kv_cache_dtype != "nvfp4":
        return
    module, _, proj_scale = name.rpartition(".self_attn.")
    attn = model.get_submodule(f"{module}.self_attn.attn")
    scale_name = proj_scale.rpartition(".")[2]
    setattr(attn, scale_name, float(loaded_weight))


def _prefill_graph_enabled() -> bool:
    return check_cuda_graph_backend(Phase.PREFILL, Backend.BREAKABLE)


class NemotronShortcutModel(nn.Module):
    """Mirrors the checkpoint's `model.{language_model,vision_tower,
    multi_modal_projector}` nesting; vision_config None builds the text stack only."""

    def __init__(self, text_config, quant_config, prefix, vision_parent_config=None):
        super().__init__()
        self.language_model = NemotronShortcutTextModel(
            text_config, quant_config, prefix=add_prefix("language_model", prefix)
        )
        if vision_parent_config is not None:
            # The vision tower and projector are unquantized in the checkpoint.
            self.vision_tower = PixtralHFVisionModel(
                vision_parent_config.vision_config,
                None,
                prefix=add_prefix("vision_tower", prefix),
            )
            self.multi_modal_projector = NemotronShortcutMultiModalProjector(
                vision_parent_config
            )

    # Breakable prefill CUDA graph (--cuda-graph-backend-prefill breakable). The
    # runner captures the module that owns `.layers` and replaces its `forward`
    # with the replay, so the text stack is exposed through this wrapper.
    @property
    def layers(self):
        if not _prefill_graph_enabled():
            raise AttributeError("layers")
        return self.language_model.layers

    @property
    def supports_hybrid_prefill_graph(self) -> bool:
        return True

    @property
    def hybrid_prefill_graph_dense_layers(self) -> frozenset[int]:
        """Plain MLP blocks: no attention or MoE handler to hand to the graph."""
        return frozenset(
            i
            for i, layer_type in enumerate(self.language_model.config.layer_types)
            if layer_type == "mlp"
        )

    def get_input_embeddings(self):
        return self.language_model.embed_tokens

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        return self.language_model(input_ids, forward_batch, input_embeds)


def forward_shortcut_generation(
    model: nn.Module,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: ForwardBatch,
    input_embeds: Optional[torch.Tensor],
):
    if _prefill_graph_enabled():
        # Both text and image batches must enter the captured wrapper.
        if (
            model.has_vision
            and input_embeds is None
            and forward_batch.contains_mm_inputs()
        ):
            hidden_states = general_mm_embed_routine(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=model.model,
                multimodal_model=model,
                positions=positions,
            )
        else:
            if input_embeds is None:
                input_embeds = model.model.language_model.embed_tokens(input_ids)
            hidden_states = model.model(
                input_ids, positions, forward_batch, input_embeds=input_embeds
            )
    elif model.has_vision and input_embeds is None:
        hidden_states = general_mm_embed_routine(
            input_ids=input_ids,
            forward_batch=forward_batch,
            language_model=model.model.language_model,
            multimodal_model=model,
        )
    else:
        hidden_states = model.model.language_model(
            input_ids, forward_batch, input_embeds
        )
    return model.logits_processor(
        input_ids, hidden_states, model.lm_head, forward_batch
    )


class NemotronShortcutForConditionalGeneration(nn.Module):
    vision_weight_prefixes = ("model.vision_tower.", "model.multi_modal_projector.")
    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    def __init__(
        self,
        *,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        text_config = config.get_text_config()
        _check_parallel_layout()
        self.config = config
        self.text_config = text_config
        self.quant_config = quant_config
        self.has_vision = not should_skip_vision_tower(config)
        self.model = NemotronShortcutModel(
            text_config,
            quant_config,
            prefix=add_prefix("model", prefix),
            vision_parent_config=config if self.has_vision else None,
        )
        self.lm_head = ParallelLMHead(
            text_config.vocab_size,
            text_config.hidden_size,
            quant_config=quant_config,
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(text_config)

    @property
    def layers(self) -> nn.ModuleList:
        # NVFP4KVCacheMethod.load_scales_from_model reads the decoder layers here;
        # self.model.layers only exists while the breakable prefill graph is on.
        return self.model.language_model.layers

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.language_model.embed_tokens

    def get_embed_and_head(self):
        return self.model.language_model.embed_tokens.weight, self.lm_head.weight

    def cuda_graph_capture_context(
        self,
        *,
        num_tokens: int,
        is_full_graph: bool,
        default_stream: torch.cuda.Stream,
    ):
        return self.model.language_model.cuda_graph_capture_context(
            num_tokens=num_tokens,
            is_full_graph=is_full_graph,
            default_stream=default_stream,
        )

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        vision_tower = require_vision_tower(
            self.model.vision_tower, type(self).__name__
        )
        return nemotron_shortcut_image_features(
            vision_tower=vision_tower,
            projector=self.model.multi_modal_projector,
            items=items,
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        return forward_shortcut_generation(
            self, input_ids, positions, forward_batch, input_embeds
        )

    def _skip_weight(self, name: str) -> bool:
        return (
            not self.has_vision and name.startswith(self.vision_weight_prefixes)
        ) or ".mtp." in name

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        expert_params_mapping = nemotron_shortcut_expert_params_mapping(
            self.text_config.n_routed_experts
        )
        params_dict = dict(self.named_parameters())
        head_sharded = gdp_head_sharded_params(self, self.text_config)
        loaded: set[str] = set()
        vision_tower_weights = []
        for name, loaded_weight in weights:
            if self._skip_weight(name):
                continue
            if name.endswith((".k_scale", ".v_scale")):
                _load_kv_cache_scale(self, name, loaded_weight)
                continue
            if name.startswith("model.vision_tower."):
                vision_tower_weights.append(
                    (name.removeprefix("model.vision_tower."), loaded_weight)
                )
                continue
            load_nemotron_shortcut_weight(
                params_dict,
                name,
                loaded_weight,
                loaded,
                expert_params_mapping,
                head_sharded=head_sharded,
            )

        if vision_tower_weights:
            self.model.vision_tower.load_weights(vision_tower_weights)
            loaded.update(
                name for name in params_dict if name.startswith("model.vision_tower.")
            )
        warn_unloaded_params(params_dict, loaded)


_STACKED_QKV = (
    ("qkv_proj", "q_proj", "q"),
    ("qkv_proj", "k_proj", "k"),
    ("qkv_proj", "v_proj", "v"),
)

# Experts stacked into one [num_experts, out, in] tensor per projection (the
# MXFP8 checkpoint, and its BF16 MTP experts): FusedMoE param and shard.
_FUSED_EXPERT_TENSORS = {
    "up_proj": ("w13_weight", "w1"),
    "up_proj_scale": ("w13_weight_scale_inv", "w1"),
    "down_proj": ("w2_weight", "w2"),
    "down_proj_scale": ("w2_weight_scale_inv", "w2"),
}


def _check_parallel_layout() -> None:
    """Attention is tensor parallel, optionally with attention DP. The experts
    shard by intermediate size and, with --ep-size, by expert, but every rank
    runs its experts on every token (gathered across attention-DP ranks): the
    routed partial sums then add up in one all-reduce over the TP group."""
    parallel = get_parallel()
    unsupported = []
    if parallel.attn_cp_size != 1:
        unsupported.append("context-parallel attention")
    if parallel.attn_dcp_size != 1:
        unsupported.append("decode context parallel")
    if parallel.moe_dp_size != 1:
        unsupported.append("MoE data parallel")
    if parallel.moe_ep_size > 1 and not get_moe_a2a_backend().is_none():
        unsupported.append("an MoE all-to-all backend")
    if unsupported:
        raise NotImplementedError(
            f"Nemotron Shortcut does not support {', '.join(unsupported)}."
        )


def nemotron_shortcut_expert_params_mapping(num_experts: int):
    # Non-gated experts: the checkpoint's up_proj is FusedMoE's w1.
    return FusedMoE.make_expert_params_mapping(
        ckpt_gate_proj_name="up_proj",
        ckpt_down_proj_name="down_proj",
        ckpt_up_proj_name="",
        num_experts=num_experts,
    )


def gdp_head_sharded_params(
    model: nn.Module, config: PretrainedConfig
) -> dict[str, list[tuple[int, int]]]:
    """GDP parameters loaded through shard_gdp_rows under TP, with their
    full-size row blocks: in_proj and the block scales that follow its rows,
    conv1d, and the per-head A_log, dt_bias and gated-norm weight."""
    if get_parallel().attn_tp_size == 1:
        return {}
    in_proj_blocks = gdp_in_proj_blocks(config)
    heads = [(config.gdp_num_heads, 1)]
    sharded = {}
    for prefix, module in model.named_modules():
        if not isinstance(module, NemotronShortcutGDPMixer):
            continue
        rows = module.in_proj.weight.shape[0]
        for name, param in module.in_proj.named_parameters():
            if param.dim() == 2 and param.shape[0] == rows:
                sharded[f"{prefix}.in_proj.{name}"] = in_proj_blocks
        sharded[f"{prefix}.conv1d.weight"] = in_proj_blocks[1:4]
        sharded[f"{prefix}.A_log"] = heads
        sharded[f"{prefix}.dt_bias"] = heads
        sharded[f"{prefix}.norm.weight"] = [(gdp_value_dim(config), 1)]
    return sharded


def _fp8_linear_scale_name(params_dict, name: str) -> str:
    """MXFP8 linear block scales: the checkpoint's weight_scale is
    Fp8LinearMethod's weight_scale_inv."""
    if name.endswith(".weight_scale") and name not in params_dict:
        return name + "_inv"
    return name


def load_nemotron_shortcut_weight(
    params_dict,
    name,
    loaded_weight,
    loaded,
    expert_params_mapping,
    head_sharded: Optional[dict[str, list[tuple[int, int]]]] = None,
) -> None:
    """Load one checkpoint tensor whose name already matches the module tree,
    stacking q/k/v into qkv_proj and routing per-expert tensors into FusedMoE."""
    if ".self_attn." in name and ".indexer." not in name:
        for param_name, weight_name, shard_id in _STACKED_QKV:
            if f".{weight_name}." in name:
                mapped = _fp8_linear_scale_name(
                    params_dict, name.replace(weight_name, param_name)
                )
                param = params_dict[mapped]
                param.weight_loader(param, loaded_weight, shard_id)
                loaded.add(mapped)
                return
    if ".moe.experts." in name:
        module, _, tensor = name.rpartition(".moe.experts.")
        if tensor in _FUSED_EXPERT_TENSORS:
            param_suffix, shard_id = _FUSED_EXPERT_TENSORS[tensor]
            mapped = f"{module}.moe.experts.{param_suffix}"
            param = params_dict[mapped]
            for expert_id in range(loaded_weight.shape[0]):
                param.weight_loader(
                    param,
                    loaded_weight[expert_id],
                    mapped,
                    shard_id=shard_id,
                    expert_id=expert_id,
                )
            loaded.add(mapped)
            return
        for param_name, weight_name, expert_id, shard_id in expert_params_mapping:
            if weight_name in name:
                mapped = name.replace(weight_name, param_name)
                param = params_dict[mapped]
                param.weight_loader(
                    param, loaded_weight, mapped, shard_id=shard_id, expert_id=expert_id
                )
                loaded.add(mapped)
                return
        raise KeyError(f"Unmapped Nemotron Shortcut expert weight: {name}")
    name = _fp8_linear_scale_name(params_dict, name)
    if name not in params_dict:
        raise KeyError(f"Unexpected Nemotron Shortcut checkpoint weight: {name}")
    param = params_dict[name]
    if head_sharded and name in head_sharded:
        param.data.copy_(
            shard_gdp_rows(
                loaded_weight,
                head_sharded[name],
                rank=get_parallel().attn_tp_rank,
                size=get_parallel().attn_tp_size,
            ).view(param.shape)
        )
        loaded.add(name)
        return
    weight_loader = getattr(param, "weight_loader", default_weight_loader)
    weight_loader(param, loaded_weight)
    loaded.add(name)


def warn_unloaded_params(params_dict, loaded) -> None:
    missing = sorted(set(params_dict) - loaded)
    if missing:
        logger.warning(
            "Nemotron Shortcut: %d parameters not loaded from the checkpoint, e.g. %s",
            len(missing),
            missing[:8],
        )


class Nemotron4ForConditionalGeneration(NemotronShortcutForConditionalGeneration):
    """The checkpoint's architecture name."""


EntryClass = [Nemotron4ForConditionalGeneration]
