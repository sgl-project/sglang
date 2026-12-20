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
"""Mistral 5 Nano & Flash ("NemoChonk"): hybrid GDP / DSA-MQA / Latent Shortcut
MoE text backbone with 3-stream Wide Residual and 30L Pixtral VLM tower.

Tensor parallel shards GDP and DSA attention by head and the experts by
intermediate size (or by expert under --ep-size). The DSA indexer, MoE router,
and latent projections are replicated. Under attention DP, GDP, attention and
standalone dense MLPs shard over the attention-TP group, and MoE gathers every
DP rank's tokens.
"""

from __future__ import annotations

import functools
import logging
import re
from array import array
from collections.abc import Iterable
from dataclasses import fields
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm as RMSNormGated
from sglang.kernels.ops.communication import fused_all_reduce
from sglang.kernels.ops.gemm.tiny_gemm import (
    can_use_tiny_gemm,
    tiny_gemm_bf16,
    tiny_router_gemm_max_tokens,
)
from sglang.srt.configs.mistral5 import (
    GDP_LAYER_TYPES,
    MOE_LAYER_TYPES,
    mistral5_gdp_conv_dim,
    mistral5_gdp_key_dim,
    mistral5_gdp_value_dim,
)
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.layers.attention.dsa.dsa_indexer import rotate_activation
from sglang.srt.layers.dp_attention import (
    dp_gather_replicate,
    dp_scatter,
    get_global_dp_buffer,
    get_local_dp_buffer,
    is_dp_attention_enabled,
)
from sglang.srt.layers.layernorm import LayerNorm, RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.mistral5_kernels import clamped_relu2 as _fused_clamped_relu2
from sglang.srt.layers.mistral5_kernels import (
    clamped_relu2_mxfp8,
    fused_indexer_q_quant,
    fused_sigmoid_bias_topk,
    wide_residual_read_rmsnorm,
    wide_residual_write_read_rmsnorm,
    wide_residual_write_read_rmsnorm_mxfp8,
)
from sglang.srt.layers.mistral5_sp_collectives import (
    can_sp_fused_all_gather_linear,
    sp_fused_all_gather_linear,
    sp_fused_linear_reduce_scatter,
)
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopK
from sglang.srt.layers.moe.utils import (
    RoutingMethodType,
    get_moe_a2a_backend,
    get_moe_runner_backend,
)
from sglang.srt.layers.quantization import QuantizationConfig
from sglang.srt.layers.quantization.mxfp8_input import (
    Mxfp8SwizzledInput,
    accepts_mxfp8_swizzled_input,
    batch_invariant_or_deterministic,
)
from sglang.srt.layers.quantization.unquant import (
    bf16_gemm_dispatch,
    get_bf16_gemm_backend,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import general_mm_embed_routine, pad_mm_tokens
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.pixtral import (
    PATCH_MERGE,
    PatchMerger,
    VisionEncoderArgs,
    VisionTransformer,
)
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

_FP8_E4M3_MAX = 448.0
_SP_RESIDUAL_MIN_TOKENS = 2048
_MISTRAL5_AR_MAX_TOKENS = 1280
_LAYER_KEY_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_EXPERT_KEY_RE = re.compile(r"^experts\.(\d+)\.(w[12])\.(weight|weight_scale)$")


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


def _sp_all_gather(local_x: torch.Tensor, num_tokens: int, tp_group) -> torch.Tensor:
    out = torch.empty(
        (local_x.shape[0] * tp_group.world_size, *local_x.shape[1:]),
        dtype=local_x.dtype,
        device=local_x.device,
    )
    tp_group.all_gather_into_tensor(out, local_x.contiguous())
    return out[:num_tokens] if out.shape[0] != num_tokens else out


def _sp_reduce_scatter(
    full_x: torch.Tensor, padded_tokens: int, tp_group
) -> torch.Tensor:
    if full_x.shape[0] != padded_tokens:
        full_x = F.pad(full_x, (0, 0, 0, padded_tokens - full_x.shape[0]))
    elif not full_x.is_contiguous():
        full_x = full_x.contiguous()
    out = torch.empty(
        (padded_tokens // tp_group.world_size, *full_x.shape[1:]),
        dtype=full_x.dtype,
        device=full_x.device,
    )
    tp_group.reduce_scatter_tensor(out, full_x)
    return out


def clamped_relu2(x: torch.Tensor, clamp_value: float) -> torch.Tensor:
    """Soft-clamped squared ReLU: relu(c * tanh(x / c))^2, with tanh in FP32."""
    if x.is_cuda:
        return _fused_clamped_relu2(x, clamp_value)
    x = (clamp_value * torch.tanh(x.float() / clamp_value)).to(x.dtype)
    return torch.square(F.relu(x))


_WideReadSpec = tuple[tuple[torch.Tensor, torch.Tensor, float], ...]


def _wide_read_spec(
    streams: torch.Tensor, spec: _WideReadSpec
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if len(spec) == 1:
        rw1, nw1, eps1 = spec[0]
        return wide_residual_read_rmsnorm(streams, rw1, nw1, eps1)
    (rw1, nw1, eps1), (rw2, nw2, eps2) = spec
    return wide_residual_read_rmsnorm(
        streams, rw1, nw1, eps1, read_weight2=rw2, norm_weight2=nw2, eps2=eps2
    )


def _wide_write_and_read_spec(
    streams: torch.Tensor,
    update: torch.Tensor,
    conn: Mistral5WideResidualConnection,
    next_spec: _WideReadSpec,
    *,
    extra_update: Optional[torch.Tensor] = None,
    ar_comm=None,
    quantize1: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor | Mxfp8SwizzledInput | tuple[torch.Tensor, torch.Tensor],
]:
    if ar_comm is not None:
        hidden_size = update.shape[1]
        cs = _wide_ar_cluster_size(hidden_size)
        two_shot = _wide_ar_two_shot(ar_comm.world_size, hidden_size, update.shape[0])
        if len(next_spec) == 1:
            rw1, nw1, eps1 = next_spec[0]
            streams, out1, q1, sf1, _ = fused_all_reduce.push.all_reduce_wide_residual(
                ar_comm,
                update,
                streams,
                conn.write_weight,
                conn.retention,
                rw1,
                nw1,
                eps1,
                cluster_size=cs,
                two_shot=two_shot,
                extra_update=extra_update,
                store_normed1=not quantize1,
                quantize1=quantize1,
                inplace=True,
            )
            return streams, Mxfp8SwizzledInput(q1, sf1) if quantize1 else out1
        (rw1, nw1, eps1), (rw2, nw2, eps2) = next_spec
        streams, out1, _, _, out2 = fused_all_reduce.push.all_reduce_wide_residual(
            ar_comm,
            update,
            streams,
            conn.write_weight,
            conn.retention,
            rw1,
            nw1,
            eps1,
            cluster_size=cs,
            two_shot=two_shot,
            extra_update=extra_update,
            read_weight2=rw2,
            norm_weight2=nw2,
            eps2=eps2,
            store_normed1=True,
            quantize1=False,
            inplace=True,
        )
        return streams, (out1, out2)

    if len(next_spec) == 1:
        rw1, nw1, eps1 = next_spec[0]
        if quantize1 and 0 < streams.shape[0] <= 512:
            streams, q1, sf1 = wide_residual_write_read_rmsnorm_mxfp8(
                streams,
                update,
                conn.write_weight,
                conn.retention,
                rw1,
                nw1,
                eps1,
                extra_update=extra_update,
                inplace=True,
            )
            return streams, Mxfp8SwizzledInput(q1, sf1)
        streams, out1 = wide_residual_write_read_rmsnorm(
            streams,
            update,
            conn.write_weight,
            conn.retention,
            rw1,
            nw1,
            eps1,
            extra_update=extra_update,
            inplace=True,
        )
        return streams, out1
    (rw1, nw1, eps1), (rw2, nw2, eps2) = next_spec
    streams, out1, out2 = wide_residual_write_read_rmsnorm(
        streams,
        update,
        conn.write_weight,
        conn.retention,
        rw1,
        nw1,
        eps1,
        extra_update=extra_update,
        read_weight2=rw2,
        norm_weight2=nw2,
        eps2=eps2,
        inplace=True,
    )
    return streams, (out1, out2)


# ---------------------------------------------------------------------------
# Wide (multi-stream) residual
# ---------------------------------------------------------------------------


def _split_streams(streams: torch.Tensor, num_streams: int) -> torch.Tensor:
    return streams.view(streams.shape[0], num_streams, streams.shape[1] // num_streams)


class Mistral5WideResidualRead(nn.Module):
    """sum_k sigmoid(logit_k) * stream_k; used for shortcut MoE read & readout."""

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.num_streams = config.wide_residual_num_streams
        self.logit = nn.Parameter(torch.empty(self.num_streams, dtype=torch.float32))
        self.out_dtype = torch.get_default_dtype()
        self.register_buffer("_read_weight", None, persistent=False)

    def refresh_cached_weights(self) -> None:
        self._read_weight = torch.sigmoid(self.logit.detach()).to(torch.float32)

    @property
    def read_weight(self) -> torch.Tensor:
        if self._read_weight is None:
            self.refresh_cached_weights()
        return self._read_weight

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        factors = self.read_weight.to(streams.dtype)
        read = torch.matmul(factors, _split_streams(streams, self.num_streams))
        return read.to(self.out_dtype)


class Mistral5WideResidualConnection(nn.Module):
    """Wide residual read/write: Y_k = gamma_k * X_k + 2 * sigmoid(w_k) * U.

    Verified against official Mistral 5 ref-code (wide_residual.py:181,478):
    gamma_k = 1 - max_forget * sigmoid(-retention_logit).
    """

    write_scale: float = 2.0

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.num_streams = config.wide_residual_num_streams
        self.max_forget = config.wide_residual_retention_max_forget
        shape = (self.num_streams,)
        self.read_logit = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        self.write_logit = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        self.retention_logit = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        self.out_dtype = torch.get_default_dtype()
        self.register_buffer("_read_weight", None, persistent=False)
        self.register_buffer("_write_weight", None, persistent=False)
        self.register_buffer("_retention", None, persistent=False)

    def refresh_cached_weights(self) -> None:
        self._read_weight = torch.sigmoid(self.read_logit.detach()).to(torch.float32)
        self._write_weight = (
            self.write_scale * torch.sigmoid(self.write_logit.detach())
        ).to(torch.float32)
        self._retention = (
            1.0 - self.max_forget * torch.sigmoid(-self.retention_logit.detach())
        ).to(torch.float32)

    @property
    def read_weight(self) -> torch.Tensor:
        if self._read_weight is None:
            self.refresh_cached_weights()
        return self._read_weight

    @property
    def write_weight(self) -> torch.Tensor:
        if self._write_weight is None:
            self.refresh_cached_weights()
        return self._write_weight

    @property
    def retention(self) -> torch.Tensor:
        if self._retention is None:
            self.refresh_cached_weights()
        return self._retention

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        factors = self.read_weight.to(streams.dtype)
        read = torch.matmul(factors, _split_streams(streams, self.num_streams))
        return read.to(self.out_dtype)

    def write(self, streams: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        split = _split_streams(streams, self.num_streams)
        write = self.write_weight.to(streams.dtype)
        retention = self.retention.to(streams.dtype)
        split = split * retention.view(1, -1, 1)
        out = torch.addcmul(
            split, update.to(streams.dtype).unsqueeze(1), write.view(1, -1, 1)
        )
        return out.view(streams.shape)


# ---------------------------------------------------------------------------
# Branches: Dense FFN, GDP Mixer, DSA-MQA Attention, Latent MoE
# ---------------------------------------------------------------------------


class Mistral5MLP(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        intermediate_size: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        parallel_group: Optional[str] = None,
    ):
        super().__init__()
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

    def _activate(self, x: torch.Tensor) -> torch.Tensor | Mxfp8SwizzledInput:
        if (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and x.stride(1) == 1
            and x.shape[0] > 0
            and x.shape[1] % 32 == 0
            and accepts_mxfp8_swizzled_input(self.down_proj)
            and not batch_invariant_or_deterministic()
        ):
            return Mxfp8SwizzledInput(*clamped_relu2_mxfp8(x, self.clamp_value))
        return clamped_relu2(x, self.clamp_value)

    def forward(
        self, x: torch.Tensor | Mxfp8SwizzledInput, *, skip_all_reduce: bool = False
    ) -> torch.Tensor:
        x, _ = self.up_proj(x)
        x, _ = self.down_proj(self._activate(x), skip_all_reduce=skip_all_reduce)
        return x

    def forward_sp(
        self,
        local_x: torch.Tensor,
        *,
        num_tokens: int,
        padded_tokens: int,
        tp_group,
    ) -> torch.Tensor:
        _, x = sp_fused_all_gather_linear(local_x, self.up_proj, num_tokens, tp_group)
        act = self._activate(x)
        if isinstance(act, torch.Tensor):
            return sp_fused_linear_reduce_scatter(
                act, self.down_proj, padded_tokens, tp_group
            )
        partial, _ = self.down_proj(act, skip_all_reduce=True)
        return _sp_reduce_scatter(partial, padded_tokens, tp_group)


class _Conv1dWeight(nn.Module):
    """Holds the packed depthwise conv weight [V_0..V_{n-1}, K_0..K_{n-1}, Q]."""

    def __init__(self, conv_dim: int, kernel: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(conv_dim, 1, kernel))


def gdp_in_proj_blocks(config: PretrainedConfig) -> list[tuple[int, int]]:
    """Packed in_proj full-size row blocks as (rows, num_householder)."""
    n = config.gdp_num_householder
    heads = config.gdp_num_heads
    return [
        (mistral5_gdp_value_dim(config), 1),  # wo_gate (z)
        (n * mistral5_gdp_value_dim(config), n),  # wv (V_0..V_{n-1})
        (n * mistral5_gdp_key_dim(config), n),  # wk (K_0..K_{n-1})
        (mistral5_gdp_key_dim(config), 1),  # wq (Q)
        (n * heads, n),  # w_beta (b_0..b_{n-1})
        (heads, 1),  # w_decay (a)
    ]


class Mistral5GDPMixer(nn.Module):
    """Gated Delta Product (num_householder=3) mixer backed by GDPAttnBackend."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        del quant_config  # All GDP projections are pure BF16 in Nano and Flash.
        n = config.gdp_num_householder
        tp_size = get_parallel().attn_tp_size
        if config.gdp_num_heads % tp_size != 0:
            raise ValueError(
                f"Mistral 5 GDP heads ({config.gdp_num_heads}) must be divisible by "
                f"attn_tp_size ({tp_size})."
            )
        self.num_householder = n
        self.global_num_heads = config.gdp_num_heads
        self.num_heads = config.gdp_num_heads // tp_size
        self.key_head_dim = config.gdp_key_head_dim
        self.value_head_dim = config.gdp_head_dim
        self.key_dim = mistral5_gdp_key_dim(config) // tp_size
        self.value_dim = mistral5_gdp_value_dim(config) // tp_size
        self.conv_dim = mistral5_gdp_conv_dim(config) // tp_size
        self.decay_lower_bound: Optional[float] = config.gdp_decay_lower_bound

        # in_proj local rows: [z, V_0..V_{n-1}, K_0..K_{n-1}, Q, b_0..b_{n-1}, a].
        self.split_sizes = [
            self.value_dim,
            self.conv_dim,
            n * self.num_heads,
            self.num_heads,
        ]
        self._in_proj_local_size = sum(self.split_sizes)
        # Pad local rows to a multiple of 32 so FlashInfer's CuTe-DSL
        # WarpSplitK BF16 GEMM (output tiles 16/32) activates on SM103 decode.
        in_proj_padded_local = ((self._in_proj_local_size + 31) // 32) * 32
        self.in_proj = ColumnParallelLinear(
            input_size=config.hidden_size,
            output_size=in_proj_padded_local * tp_size,
            bias=False,
            quant_config=None,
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
            input_size=mistral5_gdp_value_dim(config),
            output_size=config.hidden_size,
            bias=False,
            quant_config=None,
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
            lower_bound=self.decay_lower_bound,
        )

        # Local row slices inside in_proj.weight and conv1d.weight for loading
        # Mistral 5's separate GDP checkpoint projections.
        v_all = n * self.value_dim
        k_all = n * self.key_dim
        b_all = n * self.num_heads
        o0 = 0
        o1 = o0 + self.value_dim
        o2 = o1 + v_all
        o3 = o2 + k_all
        o4 = o3 + self.key_dim
        o5 = o4 + b_all
        o6 = o5 + self.num_heads
        self._in_proj_slices: dict[str, tuple[int, int, int]] = {
            "wo_gate": (o0, o1, 1),
            "wv": (o1, o2, n),
            "wk": (o2, o3, n),
            "wq": (o3, o4, 1),
            "w_beta": (o4, o5, n),
            "w_decay": (o5, o6, 1),
        }
        self._conv_slices: dict[str, tuple[int, int, int]] = {
            "v_conv1d": (0, v_all, n),
            "k_conv1d": (v_all, v_all + k_all, n),
            "q_conv1d": (v_all + k_all, v_all + k_all + self.key_dim, 1),
        }
        self.register_buffer("_a_upper", None, persistent=False)

    def refresh_cached_weights(self) -> None:
        if (
            not self.in_proj.weight.is_meta
            and self.in_proj.weight.shape[0] > self._in_proj_local_size
        ):
            self.in_proj.weight.data[self._in_proj_local_size :].zero_()
        if self.decay_lower_bound is None:
            self._a_upper = None
            return
        clamp_c = -self.decay_lower_bound
        bound = torch.expm1(clamp_c * torch.exp(-self.A_log.detach()))
        upper = torch.log(bound.clamp_min(torch.finfo(torch.float32).tiny))
        self._a_upper = (upper - self.dt_bias.detach()).to(torch.float32)

    def _get_fused_gdp_backend(self):
        backend = get_attn_backend()
        linear_backend = getattr(backend, "linear_attn_backend", backend)
        if getattr(linear_backend, "supports_mistral5_fused_gdp", False):
            return linear_backend
        return None

    def _get_a_upper(self) -> Optional[torch.Tensor]:
        if self.decay_lower_bound is None:
            return None
        if self._a_upper is None:
            self.refresh_cached_weights()
        return self._a_upper

    def _forward_projected(
        self,
        projected: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        skip_all_reduce: bool = False,
    ) -> torch.Tensor:
        if projected.shape[-1] != self._in_proj_local_size:
            projected = projected[..., : self._in_proj_local_size]
        mode = forward_batch.forward_mode
        fused_backend = self._get_fused_gdp_backend() if projected.is_cuda else None
        if fused_backend is not None and (mode.is_decode() or mode.is_target_verify()):
            a_upper = self._get_a_upper()
            if mode.is_decode():
                core, z = fused_backend.forward_decode_fused(
                    self.attn, forward_batch, projected, a_upper
                )
            else:
                core, z = fused_backend.forward_verify_fused(
                    self.attn,
                    forward_batch,
                    projected,
                    a_upper,
                    norm_weight=self.norm.weight,
                    norm_eps=self.norm.eps,
                )
            if z is not None:  # else the verify fused the gated norm
                core = self.norm(core.reshape(-1, self.value_dim), z)
            out, _ = self.out_proj(core, skip_all_reduce=skip_all_reduce)
            return out
        z, mixed_vkq, b, a = projected.split(self.split_sizes, dim=-1)
        if self.decay_lower_bound is not None and not (
            fused_backend is not None and fused_backend.handles_extend_decay_clamp
        ):
            a = self._clamp_decay_input(a)
        core = self.attn(
            forward_batch,
            mixed_qkv=mixed_vkq
            if fused_backend is not None
            else mixed_vkq.contiguous(),
            a=a,
            b=b,
        )
        core = core.reshape(-1, self.value_dim)
        core = self.norm(core, z if projected.is_cuda else z.contiguous())
        out, _ = self.out_proj(core, skip_all_reduce=skip_all_reduce)
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        skip_all_reduce: bool = False,
    ) -> torch.Tensor:
        projected, _ = self.in_proj(hidden_states)
        return self._forward_projected(
            projected, forward_batch, skip_all_reduce=skip_all_reduce
        )

    def forward_sp(
        self,
        local_hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        num_tokens: int,
        padded_tokens: int,
        tp_group,
        return_partial: bool = False,
    ) -> torch.Tensor:
        _, projected = sp_fused_all_gather_linear(
            local_hidden_states, self.in_proj, num_tokens, tp_group
        )
        partial = self._forward_projected(
            projected, forward_batch, skip_all_reduce=True
        )
        if return_partial:
            return partial
        return _sp_reduce_scatter(partial, padded_tokens, tp_group)

    def _clamp_decay_input(self, a: torch.Tensor) -> torch.Tensor:
        """Apply g >= lower_bound (< 0) through a: g = -exp(A_log) * softplus(a + dt_bias),
        so g >= -c iff a <= log(expm1(c * exp(-A_log))) - dt_bias."""
        return torch.minimum(a.float(), self._get_a_upper()).to(a.dtype)


def _slice_gdp_head_major(
    loaded_weight: torch.Tensor,
    *,
    global_heads: int,
    num_householder: int,
    tp_rank: int,
    tp_size: int,
    checkpoint_is_head_major: bool = True,
) -> torch.Tensor:
    """Shard a GDP weight along heads and convert to Householder-major (n, h, d, ...).

    Mistral 5 checkpoints store multi-householder GDP tensors (wv, wk, w_beta,
    v_conv1d, k_conv1d) in head-major (H, n, d, ...) layout, whereas
    GDPAttnBackend expects Householder-major (n, h, d, ...).
    """
    local_heads = global_heads // tp_size
    start_h = tp_rank * local_heads
    end_h = start_h + local_heads
    tail = loaded_weight.shape[1:]
    if num_householder == 1:
        per_head = loaded_weight.shape[0] // global_heads
        return loaded_weight[start_h * per_head : end_h * per_head].contiguous()
    per_slot_head = loaded_weight.shape[0] // (global_heads * num_householder)
    if checkpoint_is_head_major:
        # [H, n, d, *tail] -> slice H -> transpose to [n, h, d, *tail]
        reshaped = loaded_weight.view(
            global_heads, num_householder, per_slot_head, *tail
        )
        sliced = reshaped[start_h:end_h].transpose(0, 1).contiguous()
    else:
        # [n, H, d, *tail] -> slice H -> [n, h, d, *tail]
        reshaped = loaded_weight.view(
            num_householder, global_heads, per_slot_head, *tail
        )
        sliced = reshaped[:, start_h:end_h].contiguous()
    return sliced.view(num_householder * local_heads * per_slot_head, *tail)


def _quantize_fp8_pow2(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row block-128 E4M3FN quantization with round-up power-of-two UE8M0 scale,
    matching official Mistral 5 indexer.py / sparse_mqa_fp8_cache.py."""
    x_f = x.float()
    amax = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
    raw_scale = amax / _FP8_E4M3_MAX
    bits = raw_scale.view(torch.int32)
    scale = ((bits + 0x7FFFFF) & 0x7F800000).view(torch.float32)
    x_fp8 = (x_f / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return x_fp8, scale


class Mistral5DSAIndexer(nn.Module):
    """Multi-head NoPE FP8 DSA indexer (J=4 Nano / J=8 Flash, head_dim=128)."""

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.apply_hadamard = getattr(config, "index_apply_hadamard", False)
        self.weight_scale = (self.n_heads**-0.5) * (self.head_dim**-0.5)

        self.q_input_norm = LayerNorm(config.hidden_size, eps=config.indexer_norm_eps)
        self.wq_b = ReplicatedLinear(
            config.hidden_size,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
        )
        # wk and weights_proj are unquantized BF16 in both Nano and Flash.
        self.wk = ReplicatedLinear(
            config.hidden_size,
            self.head_dim,
            bias=False,
            quant_config=None,
            prefix=add_prefix("wk", prefix),
        )
        self.k_norm = LayerNorm(self.head_dim, eps=config.indexer_norm_eps)
        self.weights_proj = ReplicatedLinear(
            config.hidden_size,
            self.n_heads,
            bias=False,
            quant_config=None,
            prefix=add_prefix("weights_proj", prefix),
        )
        self.register_buffer("_wk_wproj_weight", None, persistent=False)
        padded_n = ((self.head_dim + self.n_heads + 31) // 32) * 32
        cuda_arch = current_arch().cuda
        self._tiny_wk_wproj_max_tokens = (
            128
            if (
                cuda_arch is not None
                and cuda_arch.major >= 10
                and can_use_tiny_gemm(padded_n, config.hidden_size)
            )
            else 0
        )

    def refresh_cached_weights(self) -> None:
        w = torch.cat(
            [self.wk.weight.detach(), self.weights_proj.weight.detach()], dim=0
        )
        # Pad rows to a multiple of 32 (e.g. 136/132 -> 160) so SM103 CuTe-DSL
        # WarpSplitK BF16 GEMM replaces cuBLAS splitK on decode.
        pad = (-w.shape[0]) % 32
        if pad:
            w = F.pad(w, (0, 0, 0, pad))
        self._wk_wproj_weight = w.contiguous()

    def forward_fused(
        self,
        hidden_states: torch.Tensor,
        *,
        n_heads_padded: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused Q quant (padded to ``n_heads_padded``) + raw K projection for direct paged store."""
        q = self.wq_b(self.q_input_norm(hidden_states))[0].view(
            -1, self.n_heads, self.head_dim
        )
        if self._wk_wproj_weight is None:
            self.refresh_cached_weights()
        if (
            self._tiny_wk_wproj_max_tokens > 0
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and self._wk_wproj_weight.dtype == torch.bfloat16
            and 16 < hidden_states.shape[0] <= self._tiny_wk_wproj_max_tokens
            and not batch_invariant_or_deterministic()
        ):
            wk_wproj = tiny_gemm_bf16(hidden_states.contiguous(), self._wk_wproj_weight)
        elif (
            (get_bf16_gemm_backend().is_cutedsl() or get_bf16_gemm_backend().is_gemv())
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and self._wk_wproj_weight.dtype == torch.bfloat16
        ):
            wk_wproj = bf16_gemm_dispatch(hidden_states, self._wk_wproj_weight, None)
        else:
            wk_wproj = F.linear(hidden_states, self._wk_wproj_weight)
        k_raw = wk_wproj[:, : self.head_dim]
        raw_weights = wk_wproj[:, self.head_dim : self.head_dim + self.n_heads]
        q_fp8, weights = fused_indexer_q_quant(
            q,
            raw_weights,
            n_heads_padded=n_heads_padded,
            weights_scale=self.weight_scale,
        )
        return q_fp8, weights, k_raw

    def forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q = self.wq_b(self.q_input_norm(hidden_states))[0].view(
            -1, self.n_heads, self.head_dim
        )
        k = self.k_norm(self.wk(hidden_states)[0])
        if self.apply_hadamard:
            q = rotate_activation(q)
            k = rotate_activation(k)

        q_fp8, q_scale = _quantize_fp8_pow2(q)
        k_fp8, k_scale = _quantize_fp8_pow2(k)

        weights = self.weights_proj(hidden_states)[0].float() * self.weight_scale
        weights = weights * q_scale.squeeze(-1)
        return q_fp8, weights, k_fp8, k_scale.squeeze(-1)


class Mistral5Attention(nn.Module):
    """NoPE MQA (n_kv_heads=1, head_dim=256) with optional multi-head FP8 DSA indexer."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        use_dsa: bool = True,
    ):
        super().__init__()
        tp_size = get_parallel().attn_tp_size
        self.head_dim = config.head_dim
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
        self.indexer = (
            Mistral5DSAIndexer(
                config, quant_config=quant_config, prefix=add_prefix("indexer", prefix)
            )
            if use_dsa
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

    def _backend_supports_dsa(self) -> bool:
        backend = get_attn_backend()
        full_backend = getattr(backend, "full_attn_backend", backend)
        return bool(getattr(full_backend, "supports_mistral5_dsa", False))

    def _forward_qkv(
        self,
        hidden_states: torch.Tensor,
        qkv: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if self.indexer is not None and self._backend_supports_dsa():
            if hidden_states.is_cuda and not self.indexer.apply_hadamard:
                q_fp8, weights, k_raw = self.indexer.forward_fused(hidden_states)
                return self.attn(
                    q,
                    k,
                    v,
                    forward_batch,
                    dsa_index_q_fp8=q_fp8,
                    dsa_index_weights=weights,
                    dsa_index_k_raw=k_raw,
                    dsa_index_k_norm_weight=self.indexer.k_norm.weight,
                    dsa_index_k_norm_bias=self.indexer.k_norm.bias,
                    dsa_index_k_norm_eps=self.indexer.k_norm.variance_epsilon,
                )
            q_fp8, weights, k_fp8, k_scale = self.indexer(hidden_states)
            return self.attn(
                q,
                k,
                v,
                forward_batch,
                dsa_index_q_fp8=q_fp8,
                dsa_index_weights=weights,
                dsa_index_k_fp8=k_fp8,
                dsa_index_k_scale=k_scale,
            )
        return self.attn(q, k, v, forward_batch)

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        skip_all_reduce: bool = False,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        out = self._forward_qkv(hidden_states, qkv, forward_batch)
        out, _ = self.o_proj(out, skip_all_reduce=skip_all_reduce)
        return out

    def forward_sp(
        self,
        local_hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        num_tokens: int,
        padded_tokens: int,
        tp_group,
        alt_stream: Optional[torch.cuda.Stream] = None,
        return_partial: bool = False,
    ) -> torch.Tensor:
        if (
            self.indexer is not None
            and self._backend_supports_dsa()
            and local_hidden_states.is_cuda
            and not self.indexer.apply_hadamard
            and local_hidden_states.dtype == torch.bfloat16
        ):
            # Token-wise indexer (q_input_norm + wq_b + wk_wproj + q_quant) is
            # 100% replicated: shard across TP ranks (4x less compute) and pack
            # its unpadded quantized outputs into one small uint8 AllGather.
            n_idx_heads = self.indexer.n_heads
            idx_dim = self.indexer.head_dim
            q_bytes = n_idx_heads * idx_dim
            w_bytes = n_idx_heads * 4
            k_bytes = idx_dim * 2
            local_t = local_hidden_states.shape[0]
            # Fork and join stay strictly inside one BCG segment (before self.attn).
            use_alt = alt_stream is not None

            def _run_local_indexer() -> torch.Tensor:
                q_fp8_l, wts_l, k_raw_l = self.indexer.forward_fused(
                    local_hidden_states, n_heads_padded=n_idx_heads
                )
                packed_l = torch.empty(
                    (local_t, q_bytes + w_bytes + k_bytes),
                    dtype=torch.uint8,
                    device=local_hidden_states.device,
                )
                packed_l[:, :q_bytes].copy_(
                    q_fp8_l.view(torch.uint8).view(local_t, q_bytes)
                )
                packed_l[:, q_bytes : q_bytes + w_bytes].copy_(
                    wts_l.view(torch.uint8).view(local_t, w_bytes)
                )
                packed_l[:, q_bytes + w_bytes :].copy_(
                    k_raw_l.contiguous().view(torch.uint8).view(local_t, k_bytes)
                )
                return packed_l

            if use_alt:
                current_stream = torch.cuda.current_stream()
                if not torch.cuda.is_current_stream_capturing():
                    local_hidden_states.record_stream(alt_stream)
                alt_stream.wait_stream(current_stream)
                with torch.cuda.stream(alt_stream):
                    packed_l = _run_local_indexer()
                _, qkv = sp_fused_all_gather_linear(
                    local_hidden_states, self.qkv_proj, num_tokens, tp_group
                )
                current_stream.wait_stream(alt_stream)
                if not torch.cuda.is_current_stream_capturing():
                    packed_l.record_stream(current_stream)
            else:
                packed_l = _run_local_indexer()
                _, qkv = sp_fused_all_gather_linear(
                    local_hidden_states, self.qkv_proj, num_tokens, tp_group
                )
            packed = _sp_all_gather(packed_l, num_tokens, tp_group)
            q_fp8 = (
                packed[:, :q_bytes]
                .contiguous()
                .view(torch.float8_e4m3fn)
                .view(num_tokens, n_idx_heads, idx_dim)
            )
            weights = (
                packed[:, q_bytes : q_bytes + w_bytes]
                .contiguous()
                .view(torch.float32)
                .view(num_tokens, n_idx_heads)
            )
            k_raw = (
                packed[:, q_bytes + w_bytes :]
                .contiguous()
                .view(torch.bfloat16)
                .view(num_tokens, idx_dim)
            )
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            out = self.attn(
                q,
                k,
                v,
                forward_batch,
                dsa_index_q_fp8=q_fp8,
                dsa_index_weights=weights,
                dsa_index_k_raw=k_raw,
                dsa_index_k_norm_weight=self.indexer.k_norm.weight,
                dsa_index_k_norm_bias=self.indexer.k_norm.bias,
                dsa_index_k_norm_eps=self.indexer.k_norm.variance_epsilon,
            )
            if return_partial:
                partial, _ = self.o_proj(out, skip_all_reduce=True)
                return partial
            return sp_fused_linear_reduce_scatter(
                out, self.o_proj, padded_tokens, tp_group
            )

        hidden_states, qkv = sp_fused_all_gather_linear(
            local_hidden_states, self.qkv_proj, num_tokens, tp_group
        )
        out = self._forward_qkv(hidden_states, qkv, forward_batch)
        if return_partial:
            partial, _ = self.o_proj(out, skip_all_reduce=True)
            return partial
        return sp_fused_linear_reduce_scatter(out, self.o_proj, padded_tokens, tp_group)


def route_score_space(
    *,
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    bias: torch.Tensor,
    routed_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Nano router_bias_space='score': topk(sigmoid(logits) + bias), weighted by
    unbiased sigmoid scores (optional fused routed_scale)."""
    del hidden_states
    if gating_output.is_cuda:
        return fused_sigmoid_bias_topk(
            gating_output,
            bias,
            topk=topk,
            routed_scale=routed_scale,
            bias_space="score",
            renormalize=renormalize,
        )
    scores = gating_output.float().sigmoid()
    topk_ids = torch.topk(scores + bias.float(), k=topk, dim=-1, sorted=False)[1]
    topk_weights = scores.gather(1, topk_ids)
    if renormalize:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    if routed_scale != 1.0:
        topk_weights = topk_weights * routed_scale
    return topk_weights, topk_ids.to(torch.int32)


def route_logit_space(
    *,
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    bias: torch.Tensor,
    routed_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flash router_bias_space='logit': topk(logits + bias), weighted by unbiased
    sigmoid scores (optional fused routed_scale)."""
    del hidden_states
    if gating_output.is_cuda:
        return fused_sigmoid_bias_topk(
            gating_output,
            bias,
            topk=topk,
            routed_scale=routed_scale,
            bias_space="logit",
            renormalize=renormalize,
        )
    logits = gating_output.float()
    topk_ids = torch.topk(logits + bias.float(), k=topk, dim=-1, sorted=False)[1]
    topk_weights = logits.gather(1, topk_ids).sigmoid()
    if renormalize:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    if routed_scale != 1.0:
        topk_weights = topk_weights * routed_scale
    return topk_weights, topk_ids.to(torch.int32)


def _check_clamped_relu2_backend() -> None:
    backend = get_moe_runner_backend()
    if (
        backend.is_triton()
        or backend.is_deep_gemm()
        or backend.is_flashinfer_cutedsl()
        or backend.is_humming()
        or backend.is_marlin()
    ):
        return
    raise ValueError(
        "Mistral 5 routed experts use soft-clamped squared ReLU; launch with "
        "--moe-runner-backend triton, deep_gemm, flashinfer_cutedsl, humming or "
        "marlin "
        f"(got {backend})."
    )


class Mistral5MoE(nn.Module):
    """Latent MoE: route at model width, run MXFP4 experts in latent space,
    RMSNorm the TP-reduced latent sum, project back, and add shared expert."""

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
        self._tiny_gate_max_tokens = tiny_router_gemm_max_tokens(
            num_experts=config.n_routed_experts,
            hidden_size=config.hidden_size,
            weight_dtype=self.gate.weight.dtype,
        )
        cuda_arch = current_arch().cuda
        if (
            self._tiny_gate_max_tokens > 0
            and cuda_arch is not None
            and cuda_arch.major >= 10
        ):
            self._tiny_gate_max_tokens = 128 if config.hidden_size <= 4096 else 64
        self._tiny_fc1_max_tokens = (
            64
            if (
                cuda_arch is not None
                and cuda_arch.major >= 10
                and config.moe_latent_size <= 768
                and can_use_tiny_gemm(config.moe_latent_size, config.hidden_size)
            )
            else 0
        )
        _check_clamped_relu2_backend()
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
        bias_space = getattr(config, "moe_router_bias_space", "score")
        if bias_space == "score":
            routing_fn = route_score_space
        elif bias_space == "logit":
            routing_fn = route_logit_space
        else:
            raise ValueError(
                f"Unsupported moe_router_bias_space={bias_space!r}; "
                "expected 'score' or 'logit'."
            )
        # Fold routed_scaling_factor directly into fused_sigmoid_bias_topk when
        # the MoE backend skips post-combine scaling, avoiding TopK's separate
        # elementwise multiply kernel on topk_weights.
        fused_routed_scale = (
            self.routed_scaling_factor
            if self.experts.should_fuse_routed_scaling_factor_in_topk
            else 1.0
        )
        self.topk = TopK(
            top_k=config.num_experts_per_tok,
            layer_id=layer_id,
            renormalize=config.num_experts_per_tok > 1,
            scoring_func="sigmoid",
            custom_routing_function=functools.partial(
                routing_fn,
                bias=self.gate.e_score_correction_bias,
                routed_scale=fused_routed_scale,
            ),
            routed_scaling_factor=self.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=False,
        )
        self.topk.bind_runner_backend(
            self.experts.runner_backend,
            routing_method_type=self.experts.routing_method_type,
        )
        # Latent down/up projections are unquantized BF16 on both Nano and Flash.
        self.fc1_latent_proj = ReplicatedLinear(
            config.hidden_size,
            config.moe_latent_size,
            bias=False,
            quant_config=None,
            prefix=add_prefix("fc1_latent_proj", prefix),
        )
        self.fc2_norm = (
            RMSNorm(config.moe_latent_size, eps=config.rms_norm_eps)
            if getattr(config, "expert_latent_rms_norm", True)
            else nn.Identity()
        )
        self.fc2_latent_proj = ReplicatedLinear(
            config.moe_latent_size,
            config.hidden_size,
            bias=False,
            quant_config=None,
            prefix=add_prefix("fc2_latent_proj", prefix),
        )
        self.shared_experts = Mistral5MLP(
            config,
            intermediate_size=config.moe_shared_expert_intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("shared_experts", prefix),
            parallel_group="attn_tp",
        )
        self.reduce_routed = get_parallel().tp_size > 1
        self.gather_tokens = get_parallel().attn_dp_size > 1

    def forward(
        self,
        routed_input: torch.Tensor,
        shared_input: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if not self.gather_tokens:
            return self._forward(routed_input, shared_input)
        # Under attn-DP, gather routed_input exactly once on every rank (active
        # or idle — avoids idle empty-tensor identity mismatch deadlock on MTP
        # shortcut MoE) and run shared_experts locally on the attn_tp group.
        routed_global = _gather_dp_tokens(routed_input, forward_batch)
        routed_out = self.finish_routed(self.forward_routed_local(routed_global))
        local = get_local_dp_buffer(get_parallel().tp_group)
        dp_scatter(
            local_tokens=local, global_tokens=routed_out, forward_batch=forward_batch
        )
        if forward_batch.forward_mode.is_idle():
            return local
        return local + self.shared_experts(shared_input)

    def forward_routed_local(self, routed_input: torch.Tensor) -> torch.Tensor:
        """Compute local routed-expert output without TP/EP reduction (safe on alt stream)."""
        if (
            routed_input.is_cuda
            and routed_input.dtype == torch.bfloat16
            and 0 < routed_input.shape[0] <= self._tiny_gate_max_tokens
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
            self._tiny_fc1_max_tokens > 0
            and routed_input.is_cuda
            and routed_input.dtype == torch.bfloat16
            and self.fc1_latent_proj.weight.dtype == torch.bfloat16
            and 16 < routed_input.shape[0] <= self._tiny_fc1_max_tokens
            and not batch_invariant_or_deterministic()
        ):
            latent = tiny_gemm_bf16(
                routed_input.contiguous(), self.fc1_latent_proj.weight
            )
        else:
            latent, _ = self.fc1_latent_proj(routed_input)
        return self.experts(latent, topk_output)

    def finish_routed(self, routed_local: torch.Tensor) -> torch.Tensor:
        """Reduce local routed-expert partials and project out of the latent space."""
        routed = (
            tensor_model_parallel_all_reduce(routed_local)
            if self.reduce_routed
            else routed_local
        )
        out, _ = self.fc2_latent_proj(self.fc2_norm(routed))
        return out

    def finish_routed_and_shared(
        self, routed_local: torch.Tensor, shared_partial: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack routed-latent and shared-expert TP partials into a single AllReduce."""
        if self.reduce_routed and routed_local.dtype == shared_partial.dtype:
            n_r = routed_local.numel()
            packed = torch.cat(
                [routed_local.reshape(-1), shared_partial.reshape(-1)], dim=0
            )
            packed = tensor_model_parallel_all_reduce(packed)
            routed = packed[:n_r].view_as(routed_local)
            shared_out = packed[n_r:].view_as(shared_partial)
        elif self.reduce_routed:
            routed = tensor_model_parallel_all_reduce(routed_local)
            shared_out = tensor_model_parallel_all_reduce(shared_partial)
        else:
            routed = routed_local
            shared_out = shared_partial
        routed_out, _ = self.fc2_latent_proj(self.fc2_norm(routed))
        return routed_out, shared_out

    def _forward(
        self, routed_input: torch.Tensor, shared_input: torch.Tensor
    ) -> torch.Tensor:
        routed_local = self.forward_routed_local(routed_input)
        shared_partial = self.shared_experts(
            shared_input, skip_all_reduce=self.reduce_routed
        )
        routed_out, shared_out = self.finish_routed_and_shared(
            routed_local, shared_partial
        )
        return routed_out + shared_out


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
# Decoder blocks
# ---------------------------------------------------------------------------


def _build_mixer(
    config: PretrainedConfig,
    layer_type: str,
    layer_id: int,
    quant_config: Optional[QuantizationConfig],
    prefix: str,
) -> nn.Module:
    if layer_type in GDP_LAYER_TYPES:
        return Mistral5GDPMixer(
            config, layer_id, quant_config, prefix=add_prefix("mixer", prefix)
        )
    return Mistral5Attention(
        config, layer_id, quant_config, prefix=add_prefix("self_attn", prefix)
    )


class Mistral5SingleBranchLayer(nn.Module):
    """Standalone GDP ('M'), dense MLP ('-'), or full attention ('*') block."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_type: str,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.layer_type = layer_type
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.residual_connection = Mistral5WideResidualConnection(config)
        self.is_mlp = layer_type == "mlp"
        if self.is_mlp:
            self.mlp = Mistral5MLP(
                config,
                intermediate_size=config.intermediate_size,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
                parallel_group="attn_tp",
            )
        elif layer_type == "linear_attention":
            self.mixer = Mistral5GDPMixer(
                config, layer_id, quant_config, prefix=add_prefix("mixer", prefix)
            )
        elif layer_type == "full_attention":
            self.self_attn = Mistral5Attention(
                config, layer_id, quant_config, prefix=add_prefix("self_attn", prefix)
            )
        else:
            raise ValueError(f"Unsupported single-branch layer_type={layer_type!r}.")

    def read_spec(self) -> _WideReadSpec:
        return (
            (
                self.residual_connection.read_weight,
                self.input_layernorm.weight,
                self.input_layernorm.variance_epsilon,
            ),
        )

    def forward_fused(
        self,
        streams: torch.Tensor,
        branch_input: torch.Tensor | Mxfp8SwizzledInput,
        next_spec: _WideReadSpec,
        forward_batch: ForwardBatch,
        *,
        ar_comm=None,
        quantize1: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | Mxfp8SwizzledInput | tuple[torch.Tensor, torch.Tensor],
    ]:
        skip_ar = ar_comm is not None
        if self.is_mlp:
            update = self.mlp(branch_input, skip_all_reduce=skip_ar)
        elif self.layer_type == "linear_attention":
            update = self.mixer(branch_input, forward_batch, skip_all_reduce=skip_ar)
        else:
            update = self.self_attn(
                branch_input, forward_batch, skip_all_reduce=skip_ar
            )
        return _wide_write_and_read_spec(
            streams,
            update,
            self.residual_connection,
            next_spec,
            ar_comm=ar_comm,
            quantize1=quantize1,
        )

    def forward_fused_sp(
        self,
        streams: torch.Tensor,
        branch_input_local: torch.Tensor,
        next_spec: _WideReadSpec,
        forward_batch: ForwardBatch,
        *,
        num_tokens: int,
        padded_tokens: int,
        tp_group,
    ) -> tuple[torch.Tensor, torch.Tensor | tuple[torch.Tensor, torch.Tensor]]:
        if self.is_mlp:
            update_local = self.mlp.forward_sp(
                branch_input_local,
                num_tokens=num_tokens,
                padded_tokens=padded_tokens,
                tp_group=tp_group,
            )
        elif self.layer_type == "linear_attention":
            update_local = self.mixer.forward_sp(
                branch_input_local,
                forward_batch,
                num_tokens=num_tokens,
                padded_tokens=padded_tokens,
                tp_group=tp_group,
            )
        else:
            update_local = self.self_attn.forward_sp(
                branch_input_local,
                forward_batch,
                num_tokens=num_tokens,
                padded_tokens=padded_tokens,
                tp_group=tp_group,
            )
        return _wide_write_and_read_spec(
            streams, update_local, self.residual_connection, next_spec
        )

    def forward(
        self, streams: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_idle():
            return streams
        branch_input = self.input_layernorm(self.residual_connection.read(streams))
        if self.is_mlp:
            update = self.mlp(branch_input)
        elif self.layer_type == "linear_attention":
            update = self.mixer(branch_input, forward_batch)
        else:
            update = self.self_attn(branch_input, forward_batch)
        return self.residual_connection.write(streams, update)


class Mistral5ShortcutMoELayer(nn.Module):
    """Fused mixer (GDP or DSA-MQA) + Latent Shortcut MoE block.

    Routed experts read the pre-mixer wide residual streams via
    ``shortcut_read`` + ``shortcut_input_layernorm``; the shared expert reads
    the post-mixer wide residual streams via ``moe_residual_connection.read`` +
    ``pre_moe_layernorm``.
    """

    def __init__(
        self,
        config: PretrainedConfig,
        layer_type: str,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        alt_stream: Optional[torch.cuda.Stream] = None,
    ):
        super().__init__()
        self.layer_type = layer_type
        self.alt_stream = alt_stream
        self.shortcut_read = Mistral5WideResidualRead(config)
        self.shortcut_input_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer_residual_connection = Mistral5WideResidualConnection(config)
        self.pre_moe_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.moe = Mistral5MoE(
            config, layer_id, quant_config, prefix=add_prefix("moe", prefix)
        )
        self.moe_residual_connection = Mistral5WideResidualConnection(config)
        self.uses_gdp = layer_type == "shortcut_moe_gdp"
        mixer = _build_mixer(config, layer_type, layer_id, quant_config, prefix)
        if self.uses_gdp:
            self.mixer = mixer
        else:
            self.self_attn = mixer

    def read_spec(self) -> _WideReadSpec:
        return (
            (
                self.shortcut_read.read_weight,
                self.shortcut_input_layernorm.weight,
                self.shortcut_input_layernorm.variance_epsilon,
            ),
            (
                self.mixer_residual_connection.read_weight,
                self.input_layernorm.weight,
                self.input_layernorm.variance_epsilon,
            ),
        )

    def _write_mixer_read_shared(
        self,
        streams: torch.Tensor,
        mixer_out: torch.Tensor,
        *,
        ar_comm=None,
    ) -> tuple[torch.Tensor, torch.Tensor | Mxfp8SwizzledInput]:
        use_mxfp8 = (
            streams.is_cuda
            and self.pre_moe_layernorm.weight.dtype == torch.bfloat16
            and self.pre_moe_layernorm.weight.shape[0] % 32 == 0
            and accepts_mxfp8_swizzled_input(self.moe.shared_experts.up_proj)
            and not batch_invariant_or_deterministic()
        )
        if ar_comm is not None:
            hidden_size = mixer_out.shape[1]
            use_mxfp8 = use_mxfp8 and hidden_size % 128 == 0
            streams, out1, q1, sf1, _ = fused_all_reduce.push.all_reduce_wide_residual(
                ar_comm,
                mixer_out,
                streams,
                self.mixer_residual_connection.write_weight,
                self.mixer_residual_connection.retention,
                self.moe_residual_connection.read_weight,
                self.pre_moe_layernorm.weight,
                self.pre_moe_layernorm.variance_epsilon,
                cluster_size=_wide_ar_cluster_size(hidden_size),
                two_shot=_wide_ar_two_shot(
                    ar_comm.world_size, hidden_size, mixer_out.shape[0]
                ),
                store_normed1=not use_mxfp8,
                quantize1=use_mxfp8,
                inplace=True,
            )
            return streams, Mxfp8SwizzledInput(q1, sf1) if use_mxfp8 else out1
        if use_mxfp8 and 0 < streams.shape[0] <= 512:
            streams, q, sf = wide_residual_write_read_rmsnorm_mxfp8(
                streams,
                mixer_out,
                self.mixer_residual_connection.write_weight,
                self.mixer_residual_connection.retention,
                self.moe_residual_connection.read_weight,
                self.pre_moe_layernorm.weight,
                self.pre_moe_layernorm.variance_epsilon,
                inplace=True,
            )
            return streams, Mxfp8SwizzledInput(q, sf)
        return wide_residual_write_read_rmsnorm(
            streams,
            mixer_out,
            self.mixer_residual_connection.write_weight,
            self.mixer_residual_connection.retention,
            self.moe_residual_connection.read_weight,
            self.pre_moe_layernorm.weight,
            self.pre_moe_layernorm.variance_epsilon,
            inplace=True,
        )

    def forward_fused(
        self,
        streams: torch.Tensor,
        pre_inputs: tuple[torch.Tensor, torch.Tensor],
        next_spec: _WideReadSpec,
        forward_batch: ForwardBatch,
        *,
        ar_comm=None,
        quantize1: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | Mxfp8SwizzledInput | tuple[torch.Tensor, torch.Tensor],
    ]:
        routed_input, mixer_input = pre_inputs
        mixer = self.mixer if self.uses_gdp else self.self_attn
        if (
            self.alt_stream is not None
            and not self.moe.gather_tokens
            and not is_in_breakable_cuda_graph()
        ):
            current_stream = torch.cuda.current_stream()
            routed_input.record_stream(self.alt_stream)
            self.alt_stream.wait_stream(current_stream)
            with torch.cuda.stream(self.alt_stream):
                routed_local = self.moe.forward_routed_local(routed_input)
            if ar_comm is not None:
                mixer_partial = mixer(mixer_input, forward_batch, skip_all_reduce=True)
                streams, shared_input = self._write_mixer_read_shared(
                    streams, mixer_partial, ar_comm=ar_comm
                )
                # Strict push-workspace order across all TP ranks:
                # mixer AR -> routed_local AR (overlapped with shared_experts) -> shared AR.
                ev_mixer_ar = torch.cuda.Event()
                ev_mixer_ar.record(current_stream)
                shared_partial = self.moe.shared_experts(
                    shared_input, skip_all_reduce=True
                )
                with torch.cuda.stream(self.alt_stream):
                    self.alt_stream.wait_event(ev_mixer_ar)
                    routed_out = self.moe.finish_routed(routed_local)
                current_stream.wait_stream(self.alt_stream)
                routed_out.record_stream(current_stream)
                return _wide_write_and_read_spec(
                    streams,
                    shared_partial,
                    self.moe_residual_connection,
                    next_spec,
                    extra_update=routed_out,
                    ar_comm=ar_comm,
                    quantize1=quantize1,
                )
            mixer_out = mixer(mixer_input, forward_batch)
            streams, shared_input = self._write_mixer_read_shared(streams, mixer_out)
            shared_partial = self.moe.shared_experts(
                shared_input, skip_all_reduce=self.moe.reduce_routed
            )
            current_stream.wait_stream(self.alt_stream)
            routed_local.record_stream(current_stream)
            routed_out, shared_out = self.moe.finish_routed_and_shared(
                routed_local, shared_partial
            )
            return _wide_write_and_read_spec(
                streams,
                routed_out,
                self.moe_residual_connection,
                next_spec,
                extra_update=shared_out,
                quantize1=quantize1,
            )
        if ar_comm is not None and not self.moe.gather_tokens:
            mixer_partial = mixer(mixer_input, forward_batch, skip_all_reduce=True)
            streams, shared_input = self._write_mixer_read_shared(
                streams, mixer_partial, ar_comm=ar_comm
            )
            routed_out = self.moe.finish_routed(
                self.moe.forward_routed_local(routed_input)
            )
            shared_partial = self.moe.shared_experts(shared_input, skip_all_reduce=True)
            return _wide_write_and_read_spec(
                streams,
                shared_partial,
                self.moe_residual_connection,
                next_spec,
                extra_update=routed_out,
                ar_comm=ar_comm,
                quantize1=quantize1,
            )
        mixer_out = mixer(mixer_input, forward_batch)
        streams, shared_input = self._write_mixer_read_shared(streams, mixer_out)
        if not self.moe.gather_tokens:
            routed_local = self.moe.forward_routed_local(routed_input)
            shared_partial = self.moe.shared_experts(
                shared_input, skip_all_reduce=self.moe.reduce_routed
            )
            routed_out, shared_out = self.moe.finish_routed_and_shared(
                routed_local, shared_partial
            )
            return _wide_write_and_read_spec(
                streams,
                routed_out,
                self.moe_residual_connection,
                next_spec,
                extra_update=shared_out,
                quantize1=quantize1,
            )
        update = self.moe(routed_input, shared_input, forward_batch)
        return _wide_write_and_read_spec(
            streams,
            update,
            self.moe_residual_connection,
            next_spec,
            quantize1=quantize1,
        )

    def forward_fused_sp(
        self,
        streams: torch.Tensor,
        pre_inputs: tuple[torch.Tensor, torch.Tensor],
        next_spec: _WideReadSpec,
        forward_batch: ForwardBatch,
        *,
        num_tokens: int,
        padded_tokens: int,
        tp_group,
    ) -> tuple[torch.Tensor, torch.Tensor | tuple[torch.Tensor, torch.Tensor]]:
        routed_input_local, mixer_input_local = pre_inputs
        mixer = self.mixer if self.uses_gdp else self.self_attn
        # Every fork/join below stays strictly within a single BCG segment
        # (never spanning mixer.attn's graph break), so alt_stream is safe
        # during both eager prefill and breakable prefill CUDA-graph capture.
        use_alt = self.alt_stream is not None
        current_stream = torch.cuda.current_stream() if use_alt else None

        def _run_router_and_fc1():
            router_logits_l = torch.mm(
                routed_input_local, self.moe.gate.weight.t(), out_dtype=torch.float32
            )
            topk_l = self.moe.topk(routed_input_local, router_logits_l)
            latent_l, _ = self.moe.fc1_latent_proj(routed_input_local)
            return router_logits_l, topk_l, latent_l

        if use_alt:
            # Run mixer compute (with its BCG break) first, then overlap pure
            # local router+topk+fc1 (~95 us, tiny alloc) on alt_stream with
            # mixer's ~270 us NCCL ReduceScatter + wide-residual update.
            if self.uses_gdp:
                mixer_partial = mixer.forward_sp(
                    mixer_input_local,
                    forward_batch,
                    num_tokens=num_tokens,
                    padded_tokens=padded_tokens,
                    tp_group=tp_group,
                    return_partial=True,
                )
            else:
                mixer_partial = mixer.forward_sp(
                    mixer_input_local,
                    forward_batch,
                    num_tokens=num_tokens,
                    padded_tokens=padded_tokens,
                    tp_group=tp_group,
                    alt_stream=self.alt_stream,
                    return_partial=True,
                )
            capturing = torch.cuda.is_current_stream_capturing()
            if not capturing:
                routed_input_local.record_stream(self.alt_stream)
            self.alt_stream.wait_stream(current_stream)
            with torch.cuda.stream(self.alt_stream):
                router_logits_local, topk_local, latent_local = _run_router_and_fc1()
            mixer_local = _sp_reduce_scatter(mixer_partial, padded_tokens, tp_group)
            streams, shared_input_local = wide_residual_write_read_rmsnorm(
                streams,
                mixer_local,
                self.mixer_residual_connection.write_weight,
                self.mixer_residual_connection.retention,
                self.moe_residual_connection.read_weight,
                self.pre_moe_layernorm.weight,
                self.pre_moe_layernorm.variance_epsilon,
                inplace=True,
            )
            current_stream.wait_stream(self.alt_stream)
            if not capturing:
                router_logits_local.record_stream(current_stream)
                latent_local.record_stream(current_stream)
                if type(topk_local) is StandardTopKOutput:
                    topk_local.topk_weights.record_stream(current_stream)
                    topk_local.topk_ids.record_stream(current_stream)
        else:
            mixer_local = mixer.forward_sp(
                mixer_input_local,
                forward_batch,
                num_tokens=num_tokens,
                padded_tokens=padded_tokens,
                tp_group=tp_group,
            )
            streams, shared_input_local = wide_residual_write_read_rmsnorm(
                streams,
                mixer_local,
                self.mixer_residual_connection.write_weight,
                self.mixer_residual_connection.retention,
                self.moe_residual_connection.read_weight,
                self.pre_moe_layernorm.weight,
                self.pre_moe_layernorm.variance_epsilon,
                inplace=True,
            )
            router_logits_local, topk_local, latent_local = _run_router_and_fc1()

        if type(topk_local) is StandardTopKOutput:
            if (
                topk_local.topk_weights.dtype == torch.float32
                and topk_local.topk_ids.dtype == torch.int32
                and latent_local.dtype == torch.bfloat16
            ):
                k = topk_local.topk_ids.shape[-1]
                latent_dim = latent_local.shape[-1]
                packed_tk = torch.cat(
                    [topk_local.topk_weights.view(torch.int32), topk_local.topk_ids],
                    dim=-1,
                )
                packed_all = _sp_all_gather(
                    torch.cat([latent_local, packed_tk.view(torch.bfloat16)], dim=-1),
                    num_tokens,
                    tp_group,
                )
                latent = packed_all[:, :latent_dim].contiguous()
                tk_all = packed_all[:, latent_dim:].contiguous().view(torch.int32)
                topk_weights = tk_all[:, :k].contiguous().view(torch.float32)
                topk_ids = tk_all[:, k:].contiguous()
            else:
                latent = _sp_all_gather(latent_local, num_tokens, tp_group)
                topk_weights = _sp_all_gather(
                    topk_local.topk_weights, num_tokens, tp_group
                )
                topk_ids = _sp_all_gather(topk_local.topk_ids, num_tokens, tp_group)
            topk_output = StandardTopKOutput(
                topk_weights, topk_ids, topk_local.router_logits
            )
        else:
            latent = _sp_all_gather(latent_local, num_tokens, tp_group)
            router_logits = _sp_all_gather(router_logits_local, num_tokens, tp_group)
            topk_output = self.moe.topk(latent, router_logits)

        shared = self.moe.shared_experts
        # If shared.up_proj is narrow enough to skip symm_mem AG+MM (e.g.
        # Flash N=2816 < 4096), shared.down_proj (K=N) skips MM+RS too, so
        # pure Compute || NVLink overlap wins cleanly over serial NCCL.
        can_overlap_shared = use_alt and not can_sp_fused_all_gather_linear(
            shared_input_local, shared.up_proj, tp_group
        )
        if can_overlap_shared:
            # Strict Compute || NVLink overlap keeping heavy MoE/MLP workspace
            # allocations on main_stream (preventing alt_stream allocator pool
            # bloat during 74-bucket BCG capture) and strictly serializing all
            # NCCL collectives via fork/join barriers:
            # 1) main: routed MoE compute  || alt: AG(shared_input_local)
            # 2) main: shared_experts MLP  || alt: RS(routed_partial)
            # 3) main: RS(shared_partial)  || alt: fc2_norm+fc2_latent
            capturing = torch.cuda.is_current_stream_capturing()
            if not capturing:
                shared_input_local.record_stream(self.alt_stream)
            self.alt_stream.wait_stream(current_stream)
            with torch.cuda.stream(self.alt_stream):
                shared_input = _sp_all_gather(shared_input_local, num_tokens, tp_group)
            routed_partial = self.moe.experts(latent, topk_output)
            current_stream.wait_stream(self.alt_stream)
            if not capturing:
                shared_input.record_stream(current_stream)

            if not capturing:
                routed_partial.record_stream(self.alt_stream)
            self.alt_stream.wait_stream(current_stream)
            with torch.cuda.stream(self.alt_stream):
                routed_local = _sp_reduce_scatter(
                    routed_partial, padded_tokens, tp_group
                )
            shared_up, _ = shared.up_proj(shared_input)
            shared_act = shared._activate(shared_up)
            shared_partial, _ = shared.down_proj(shared_act, skip_all_reduce=True)
            current_stream.wait_stream(self.alt_stream)
            if not capturing:
                routed_local.record_stream(current_stream)

            if not capturing:
                routed_local.record_stream(self.alt_stream)
            self.alt_stream.wait_stream(current_stream)
            with torch.cuda.stream(self.alt_stream):
                routed_out_local, _ = self.moe.fc2_latent_proj(
                    self.moe.fc2_norm(routed_local)
                )
            shared_out_local = _sp_reduce_scatter(
                shared_partial, padded_tokens, tp_group
            )
            current_stream.wait_stream(self.alt_stream)
            if not capturing:
                routed_out_local.record_stream(current_stream)
        else:
            routed_partial = self.moe.experts(latent, topk_output)
            routed_local = _sp_reduce_scatter(routed_partial, padded_tokens, tp_group)
            routed_out_local, _ = self.moe.fc2_latent_proj(
                self.moe.fc2_norm(routed_local)
            )
            shared_out_local = shared.forward_sp(
                shared_input_local,
                num_tokens=num_tokens,
                padded_tokens=padded_tokens,
                tp_group=tp_group,
            )

        return _wide_write_and_read_spec(
            streams,
            routed_out_local,
            self.moe_residual_connection,
            next_spec,
            extra_update=shared_out_local,
        )

    def forward(
        self, streams: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        routed_input = self.shortcut_input_layernorm(self.shortcut_read(streams))
        mixer_input = self.input_layernorm(self.mixer_residual_connection.read(streams))
        mixer = self.mixer if self.uses_gdp else self.self_attn
        is_idle = forward_batch.forward_mode.is_idle()
        if (
            self.alt_stream is not None
            and not is_idle
            and not self.moe.gather_tokens
            and not is_in_breakable_cuda_graph()
        ):
            # Overlap local routed-MoE compute on alt_stream concurrently with
            # mixer (GDP/DSA + TP AllReduce) and shared_experts on main stream.
            current_stream = torch.cuda.current_stream()
            routed_input.record_stream(self.alt_stream)
            self.alt_stream.wait_stream(current_stream)
            with torch.cuda.stream(self.alt_stream):
                routed_local = self.moe.forward_routed_local(routed_input)
            streams = self.mixer_residual_connection.write(
                streams, mixer(mixer_input, forward_batch)
            )
            shared_input = self.pre_moe_layernorm(
                self.moe_residual_connection.read(streams)
            )
            shared_out = self.moe.shared_experts(shared_input)
            current_stream.wait_stream(self.alt_stream)
            routed_local.record_stream(current_stream)
            update = self.moe.finish_routed(routed_local) + shared_out
            return self.moe_residual_connection.write(streams, update)
        if not is_idle:
            streams = self.mixer_residual_connection.write(
                streams, mixer(mixer_input, forward_batch)
            )
        shared_input = self.pre_moe_layernorm(
            self.moe_residual_connection.read(streams)
        )
        update = self.moe(routed_input, shared_input, forward_batch)
        return self.moe_residual_connection.write(streams, update)


class Mistral5MTPDecoderLayer(nn.Module):
    """Single-residual DSA-MQA + Latent MoE layer for the built-in MTP draft.

    When ``shortcut_moe=True`` (Nano), routed experts read pre-attention state
    via ``shortcut_input_layernorm`` while the shared expert reads post-attention
    state via ``pre_moe_layernorm``. When ``shortcut_moe=False`` (Flash), both
    branches read the post-attention state.
    """

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        *,
        shortcut_moe: bool = False,
        use_dsa: bool = False,
    ):
        super().__init__()
        self.shortcut_moe = shortcut_moe
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Mistral5Attention(
            config,
            layer_id,
            quant_config,
            prefix=add_prefix("self_attn", prefix),
            use_dsa=use_dsa,
        )
        if shortcut_moe:
            self.shortcut_input_layernorm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
        self.pre_moe_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.moe = Mistral5MoE(
            config, layer_id, quant_config, prefix=add_prefix("moe", prefix)
        )

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        routed_input = (
            self.shortcut_input_layernorm(hidden_states) if self.shortcut_moe else None
        )
        if not forward_batch.forward_mode.is_idle():
            hidden_states = hidden_states + self.self_attn(
                self.input_layernorm(hidden_states), forward_batch
            )
        shared_input = self.pre_moe_layernorm(hidden_states)
        if routed_input is None:
            routed_input = shared_input
        return hidden_states + self.moe(routed_input, shared_input, forward_batch)


# ---------------------------------------------------------------------------
# Text backbone & VLM adapter
# ---------------------------------------------------------------------------


class Mistral5TextModel(nn.Module):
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
        self._alt_stream = (
            torch.cuda.Stream()
            if torch.cuda.is_available()
            and get_parallel().attn_dp_size == 1
            and get_moe_a2a_backend().is_none()
            else None
        )
        layers = []
        for layer_id, layer_type in enumerate(config.layer_types):
            if layer_type in MOE_LAYER_TYPES:
                layers.append(
                    Mistral5ShortcutMoELayer(
                        config,
                        layer_type,
                        layer_id,
                        quant_config,
                        prefix=add_prefix(f"layers.{layer_id}", prefix),
                        alt_stream=self._alt_stream,
                    )
                )
            else:
                layers.append(
                    Mistral5SingleBranchLayer(
                        config,
                        layer_type,
                        layer_id,
                        quant_config,
                        prefix=add_prefix(f"layers.{layer_id}", prefix),
                    )
                )
        self.layers = nn.ModuleList(layers)
        self.residual_readout = Mistral5WideResidualRead(config)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._ar_lease = _request_mistral5_ar_workspace(config.hidden_size)
        self._ar_comm = None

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
        num_tokens, hidden_size = input_embeds.shape
        if (
            not (0 < num_tokens <= _MISTRAL5_AR_MAX_TOKENS)
            or num_tokens * hidden_size * 2 > lease.request.push_slot_bytes
        ):
            return None
        tp_group = get_parallel().tp_group
        if (
            tp_group.ca_comm is None
            or tp_group.ca_comm.disabled
            or tp_group._can_use_flashinfer_allreduce(input_embeds)
            or tp_group._resolve_outplace_all_reduce_method(input_embeds) != "ca"
        ):
            return None
        if self._ar_comm is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            self._ar_comm = lease.get_communicator()
        return self._ar_comm

    @staticmethod
    def _layer_accepts_mxfp8_input(layer: nn.Module) -> bool:
        return (
            isinstance(layer, Mistral5SingleBranchLayer)
            and layer.is_mlp
            and layer.input_layernorm.weight.dtype == torch.bfloat16
            and layer.input_layernorm.weight.shape[0] % 128 == 0
            and accepts_mxfp8_swizzled_input(layer.mlp.up_proj)
            and not batch_invariant_or_deterministic()
        )

    def finalize_weights(self) -> None:
        """Refresh precomputed wide-residual and GDP decay-clamp buffers after weight load."""
        for module in self.modules():
            if hasattr(module, "refresh_cached_weights"):
                module.refresh_cached_weights()
        if (
            self._ar_lease is not None
            and self._ar_comm is None
            and not torch.cuda.is_current_stream_capturing()
        ):
            self._ar_comm = self._ar_lease.get_communicator()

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
        if (
            input_embeds.is_cuda
            and self.num_streams == 3
            and self.layers
            and not forward_batch.forward_mode.is_idle()
        ):
            final_spec: _WideReadSpec = (
                (
                    self.residual_readout.read_weight,
                    self.norm.weight,
                    self.norm.variance_epsilon,
                ),
            )
            layer_specs = [layer.read_spec() for layer in self.layers]
            layer_specs.append(final_spec)
            parallel = get_parallel()
            num_tokens = input_embeds.shape[0]
            if (
                parallel.tp_size > 1
                and parallel.attn_dp_size == 1
                and num_tokens >= _SP_RESIDUAL_MIN_TOKENS
            ):
                tp_group = parallel.tp_group
                tp_size = parallel.tp_size
                tp_rank = parallel.tp_rank
                sp_pad = (-num_tokens) % tp_size
                padded_tokens = num_tokens + sp_pad
                local_tokens = padded_tokens // tp_size
                start = tp_rank * local_tokens
                end = start + local_tokens
                if end <= num_tokens:
                    local_embeds = input_embeds[start:end]
                else:
                    local_embeds = F.pad(
                        input_embeds[start:num_tokens],
                        (0, 0, 0, end - num_tokens),
                    )
                streams = local_embeds.repeat(1, self.num_streams).float()
                cur_in = _wide_read_spec(streams, layer_specs[0])
                for idx, layer in enumerate(self.layers):
                    streams, cur_in = layer.forward_fused_sp(
                        streams,
                        cur_in,
                        layer_specs[idx + 1],
                        forward_batch,
                        num_tokens=num_tokens,
                        padded_tokens=padded_tokens,
                        tp_group=tp_group,
                    )
                return _sp_all_gather(cur_in, num_tokens, tp_group)
            ar_comm = self._prepare_ar_comm(input_embeds)
            streams = input_embeds.repeat(1, self.num_streams).float()
            cur_in = _wide_read_spec(streams, layer_specs[0])
            num_layers = len(self.layers)
            for idx, layer in enumerate(self.layers):
                quantize1 = idx + 1 < num_layers and self._layer_accepts_mxfp8_input(
                    self.layers[idx + 1]
                )
                streams, cur_in = layer.forward_fused(
                    streams,
                    cur_in,
                    layer_specs[idx + 1],
                    forward_batch,
                    ar_comm=ar_comm,
                    quantize1=quantize1,
                )
            return cur_in
        streams = input_embeds.repeat(1, self.num_streams).float()
        for layer in self.layers:
            streams = layer(streams, forward_batch)
        return self.norm(self.residual_readout(streams))


class Mistral5VisionLanguageAdapter(nn.Module):
    """2-layer MLP projector matching checkpoint keys ``w_in.weight`` / ``w_out.weight``
    with optional tanh-approximated GELU (``projector_gelu_tanh_approximate``)."""

    def __init__(
        self,
        vision_hidden_size: int,
        text_hidden_size: int,
        *,
        bias: bool = False,
        gelu_tanh_approximate: bool = True,
    ):
        super().__init__()
        self.w_in = nn.Linear(vision_hidden_size, text_hidden_size, bias=bias)
        self.w_out = nn.Linear(text_hidden_size, text_hidden_size, bias=bias)
        self.gelu_approximate = "tanh" if gelu_tanh_approximate else "none"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_out(F.gelu(self.w_in(x), approximate=self.gelu_approximate))


def _check_parallel_layout() -> None:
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
            f"Mistral 5 does not support {', '.join(unsupported)}."
        )


def _extract_vision_args(config: PretrainedConfig) -> VisionEncoderArgs:
    vc_dict = config.vision_config.to_dict()
    if vc_dict.get("rope_parameters"):
        vc_dict["rope_theta"] = vc_dict["rope_parameters"].get("rope_theta")
    vc_dict.setdefault("image_token_id", getattr(config, "image_token_id", 10))
    vc_dict.setdefault("spatial_merge_size", getattr(config, "spatial_merge_size", 2))
    vc_dict.setdefault("add_pre_mm_projector_layer_norm", True)
    vc_dict.setdefault("mm_projector_id", PATCH_MERGE)
    vc_dict.setdefault("adapter_bias", False)
    allowed = {f.name for f in fields(VisionEncoderArgs)}
    return VisionEncoderArgs(**{k: v for k, v in vc_dict.items() if k in allowed})


# ---------------------------------------------------------------------------
# Weight loading shared across CausalLM, ConditionalGeneration, and MTP
# ---------------------------------------------------------------------------


_WIDE_CONN_MAP = {
    "reader.read_logit": "read_logit",
    "writer.write_logit": "write_logit",
    "writer.discount.retention_logit": "retention_logit",
}


def _load_linear_tensor(
    params_dict: dict[str, nn.Parameter],
    loaded: set[str],
    module_prefix: str,
    tensor_suffix: str,
    loaded_weight: torch.Tensor,
    shard_id: Optional[str] = None,
) -> None:
    """Load a linear weight or Nano ``qscale_weight`` into *module_prefix*."""
    if tensor_suffix == "qscale_weight":
        target = f"{module_prefix}.weight_scale_inv"
        if target not in params_dict:
            # BF16 dense execution mode (e.g. SGLANG_MISTRAL5_NANO_DENSE_BF16=1)
            # uses full-scale BF16 weights directly and ignores qscale_weight.
            return
    elif tensor_suffix == "weight":
        target = f"{module_prefix}.weight"
    else:
        target = f"{module_prefix}.{tensor_suffix}"

    if target not in params_dict:
        raise KeyError(f"Unexpected Mistral 5 linear weight target: {target}")
    param = params_dict[target]
    weight_loader = getattr(param, "weight_loader", default_weight_loader)
    if shard_id is not None:
        weight_loader(param, loaded_weight, shard_id)
    else:
        weight_loader(param, loaded_weight)
    loaded.add(target)


def _load_simple_param(
    params_dict: dict[str, nn.Parameter],
    loaded: set[str],
    target: str,
    loaded_weight: torch.Tensor,
) -> None:
    if target not in params_dict:
        raise KeyError(f"Unexpected Mistral 5 parameter target: {target}")
    param = params_dict[target]
    weight_loader = getattr(param, "weight_loader", default_weight_loader)
    weight_loader(param, loaded_weight)
    loaded.add(target)


def _load_gdp_attention_weight(
    mixer: Mistral5GDPMixer,
    mixer_prefix: str,
    subkey: str,
    loaded_weight: torch.Tensor,
    params_dict: dict[str, nn.Parameter],
    loaded: set[str],
    partial_tracker: dict[str, set[str]],
) -> None:
    tp_rank = get_parallel().attn_tp_rank
    tp_size = get_parallel().attn_tp_size
    H = mixer.global_num_heads

    if subkey == "wo.weight":
        _load_linear_tensor(
            params_dict, loaded, f"{mixer_prefix}.out_proj", "weight", loaded_weight
        )
        return

    if subkey in ("decay.A_log", "decay.dt_bias"):
        attr = subkey.split(".", 1)[1]
        target = f"{mixer_prefix}.{attr}"
        shard = _slice_gdp_head_major(
            loaded_weight,
            global_heads=H,
            num_householder=1,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        params_dict[target].data.copy_(shard.to(params_dict[target].dtype))
        loaded.add(target)
        return

    if subkey == "o_norm.weight":
        target = f"{mixer_prefix}.norm.weight"
        shard = _slice_gdp_head_major(
            loaded_weight,
            global_heads=H,
            num_householder=1,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        params_dict[target].data.copy_(shard.to(params_dict[target].dtype))
        loaded.add(target)
        return

    if subkey.endswith(".weight"):
        proj = subkey.removesuffix(".weight")
        if proj in mixer._in_proj_slices:
            start, end, n_h = mixer._in_proj_slices[proj]
            shard = _slice_gdp_head_major(
                loaded_weight,
                global_heads=H,
                num_householder=n_h,
                tp_rank=tp_rank,
                tp_size=tp_size,
                checkpoint_is_head_major=True,
            )
            target = f"{mixer_prefix}.in_proj.weight"
            param = params_dict[target]
            param.data[start:end].copy_(shard.to(param.dtype))
            seen = partial_tracker.setdefault(target, set())
            seen.add(proj)
            if len(seen) == len(mixer._in_proj_slices):
                if param.shape[0] > mixer._in_proj_local_size:
                    param.data[mixer._in_proj_local_size :].zero_()
                loaded.add(target)
            return
        if proj in mixer._conv_slices:
            start, end, n_h = mixer._conv_slices[proj]
            shard = _slice_gdp_head_major(
                loaded_weight,
                global_heads=H,
                num_householder=n_h,
                tp_rank=tp_rank,
                tp_size=tp_size,
                checkpoint_is_head_major=True,
            )
            target = f"{mixer_prefix}.conv1d.weight"
            param = params_dict[target]
            param.data[start:end].copy_(shard.unsqueeze(1).to(param.dtype))
            seen = partial_tracker.setdefault(target, set())
            seen.add(proj)
            if len(seen) == len(mixer._conv_slices):
                loaded.add(target)
            return

    raise KeyError(f"Unrecognized Mistral 5 GDP weight: {mixer_prefix} / {subkey}")


def load_mistral5_block_weight(
    *,
    block: nn.Module,
    block_prefix: str,
    subkey: str,
    loaded_weight: torch.Tensor,
    params_dict: dict[str, nn.Parameter],
    loaded: set[str],
    partial_tracker: dict[str, set[str]],
    is_mtp: bool = False,
) -> None:
    """Route a single ``layers.<ckpt>.<subkey>`` or ``mtp_layers.0.<subkey>``
    tensor into its SGLang module parameter."""
    # 1. Routed experts (~98% of all checkpoint tensors — match first).
    if subkey.startswith("experts."):
        m = _EXPERT_KEY_RE.fullmatch(subkey)
        if m is None:
            raise KeyError(
                f"Unrecognized Mistral 5 expert weight: {block_prefix}.{subkey}"
            )
        expert_id = int(m.group(1))
        proj = m.group(2)  # "w1" or "w2"
        suffix = m.group(3)  # "weight" or "weight_scale"
        param_prefix = "w13" if proj == "w1" else "w2"
        target = f"{block_prefix}.moe.experts.{param_prefix}_{suffix}"
        param = params_dict[target]
        param.weight_loader(
            param,
            loaded_weight,
            target,
            shard_id=proj,
            expert_id=expert_id,
        )
        loaded.add(target)
        return

    # 2. Shared experts.
    if subkey.startswith("shared_experts."):
        rest = subkey.removeprefix("shared_experts.")
        proj, suffix = rest.split(".", 1)
        mapped = "up_proj" if proj == "w1" else "down_proj"
        _load_linear_tensor(
            params_dict,
            loaded,
            f"{block_prefix}.moe.shared_experts.{mapped}",
            suffix,
            loaded_weight,
        )
        return

    # 3. MoE router + latent projections.
    if subkey == "gate.weight":
        _load_simple_param(
            params_dict, loaded, f"{block_prefix}.moe.gate.weight", loaded_weight
        )
        return
    if subkey == "router_biases":
        _load_simple_param(
            params_dict,
            loaded,
            f"{block_prefix}.moe.gate.e_score_correction_bias",
            loaded_weight,
        )
        return
    if subkey == "routed_expert_down_proj.weight":
        _load_simple_param(
            params_dict,
            loaded,
            f"{block_prefix}.moe.fc1_latent_proj.weight",
            loaded_weight,
        )
        return
    if subkey == "routed_expert_norm.weight":
        _load_simple_param(
            params_dict, loaded, f"{block_prefix}.moe.fc2_norm.weight", loaded_weight
        )
        return
    if subkey == "routed_expert_up_proj.weight":
        _load_simple_param(
            params_dict,
            loaded,
            f"{block_prefix}.moe.fc2_latent_proj.weight",
            loaded_weight,
        )
        return

    # 4. Shortcut MoE reader / pre-norm.
    if subkey == "shortcut_moe_reader.read_logit":
        _load_simple_param(
            params_dict, loaded, f"{block_prefix}.shortcut_read.logit", loaded_weight
        )
        return
    if subkey == "shortcut_moe_pre_norm.weight":
        _load_simple_param(
            params_dict,
            loaded,
            f"{block_prefix}.shortcut_input_layernorm.weight",
            loaded_weight,
        )
        return

    # 5. Norms and wide residual connections.
    if subkey == "attention_norm.weight":
        _load_simple_param(
            params_dict, loaded, f"{block_prefix}.input_layernorm.weight", loaded_weight
        )
        return
    if subkey == "ffn_norm.weight":
        is_standalone_mlp = (
            isinstance(block, Mistral5SingleBranchLayer) and block.is_mlp
        )
        norm_name = "input_layernorm" if is_standalone_mlp else "pre_moe_layernorm"
        _load_simple_param(
            params_dict, loaded, f"{block_prefix}.{norm_name}.weight", loaded_weight
        )
        return
    if subkey.startswith("attention_connection."):
        tail = subkey.removeprefix("attention_connection.")
        conn_attr = (
            "residual_connection"
            if isinstance(block, Mistral5SingleBranchLayer)
            else "mixer_residual_connection"
        )
        _load_simple_param(
            params_dict,
            loaded,
            f"{block_prefix}.{conn_attr}.{_WIDE_CONN_MAP[tail]}",
            loaded_weight,
        )
        return
    if subkey.startswith("ffn_connection."):
        tail = subkey.removeprefix("ffn_connection.")
        conn_attr = (
            "residual_connection"
            if isinstance(block, Mistral5SingleBranchLayer)
            else "moe_residual_connection"
        )
        _load_simple_param(
            params_dict,
            loaded,
            f"{block_prefix}.{conn_attr}.{_WIDE_CONN_MAP[tail]}",
            loaded_weight,
        )
        return

    # 6. Standalone dense FFN ('-').
    if subkey.startswith("ffn.ffn."):
        rest = subkey.removeprefix("ffn.ffn.")
        proj, suffix = rest.split(".", 1)
        mapped = "up_proj" if proj == "w1" else "down_proj"
        _load_linear_tensor(
            params_dict, loaded, f"{block_prefix}.mlp.{mapped}", suffix, loaded_weight
        )
        return

    # 7. Mixer / Attention (`attention.*`).
    if subkey.startswith("attention."):
        attn_sub = subkey.removeprefix("attention.")
        if hasattr(block, "mixer"):
            _load_gdp_attention_weight(
                block.mixer,
                f"{block_prefix}.mixer",
                attn_sub,
                loaded_weight,
                params_dict,
                loaded,
                partial_tracker,
            )
            return
        # DSA-MQA attention (main model or MTP).
        if attn_sub.startswith("indexer."):
            if getattr(block.self_attn, "indexer", None) is None:
                # MTP draft runs dense attention and skips indexer weights.
                return
            idx_sub = attn_sub.removeprefix("indexer.")
            mod_name, suffix = idx_sub.split(".", 1)
            if mod_name == "wq_b":
                _load_linear_tensor(
                    params_dict,
                    loaded,
                    f"{block_prefix}.self_attn.indexer.wq_b",
                    suffix,
                    loaded_weight,
                )
            else:
                _load_simple_param(
                    params_dict,
                    loaded,
                    f"{block_prefix}.self_attn.indexer.{mod_name}.{suffix}",
                    loaded_weight,
                )
            return
        proj, suffix = attn_sub.split(".", 1)
        if proj in ("wq", "wk", "wv"):
            shard_id = proj[1]  # "q", "k", "v"
            _load_linear_tensor(
                params_dict,
                loaded,
                f"{block_prefix}.self_attn.qkv_proj",
                suffix,
                loaded_weight,
                shard_id=shard_id,
            )
            return
        if proj == "wo":
            _load_linear_tensor(
                params_dict,
                loaded,
                f"{block_prefix}.self_attn.o_proj",
                suffix,
                loaded_weight,
            )
            return

    raise KeyError(
        f"Unexpected Mistral 5 {'MTP ' if is_mtp else ''}layer weight: "
        f"{block_prefix}.{subkey}"
    )


def warn_unloaded_params(
    params_dict: dict[str, nn.Parameter], loaded: set[str]
) -> None:
    # Mxfp4MoEMethod allocates zero-initialized bias buffers even when the
    # checkpoint has no expert biases.
    missing = sorted(
        name
        for name in (set(params_dict) - loaded)
        if not name.endswith((".w13_weight_bias", ".w2_weight_bias"))
    )
    if missing:
        logger.warning(
            "Mistral 5: %d parameters not loaded from checkpoint, e.g. %s",
            len(missing),
            missing[:8],
        )


# ---------------------------------------------------------------------------
# Entry classes: Text-only CausalLM and Multimodal ConditionalGeneration
# ---------------------------------------------------------------------------


_VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)


class _Mistral5LanguageWrapper(nn.Module):
    """Holds ``language_model`` under ``self.model.language_model``."""

    def __init__(
        self,
        text_config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.language_model = Mistral5TextModel(
            text_config, quant_config, prefix=add_prefix("language_model", prefix)
        )


class Mistral5ForCausalLM(nn.Module):
    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    def __init__(
        self,
        *,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        text_config = (
            config.get_text_config() if hasattr(config, "get_text_config") else config
        )
        _check_parallel_layout()
        self.config = config
        self.text_config = text_config
        self.quant_config = quant_config
        self.model = _Mistral5LanguageWrapper(
            text_config, quant_config, prefix=add_prefix("model", prefix)
        )
        self.lm_head = ParallelLMHead(
            text_config.vocab_size,
            text_config.hidden_size,
            quant_config=None,
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(text_config)

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.model.language_model.embed_tokens

    def get_embed_and_head(self):
        return self.model.language_model.embed_tokens.weight, self.lm_head.weight

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        del positions, kwargs
        hidden_states = self.model.language_model(
            input_ids, forward_batch, input_embeds
        )
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def _load_text_weight(
        self,
        name: str,
        loaded_weight: torch.Tensor,
        *,
        params_dict: dict[str, nn.Parameter],
        loaded: set[str],
        ckpt_to_block: dict[int, int],
        partial_tracker: dict[str, set[str]],
    ) -> None:
        if name == "tok_embeddings.weight":
            _load_simple_param(
                params_dict,
                loaded,
                "model.language_model.embed_tokens.weight",
                loaded_weight,
            )
            return
        if name == "norm.weight":
            _load_simple_param(
                params_dict, loaded, "model.language_model.norm.weight", loaded_weight
            )
            return
        if name == "wide_residual_readout.read_logit":
            _load_simple_param(
                params_dict,
                loaded,
                "model.language_model.residual_readout.logit",
                loaded_weight,
            )
            return
        if name == "output.weight":
            _load_simple_param(params_dict, loaded, "lm_head.weight", loaded_weight)
            return

        m = _LAYER_KEY_RE.fullmatch(name)
        if m is None:
            raise KeyError(f"Unexpected Mistral 5 checkpoint weight: {name}")
        ckpt_id = int(m.group(1))
        subkey = m.group(2)
        if ckpt_id not in ckpt_to_block:
            raise KeyError(
                f"Checkpoint layer index {ckpt_id} not in ckpt_layer_ids "
                f"({self.text_config.ckpt_layer_ids}) for weight {name}"
            )
        block_id = ckpt_to_block[ckpt_id]
        block = self.model.language_model.layers[block_id]
        load_mistral5_block_weight(
            block=block,
            block_prefix=f"model.language_model.layers.{block_id}",
            subkey=subkey,
            loaded_weight=loaded_weight,
            params_dict=params_dict,
            loaded=loaded,
            partial_tracker=partial_tracker,
            is_mtp=False,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        params_dict = dict(self.named_parameters())
        loaded: set[str] = set()
        partial_tracker: dict[str, set[str]] = {}
        ckpt_to_block = {
            ckpt_id: block_id
            for block_id, ckpt_id in enumerate(self.text_config.ckpt_layer_ids)
        }
        for name, loaded_weight in weights:
            if name.startswith(("mtp_", *_VISION_PREFIXES)):
                continue
            self._load_text_weight(
                name,
                loaded_weight,
                params_dict=params_dict,
                loaded=loaded,
                ckpt_to_block=ckpt_to_block,
                partial_tracker=partial_tracker,
            )
        self.model.language_model.finalize_weights()
        warn_unloaded_params(params_dict, loaded)


class Mistral5ForConditionalGeneration(Mistral5ForCausalLM):
    """Mistral 5 VLM: text backbone + 30L Pixtral ViT + 2x2 patch merger +
    tanh-GELU vision-language adapter."""

    def __init__(
        self,
        *,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        self.has_vision = getattr(
            config, "vision_config", None
        ) is not None and not getattr(config, "language_model_only", False)
        if self.has_vision:
            self.vision_args = _extract_vision_args(config)
            self.vision_encoder = VisionTransformer(self.vision_args)
            if self.vision_args.add_pre_mm_projector_layer_norm:
                self.pre_mm_projector_norm = RMSNorm(
                    self.vision_args.hidden_size, eps=1e-5
                )
            else:
                self.pre_mm_projector_norm = None
            if self.vision_args.mm_projector_id == PATCH_MERGE:
                self.patch_merger = PatchMerger(
                    vision_encoder_dim=self.vision_args.hidden_size,
                    spatial_merge_size=self.vision_args.spatial_merge_size,
                    use_mlp_bias=False,
                )
            else:
                self.patch_merger = None
            gelu_tanh = bool(
                getattr(
                    config.vision_config,
                    "projector_gelu_tanh_approximate",
                    True,
                )
            )
            self.vision_language_adapter = Mistral5VisionLanguageAdapter(
                self.vision_args.hidden_size,
                self.text_config.hidden_size,
                bias=self.vision_args.adapter_bias,
                gelu_tanh_approximate=gelu_tanh,
            )

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        images = [
            item.feature.unsqueeze(0) if item.feature.dim() == 3 else item.feature
            for item in items
        ]
        image_features = self.vision_encoder(images)
        if self.pre_mm_projector_norm is not None:
            image_features = self.pre_mm_projector_norm(
                image_features.view(-1, image_features.shape[-1])
            )
        if self.patch_merger is not None:
            patch_size = self.vision_args.patch_size
            img_patch_dims = [
                (img.shape[-2] // patch_size, img.shape[-1] // patch_size)
                for img in images
                for _ in range(img.shape[0])
            ]
            image_features = self.patch_merger(
                image_features, image_sizes=img_patch_dims
            )
        return self.vision_language_adapter(image_features)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        del positions, kwargs
        if self.has_vision and input_embeds is None:
            hidden_states = general_mm_embed_routine(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self.model.language_model,
                multimodal_model=self,
            )
        else:
            hidden_states = self.model.language_model(
                input_ids, forward_batch, input_embeds
            )
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        params_dict = dict(self.named_parameters())
        loaded: set[str] = set()
        partial_tracker: dict[str, set[str]] = {}
        ckpt_to_block = {
            ckpt_id: block_id
            for block_id, ckpt_id in enumerate(self.text_config.ckpt_layer_ids)
        }
        for name, loaded_weight in weights:
            if name.startswith("mtp_"):
                continue
            if name.startswith(_VISION_PREFIXES):
                if not self.has_vision:
                    continue
                if "fake_quantizer.qscale_act" in name:
                    continue
                _load_simple_param(params_dict, loaded, name, loaded_weight)
                continue
            self._load_text_weight(
                name,
                loaded_weight,
                params_dict=params_dict,
                loaded=loaded,
                ckpt_to_block=ckpt_to_block,
                partial_tracker=partial_tracker,
            )
        self.model.language_model.finalize_weights()
        warn_unloaded_params(params_dict, loaded)


EntryClass = [Mistral5ForCausalLM, Mistral5ForConditionalGeneration]
