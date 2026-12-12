# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-2024 SGLang Team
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
"""Inference-only Zyphra Zaya (CCA attention + MoE + optional TiDAR heads) model.

Supports both legacy Megatron-style ZAYA1 exports and native HuggingFace
``transformers >= 5.13`` checkpoints (Zaya-8B, Zaya-76B with hybrid sliding
window attention, and Zaya1.5 TiDAR diffusion checkpoints).
"""

from __future__ import annotations

import logging
import re
import types
from collections.abc import Iterable, Iterator
from typing import List, NamedTuple, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.activation.softcap import softcap_to_float32_logits
from sglang.srt.configs.zaya import ZayaConfig
from sglang.srt.layers.layer_boundary import (
    append_stages,
    declare_attn,
    declare_ffn,
)
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layer_boundary.residual.add_norm import PLAIN_ADD
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    LinearParallelGroup,
    ReplicatedLinear,
    RowParallelLinear,
    resolve_linear_parallel_group,
)
from sglang.srt.layers.logits_processor import (
    LogitsProcessor,
    should_apply_lm_head_quant_method,
)
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import adds_replicated_output_to_partial
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import RotaryEmbedding, get_rope
from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
from sglang.srt.layers.utils.layer_list import make_pp_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.lora.layers import BaseLayerWithLoRA
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    MambaPool,
    MHATokenToKVPool,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Residual scaling
# ---------------------------------------------------------------------------


class ResidualScaling(nn.Module):
    """Affine fp32 scaling applied to the residual and hidden_states streams."""

    def __init__(self, config: ZayaConfig, layer_n: int) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.has_residual = layer_n != 0
        self.hidden_states_scale = nn.Parameter(torch.ones(self.hidden_size))
        self.hidden_states_bias = nn.Parameter(torch.zeros(self.hidden_size))
        if self.has_residual:
            self.residual_scale = nn.Parameter(torch.ones(self.hidden_size))
            self.residual_bias = nn.Parameter(torch.zeros(self.hidden_size))

    def forward(
        self,
        residual: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        hs_scale = self.hidden_states_scale.to(torch.float32)
        hs_bias = self.hidden_states_bias.to(torch.float32)
        hidden_states = (hidden_states.float() + hs_bias) * hs_scale

        if self.has_residual and residual is not None:
            res_scale = self.residual_scale.to(torch.float32)
            res_bias = self.residual_bias.to(torch.float32)
            residual = (residual.float() + res_bias) * res_scale

        return residual, hidden_states


class _ResidualMergeRead:
    """Layer boundary read for Zaya fp32 affine residual scaling + RMSNorm."""

    bind = None

    is_plain_norm = False
    completing_fusions = ()
    gathering_reads = ()
    reads_before_dp_gather = False
    reads_after_attn_tp_gather = False

    def __init__(self, res_scale: Optional[ResidualScaling]):
        self.res_scale = res_scale

    def _merge(self, residual, hidden_states):
        if self.res_scale is not None:
            residual, hidden_states = self.res_scale(residual, hidden_states)
        if residual is None:
            return hidden_states.float()
        return residual.float() + hidden_states.float()

    def init_residual(self, hidden_states):
        return self._merge(None, hidden_states)

    def read(self, residual, norm, quant_format="", post_residual_addition=None):
        if quant_format or post_residual_addition is not None:
            raise NotImplementedError(
                f"Zaya read with {quant_format=} or post_residual_addition"
            )
        hidden_states = _apply_norm_with_fp32_residual(
            norm, residual, norm.weight.dtype
        )
        return hidden_states, residual

    def update_and_read(
        self,
        update,
        hidden_states,
        residual,
        norm,
        quant_format="",
        post_residual_addition=None,
    ):
        if not update.is_plain_add:
            raise NotImplementedError("Zaya read requires a plain residual add")
        if quant_format or post_residual_addition is not None:
            raise NotImplementedError(
                f"Zaya read with {quant_format=} or post_residual_addition"
            )
        return self.read(
            self._merge(residual, hidden_states),
            norm,
            quant_format,
            post_residual_addition,
        )


class _MergedNorm:
    """Final norm adapter using the same fp32 residual merge as decoder layers."""

    def __init__(self, read: _ResidualMergeRead, norm: nn.Module):
        self.read = read
        self.norm = norm

    def __call__(self, hidden_states, residual=None):
        if residual is None:
            residual = self.read.init_residual(hidden_states)
            return self.read.read(residual, self.norm)[0]
        return self.read.update_and_read(PLAIN_ADD, hidden_states, residual, self.norm)


def _apply_norm_with_fp32_residual(
    norm: nn.Module,
    residual: torch.Tensor,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    return norm(residual.to(target_dtype))


def cca_extend(
    qk: torch.Tensor,
    hidden_states: torch.Tensor,
    conv_qk: nn.Module,
    conv_state: torch.Tensor,
    prev_hs_state: torch.Tensor,
    slot_ids: List[int],
    has_prefix: List[bool],
    extend_seq_lens_cpu: List[int],
    total_padding: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference torch prefill conv-state step."""
    dtype = hidden_states.dtype
    if total_padding is None:
        total_padding = conv_state.shape[-1]
    in_out_ch = qk.shape[-1]
    lag_dim = hidden_states.shape[-1]

    qk_out = torch.empty_like(qk)
    v2_input = torch.empty_like(hidden_states)

    all_fresh = bool(extend_seq_lens_cpu) and not any(has_prefix)

    if all_fresh:
        seq_lens = [int(s) for s in extend_seq_lens_cpu]
        pad = total_padding
        offsets_in = [0]
        for s in seq_lens:
            offsets_in.append(offsets_in[-1] + s + pad)
        packed = qk.new_zeros((1, in_out_ch, offsets_in[-1]))
        start = 0
        for i, s in enumerate(seq_lens):
            end = start + s
            packed[0, :, offsets_in[i] + pad : offsets_in[i + 1]] = qk[
                start:end
            ].transpose(0, 1)
            start = end

        packed_out = conv_qk(packed)

        start = 0
        for i, s in enumerate(seq_lens):
            end = start + s
            a_i = offsets_in[i]
            qk_out[start:end] = packed_out[0, :, a_i : a_i + s].transpose(0, 1)
            if pad > 0:
                new_state = packed[0, :, a_i + s : a_i + s + pad]
                conv_state[slot_ids[i]] = new_state.to(conv_state.dtype)

            hs_cur = hidden_states[start:end]
            first = hidden_states.new_zeros((1, lag_dim))
            v2_input[start:end] = torch.cat([first, hs_cur[:-1]], dim=0)
            prev_hs_state[slot_ids[i]] = (
                hs_cur[-1].unsqueeze(-1).to(prev_hs_state.dtype)
            )
            start = end
    else:
        start = 0
        for i, seq_len in enumerate(extend_seq_lens_cpu):
            end = start + int(seq_len)
            slot = slot_ids[i]
            prefix = bool(has_prefix[i])

            qk_cur = qk[start:end].transpose(0, 1).unsqueeze(0)
            if total_padding > 0:
                if prefix:
                    left_pad = conv_state[slot].unsqueeze(0).to(dtype)
                else:
                    left_pad = qk_cur.new_zeros((1, in_out_ch, total_padding))
                padded = torch.cat([left_pad, qk_cur], dim=-1)
            else:
                padded = qk_cur

            out = conv_qk(padded)
            qk_out[start:end] = out.squeeze(0).transpose(0, 1)

            if total_padding > 0:
                new_state = padded[..., -total_padding:]
                conv_state[slot] = new_state.squeeze(0).to(conv_state.dtype)

            hs_cur = hidden_states[start:end]
            if prefix:
                first = prev_hs_state[slot].squeeze(-1).to(dtype).unsqueeze(0)
            else:
                first = hidden_states.new_zeros((1, lag_dim))
            v2_input[start:end] = torch.cat([first, hs_cur[:-1]], dim=0)

            prev_hs_state[slot] = hs_cur[-1].unsqueeze(-1).to(prev_hs_state.dtype)
            start = end

    return qk_out, v2_input


def cca_decode(
    qk: torch.Tensor,
    hidden_states: torch.Tensor,
    conv_qk: nn.Module,
    conv_state: torch.Tensor,
    prev_hs_state: torch.Tensor,
    mamba_indices: torch.Tensor,
    total_padding: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference torch single-token decode conv-state step."""
    dtype = hidden_states.dtype
    if total_padding is None:
        total_padding = conv_state.shape[-1]

    cur = qk.unsqueeze(-1)
    if total_padding > 0:
        left_pad = conv_state.index_select(0, mamba_indices).to(dtype)
        padded = torch.cat([left_pad, cur], dim=-1)
    else:
        padded = cur
    out = conv_qk(padded)
    qk_out = out.squeeze(-1)

    if total_padding > 0:
        new_state = padded[..., -total_padding:]
        conv_state.index_copy_(0, mamba_indices, new_state.to(conv_state.dtype))

    prev_hs = prev_hs_state.index_select(0, mamba_indices).squeeze(-1).to(dtype)
    prev_hs_state.index_copy_(
        0, mamba_indices, hidden_states.unsqueeze(-1).to(prev_hs_state.dtype)
    )
    return qk_out, prev_hs


def _cca_decode_conv(
    padded: torch.Tensor,
    conv_qk: nn.Module,
    decode_conv_weight: Optional[torch.Tensor],
    decode_conv_groups: Optional[int],
) -> torch.Tensor:
    if decode_conv_weight is not None and decode_conv_groups is not None:
        num_tokens, num_channels = padded.shape[0], padded.shape[1]
        ch_per_group = num_channels // decode_conv_groups
        taps_ext = decode_conv_weight.shape[-1] // ch_per_group
        if padded.shape[-1] != taps_ext:
            padded = F.pad(padded, (0, taps_ext - padded.shape[-1]), value=1.0)
        grouped = padded.reshape(num_tokens, decode_conv_groups, -1)
        qk_out = torch.empty(
            (num_tokens, num_channels),
            dtype=torch.result_type(grouped, decode_conv_weight),
            device=grouped.device,
        )
        torch.bmm(
            grouped.transpose(0, 1),
            decode_conv_weight.transpose(1, 2),
            out=qk_out.view(num_tokens, decode_conv_groups, ch_per_group).transpose(
                0, 1
            ),
        )
        return qk_out
    return conv_qk(
        padded[..., : conv_qk[0].kernel_size[0] + conv_qk[1].kernel_size[0] - 1]
    ).squeeze(-1)


class CCARope(NamedTuple):
    positions: torch.Tensor
    cos_sin_cache: torch.Tensor
    rotary_dim: int
    is_neox_style: bool

    @classmethod
    def of(cls, rotary_emb: nn.Module, positions: torch.Tensor) -> Optional[CCARope]:
        if type(rotary_emb) is not RotaryEmbedding:
            return None
        if rotary_emb._force_native:
            return None
        cache = rotary_emb.cos_sin_cache
        if cache is None or "sin_cos_cache" in rotary_emb._buffers:
            return None
        if positions is None or positions.ndim != 1:
            return None
        return cls(
            positions=positions,
            cos_sin_cache=cache,
            rotary_dim=int(rotary_emb.rotary_dim),
            is_neox_style=bool(rotary_emb.is_neox_style),
        )


class CCAKVStore(NamedTuple):
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    out_cache_loc: torch.Tensor
    full_to_swa: Optional[torch.Tensor]


# ---------------------------------------------------------------------------
# CCA: Compressed Convolutional Attention QKV projection
# ---------------------------------------------------------------------------


class CCA(nn.Module):
    """Compressed Convolutional Attention QKV projection."""

    def __init__(
        self,
        config: ZayaConfig,
        cca_num_k_heads: int,
        cca_num_q_heads: int,
        hidden_size: int,
        head_dim: int,
        cca_time0: int,
        cca_time1: int,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        parallel_group: LinearParallelGroup = "tp",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.hidden_size = int(hidden_size)
        self.head_dim = int(head_dim)
        self.cca_time0 = int(cca_time0)
        self.cca_time1 = int(cca_time1)
        self.padding0 = self.cca_time0 - 1
        self.padding1 = self.cca_time1 - 1
        self.total_padding = self.padding0 + self.padding1

        self.tp_rank, self.tp_size = resolve_linear_parallel_group(parallel_group)

        self.num_q_heads_full = int(cca_num_q_heads)
        self.num_k_heads_full = int(cca_num_k_heads)
        assert self.num_q_heads_full % self.num_k_heads_full == 0, (
            "num_q_heads must be a multiple of num_k_heads"
        )
        self.gqa_groups = self.num_q_heads_full // self.num_k_heads_full

        assert self.num_q_heads_full % self.tp_size == 0, (
            f"num_q_heads ({self.num_q_heads_full}) must be divisible by tp_size ({self.tp_size})"
        )
        assert self.num_k_heads_full % self.tp_size == 0, (
            f"num_k_heads ({self.num_k_heads_full}) must be divisible by tp_size ({self.tp_size})"
        )

        self.num_q_heads = self.num_q_heads_full // self.tp_size
        self.num_k_heads = self.num_k_heads_full // self.tp_size

        self.latent_q_dim_full = self.num_q_heads_full * self.head_dim
        self.latent_k_dim_full = self.num_k_heads_full * self.head_dim
        self.in_out_ch_full = self.latent_q_dim_full + self.latent_k_dim_full
        self.latent_q_dim = self.num_q_heads * self.head_dim
        self.latent_k_dim = self.num_k_heads * self.head_dim
        self.in_out_ch = self.latent_q_dim + self.latent_k_dim
        self.sqrt_head_dim = float(self.head_dim) ** 0.5
        self.clamp_temp = bool(config.clamp_temp)
        self.cache_projected_v2 = bool(config.cca_cache_projected_v2)
        self.quant_config = quant_config

        bias = bool(config.attention_bias)
        self.attention_bias = bias
        if self.tp_size > 1:
            self.linear_q = ColumnParallelLinear(
                self.hidden_size,
                self.latent_q_dim_full,
                bias=bias,
                gather_output=False,
                quant_config=quant_config,
                prefix=add_prefix("linear_q", prefix),
                parallel_group=parallel_group,
            )
            self.linear_k = ColumnParallelLinear(
                self.hidden_size,
                self.latent_k_dim_full,
                bias=bias,
                gather_output=False,
                quant_config=quant_config,
                prefix=add_prefix("linear_k", prefix),
                parallel_group=parallel_group,
            )
        else:
            self.linear_q = ReplicatedLinear(
                self.hidden_size,
                self.latent_q_dim_full,
                bias=bias,
                quant_config=quant_config,
                prefix=add_prefix("linear_q", prefix),
            )
            self.linear_k = ReplicatedLinear(
                self.hidden_size,
                self.latent_k_dim_full,
                bias=bias,
                quant_config=quant_config,
                prefix=add_prefix("linear_k", prefix),
            )
        self.val_proj1 = ReplicatedLinear(
            self.hidden_size,
            self.latent_k_dim_full // 2,
            bias=bias,
            quant_config=quant_config,
            prefix=add_prefix("val_proj1", prefix),
        )
        self.val_proj2 = ReplicatedLinear(
            self.hidden_size,
            self.latent_k_dim_full // 2,
            bias=bias,
            quant_config=quant_config,
            prefix=add_prefix("val_proj2", prefix),
        )

        self.k_head_start = self.tp_rank * self.num_k_heads
        self.k_head_end = self.k_head_start + self.num_k_heads

        self.conv_qk = nn.Sequential(
            nn.Conv1d(
                in_channels=self.in_out_ch,
                out_channels=self.in_out_ch,
                kernel_size=self.cca_time0,
                groups=self.in_out_ch,
                padding=0,
                stride=1,
            ),
            nn.Conv1d(
                in_channels=self.in_out_ch,
                out_channels=self.in_out_ch,
                kernel_size=self.cca_time1,
                groups=(self.num_k_heads + self.num_q_heads),
                padding=0,
                stride=1,
            ),
        )
        self.temp = nn.Parameter(torch.zeros(self.num_k_heads))

        # Folded CUDA decode and prefill buffers populated lazily by fold_decode_conv().
        self.decode_conv_groups = self.num_k_heads + self.num_q_heads
        self.decode_conv_taps = self.total_padding + 1
        self.decode_conv_weight: Optional[torch.Tensor] = None
        self.decode_conv_bias: Optional[torch.Tensor] = None
        self.fold_conv_w_t: Optional[torch.Tensor] = None
        self._decode_conv_folded = False
        self._packed_qkv_weight: Optional[torch.Tensor] = None
        self._packed_qk_weight: Optional[torch.Tensor] = None

        if self.tp_size > 1:
            self._install_tp_weight_loaders()

    def _install_tp_weight_loaders(self) -> None:
        head_dim = self.head_dim
        latent_q_dim_full = self.latent_q_dim_full
        num_q_heads_per_rank = self.num_q_heads
        num_k_heads_per_rank = self.num_k_heads
        tp_rank = self.tp_rank

        q_start = tp_rank * num_q_heads_per_rank * head_dim
        q_end = q_start + num_q_heads_per_rank * head_dim
        k_start = latent_q_dim_full + tp_rank * num_k_heads_per_rank * head_dim
        k_end = k_start + num_k_heads_per_rank * head_dim
        k_temp_start = tp_rank * num_k_heads_per_rank
        k_temp_end = k_temp_start + num_k_heads_per_rank

        in_out_ch_full = self.in_out_ch_full
        num_k_heads_full = self.num_k_heads_full

        def conv_row_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
            expected_shape = (in_out_ch_full, *param.shape[1:])
            if loaded_weight.shape != expected_shape:
                raise ValueError(
                    f"Attempted to load CCA conv weight ({loaded_weight.size()}) "
                    f"with expected checkpoint shape {expected_shape}"
                )
            sliced = torch.cat(
                [loaded_weight[q_start:q_end], loaded_weight[k_start:k_end]],
                dim=0,
            )
            param.data.copy_(sliced)

        def temp_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
            expected_shape = (num_k_heads_full,)
            if loaded_weight.shape != expected_shape:
                raise ValueError(
                    f"Attempted to load CCA temp weight ({loaded_weight.size()}) "
                    f"with expected checkpoint shape {expected_shape}"
                )
            sliced = loaded_weight[k_temp_start:k_temp_end]
            param.data.copy_(sliced)

        for conv_param in (
            self.conv_qk[0].weight,
            self.conv_qk[0].bias,
            self.conv_qk[1].weight,
            self.conv_qk[1].bias,
        ):
            set_weight_attrs(
                conv_param,
                {
                    "weight_loader": conv_row_loader,
                    "output_dim": 0,
                    "expected_ckpt_shape": (in_out_ch_full, *conv_param.shape[1:]),
                },
            )
        set_weight_attrs(
            self.temp,
            {
                "weight_loader": temp_loader,
                "output_dim": 0,
                "expected_ckpt_shape": (num_k_heads_full,),
            },
        )

    @torch.no_grad()
    def fold_decode_conv(self) -> None:
        """Fold two-stage depthwise + grouped conv into a single 3-tap grouped map."""
        if not self.conv_qk[0].weight.is_cuda:
            self.decode_conv_weight = None
            self.decode_conv_bias = None
            self.fold_conv_w_t = None
            self._decode_conv_folded = False
            return
        t0, t1 = self.cca_time0, self.cca_time1
        groups = self.decode_conv_groups
        cg = self.in_out_ch // groups
        taps = self.decode_conv_taps

        w0 = self.conv_qk[0].weight.float().view(groups, cg, t0)
        b0 = self.conv_qk[0].bias.float().view(groups, cg)
        w1 = self.conv_qk[1].weight.float().view(groups, cg, cg, t1)
        b1 = self.conv_qk[1].bias.float().view(groups, cg)

        folded = torch.zeros(
            groups, cg, cg, taps, device=w0.device, dtype=torch.float32
        )
        for j in range(t1):
            for k in range(t0):
                folded[..., j + k] += w1[..., j] * w0[:, None, :, k]

        bias = b1 + (w1.sum(dim=3) * b0[:, None, :]).sum(dim=2)

        folded_ext = torch.zeros(
            groups, cg, cg, taps + 1, device=w0.device, dtype=torch.float32
        )
        folded_ext[..., :taps] = folded
        folded_ext[:, :, cg - 1, taps] = bias
        out_dtype = self.conv_qk[0].weight.dtype
        dcw = folded_ext.reshape(groups, cg, cg * (taps + 1)).to(out_dtype).contiguous()
        dcb = bias.reshape(self.in_out_ch).to(out_dtype).contiguous()
        fcw = folded.permute(0, 3, 2, 1).contiguous().to(out_dtype)
        self.decode_conv_weight = ZayaRouter._copy_or_alloc_contiguous(
            self.decode_conv_weight, dcw
        )
        self.decode_conv_bias = ZayaRouter._copy_or_alloc_contiguous(
            self.decode_conv_bias, dcb
        )
        self.fold_conv_w_t = ZayaRouter._copy_or_alloc_contiguous(
            self.fold_conv_w_t, fcw
        )
        self._decode_conv_folded = True

    @torch.no_grad()
    def fold_qkv_projections(self) -> None:
        """Pack unquantized native bias-free Q, K, V1, V2 projections into one GEMM."""
        if self.config.checkpoint_format != "native" or self.attention_bias:
            self._packed_qkv_weight = None
            self._packed_qk_weight = None
            return
        linears = (self.linear_q, self.linear_k, self.val_proj1, self.val_proj2)
        if not all(
            isinstance(m.quant_method, UnquantizedLinearMethod)
            and m.weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
            for m in linears
        ):
            self._packed_qkv_weight = None
            self._packed_qk_weight = None
            return
        if self.cache_projected_v2:
            parts = [
                self.linear_q.weight.data,
                self.linear_k.weight.data,
                self.val_proj1.weight.data,
                self.val_proj2.weight.data,
            ]
            target_shape = (sum(p.shape[0] for p in parts), parts[0].shape[1])
            existing = self._packed_qkv_weight
            if (
                existing is not None
                and existing.shape == target_shape
                and existing.dtype == parts[0].dtype
                and existing.device == parts[0].device
                and existing.is_contiguous()
            ):
                torch.cat(parts, dim=0, out=existing)
            else:
                self._packed_qkv_weight = torch.cat(parts, dim=0).contiguous()
            self._packed_qk_weight = None
        else:
            parts = [self.linear_q.weight.data, self.linear_k.weight.data]
            target_shape = (sum(p.shape[0] for p in parts), parts[0].shape[1])
            existing = self._packed_qk_weight
            if (
                existing is not None
                and existing.shape == target_shape
                and existing.dtype == parts[0].dtype
                and existing.device == parts[0].device
                and existing.is_contiguous()
            ):
                torch.cat(parts, dim=0, out=existing)
            else:
                self._packed_qk_weight = torch.cat(parts, dim=0).contiguous()
            self._packed_qkv_weight = None

    def _normalize_qk(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        eps_dtype: Optional[torch.dtype] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sqrt_head_dim = float(self.sqrt_head_dim)
        query_fp32 = query.to(torch.float32)
        key_fp32 = key.to(torch.float32)
        if self.config.checkpoint_format == "native":
            norm_eps = torch.finfo(eps_dtype or query.dtype).eps
            q_norm = query_fp32.norm(p=2, dim=-1, keepdim=True).clamp_min(norm_eps)
            query_fp32 = query_fp32 * (sqrt_head_dim / q_norm)
            k_norm = key_fp32.norm(p=2, dim=-1, keepdim=True).clamp_min(norm_eps)
            key_fp32 = key_fp32 * (sqrt_head_dim / k_norm)
        else:
            eps = 1e-12
            inv_q = (
                torch.rsqrt(query_fp32.pow(2).sum(-1, keepdim=True) + eps)
                * sqrt_head_dim
            )
            query_fp32 = query_fp32 * inv_q
            inv_k = (
                torch.rsqrt(key_fp32.pow(2).sum(-1, keepdim=True) + eps) * sqrt_head_dim
            )
            key_fp32 = key_fp32 * inv_k
        temp = self.temp.to(torch.float32).view(1, self.num_k_heads, 1)
        if self.clamp_temp:
            temp = torch.exp(torch.clamp(temp, 1e-7, 2.0))
        key_fp32 = key_fp32 * temp
        return query_fp32, key_fp32

    def _add_grouped_qk_means(
        self,
        query_conv: torch.Tensor,
        key_conv: torch.Tensor,
        query_pre: torch.Tensor,
        key_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_k_heads = key_base.shape[-2]
        key_base_fp32 = key_base.to(torch.float32)
        query_pre_grouped = query_pre.view(
            query_pre.shape[0], num_k_heads, self.gqa_groups, query_pre.shape[-1]
        )
        query_pre_grouped_fp32 = query_pre_grouped.to(torch.float32)
        query_out_grouped = (
            query_conv.view_as(query_pre_grouped).to(torch.float32)
            + 0.5 * query_pre_grouped_fp32
            + 0.5 * key_base_fp32.unsqueeze(-2)
        )
        query_out = query_out_grouped.reshape(
            query_pre.shape[0], -1, query_pre.shape[-1]
        )

        query_pre_mean = query_pre_grouped_fp32.mean(dim=-2, dtype=torch.float32)
        key_out = (
            key_conv.to(torch.float32) + 0.5 * query_pre_mean + 0.5 * key_base_fp32
        )
        return query_out, key_out

    def _conv_qk_run(self, padded: torch.Tensor) -> torch.Tensor:
        return self.conv_qk(padded)

    def _slice_v_per_rank(self, value_full: torch.Tensor) -> torch.Tensor:
        if self.tp_size == 1:
            return value_full
        return value_full[:, self.k_head_start : self.k_head_end, :].contiguous()

    def _forward_no_state(
        self, hs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        S = hs.shape[0]
        hs_3d = hs.unsqueeze(1)

        q_raw, _ = self.linear_q(hs_3d)
        k_raw, _ = self.linear_k(hs_3d)
        qk = torch.cat([q_raw, k_raw], dim=-1)

        query_pre = q_raw.view(S, self.num_q_heads, self.head_dim)
        key_base = k_raw.view(S, self.num_k_heads, self.head_dim)

        qk_perm = qk.permute(1, 2, 0)
        qk_pad = F.pad(qk_perm, (self.total_padding, 0))
        qk_out = self._conv_qk_run(qk_pad).permute(2, 0, 1).squeeze(1)

        query_conv = qk_out[:, : self.latent_q_dim].view(
            S, self.num_q_heads, self.head_dim
        )
        key_conv = qk_out[:, self.latent_q_dim :].view(
            S, self.num_k_heads, self.head_dim
        )

        query, key = self._add_grouped_qk_means(
            query_conv, key_conv, query_pre, key_base
        )
        query, key = self._normalize_qk(query, key, eps_dtype=query_pre.dtype)

        hs_shifted = F.pad(hs_3d[:-1], (0, 0, 0, 0, 1, 0))
        v1, _ = self.val_proj1(hs_3d)
        v2, _ = self.val_proj2(hs_shifted)
        value_full = (
            torch.cat([v1, v2], dim=-1)
            .squeeze(1)
            .view(S, self.num_k_heads_full, self.head_dim)
        )
        value = self._slice_v_per_rank(value_full)
        return query, key, value

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        rope: Optional[CCARope] = None,
        kv_store: Optional[CCAKVStore] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project ``hidden_states`` into ``(q, k, v)`` honoring per-request CCA state.

        When ``rope`` (and optionally ``kv_store``) are passed and covered by
        ``cca_qk_mix``, fused partial NeoX RoPE and KV cache scatter execute
        inside the mix kernel, setting ``self._last_rope_fused`` and
        ``self._last_kv_store_fused`` for the caller.
        """
        self._last_rope_fused = False
        self._last_kv_store_fused = False

        if hidden_states.shape[0] == 0:
            zero = hidden_states.new_zeros((0,))
            return (
                zero.view(0, self.num_q_heads, self.head_dim).to(torch.float32),
                zero.view(0, self.num_k_heads, self.head_dim).to(torch.float32),
                zero.view(0, self.num_k_heads, self.head_dim),
            )

        T = hidden_states.shape[0]
        v1: Optional[torch.Tensor] = None
        v2_curr: Optional[torch.Tensor] = None
        if self._packed_qkv_weight is not None:
            qkv = F.linear(hidden_states, self._packed_qkv_weight)
            qk = qkv[:, : self.in_out_ch]
            q_raw = qk[:, : self.latent_q_dim]
            k_raw = qk[:, self.latent_q_dim :]
            v_half = self.latent_k_dim_full // 2
            v1 = qkv[:, self.in_out_ch : self.in_out_ch + v_half]
            v2_curr = qkv[:, self.in_out_ch + v_half :]
        elif self._packed_qk_weight is not None:
            qk = F.linear(hidden_states, self._packed_qk_weight)
            q_raw = qk[:, : self.latent_q_dim]
            k_raw = qk[:, self.latent_q_dim :]
        else:
            q_raw, _ = self.linear_q(hidden_states)
            k_raw, _ = self.linear_k(hidden_states)
            qk = torch.cat([q_raw, k_raw], dim=-1)

        if self.cache_projected_v2:
            if v2_curr is None:
                v2_curr, _ = self.val_proj2(hidden_states)
            lag_now = v2_curr
        else:
            lag_now = hidden_states

        meta = get_attn_backend().conv_state_metadata(self.layer_id, forward_batch)
        conv_state = meta.layer_cache.conv[0]
        lag_state = meta.layer_cache.conv[1]

        mode = forward_batch.forward_mode
        if mode.is_target_verify():
            bs = int(meta.cache_indices.shape[0])
            verify_len = T // max(bs, 1)
            levels = 0
            block_size = 0
            write_snapshots = True
            inter_windows = (
                meta.layer_cache.intermediate_conv_window
                if isinstance(meta.layer_cache, MambaPool.SpeculativeState)
                else None
            )
            inter_conv = (
                inter_windows[0]
                if (write_snapshots and inter_windows is not None)
                else None
            )
            inter_lag = (
                inter_windows[1]
                if (
                    write_snapshots
                    and inter_windows is not None
                    and len(inter_windows) > 1
                )
                else None
            )
            fused_value: Optional[torch.Tensor] = None
            qk_out, lag_prev = self._verify_conv_torch_fallback(
                qk=qk,
                lag_now=lag_now,
                conv_state=conv_state,
                lag_state=lag_state,
                slots=meta.cache_indices,
                verify_len=verify_len,
                levels=levels,
                block_size=block_size,
                inter_conv=inter_conv,
                inter_lag=inter_lag,
            )
        elif mode.is_decode_or_idle():
            qk_out, lag_prev = cca_decode(
                qk,
                lag_now,
                self.conv_qk,
                conv_state,
                lag_state,
                meta.cache_indices,
                self.total_padding,
            )
        else:
            qk_out, lag_prev = cca_extend(
                qk,
                lag_now,
                self.conv_qk,
                conv_state,
                lag_state,
                meta.slot_ids_cpu,
                meta.has_prefix_cpu,
                forward_batch.extend_seq_lens_cpu,
                self.total_padding,
            )

        if mode.is_target_verify() and fused_value is not None:
            value = fused_value.view(T, self.num_k_heads, self.head_dim)
        else:
            if v1 is None:
                v1, _ = self.val_proj1(hidden_states)
            if self.cache_projected_v2:
                v2 = lag_prev
            else:
                v2, _ = self.val_proj2(lag_prev)
            value_full = torch.cat([v1, v2], dim=-1).view(
                T, self.num_k_heads_full, self.head_dim
            )
            value = self._slice_v_per_rank(value_full)

        query_pre = q_raw.view(T, self.num_q_heads, self.head_dim)
        key_base = k_raw.view(T, self.num_k_heads, self.head_dim)
        query_conv = qk_out[:, : self.latent_q_dim].view(
            T, self.num_q_heads, self.head_dim
        )
        key_conv = qk_out[:, self.latent_q_dim :].view(
            T, self.num_k_heads, self.head_dim
        )

        query, key = self._add_grouped_qk_means(
            query_conv, key_conv, query_pre, key_base
        )
        query, key = self._normalize_qk(query, key, eps_dtype=query_pre.dtype)
        return query, key, value

    def _verify_conv_torch_fallback(
        self,
        *,
        qk: torch.Tensor,
        lag_now: torch.Tensor,
        conv_state: torch.Tensor,
        lag_state: torch.Tensor,
        slots: torch.Tensor,
        verify_len: int,
        levels: int,
        block_size: int,
        inter_conv: Optional[torch.Tensor],
        inter_lag: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Reference torch speculative verify + TiDAR fork conv (read-only state).
        bs = int(slots.shape[0])
        w_req = verify_len + levels * block_size
        qk_out = torch.empty_like(qk)
        lag_prev = torch.empty_like(lag_now)
        dtype = qk.dtype
        pad = self.total_padding
        for b in range(bs):
            slot = int(slots[b].item())
            base = b * w_req
            left = (
                conv_state[slot].to(dtype)
                if slot >= 0
                else qk.new_zeros((self.in_out_ch, pad))
            )
            v_qk = qk[base : base + verify_len].transpose(0, 1)
            padded = torch.cat([left, v_qk], dim=-1).unsqueeze(0)
            qk_out[base : base + verify_len] = (
                self.conv_qk(padded).squeeze(0).transpose(0, 1)
            )
            if inter_conv is not None:
                for v in range(verify_len):
                    inter_conv[b, v].copy_(
                        padded[0, :, v + 1 : v + 1 + pad].to(inter_conv.dtype)
                    )

            l_init = (
                lag_state[slot].squeeze(-1).to(dtype)
                if slot >= 0
                else lag_now.new_zeros((lag_now.shape[-1],))
            )
            v_lag = lag_now[base : base + verify_len]
            lag_prev[base] = l_init
            if verify_len > 1:
                lag_prev[base + 1 : base + verify_len] = v_lag[:-1]
            if inter_lag is not None:
                for v in range(verify_len):
                    inter_lag[b, v, :, 0].copy_(v_lag[v].to(inter_lag.dtype))

            for g in range(levels):
                anchor_v = min(g, verify_len - 1)
                fork_left = padded[0, :, anchor_v + 1 : anchor_v + 1 + pad]
                m_start = base + verify_len + g * block_size
                m_end = m_start + block_size
                m_qk = qk[m_start:m_end].transpose(0, 1)
                m_pad = torch.cat([fork_left, m_qk], dim=-1).unsqueeze(0)
                qk_out[m_start:m_end] = self.conv_qk(m_pad).squeeze(0).transpose(0, 1)
                lag_prev[m_start] = v_lag[anchor_v]
                if block_size > 1:
                    lag_prev[m_start + 1 : m_end] = lag_now[m_start : m_end - 1]
        return qk_out, lag_prev


# ---------------------------------------------------------------------------
# Attention layer (CCA QKV + rotary + RadixAttention)
# ---------------------------------------------------------------------------


class ZayaAttention(nn.Module):
    def __init__(
        self,
        config: ZayaConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.num_q_heads_full = config.num_attention_heads
        self.num_k_heads_full = config.num_query_groups
        self.head_dim = config.head_dim

        self.tp_size = get_parallel().tp_size
        attn_tp_size = get_parallel().attn_tp_size
        if attn_tp_size != self.tp_size:
            raise ValueError(
                f"Zaya head-parallel attention requires attention TP ({attn_tp_size}) "
                f"to equal global TP ({self.tp_size})"
            )
        if (
            self.num_q_heads_full % self.tp_size != 0
            or self.num_k_heads_full % self.tp_size != 0
        ):
            raise ValueError(
                f"Zaya attention head counts (q={self.num_q_heads_full}, "
                f"kv={self.num_k_heads_full}) must be divisible by TP size ({self.tp_size})"
            )
        self.num_q_heads = self.num_q_heads_full // self.tp_size
        self.num_k_heads = self.num_k_heads_full // self.tp_size
        self.q_dim_full = self.num_q_heads_full * self.head_dim
        self.scale = self.head_dim**-0.5

        layer_window = config.sliding_window_for_layer(layer_id)
        self.is_sliding = layer_window > 0
        self.sliding_window_size = (layer_window - 1) if self.is_sliding else -1

        # Online FP8 on a native BF16 checkpoint keeps CCA projections and o_proj
        # in BF16 so packed QKV and fused KV-store stay active, matching ZayaRouter.
        attn_quant_config = (
            None
            if (
                config.checkpoint_format == "native"
                and isinstance(quant_config, Fp8Config)
                and not quant_config.is_checkpoint_fp8_serialized
            )
            else quant_config
        )
        self.qkv = CCA(
            config=config,
            cca_num_k_heads=self.num_k_heads_full,
            cca_num_q_heads=self.num_q_heads_full,
            hidden_size=self.hidden_size,
            head_dim=self.head_dim,
            cca_time0=config.cca_time0,
            cca_time1=config.cca_time1,
            layer_id=layer_id,
            quant_config=attn_quant_config,
            prefix=add_prefix("qkv", prefix),
        )

        self.o_proj = RowParallelLinear(
            self.q_dim_full,
            self.hidden_size,
            bias=bool(config.attention_bias),
            input_is_parallel=True,
            reduce_results=False,
            quant_config=attn_quant_config,
            prefix=add_prefix("o_proj", prefix),
        )

        if self.is_sliding and config.swa_rotary_base is not None:
            rope_theta = float(config.swa_rotary_base)
            partial_rotary_factor = float(config.swa_partial_rotary_factor)
        else:
            rope_theta = float(config.rope_theta)
            partial_rotary_factor = float(config.partial_rotary_factor)

        layer_rope_params = (
            config.swa_rope_parameters
            if self.is_sliding
            else (config.rope_parameters or config.rope_scaling)
        )
        layer_rope_scaling = None
        if isinstance(layer_rope_params, dict):
            rope_type = layer_rope_params.get("rope_type") or layer_rope_params.get(
                "type"
            )
            if (
                (rope_type is not None and rope_type != "default")
                or "mrope_section" in layer_rope_params
                or layer_rope_params.get("use_fope", False)
            ):
                layer_rope_scaling = {
                    k: v
                    for k, v in layer_rope_params.items()
                    if k not in ("rope_theta", "partial_rotary_factor")
                }
                if (
                    "type" in layer_rope_scaling
                    and "rope_type" not in layer_rope_scaling
                ):
                    layer_rope_scaling["rope_type"] = layer_rope_scaling.pop("type")

        # Extend max_position slightly when TiDAR overlapping mask positions can
        # exceed max_position_embeddings by block_size + predraft levels.
        extra_pos = (
            int(config.tidar_block_size or 0) + 16 if config.has_tidar_heads else 0
        )
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            max_position=int(config.max_position_embeddings) + extra_pos,
            base=int(rope_theta),
            is_neox_style=True,
            rope_scaling=layer_rope_scaling,
            partial_rotary_factor=partial_rotary_factor,
        )

        self.attn = RadixAttention(
            num_heads=self.num_q_heads,
            head_dim=self.head_dim,
            scaling=self.scale,
            num_kv_heads=self.num_k_heads,
            layer_id=layer_id,
            sliding_window_size=self.sliding_window_size,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )

    def _kv_store(self, forward_batch: ForwardBatch) -> Optional[CCAKVStore]:
        out_cache_loc = forward_batch.out_cache_loc
        if out_cache_loc is None:
            return None
        if self.attn.k_scale is not None or self.attn.v_scale is not None:
            return None
        if forward_batch.dcp_kv_mask is not None:
            return None
        if get_parallel().attn_dcp_size > 1 or get_parallel().attn_cp_size > 1:
            return None

        pool = get_token_to_kv_pool()
        full_to_swa = None
        pool_type = type(pool)
        if pool_type is SWAKVPool:
            _, is_swa_layer = pool.layers_mapping[self.layer_id]
            if is_swa_layer != self.is_sliding:
                return None
            sub = pool.swa_kv_pool if is_swa_layer else pool.full_kv_pool
            if is_swa_layer:
                full_to_swa = pool.full_to_swa_index_mapping
                if full_to_swa is None:
                    return None
                full_rows = pool.full_kv_pool.size + pool.full_kv_pool.page_size
                if full_to_swa.numel() <= full_rows:
                    return None
        elif pool_type is HybridLinearKVPool:
            if pool.use_mla:
                return None
            sub = pool.full_kv_pool
        elif pool_type is MHATokenToKVPool:
            sub = pool
        else:
            return None

        if type(sub) is not MHATokenToKVPool:
            return None
        if sub.is_quantized_kv_cache or sub.store_dtype != sub.dtype:
            return None
        if sub.use_hnd or sub.kv_cache_layout != "nhd":
            return None

        k_cache = pool.get_key_buffer(self.layer_id)
        v_cache = pool.get_value_buffer(self.layer_id)
        rows = sub.size + sub.page_size
        if k_cache.shape[0] != rows or v_cache.shape[0] != rows:
            return None
        return CCAKVStore(k_cache, v_cache, out_cache_loc, full_to_swa)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if hidden_states.shape[0] == 0:
            return hidden_states

        rope = CCARope.of(self.rotary_emb, positions)
        kv_store = self._kv_store(forward_batch) if rope is not None else None
        q, k, v = self.qkv(hidden_states, forward_batch, rope=rope, kv_store=kv_store)
        target_dtype = hidden_states.dtype
        q = q.reshape(q.shape[0], -1)
        k = k.reshape(k.shape[0], -1)
        v = v.reshape(v.shape[0], -1)
        if q.dtype != target_dtype:
            q = q.to(target_dtype)
        if k.dtype != target_dtype:
            k = k.to(target_dtype)
        if v.dtype != target_dtype:
            v = v.to(target_dtype)

        if not self.qkv._last_rope_fused:
            q, k = self.rotary_emb(positions, q, k)
            q = q.contiguous()
            k = k.contiguous()
            v = v.contiguous()

        save_kv = not self.qkv._last_kv_store_fused
        attn_output = self.attn(q, k, v, forward_batch, save_kv_cache=save_kv)
        output, _ = self.o_proj(attn_output)
        return output


# ---------------------------------------------------------------------------
# Router (EDA + MOD) and MoE block
# ---------------------------------------------------------------------------


class ZayaRouter(nn.Module):
    """Zaya expert router: 3-layer MLP with EDA and MOD skip class."""

    def __init__(
        self,
        config: ZayaConfig,
        layer_id: int,
        num_moe_experts: int,
        moe_router_topk: int,
        mlp_expansion: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.router_softmax_fp32 = bool(config.zaya_high_prec)

        self.use_mod = bool(config.zaya_use_mod)
        self.num_real_experts = int(num_moe_experts)
        self.num_experts = (num_moe_experts + 1) if self.use_mod else num_moe_experts
        self.topk = int(moe_router_topk)
        self.mlp_expansion = int(mlp_expansion)
        self.skip_expert_mode = str(config.skip_expert_mode)

        # Keep routing MLP weights unquantized for numerical stability under FP8 MoE.
        self.down_proj = ReplicatedLinear(
            self.hidden_size,
            self.mlp_expansion,
            bias=True,
            quant_config=None,
            prefix=add_prefix("down_proj", prefix),
        )

        ln_eps = float(config.norm_epsilon)
        self.use_eda = bool(config.zaya_use_eda)
        self.rmsnorm_eda = RMSNorm(self.mlp_expansion, eps=ln_eps)
        if self.use_eda:
            self.router_states_scale: Optional[nn.Parameter] = nn.Parameter(
                torch.ones(self.mlp_expansion)
            )
        else:
            self.router_states_scale = None

        self.non_linearity = nn.GELU()
        self.router_mlp = nn.Sequential(
            ReplicatedLinear(
                self.mlp_expansion,
                self.mlp_expansion,
                bias=True,
                quant_config=None,
                prefix=add_prefix("router_mlp.0", prefix),
            ),
            self.non_linearity,
            ReplicatedLinear(
                self.mlp_expansion,
                self.mlp_expansion,
                bias=True,
                quant_config=None,
                prefix=add_prefix("router_mlp.2", prefix),
            ),
            self.non_linearity,
            ReplicatedLinear(
                self.mlp_expansion,
                self.num_experts,
                bias=False,
                quant_config=None,
                prefix=add_prefix("router_mlp.4", prefix),
            ),
        )

        self.register_buffer(
            "balancing_biases",
            torch.zeros(self.num_experts, dtype=torch.float32),
            persistent=True,
        )
        if self.use_mod:
            with torch.no_grad():
                self.balancing_biases[-1] = -1.0
        self._w1_t: Optional[torch.Tensor] = None
        self._b1: Optional[torch.Tensor] = None
        self._w2_t: Optional[torch.Tensor] = None
        self._b2: Optional[torch.Tensor] = None
        self._w3_t: Optional[torch.Tensor] = None

    @staticmethod
    def _copy_or_alloc_contiguous(
        existing: Optional[torch.Tensor], src: torch.Tensor
    ) -> torch.Tensor:
        if (
            existing is not None
            and existing.shape == src.shape
            and existing.dtype == src.dtype
            and existing.device == src.device
            and existing.is_contiguous()
        ):
            existing.copy_(src)
            return existing
        return src.contiguous()

    @torch.no_grad()
    def fold_router_weights(self) -> None:
        fc1, fc2, out_proj = self.router_mlp[0], self.router_mlp[2], self.router_mlp[4]
        if not (
            self.topk == 1
            and isinstance(fc1, ReplicatedLinear)
            and isinstance(fc2, ReplicatedLinear)
            and isinstance(out_proj, ReplicatedLinear)
            and fc1.bias is not None
            and fc2.bias is not None
            and out_proj.bias is None
            and fc1.weight.is_cuda
            and fc2.weight.is_cuda
            and out_proj.weight.is_cuda
            and fc1.weight.dtype in (torch.bfloat16, torch.float16)
            and fc1.weight.dtype == fc2.weight.dtype == out_proj.weight.dtype
        ):
            self._w1_t = None
            self._b1 = None
            self._w2_t = None
            self._b2 = None
            self._w3_t = None
            return
        self._w1_t = self._copy_or_alloc_contiguous(self._w1_t, fc1.weight.detach().t())
        self._b1 = self._copy_or_alloc_contiguous(self._b1, fc1.bias.detach())
        self._w2_t = self._copy_or_alloc_contiguous(self._w2_t, fc2.weight.detach().t())
        self._b2 = self._copy_or_alloc_contiguous(self._b2, fc2.bias.detach())
        self._w3_t = self._copy_or_alloc_contiguous(
            self._w3_t, out_proj.weight.detach().t()
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_router_hidden_states: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hs, _ = self.down_proj(hidden_states)
        eda_scale = (
            self.router_states_scale
            if (
                self.use_eda
                and prev_router_hidden_states is not None
                and self.router_states_scale is not None
            )
            else None
        )

        if eda_scale is not None:
            hs = hs + prev_router_hidden_states * eda_scale
        router_hidden_states_next = hs
        hs_norm = self.rmsnorm_eda(hs)

        out = hs_norm
        for stage in self.router_mlp:
            if isinstance(stage, ReplicatedLinear):
                out, _ = stage(out)
            else:
                out = stage(out)
        logits = out

        if self.router_softmax_fp32:
            expert_prob = torch.softmax(logits, dim=-1, dtype=torch.float32)
        else:
            expert_prob = torch.softmax(logits, dim=-1)

        biased = expert_prob.detach().to(torch.float32) + self.balancing_biases
        _, expert_choice = torch.topk(biased, self.topk, dim=-1)

        if self.topk > 1 and self.use_mod:
            skip_idx = self.num_experts - 1
            n_mask = expert_choice == skip_idx
            cumsum_mask = torch.cumsum(n_mask, dim=-1)
            expert_choice = expert_choice.masked_fill(cumsum_mask > 0, skip_idx)

        route_prob = torch.gather(expert_prob, dim=1, index=expert_choice)
        if self.use_mod and self.skip_expert_mode == "zero":
            skip_mask = expert_choice == self.num_real_experts
            route_prob = route_prob.masked_fill(skip_mask, 0.0)
            expert_choice = expert_choice.masked_fill(skip_mask, 0)
        if route_prob.dtype != hidden_states.dtype:
            route_prob = route_prob.to(hidden_states.dtype)

        return route_prob, expert_choice, router_hidden_states_next


def mod_premask_experts(
    experts_out: torch.Tensor,
    indices: torch.Tensor,
    num_moe_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    mod_mask = (indices != num_moe_experts).to(experts_out.dtype)
    return mod_mask, mod_mask * experts_out


def mod_blend(
    masked_experts: torch.Tensor,
    mod_mask: torch.Tensor,
    mod_out: torch.Tensor,
) -> torch.Tensor:
    return masked_experts + (1.0 - mod_mask) * mod_out


class ZayaBlock(nn.Module):
    """Zaya MoE mixer: ZayaRouter feeding FusedMoE with legacy or native skip class."""

    def __init__(
        self,
        config: ZayaConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.num_moe_experts = int(config.num_experts)
        self.mlp_expansion = int(config.zaya_mlp_expansion)
        self.topk = int(config.moe_router_topk)
        self.skip_expert_mode = str(config.skip_expert_mode)

        self.tp_size = get_parallel().tp_size
        if self.tp_size > self.num_moe_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} exceeds num_experts {self.num_moe_experts}"
            )

        assert config.activation_func == "swiglu", (
            "ZayaBlock only supports SwiGLU activation"
        )
        assert config.gated_linear_unit, "ZayaBlock requires gated_linear_unit=True"

        self.router = ZayaRouter(
            config=config,
            layer_id=layer_id,
            num_moe_experts=self.num_moe_experts,
            moe_router_topk=self.topk,
            mlp_expansion=self.mlp_expansion,
            quant_config=None,
            prefix=add_prefix("router", prefix),
        )

        intermediate = int(config.ffn_hidden_size) // 2
        self.experts = get_moe_impl_class(quant_config)(
            num_experts=self.num_moe_experts,
            top_k=self.topk,
            hidden_size=config.hidden_size,
            intermediate_size=intermediate,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
            activation="silu",
            reduce_results=False,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_router_hidden_states: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if hidden_states.shape[0] == 0:
            return hidden_states, hidden_states.new_zeros((0, self.mlp_expansion))

        probs, indices, router_hs_next = self.router(
            hidden_states, prev_router_hidden_states
        )

        if self.config.zaya_use_mod:
            if self.skip_expert_mode == "zero":
                # Native HF Zaya: skip-expert tokens already have probs=0 and
                # topk_ids=0, so expert output contributes zero on all backends.
                w_out = (
                    probs if probs.dtype == torch.float32 else probs.to(torch.float32)
                )
                id_out = (
                    indices if indices.dtype == torch.int32 else indices.to(torch.int32)
                )
                topk_out = StandardTopKOutput(
                    topk_weights=w_out,
                    topk_ids=id_out,
                    router_logits=w_out,
                )
                hidden_out = self.experts(hidden_states, topk_out)
                return hidden_out, router_hs_next

            if self.topk > 1:
                skip_mask = indices == self.num_moe_experts
                clamped_ids = torch.clamp(
                    indices, min=0, max=self.num_moe_experts - 1
                ).to(torch.int32)
                expert_probs = probs.masked_fill(skip_mask, 0.0).to(hidden_states.dtype)
                topk_out = StandardTopKOutput(
                    topk_weights=expert_probs,
                    topk_ids=clamped_ids,
                    router_logits=expert_probs,
                )
                hidden_out = self.experts(hidden_states, topk_out)
                if adds_replicated_output_to_partial():
                    first_skip = skip_mask & (
                        torch.cumsum(skip_mask.to(torch.int32), dim=-1) == 1
                    )
                    skip_prob = (
                        probs.to(hidden_states.dtype)
                        * first_skip.to(hidden_states.dtype)
                    ).sum(dim=-1, keepdim=True)
                    hidden_out = hidden_out + hidden_states * skip_prob
                return hidden_out, router_hs_next

            clamped_ids = torch.clamp(indices, min=0, max=self.num_moe_experts - 1).to(
                torch.int32
            )
            topk_out = StandardTopKOutput(
                topk_weights=probs.to(hidden_states.dtype),
                topk_ids=clamped_ids,
                router_logits=probs.to(hidden_states.dtype),
            )
            experts_out = self.experts(hidden_states, topk_out)
            mod_out = hidden_states * probs
            mod_mask, hidden_out = mod_premask_experts(
                experts_out, indices, self.num_moe_experts
            )
            if adds_replicated_output_to_partial():
                hidden_out = mod_blend(hidden_out, mod_mask, mod_out)
            return hidden_out, router_hs_next

        topk_out = StandardTopKOutput(
            topk_weights=probs.to(hidden_states.dtype),
            topk_ids=indices.to(torch.int32),
            router_logits=probs.to(hidden_states.dtype),
        )
        hidden_out = self.experts(hidden_states, topk_out)
        return hidden_out, router_hs_next


class ZayaDiffusionMarkovHead(nn.Module):
    """Rank-R TiDAR / DSpark Markov transition head: ``W1[prev] @ W2``."""

    def __init__(self, vocab_size: int, markov_rank: int) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.markov_rank = int(markov_rank)
        self.w1 = nn.Parameter(torch.empty(self.vocab_size, self.markov_rank))
        self.w2 = nn.Parameter(torch.empty(self.markov_rank, self.vocab_size))


# ---------------------------------------------------------------------------
# Decoder layers
# ---------------------------------------------------------------------------


class ZayaDecoderATTLayer(nn.Module):
    """Attention decoder layer: ``res_scale -> input_norm -> ZayaAttention``."""

    def __init__(
        self,
        config: ZayaConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_id = layer_id

        self.self_attn = ZayaAttention(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )
        self.input_norm = self._build_norm(config)
        if config.scale_residual_merge:
            self.res_scale = ResidualScaling(config, layer_id)
        else:
            self.res_scale = None
        (attn,) = self.stage_facts(res_scale=self.res_scale)
        (self.attn_boundary,) = append_stages((attn, self.input_norm))
        self.entry_boundary = self.attn_boundary

    @staticmethod
    def stage_facts(*, res_scale: Optional[ResidualScaling] = None):
        return (declare_attn(read=_ResidualMergeRead(res_scale)),)

    @staticmethod
    def _build_norm(config: ZayaConfig) -> nn.Module:
        if config.normalization == "RMSNorm":
            return RMSNorm(config.hidden_size, eps=config.norm_epsilon)
        if config.normalization == "LayerNorm":
            return nn.LayerNorm(config.hidden_size, eps=config.norm_epsilon)
        raise ValueError(f"Unsupported normalization: {config.normalization}")

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        prev_router_hidden_states: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        hidden_states = self.attn_boundary.prepare(hidden_states, forward_batch)
        hidden_states = self.self_attn(hidden_states, positions, forward_batch)
        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        return hidden_states, prev_router_hidden_states


class ZayaDecoderMLPLayer(nn.Module):
    """MoE decoder layer: ``res_scale -> input_norm -> ZayaBlock``."""

    def __init__(
        self,
        config: ZayaConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_id = layer_id

        self.zaya_block = ZayaBlock(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("zaya_block", prefix),
        )
        self.input_norm = ZayaDecoderATTLayer._build_norm(config)
        if config.scale_residual_merge:
            self.res_scale = ResidualScaling(config, layer_id)
        else:
            self.res_scale = None
        (ffn,) = self.stage_facts(res_scale=self.res_scale)
        (self.ffn_boundary,) = append_stages((ffn, self.input_norm))
        self.entry_boundary = self.ffn_boundary

    @staticmethod
    def stage_facts(*, res_scale: Optional[ResidualScaling] = None):
        return (
            declare_ffn(
                sparse=True,
                next_layer_sparse=True,
                read=_ResidualMergeRead(res_scale),
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        prev_router_hidden_states: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
        hidden_states, prev_router_hidden_states = self.zaya_block(
            hidden_states, prev_router_hidden_states
        )
        hidden_states = self.ffn_boundary.finish(hidden_states, forward_batch)
        return hidden_states, prev_router_hidden_states


_NATIVE_TOP_LEVEL_KEYS = {
    "model.embed_tokens.weight": "model.embed_tokens.weight",
    "model.norm.weight": "model.final_norm.weight",
    "model.input_hidden_states_scale": "model.layers.0.res_scale.hidden_states_scale",
    "model.input_hidden_states_bias": "model.layers.0.res_scale.hidden_states_bias",
}

_NATIVE_ATTN_SUFFIXES = {
    "input_layernorm.weight": "input_norm.weight",
    "self_attn.qkv_proj.q_proj.weight": "self_attn.qkv.linear_q.weight",
    "self_attn.qkv_proj.q_proj.bias": "self_attn.qkv.linear_q.bias",
    "self_attn.qkv_proj.k_proj.weight": "self_attn.qkv.linear_k.weight",
    "self_attn.qkv_proj.k_proj.bias": "self_attn.qkv.linear_k.bias",
    "self_attn.qkv_proj.v_proj_current.weight": "self_attn.qkv.val_proj1.weight",
    "self_attn.qkv_proj.v_proj_current.bias": "self_attn.qkv.val_proj1.bias",
    "self_attn.qkv_proj.v_proj_delayed.weight": "self_attn.qkv.val_proj2.weight",
    "self_attn.qkv_proj.v_proj_delayed.bias": "self_attn.qkv.val_proj2.bias",
    "self_attn.qkv_proj.conv_qk_depthwise.weight": "self_attn.qkv.conv_qk.0.weight",
    "self_attn.qkv_proj.conv_qk_depthwise.bias": "self_attn.qkv.conv_qk.0.bias",
    "self_attn.qkv_proj.conv_qk_grouped.weight": "self_attn.qkv.conv_qk.1.weight",
    "self_attn.qkv_proj.conv_qk_grouped.bias": "self_attn.qkv.conv_qk.1.bias",
    "self_attn.qk_norm.temp": "self_attn.qkv.temp",
    "self_attn.o_proj.weight": "self_attn.o_proj.weight",
    "self_attn.o_proj.bias": "self_attn.o_proj.bias",
}

_NATIVE_MOE_SUFFIXES = {
    "post_attention_layernorm.weight": "input_norm.weight",
    "mlp.gate.down_proj.weight": "zaya_block.router.down_proj.weight",
    "mlp.gate.down_proj.bias": "zaya_block.router.down_proj.bias",
    "mlp.gate.router_states_scale": "zaya_block.router.router_states_scale",
    "mlp.gate.router_mlp.norm.weight": "zaya_block.router.rmsnorm_eda.weight",
    "mlp.gate.router_mlp.fc1.weight": "zaya_block.router.router_mlp.0.weight",
    "mlp.gate.router_mlp.fc1.bias": "zaya_block.router.router_mlp.0.bias",
    "mlp.gate.router_mlp.fc2.weight": "zaya_block.router.router_mlp.2.weight",
    "mlp.gate.router_mlp.fc2.bias": "zaya_block.router.router_mlp.2.bias",
    "mlp.gate.router_mlp.out_proj.weight": "zaya_block.router.router_mlp.4.weight",
    "mlp.gate.balancing_biases": "zaya_block.router.balancing_biases",
}

_NATIVE_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_NATIVE_FUSED_EXPERT_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$"
)


def _native_to_legacy_key(name: str, num_native_layers: int) -> str:
    if name in _NATIVE_TOP_LEVEL_KEYS:
        return _NATIVE_TOP_LEVEL_KEYS[name]
    match = _NATIVE_LAYER_RE.match(name)
    if match is None:
        return name
    k = int(match.group(1))
    suffix = match.group(2)
    if suffix in _NATIVE_ATTN_SUFFIXES:
        return f"model.layers.{2 * k}.{_NATIVE_ATTN_SUFFIXES[suffix]}"
    if suffix in _NATIVE_MOE_SUFFIXES:
        return f"model.layers.{2 * k + 1}.{_NATIVE_MOE_SUFFIXES[suffix]}"
    for native_block, internal_layer in (
        ("post_attention_residual_scale", 2 * k + 1),
        ("post_mlp_residual_scale", 2 * k + 2),
    ):
        prefix = f"{native_block}."
        if suffix.startswith(prefix):
            field = suffix[len(prefix) :]
            if internal_layer == 2 * num_native_layers:
                return f"model.res_scale.{field}"
            return f"model.layers.{internal_layer}.res_scale.{field}"
    return name


_NATIVE_SCALE_SUFFIXES = (
    "_scale",
    "_scale_inv",
    ".weight_scale",
    ".weight_scale_inv",
    ".input_scale",
)


def _native_weights_to_legacy(
    weights: Iterable[tuple[str, torch.Tensor]],
    num_native_layers: int,
    num_experts: Optional[int] = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    for name, tensor in weights:
        match = _NATIVE_FUSED_EXPERT_RE.match(name)
        if match is not None:
            k = int(match.group(1))
            proj_name = match.group(2)
            if tensor.ndim != 3:
                raise ValueError(
                    f"Expected 3D stacked expert tensor for {name!r}, got shape {tuple(tensor.shape)}"
                )
            if num_experts is not None and tensor.shape[0] != num_experts:
                raise ValueError(
                    f"Expert count mismatch for {name!r}: expected {num_experts}, got {tensor.shape[0]}"
                )
            if proj_name == "gate_up_proj" and tensor.shape[1] % 2 != 0:
                raise ValueError(
                    f"Expected even dim 1 for {name!r}, got shape {tuple(tensor.shape)}"
                )
            kind = "linear_fc1" if proj_name == "gate_up_proj" else "linear_fc2"
            prefix = f"model.layers.{2 * k + 1}.zaya_block.experts"
            for expert_id in range(tensor.shape[0]):
                yield (
                    f"{prefix}.local_experts.{expert_id}.{kind}.weight",
                    tensor[expert_id],
                )
            continue
        mapped = _native_to_legacy_key(name, num_native_layers)
        if (
            mapped == name
            and _NATIVE_LAYER_RE.match(name)
            and name.endswith(_NATIVE_SCALE_SUFFIXES)
        ):
            raise ValueError(
                f"Unsupported native Zaya quantized scale tensor {name!r}. "
                "Provide unquantized native BF16 weights with online quantization."
            )
        yield mapped, tensor


# ---------------------------------------------------------------------------
# Top-level model
# ---------------------------------------------------------------------------


def _layer_class(layer_id: int):
    if layer_id % 2 == 0:
        return ZayaDecoderATTLayer
    return ZayaDecoderMLPLayer


def _build_layer(
    layer_id: int,
    config: ZayaConfig,
    quant_config: Optional[QuantizationConfig],
    prefix: str,
) -> nn.Module:
    return _layer_class(layer_id)(
        config=config,
        layer_id=layer_id,
        quant_config=quant_config,
        prefix=prefix,
    )


def stage_facts(layer_id: int):
    return _layer_class(layer_id).stage_facts()


class ZayaModel(nn.Module):
    def __init__(
        self,
        config: ZayaConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.pp_group = get_parallel().pp_group

        if self.pp_group.is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                org_num_embeddings=config.vocab_size,
                prefix=add_prefix("embed_tokens", prefix),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            lambda idx, prefix: _build_layer(
                layer_id=idx,
                config=config,
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=add_prefix("layers", prefix),
            stage_facts=stage_facts,
        )

        if self.pp_group.is_last_rank:
            self.final_norm = ZayaDecoderATTLayer._build_norm(config)
            if config.scale_residual_merge:
                self.res_scale = ResidualScaling(config, config.num_hidden_layers)
            else:
                self.res_scale = None
            self._final_merged_norm = _MergedNorm(
                _ResidualMergeRead(self.res_scale), self.final_norm
            )
        else:
            self.final_norm = PPMissingLayer()
            self.res_scale = None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        inputs_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> torch.Tensor:
        if self.pp_group.is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_tokens(input_ids)
            residual_batch.start(forward_batch)
        else:
            assert pp_proxy_tensors is not None
            hidden_states = self.layers[self.start_layer].entry_boundary.from_pp(
                pp_proxy_tensors, forward_batch
            )

        prev_router_hidden_states: Optional[torch.Tensor] = None
        for i in range(self.start_layer, self.end_layer):
            hidden_states, prev_router_hidden_states = self.layers[i](
                hidden_states=hidden_states,
                positions=positions,
                forward_batch=forward_batch,
                prev_router_hidden_states=prev_router_hidden_states,
            )

        if not self.pp_group.is_last_rank:
            return residual_batch.to_pp(hidden_states, forward_batch)
        return residual_batch.final_norm(
            hidden_states, forward_batch, self._final_merged_norm
        )


class _ZayaLogitsProcessor(LogitsProcessor):
    """Applies unquantized output-head bias when enabled on native Zaya heads."""

    def _compute_lm_head(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: Optional[torch.Tensor] = None,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bias = (
            embedding_bias
            if embedding_bias is not None
            else (lm_head.bias if isinstance(lm_head, ParallelLMHead) else None)
        )
        logits = super()._compute_lm_head(hidden_states, lm_head, bias, out=out)
        if (
            bias is not None
            and isinstance(lm_head, VocabParallelEmbedding)
            and not isinstance(lm_head, BaseLayerWithLoRA)
            and not should_apply_lm_head_quant_method(lm_head, lm_head.quant_method)
        ):
            if out is not None and logits is out:
                logits.add_(bias.to(dtype=logits.dtype))
            else:
                logits = logits + bias.to(dtype=logits.dtype)
        return logits


class _ZayaLogitsProcessor(LogitsProcessor):
    """Applies unquantized output-head bias when enabled on native Zaya heads."""

    def _compute_lm_head(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: Optional[torch.Tensor] = None,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bias = (
            embedding_bias
            if embedding_bias is not None
            else (lm_head.bias if isinstance(lm_head, ParallelLMHead) else None)
        )
        logits = super()._compute_lm_head(hidden_states, lm_head, bias, out=out)
        if (
            bias is not None
            and isinstance(lm_head, VocabParallelEmbedding)
            and not isinstance(lm_head, BaseLayerWithLoRA)
            and not should_apply_lm_head_quant_method(lm_head, lm_head.quant_method)
        ):
            if out is not None and logits is out:
                logits.add_(bias.to(dtype=logits.dtype))
            else:
                logits = logits + bias.to(dtype=logits.dtype)
        return logits


class ZayaForCausalLM(nn.Module):
    def __init__(
        self,
        config: ZayaConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.pp_group = get_parallel().pp_group

        self.model = ZayaModel(
            config=config,
            quant_config=quant_config,
            prefix=add_prefix("model", prefix),
        )

        if self.pp_group.is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                org_num_embeddings=config.vocab_size,
                bias=bool(config.lm_head_bias),
                quant_config=None,
                use_attn_tp_group=get_parallel().enable_dp_lm_head,
                prefix=add_prefix("lm_head", prefix),
            )
            if config.tie_word_embeddings and self.pp_group.is_first_rank:
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)

            if config.has_tidar_heads:
                self.diffusion_output_layer = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    org_num_embeddings=config.vocab_size,
                    bias=False,
                    quant_config=None,
                    use_attn_tp_group=get_parallel().enable_dp_lm_head,
                    prefix=add_prefix("diffusion_output_layer", prefix),
                )
                self.diffusion_markov_head = ZayaDiffusionMarkovHead(
                    vocab_size=config.vocab_size,
                    markov_rank=int(config.tidar_markov_rank or 256),
                )
            else:
                self.diffusion_output_layer = None
                self.diffusion_markov_head = None
        else:
            self.lm_head = PPMissingLayer()
            self.diffusion_output_layer = None
            self.diffusion_markov_head = None

        self.logits_processor = _ZayaLogitsProcessor(config)
        self._loaded_expert_ids: dict[str, set[int]] = {}
        self._loaded_tidar_params: set[str] = set()

    def get_attention_sliding_window_size(self) -> Optional[int]:
        return self.config.get_attention_sliding_window_size()

    def _project_vocab_head(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: Optional[torch.Tensor] = None,
        *,
        apply_softcap: bool = False,
    ) -> torch.Tensor:
        # Compute full-vocabulary logits without an unnecessary FP32 copy.
        lp = self.logits_processor
        logits = lp._compute_lm_head(hidden_states, lm_head, embedding_bias)
        if lp.logit_scale is not None:
            logits.mul_(lp.logit_scale)
        if lp.do_tensor_parallel_all_gather:
            if lp.use_attn_tp_group:
                logits = lp._gather_attn_tp_logits(logits)
            else:
                logits = lp._logits_gatherer(logits)
        if logits.shape[-1] > self.config.vocab_size:
            logits = logits[:, : self.config.vocab_size]
        if apply_softcap and lp.final_logit_softcapping:
            cap = float(lp.final_logit_softcapping)
            if logits.is_cuda and logits.dtype in (torch.float16, torch.bfloat16):
                logits = softcap_to_float32_logits(
                    logits, cap, torch.empty_like(logits, dtype=torch.float32)
                )
            else:
                logits = cap * torch.tanh(logits.float() / cap)
        return logits

    def compute_diffusion_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project selected canvas hidden states through ``diffusion_output_layer``."""
        if self.diffusion_output_layer is None:
            raise RuntimeError("Checkpoint has no diffusion_output_layer")
        return self._project_vocab_head(hidden_states, self.diffusion_output_layer)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        inputs_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> torch.Tensor:
        hidden_states = self.model(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            inputs_embeds=inputs_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        if not self.pp_group.is_last_rank:
            return hidden_states

        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    # ---------------- weight loading ----------------

    _EXPERT_RE = re.compile(
        r"^(.*\.zaya_block\.experts)\.local_experts\.(\d+)\.(linear_fc1|linear_fc2)\.weight$"
    )
    _TIDAR_HEAD_PARAMS = (
        "diffusion_output_layer.weight",
        "diffusion_markov_head.w1",
        "diffusion_markov_head.w2",
    )

    @staticmethod
    def _validate_expert_tensor(
        ckpt_name: str,
        expert_id: int,
        kind: str,
        loaded_weight: torch.Tensor,
        expected_experts: int,
    ) -> None:
        if expert_id < 0 or expert_id >= expected_experts:
            raise ValueError(
                f"Out-of-range expert_id {expert_id} for {ckpt_name!r} "
                f"(num_experts={expected_experts})"
            )
        if loaded_weight.ndim != 2:
            raise ValueError(
                f"Expected 2D expert weight for {ckpt_name!r}, got shape {tuple(loaded_weight.shape)}"
            )
        if kind == "linear_fc1" and loaded_weight.shape[0] % 2 != 0:
            raise ValueError(
                f"Expected even dim 0 for {ckpt_name!r}, got shape {tuple(loaded_weight.shape)}"
            )

    @staticmethod
    def _validate_param_shape(
        ckpt_name: str, param: torch.Tensor, loaded_weight: torch.Tensor
    ) -> None:
        expected_ckpt_shape = param.__dict__.get("expected_ckpt_shape")
        if expected_ckpt_shape is not None:
            if tuple(loaded_weight.shape) != tuple(expected_ckpt_shape):
                raise ValueError(
                    f"Attempted to load weight ({loaded_weight.size()}) "
                    f"into parameter ({param.size()}) for {ckpt_name!r}"
                )
            return
        if (param.numel() == 1 and loaded_weight.numel() == 1) or (
            loaded_weight.ndim == 0 and param.numel() == 1
        ):
            return
        if loaded_weight.ndim != param.ndim:
            raise ValueError(
                f"Attempted to load weight ({loaded_weight.size()}) "
                f"into parameter ({param.size()}) for {ckpt_name!r}"
            )
        weight_loader = param.__dict__.get("weight_loader", default_weight_loader)
        if weight_loader is default_weight_loader:
            if param.size() != loaded_weight.size():
                raise ValueError(
                    f"Attempted to load weight ({loaded_weight.size()}) "
                    f"into parameter ({param.size()}) for {ckpt_name!r}"
                )
            return

        owner = (
            weight_loader.__self__
            if isinstance(weight_loader, types.MethodType)
            else None
        )
        output_dim = param.__dict__.get("output_dim")
        input_dim = param.__dict__.get("input_dim")

        if isinstance(owner, VocabParallelEmbedding):
            sharded_dim = output_dim
            if sharded_dim is None:
                if loaded_weight.shape != param.shape:
                    raise ValueError(
                        f"Attempted to load weight ({loaded_weight.size()}) "
                        f"into parameter ({param.size()}) for {ckpt_name!r}"
                    )
                return
            packed_dim = param.__dict__.get("packed_dim")
            packed_factor = (
                max(int(param.packed_factor), 1) if packed_dim == sharded_dim else 1
            )
            tp_size = max(int(owner.tp_size), 1)
            presharded = bool(owner.use_presharded_weights)
            org_vocab = owner.org_vocab_size
            for axis in range(param.ndim):
                if axis != sharded_dim:
                    if loaded_weight.shape[axis] != param.shape[axis]:
                        raise ValueError(
                            f"Attempted to load weight ({loaded_weight.size()}) "
                            f"into parameter ({param.size()}) for {ckpt_name!r}"
                        )
                elif org_vocab is not None:
                    expected = (
                        org_vocab // packed_factor
                        if packed_dim == sharded_dim
                        else org_vocab // (tp_size if presharded else 1)
                    )
                    if loaded_weight.shape[axis] != expected:
                        raise ValueError(
                            f"Attempted to load weight ({loaded_weight.size()}) "
                            f"into parameter ({param.size()}) for {ckpt_name!r}"
                        )
                elif loaded_weight.shape[axis] not in (
                    param.shape[axis],
                    param.shape[axis] * tp_size,
                ):
                    raise ValueError(
                        f"Attempted to load weight ({loaded_weight.size()}) "
                        f"into parameter ({param.size()}) for {ckpt_name!r}"
                    )
            return

        if isinstance(owner, (ColumnParallelLinear, RowParallelLinear)):
            from sglang.srt.distributed.utils import get_group_rank_size

            tp_size = get_group_rank_size(owner.tp_group)[1]
            presharded = bool(owner.use_presharded_weights)
            is_col = isinstance(owner, ColumnParallelLinear)
            sharded_dim = (
                None
                if (presharded or tp_size <= 1)
                else (output_dim if is_col else input_dim)
            )
            full_dim = owner.output_size if is_col else owner.input_size
            for axis in range(param.ndim):
                if axis != sharded_dim:
                    if loaded_weight.shape[axis] != param.shape[axis]:
                        raise ValueError(
                            f"Attempted to load weight ({loaded_weight.size()}) "
                            f"into parameter ({param.size()}) for {ckpt_name!r}"
                        )
                else:
                    allowed = {param.shape[axis] * tp_size}
                    if full_dim is not None:
                        allowed.add(int(full_dim))
                    if loaded_weight.shape[axis] not in allowed:
                        raise ValueError(
                            f"Attempted to load weight ({loaded_weight.size()}) "
                            f"into parameter ({param.size()}) for {ckpt_name!r}"
                        )
            return

        if isinstance(owner, ReplicatedLinear):
            if loaded_weight.shape != param.shape:
                raise ValueError(
                    f"Attempted to load weight ({loaded_weight.size()}) "
                    f"into parameter ({param.size()}) for {ckpt_name!r}"
                )
            return

        sharded_axes = {d for d in (output_dim, input_dim) if d is not None}
        for axis in range(param.ndim):
            if axis not in sharded_axes:
                if loaded_weight.shape[axis] != param.shape[axis]:
                    raise ValueError(
                        f"Attempted to load weight ({loaded_weight.size()}) "
                        f"into parameter ({param.size()}) for {ckpt_name!r}"
                    )
            elif loaded_weight.shape[axis] < param.shape[axis]:
                raise ValueError(
                    f"Attempted to load weight ({loaded_weight.size()}) "
                    f"into parameter ({param.size()}) for {ckpt_name!r}"
                )

    def _prevalidate_weight_entry(
        self,
        ckpt_name: str,
        loaded_weight: torch.Tensor,
        params_dict: dict[str, torch.Tensor],
        fused_moe_modules: dict[str, nn.Module],
        expected_experts: int,
    ) -> None:
        if ckpt_name == "lm_head.weight" and self.config.tie_word_embeddings:
            return
        if "rotary_emb" in ckpt_name:
            return
        if (
            ckpt_name == "model.embed_tokens.weight"
            and self.config.tie_word_embeddings
            and self.pp_group.is_last_rank
            and not self.pp_group.is_first_rank
            and "lm_head.weight" in params_dict
        ):
            self._validate_param_shape(
                ckpt_name, params_dict["lm_head.weight"], loaded_weight
            )
            return

        match = self._EXPERT_RE.match(ckpt_name)
        if match is not None:
            experts_prefix = match.group(1)
            expert_id = int(match.group(2))
            kind = match.group(3)
            self._validate_expert_tensor(
                ckpt_name, expert_id, kind, loaded_weight, expected_experts
            )
            moe_module = fused_moe_modules.get(experts_prefix)
            if moe_module is None:
                return
            param_name = (
                f"{experts_prefix}.w13_weight"
                if kind == "linear_fc1"
                else f"{experts_prefix}.w2_weight"
            )
            param = params_dict.get(param_name)
            if (
                param is not None
                and param.ndim == 3
                and loaded_weight.dtype.itemsize == param.dtype.itemsize
            ):
                tp_size = (
                    max(int(moe_module.moe_tp_size), 1)
                    if isinstance(moe_module, FusedMoE)
                    else 1
                )
                exp_rows, exp_cols = param.shape[1], param.shape[2]
                if kind == "linear_fc1":
                    if (
                        loaded_weight.shape[0] not in (exp_rows, exp_rows * tp_size)
                        or loaded_weight.shape[1] != exp_cols
                    ):
                        raise ValueError(
                            f"Attempted to load expert weight ({loaded_weight.size()}) "
                            f"into parameter ({param.size()}) for {ckpt_name!r}"
                        )
                elif loaded_weight.shape[0] != exp_rows or loaded_weight.shape[
                    1
                ] not in (exp_cols, exp_cols * tp_size):
                    raise ValueError(
                        f"Attempted to load expert weight ({loaded_weight.size()}) "
                        f"into parameter ({param.size()}) for {ckpt_name!r}"
                    )
            return

        param = params_dict.get(ckpt_name)
        if param is None:
            return
        self._validate_param_shape(ckpt_name, param, loaded_weight)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        is_sequence = isinstance(weights, (list, tuple))
        if self.config.checkpoint_format == "native":
            weights = _native_weights_to_legacy(
                weights,
                num_native_layers=self.config.num_hidden_layers // 2,
                num_experts=self.config.num_experts,
            )
            if is_sequence:
                weights = list(weights)

        params_dict = dict(self.named_parameters())
        buffers_dict = dict(self.named_buffers())
        for key, buf in buffers_dict.items():
            params_dict.setdefault(key, buf)

        fused_moe_modules: dict[str, nn.Module] = {}
        for name, module in self.named_modules():
            if isinstance(module, ZayaBlock):
                fused_moe_modules[f"{name}.experts"] = module.experts

        loaded_params: set[str] = set()
        expected_experts = int(self.config.num_experts)

        # Pre-validate sequence update buckets before mutating any live weight.
        if is_sequence:
            for ckpt_name, loaded_weight in weights:
                self._prevalidate_weight_entry(
                    ckpt_name,
                    loaded_weight,
                    params_dict,
                    fused_moe_modules,
                    expected_experts,
                )

        for ckpt_name, loaded_weight in weights:
            if ckpt_name == "lm_head.weight" and self.config.tie_word_embeddings:
                continue
            if (
                ckpt_name == "model.embed_tokens.weight"
                and self.config.tie_word_embeddings
                and self.pp_group.is_last_rank
                and not self.pp_group.is_first_rank
                and "lm_head.weight" in params_dict
            ):
                param = params_dict["lm_head.weight"]
                weight_loader = param.__dict__.get(
                    "weight_loader", default_weight_loader
                )
                weight_loader(param, loaded_weight)
                loaded_params.add("lm_head.weight")
                continue
            if "rotary_emb" in ckpt_name:
                continue

            match = self._EXPERT_RE.match(ckpt_name)
            if match is not None:
                experts_prefix = match.group(1)
                expert_id = int(match.group(2))
                kind = match.group(3)
                self._validate_expert_tensor(
                    ckpt_name, expert_id, kind, loaded_weight, expected_experts
                )
                moe_module = fused_moe_modules.get(experts_prefix)
                if moe_module is None:
                    logger.warning(
                        "FusedMoE module %s missing for %s",
                        experts_prefix,
                        ckpt_name,
                    )
                    continue
                weight_loader = moe_module.weight_loader
                if kind == "linear_fc1":
                    param_name = f"{experts_prefix}.w13_weight"
                    param = params_dict.get(param_name)
                    if param is None:
                        continue
                    half = loaded_weight.shape[0] // 2
                    weight_loader(
                        param,
                        loaded_weight[:half],
                        ckpt_name,
                        shard_id="w1",
                        expert_id=expert_id,
                    )
                    weight_loader(
                        param,
                        loaded_weight[half:],
                        ckpt_name,
                        shard_id="w3",
                        expert_id=expert_id,
                    )
                    self._loaded_expert_ids.setdefault(param_name, set()).add(expert_id)
                    loaded_params.add(param_name)
                else:
                    param_name = f"{experts_prefix}.w2_weight"
                    param = params_dict.get(param_name)
                    if param is None:
                        continue
                    weight_loader(
                        param,
                        loaded_weight,
                        ckpt_name,
                        shard_id="w2",
                        expert_id=expert_id,
                    )
                    self._loaded_expert_ids.setdefault(param_name, set()).add(expert_id)
                    loaded_params.add(param_name)
                continue

            if ckpt_name not in params_dict:
                logger.warning(
                    "WARNING: checkpoint key %s has no matching parameter",
                    ckpt_name,
                )
                continue

            param = params_dict[ckpt_name]
            weight_loader = param.__dict__.get("weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded_params.add(ckpt_name)
            if ckpt_name in self._TIDAR_HEAD_PARAMS:
                self._loaded_tidar_params.add(ckpt_name)

        self.post_load_weights()
        return loaded_params

    def begin_full_weight_load(self) -> None:
        """Reset full-checkpoint completeness trackers before a full load."""
        self._loaded_expert_ids.clear()
        self._loaded_tidar_params.clear()

    def validate_loaded_weights(self) -> None:
        """Verify full-checkpoint completeness for declared TiDAR heads and experts."""
        if self.pp_group.is_last_rank and self.config.has_tidar_heads:
            missing = [
                name
                for name in self._TIDAR_HEAD_PARAMS
                if name not in self._loaded_tidar_params
            ]
            if missing:
                raise ValueError(
                    f"Incomplete TiDAR diffusion weights: missing {missing}"
                )
        expected_experts = int(self.config.num_experts)
        params_dict = dict(self.named_parameters())
        expected_expert_params: list[str] = []
        for name, module in self.named_modules():
            if isinstance(module, ZayaBlock):
                for suffix in ("w13_weight", "w2_weight"):
                    param_name = f"{name}.experts.{suffix}"
                    if param_name in params_dict:
                        expected_expert_params.append(param_name)
        seen_names = set(expected_expert_params)
        for param_name in expected_expert_params:
            seen_experts = self._loaded_expert_ids.get(param_name, ())
            if len(seen_experts) != expected_experts:
                raise ValueError(
                    f"Incomplete expert weights for {param_name!r}: "
                    f"loaded {len(seen_experts)} of {expected_experts} experts"
                )
        for param_name, seen_experts in self._loaded_expert_ids.items():
            if param_name not in seen_names and len(seen_experts) != expected_experts:
                raise ValueError(
                    f"Incomplete expert weights for {param_name!r}: "
                    f"loaded {len(seen_experts)} of {expected_experts} experts"
                )

    def post_load_weights(self) -> None:
        """Refresh folded Zaya decode, conv, QKV, and router buffers after weight load."""
        self.fold_decode_constants()

    def _refresh_after_direct_weight_update(self) -> None:
        # Keep folded CCA, QKV, router, and TiDAR buffers live after direct updates.
        self.post_load_weights()

    def fold_decode_constants(self) -> None:
        """Precompute load-time constants (folded conv, packed QKV, MOD)."""
        for module in self.modules():
            if isinstance(module, CCA):
                module.fold_decode_conv()
                module.fold_qkv_projections()
            elif isinstance(module, ZayaRouter):
                module.fold_router_weights()


EntryClass = ZayaForCausalLM
