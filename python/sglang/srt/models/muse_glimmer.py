# Copyright 2023-2026 SGLang Team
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
# ==============================================================================

import logging
import math
from array import array
from typing import Iterable, List, Optional, Tuple, Union

import torch
from torch import nn
from transformers.activations import ACT2FN
from transformers.vision_utils import (
    get_vision_cu_seqlens,
    get_vision_position_ids,
    get_vision_window_index,
)

from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import FusedQKNorm
from sglang.kernels.ops.layernorm.beam_fused import BeamSandwichResidualRMSNormOp
from sglang.kernels.ops.layernorm.sandwich_rmsnorm_nvfp4_quant import (
    sandwich_rmsnorm_nvfp4_quant,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.attention.vision import (
    VisionAttention,
    VisionAttentionMetadata,
    prepare_vision_attention_metadata,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.qk_norm import apply_qk_norm
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.silu_fp4_quant_fusion import (
    can_run_silu_fp4_quant_fusion,
    maybe_enable_silu_fp4_quant_fusion,
    silu_and_mul_fp4_quant,
)
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import RotaryEmbedding, get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.lora.layers import BaseLayerWithLoRA
from sglang.srt.managers.mm_utils import (
    general_mm_embed_routine,
    pad_mm_tokens,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from sglang.srt.models.utils import permute_inv
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_forward,
    get_lora,
    get_model,
    get_parallel,
)
from sglang.srt.utils import is_cpu, is_cuda

_is_cuda = is_cuda()
_is_cpu = is_cpu()

if _is_cuda:
    from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
elif _is_cpu:
    _fused_sigmoid_mul_cpu = torch.ops.sgl_kernel.fused_sigmoid_mul_cpu

    def fused_sigmoid_mul(x, gate, inplace=True):
        if not inplace:
            x = x.clone()
        _fused_sigmoid_mul_cpu(x, gate)
        return x


logger = logging.getLogger(__name__)

# The four per-layer norms whose checkpoint weight is an offset from 1.0.
_OFFSET_NORM_SUFFIXES = (
    "input_layernorm.weight",
    "post_attn_norm.weight",
    "post_attention_layernorm.weight",
    "post_ffn_norm.weight",
)

_VISION_NAME_FRAGMENTS = (
    "vision_encoder",
    "vision_tower",
    "vision_adapter",
    "vision_projection",
    "perception_emb_norm",
)

# Shared by _vendor_weight_name and hf_to_sglang_mapper;
# a rule missing from one silently breaks the other.
_VENDOR_TO_SGLANG = WeightsMapper(
    orig_to_new_prefix={
        "model.language_model.": "model.",
        # The vision modules hang off the entry class, not off ``model``.
        "model.vision_": "vision_",
    },
    # Only the first matching substring is applied; keep these non-overlapping.
    orig_to_new_substr={
        "post_attention_layernorm": "post_attn_norm",
        "pre_feedforward_layernorm": "post_attention_layernorm",
        "post_feedforward_layernorm": "post_ffn_norm",
        "self_attn.gate_proj": "self_attn.output_gate_proj",
    },
)


def _vendor_weight_name(name: str) -> str:
    return _VENDOR_TO_SGLANG.apply_list([name])[0]


def get_attention_sliding_window_size(config) -> int:
    return config.sliding_window - 1


class MuseGlimmerMLP(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )
        if config.hidden_act != "silu":
            raise ValueError(
                f"Muse Glimmer expects hidden_act=silu, got {config.hidden_act}"
            )
        self.act_fn = SiluAndMul()
        self._enable_silu_fp4_quant_fusion = False
        self._use_dense_silu_nvfp4 = False
        self._masked_m_cache: dict = {}
        self._down_input_scale_inv_1d = None
        maybe_enable_silu_fp4_quant_fusion(self)

    def forward(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
    ) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        if can_run_silu_fp4_quant_fusion(self, gate_up):
            x = silu_and_mul_fp4_quant(self, gate_up)
        else:
            x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


_QKVG_SHARDS = ("q_proj", "k_proj", "v_proj", "output_gate_proj")
_QKVG_REQUIRED_PARAMS = ("weight", "weight_scale", "weight_scale_2")
_QKVG_RAW_LOAD_FORMATS = frozenset(
    {
        "auto",
        "pt",
        "safetensors",
        "npcache",
        "fastsafetensors",
        "instanttensor",
        "runai_streamer",
    }
)


def _can_pack_qkvg(quant_config: Optional[QuantizationConfig], prefix: str) -> bool:
    lora = get_lora()
    if lora.enable_lora or lora.lora_paths:
        return False
    model_cfg = get_model()
    if (
        model_cfg.load_format not in _QKVG_RAW_LOAD_FORMATS
        or model_cfg.remote_instance_weight_loader_start_seed_via_transfer_engine
        or model_cfg.weight_cache_mode != "off"
    ):
        return False
    if quant_config is None or quant_config.get_name() != "modelopt_mixed":
        return False
    for name in _QKVG_SHARDS:
        shard = add_prefix(name, prefix)
        if (
            quant_config.resolve_quant_algo(shard) != "W4A16_NVFP4"
            or quant_config.is_layer_excluded(shard)
            or is_layer_skipped(shard, quant_config.exclude_modules)
        ):
            return False
    return True


class MuseGlimmerAttention(nn.Module):
    def __init__(
        self,
        config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        tp_size = get_parallel().tp_size
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim

        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size

        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)

        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        self.scaling = config.qk_scale_factor / self.head_dim

        self.use_rope = config.no_rope_layers[layer_id] == 1
        self.is_sliding = config.layer_types[layer_id] == "sliding_attention"
        self.use_qk_norm = config.use_qk_norm
        self.use_output_gate = config.use_attn_output_gate

        self.qkvg_proj = None
        self._qkvg_loaded: set[tuple[int, str]] = set()
        self._qkvg_finalized = False
        if (
            self.use_output_gate
            and self.total_num_kv_heads >= tp_size
            and _can_pack_qkvg(quant_config, prefix)
        ):
            self.qkvg_proj = MergedColumnParallelLinear(
                config.hidden_size,
                [
                    self.total_num_heads * self.head_dim,
                    self.total_num_kv_heads * self.head_dim,
                    self.total_num_kv_heads * self.head_dim,
                    self.total_num_heads * self.head_dim,
                ],
                bias=False,
                quant_config=quant_config.nvfp4a16_config,
                prefix=add_prefix("qkvg_proj", prefix),
            )
            self.qkvg_proj._weight_export_error = (
                "Weight export is not supported for packed W4A16 NVFP4 QKVG "
                "projections: sharded_state and remote export expect separate "
                "q/k/v/output_gate projections."
            )
            self._derived_weight_cache_error = (
                "Online weight updates are not supported for packed W4A16 "
                "NVFP4 QKVG projections: repacked weights cannot be restored in place."
            )
        self.unfused_qkv = quant_config is not None and self.qkvg_proj is None
        if self.unfused_qkv:
            if self.total_num_kv_heads < tp_size:
                raise ValueError(
                    "Muse Glimmer unfused q/k/v needs num_key_value_heads >= tp_size "
                    f"(got {self.total_num_kv_heads} kv heads, tp_size={tp_size}); "
                    "the KV-head replication QKVParallelLinear does is not "
                    "reproduced here."
                )
            self.q_proj = ColumnParallelLinear(
                config.hidden_size,
                self.total_num_heads * self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("q_proj", prefix),
            )
            self.k_proj = ColumnParallelLinear(
                config.hidden_size,
                self.total_num_kv_heads * self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("k_proj", prefix),
            )
            self.v_proj = ColumnParallelLinear(
                config.hidden_size,
                self.total_num_kv_heads * self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("v_proj", prefix),
            )
        elif self.qkvg_proj is None:
            self.qkv_proj = QKVParallelLinear(
                config.hidden_size,
                self.head_dim,
                self.total_num_heads,
                self.total_num_kv_heads,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("qkv_proj", prefix),
            )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
        )
        if self.use_output_gate and self.qkvg_proj is None:
            self.output_gate_proj = ColumnParallelLinear(
                config.hidden_size,
                self.total_num_heads * self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("output_gate_proj", prefix),
            )

        self.qk_norm = (
            RMSNorm(
                hidden_size=self.head_dim,
                eps=config.rms_norm_eps,
                has_weight=False,
            )
            if self.use_qk_norm
            else None
        )

        # Reference RoPE pairs adjacent elements (GPT-J), not NeoX.
        self.rotary_emb = (
            get_rope(
                self.head_dim,
                rotary_dim=self.head_dim,
                max_position=config.max_position_embeddings,
                base=config.rope_theta,
                is_neox_style=config.rope_is_neox_style,
            )
            if self.use_rope
            else None
        )

        exec_cfg = (
            get_exec() if get_context().is_config_namespace_published("exec") else None
        )
        cuda_graph_config = (
            exec_cfg.graph.cuda_graph_config if exec_cfg is not None else None
        )
        use_fused_qk_norm_store = (
            _is_cuda
            and self.qk_norm is not None
            and not self.qk_norm.has_weight
            and self.head_dim in (64, 128, 256)
            and not is_batch_invariant_mode_enabled()
            and exec_cfg is not None
            and (
                exec_cfg.kernel.enable_fused_qk_norm_rope is True
                and not exec_cfg.deterministic.enable_deterministic_inference
                and exec_cfg.deterministic.rl_on_policy_target is None
                and (
                    cuda_graph_config is None
                    or (
                        cuda_graph_config.prefill.tc_compiler != "inductor"
                        and cuda_graph_config.decode.tc_compiler != "inductor"
                    )
                )
            )
            and (
                self.rotary_emb is None
                or (
                    type(self.rotary_emb) is RotaryEmbedding
                    and not self.rotary_emb._force_native
                    and self.rotary_emb.rotary_dim == self.head_dim
                )
            )
        )
        self._fused_qk_norm = (
            FusedQKNorm(
                head_dim=self.head_dim,
                num_q_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                eps=self.qk_norm.variance_epsilon,
            )
            if use_fused_qk_norm_store
            else None
        )

        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            sliding_window_size=(
                get_attention_sliding_window_size(config) if self.is_sliding else -1
            ),
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )

    def finalize_qkvg(self) -> Optional[bool]:
        packed = self.qkvg_proj
        if packed is None or self._qkvg_finalized:
            return None

        if "weight_scale_2" not in packed._parameters or len(self._qkvg_loaded) < len(
            _QKVG_SHARDS
        ) * len(_QKVG_REQUIRED_PARAMS):
            return None

        scales = packed.weight_scale_2
        if torch.equal(scales, scales[0].expand_as(scales)):
            self._qkvg_finalized = True
            return True

        local_sizes = (self.q_size, self.kv_size, self.kv_size, self.q_size)
        start = 0
        with torch.no_grad(), torch.device(packed.weight.device):
            for i, name in enumerate(_QKVG_SHARDS):
                local_size = local_sizes[i]
                shard = ColumnParallelLinear(
                    self.hidden_size,
                    packed.output_sizes[i],
                    bias=False,
                    params_dtype=packed.params_dtype,
                    quant_config=packed.quant_method.quant_config,
                    prefix=packed.prefix.replace("qkvg_proj", name),
                )
                shard.weight.copy_(packed.weight[start : start + local_size])
                shard.weight_scale.copy_(
                    packed.weight_scale[start : start + local_size]
                )
                shard.weight_scale_2.copy_(scales[i : i + 1])
                setattr(self, name, shard)
                start += local_size
        self.qkvg_proj = None
        self.unfused_qkv = True
        self._qkvg_finalized = True
        return False

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        gate = None
        packed_qkv = None
        if self.qkvg_proj is not None:
            qkvg, _ = self.qkvg_proj(hidden_states)
            gate = qkvg[:, self.q_size + 2 * self.kv_size :]
            packed_qkv = qkvg
        elif self.unfused_qkv:
            q, _ = self.q_proj(hidden_states)
            k, _ = self.k_proj(hidden_states)
            v, _ = self.v_proj(hidden_states)
        else:
            qkv, _ = self.qkv_proj(hidden_states)
            packed_qkv = qkv

        backend = get_attn_backend()
        save_kv_cache = True
        if (
            packed_qkv is not None
            and packed_qkv.numel() > 0
            and self._fused_qk_norm is not None
            and not torch.compiler.is_compiling()
        ):
            kv_store = (
                backend.get_fused_kv_store_target(
                    self.attn, forward_batch, packed_qkv.dtype
                )
                if backend is not None
                else None
            )
            if kv_store is not None and kv_store[2].shape[0] < packed_qkv.shape[0]:
                kv_store = None
            if self.rotary_emb is not None:
                q, k = self._fused_qk_norm(
                    packed_qkv,
                    positions,
                    self.rotary_emb.cos_sin_cache,
                    kv_store=kv_store,
                    is_neox_style=self.rotary_emb.is_neox_style,
                )
            else:
                q, k = self._fused_qk_norm(packed_qkv, kv_store=kv_store)
            if kv_store is not None:
                k = None
                v = None
                save_kv_cache = False
            else:
                v = packed_qkv[
                    :, self.q_size + self.kv_size : self.q_size + 2 * self.kv_size
                ]
        else:
            if packed_qkv is not None:
                q, k, v = packed_qkv[:, : self.q_size + 2 * self.kv_size].split(
                    [self.q_size, self.kv_size, self.kv_size], dim=-1
                )
            if q.numel() > 0:
                if self.qk_norm is not None:
                    q, k = apply_qk_norm(
                        q,
                        k,
                        q_norm=self.qk_norm,
                        k_norm=self.qk_norm,
                        head_dim=self.head_dim,
                    )

                if self.rotary_emb is not None:
                    q, k = self.rotary_emb(positions, q, k)

        if self.use_output_gate and gate is None:
            gate, _ = self.output_gate_proj(hidden_states)

        if (
            gate is not None
            and backend is not None
            and backend.resolve(forward_batch.forward_mode).supports_output_gate
        ):
            attn_out = self.attn(
                q, k, v, forward_batch, save_kv_cache=save_kv_cache, output_gate=gate
            )
        else:
            attn_out = self.attn(q, k, v, forward_batch, save_kv_cache=save_kv_cache)
            if gate is not None:
                if _is_cuda or _is_cpu:
                    attn_out = fused_sigmoid_mul(attn_out, gate, inplace=True)
                else:
                    attn_out = torch.sigmoid(gate) * attn_out

        out, _ = self.o_proj(attn_out)
        return out


def _maybe_enable_sandwich_norm_fp4_quant_fusion(
    linear: nn.Module,
    hidden_size: int,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
) -> bool:
    from sglang.kernels.arch import current_arch
    from sglang.srt.layers.quantization.fp4_utils import get_fp4_gemm_runner_backend
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4LinearMethod

    qm = linear.quant_method
    if not (isinstance(qm, ModelOptFp4LinearMethod) and qm.quant_mode == "w4a4"):
        return False
    if qm.quant_config.is_awq:
        return False
    if get_fp4_gemm_runner_backend().is_marlin():
        return False
    if (
        hidden_size <= 0
        or hidden_size % 64 != 0
        or linear.input_size_per_partition != hidden_size
        or linear.params_dtype != torch.bfloat16
        or post_weight.dtype != torch.bfloat16
        or pre_weight.dtype != torch.bfloat16
    ):
        return False
    lora = get_lora()
    if lora.enable_lora or lora.lora_paths:
        return False
    execution = get_exec()
    if (
        execution.deterministic.enable_deterministic_inference
        or is_batch_invariant_mode_enabled()
    ):
        return False
    if not current_arch().is_sm_at_least(10):
        return False
    linear._accepts_prequantized_fp4 = True
    return True


class MuseGlimmerDecoderLayer(nn.Module):
    def __init__(
        self,
        config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = MuseGlimmerAttention(
            config,
            layer_id,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )
        self.post_attn_norm = RMSNorm(config.hidden_size, eps=config.post_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = MuseGlimmerMLP(
            config, quant_config=quant_config, prefix=add_prefix("mlp", prefix)
        )
        self.post_ffn_norm = RMSNorm(config.hidden_size, eps=config.post_norm_eps)
        self.sandwich_residual_norm = BeamSandwichResidualRMSNormOp()
        self._fuse_post_attn_norm_fp4 = _maybe_enable_sandwich_norm_fp4_quant_fusion(
            self.mlp.gate_up_proj,
            config.hidden_size,
            self.post_attn_norm.weight,
            self.post_attention_layernorm.weight,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(positions, hidden_states, forward_batch)
        hidden_states = residual + self.post_attn_norm(hidden_states)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + self.post_ffn_norm(hidden_states)
        return hidden_states

    def forward_fused(
        self,
        positions: torch.Tensor,
        normed: torch.Tensor,
        residual: torch.Tensor,
        forward_batch: ForwardBatch,
        next_norm: RMSNorm,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn = self.self_attn(positions, normed, forward_batch)
        if (
            self._fuse_post_attn_norm_fp4
            and attn.shape[0] > 0
            and not torch.compiler.is_dynamo_compiling()
            and not get_forward().sp_active
            and not isinstance(self.mlp.gate_up_proj, BaseLayerWithLoRA)
            and self.mlp.gate_up_proj.weights_padding_cols == 0
        ):
            x_fp4, x_scale, residual = sandwich_rmsnorm_nvfp4_quant(
                attn,
                residual,
                self.post_attn_norm.weight,
                self.post_attention_layernorm.weight,
                self.mlp.gate_up_proj.input_scale_inv,
                self.post_attn_norm.variance_epsilon,
                self.post_attention_layernorm.variance_epsilon,
            )
            mlp_input: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]] = (
                x_fp4,
                x_scale,
            )
        else:
            mlp_input, residual = self.sandwich_residual_norm(
                attn,
                residual,
                self.post_attn_norm.weight,
                self.post_attention_layernorm.weight,
                self.post_attn_norm.variance_epsilon,
                out_eps=self.post_attention_layernorm.variance_epsilon,
            )
        mlp_out = self.mlp(mlp_input)
        return self.sandwich_residual_norm(
            mlp_out,
            residual,
            self.post_ffn_norm.weight,
            next_norm.weight,
            self.post_ffn_norm.variance_epsilon,
            out_eps=next_norm.variance_epsilon,
        )


class MuseGlimmerModel(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.embed_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps, has_weight=False)
            if config.normalize_tok_embeddings
            else None
        )
        self.layers = nn.ModuleList(
            [
                MuseGlimmerDecoderLayer(
                    config,
                    i,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{i}", prefix),
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        # Reference MuseGlimmerFinalRMSNorm: weight is the scale, not an offset.
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.layers_to_capture: List[int] = []
        execution = get_exec()
        self.fuse_layers = (
            _is_cuda
            and len(self.layers) > 0
            and execution.offload.cpu_offload_gb <= 0
            and execution.offload.offload_group_size <= 0
            and not execution.deterministic.enable_deterministic_inference
            and not is_batch_invariant_mode_enabled()
        )

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_states = (
            self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        if self.embed_norm is not None:
            hidden_states = self.embed_norm(hidden_states)

        aux_hidden_states = []
        if (
            self.fuse_layers
            and hidden_states.is_cuda
            and hidden_states.ndim == 2
            and hidden_states.stride(1) == 1
        ):
            residual = hidden_states
            normed = self.layers[0].input_layernorm(residual)
            for i, layer in enumerate(self.layers):
                if i in self.layers_to_capture:
                    aux_hidden_states.append(residual)
                next_norm = (
                    self.layers[i + 1].input_layernorm
                    if i + 1 < len(self.layers)
                    else self.norm
                )
                normed, residual = layer.forward_fused(
                    positions, normed, residual, forward_batch, next_norm
                )
            hidden_states = normed
        else:
            for i, layer in enumerate(self.layers):
                if i in self.layers_to_capture:
                    aux_hidden_states.append(hidden_states)
                hidden_states = layer(positions, hidden_states, forward_batch)
            hidden_states = self.norm(hidden_states)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


def muse_glimmer_bilinear_pos_embed_lookup(
    grid_thw: torch.Tensor,
    num_grid_per_side: int,
    use_ij_pos_encoding: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bilinear resample of the position-embedding grid; returns (indices, weights) to gather-and-sum."""
    side = num_grid_per_side
    device = grid_thw.device
    index_parts: List[List[torch.Tensor]] = [[] for _ in range(4)]
    weight_parts: List[List[torch.Tensor]] = [[] for _ in range(4)]

    for t, h, w in grid_thw.tolist():
        # 1.0 samples the position grid with `meshgrid(pos_h, pos_w, indexing="xy")`
        # (height and width swap roles); 1.5+ (`use_ij_pos_encoding=True`) uses `indexing="ij"`.
        if use_ij_pos_encoding:
            t, h, w = int(t), int(h), int(w)
        else:
            t, h, w = int(t), int(w), int(h)
        h_grid = (torch.arange(h, device=device).float() + 0.5) * (side / h) - 0.5
        w_grid = (torch.arange(w, device=device).float() + 0.5) * (side / w) - 0.5

        h_floor = torch.floor(h_grid).long()
        w_floor = torch.floor(w_grid).long()
        h_ceil = h_floor + 1
        w_ceil = w_floor + 1
        h_frac = h_grid - h_floor.float()
        w_frac = w_grid - w_floor.float()

        h_floor_valid = (h_floor >= 0) & (h_floor <= side - 1)
        h_ceil_valid = (h_ceil >= 0) & (h_ceil <= side - 1)
        w_floor_valid = (w_floor >= 0) & (w_floor <= side - 1)
        w_ceil_valid = (w_ceil >= 0) & (w_ceil <= side - 1)
        h_floor = h_floor.clamp(0, side - 1)
        h_ceil = h_ceil.clamp(0, side - 1)
        w_floor = w_floor.clamp(0, side - 1)
        w_ceil = w_ceil.clamp(0, side - 1)

        h_floor_offset = h_floor * side
        h_ceil_offset = h_ceil * side
        corner_indices = [
            (h_floor_offset[:, None] + w_floor[None, :]).flatten(),
            (h_floor_offset[:, None] + w_ceil[None, :]).flatten(),
            (h_ceil_offset[:, None] + w_floor[None, :]).flatten(),
            (h_ceil_offset[:, None] + w_ceil[None, :]).flatten(),
        ]
        corner_weights = [
            (
                (1 - h_frac)[:, None]
                * (1 - w_frac)[None, :]
                * (h_floor_valid[:, None] & w_floor_valid[None, :])
            ).flatten(),
            (
                (1 - h_frac)[:, None]
                * w_frac[None, :]
                * (h_floor_valid[:, None] & w_ceil_valid[None, :])
            ).flatten(),
            (
                h_frac[:, None]
                * (1 - w_frac)[None, :]
                * (h_ceil_valid[:, None] & w_floor_valid[None, :])
            ).flatten(),
            (
                h_frac[:, None]
                * w_frac[None, :]
                * (h_ceil_valid[:, None] & w_ceil_valid[None, :])
            ).flatten(),
        ]
        for corner in range(4):
            index_parts[corner].append(corner_indices[corner].repeat(t))
            weight_parts[corner].append(corner_weights[corner].repeat(t))

    indices = torch.stack([torch.cat(part) for part in index_parts])
    weights = torch.stack([torch.cat(part) for part in weight_parts])
    return indices, weights


class MuseGlimmerVisionPatchEmbedder(nn.Module):
    """Linear patch projection plus a bilinearly resampled learned position grid."""

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.num_grid_per_side = config.pos_emb_height
        self.use_ij_pos_encoding = bool(getattr(config, "use_ij_pos_encoding", False))
        self.patch_embedding = ReplicatedLinear(
            config.patch_temporal * 3 * config.patch_size**2,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("patch_embedding", prefix),
        )
        self.position_embedding_table = nn.Embedding(
            config.pos_emb_height * config.pos_emb_width, config.hidden_size
        )

    def forward(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        embeddings, _ = self.patch_embedding(pixel_values)
        indices, weights = muse_glimmer_bilinear_pos_embed_lookup(
            grid_thw,
            self.num_grid_per_side,
            use_ij_pos_encoding=self.use_ij_pos_encoding,
        )
        indices = indices.to(embeddings.device)
        weights = weights.to(device=embeddings.device, dtype=torch.float32)
        pos_embeds = (
            self.position_embedding_table(indices).float() * weights[:, :, None]
        ).sum(0)
        return embeddings + pos_embeds.to(embeddings.dtype)


class MuseGlimmerVisionRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float):
        super().__init__()
        spatial_dim = head_dim // 2
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # position_ids: (total_patches, 2) laid out as (width, height).
        freqs = position_ids.float()[:, :, None] * self.inv_freq[None, None, :]
        freq = torch.cat([freqs[:, 0], freqs[:, 1]], dim=-1)
        return freq.cos(), freq.sin()


class MuseGlimmerVisionMLP(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.fc1 = ColumnParallelLinear(
            config.hidden_size,
            config.intermediate_size,
            bias=True,
            quant_config=quant_config,
            prefix=add_prefix("fc1", prefix),
        )
        self.fc2 = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=True,
            quant_config=quant_config,
            prefix=add_prefix("fc2", prefix),
        )
        self.act = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.fc1(x)
        x = self.act(x)
        x, _ = self.fc2(x)
        return x


class MuseGlimmerVisionEncoderLayer(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn = VisionAttention(
            embed_dim=config.hidden_size,
            num_heads=config.num_attention_heads,
            head_dim=config.head_dim,
            projection_size=config.num_attention_heads * config.head_dim,
            use_qkv_parallel=True,
            qkv_bias=True,
            proj_bias=True,
            flatten_batch=True,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )
        self.mlp = MuseGlimmerVisionMLP(
            config, quant_config=quant_config, prefix=add_prefix("mlp", prefix)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        forward_metadata: VisionAttentionMetadata,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            forward_metadata=forward_metadata,
        )
        return hidden_states + self.mlp(self.norm2(hidden_states))


class MuseGlimmerVisionModel(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.merge_size = config.merge_size
        self.patch_size = config.patch_size
        self.video_compression_ratio = int(
            getattr(config, "video_compression_ratio", 1)
        )
        self.video_pool_factor = math.isqrt(self.video_compression_ratio)
        # Square position grid; the window is the full extent of that grid.
        self.window_size = config.pos_emb_height * config.patch_size
        self.attention_types = config.attention_types

        self.patch_embedder = MuseGlimmerVisionPatchEmbedder(
            config,
            quant_config=quant_config,
            prefix=add_prefix("patch_embedder", prefix),
        )
        self.rotary_emb = MuseGlimmerVisionRotaryEmbedding(
            config.head_dim, config.rope_theta
        )
        self.ln_pre = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layers = nn.ModuleList(
            [
                MuseGlimmerVisionEncoderLayer(
                    config,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{i}", prefix),
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.ln_post = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    @property
    def dtype(self) -> torch.dtype:
        return self.ln_pre.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.ln_pre.weight.device

    def pixel_shuffle(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        """Fold each ``merge_size x merge_size`` patch block into one wider token."""
        factor = self.merge_size
        dim = hidden_states.shape[-1]
        outputs = []
        offset = 0

        for t, h, w in grid_thw.tolist():
            t, h, w = int(t), int(h), int(w)
            num_tokens = t * h * w
            chunk = hidden_states[offset : offset + num_tokens]
            offset += num_tokens

            num_out_per_frame = (h // factor) * (w // factor)
            block_perm = torch.arange(h * w, device=hidden_states.device)
            block_perm = (
                block_perm.view(h // factor, factor, w // factor, factor)
                .permute(0, 2, 1, 3)
                .reshape(-1)
            )
            if t > 1:
                frame_offsets = (
                    torch.arange(t, device=hidden_states.device) * h * w
                ).view(t, 1)
                block_perm = (block_perm.unsqueeze(0) + frame_offsets).reshape(-1)

            merged = chunk[block_perm].view(t * num_out_per_frame, factor * factor, dim)
            merged = (
                merged.permute(0, 2, 1)
                .contiguous()
                .view(t * num_out_per_frame, dim * factor * factor)
            )
            outputs.append(merged)

        return torch.cat(outputs, dim=0)

    def _pool_video_features(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, pool_factor: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Average contiguous ``pool_factor x pool_factor`` blocks before pixel shuffle."""
        dim = hidden_states.shape[-1]
        pooled_chunks = []
        offset = 0
        for frames, height, width in grid_thw.tolist():
            frames, height, width = int(frames), int(height), int(width)
            if height % pool_factor != 0 or width % pool_factor != 0:
                raise ValueError(
                    f"Video patch grid ({height}, {width}) must be divisible by "
                    f"pool_factor={pool_factor}."
                )
            n = frames * height * width
            chunk = hidden_states[offset : offset + n]
            chunk = (
                chunk.view(
                    frames,
                    height // pool_factor,
                    pool_factor,
                    width // pool_factor,
                    pool_factor,
                    dim,
                )
                .mean(dim=(2, 4), dtype=torch.float32)
                .to(hidden_states.dtype)
                .reshape(-1, dim)
            )
            pooled_chunks.append(chunk)
            offset += n
        pooled_grid_thw = torch.stack(
            [
                grid_thw[:, 0],
                grid_thw[:, 1] // pool_factor,
                grid_thw[:, 2] // pool_factor,
            ],
            dim=-1,
        )
        return torch.cat(pooled_chunks, dim=0), pooled_grid_thw

    def _forward_chunk(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor, pool_factor: int = 1
    ) -> torch.Tensor:
        pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)
        hidden_states = self.patch_embedder(pixel_values, grid_thw)
        hidden_states = self.ln_pre(hidden_states)

        cu_seqlens = get_vision_cu_seqlens(grid_thw).to(self.device)
        window_index, cu_window_seqlens = get_vision_window_index(
            grid_thw,
            spatial_merge_size=1,
            window_size=self.window_size,
            patch_size=self.patch_size,
        )
        window_index = window_index.to(self.device)
        cu_window_seqlens = cu_window_seqlens.to(self.device)

        # The reference offsets patch coordinates by 1 and orders them (w, h).
        position_ids = get_vision_position_ids(grid_thw, spatial_merge_size=1)
        position_ids = (position_ids.flip(-1) + 1).to(self.device)

        hidden_states = hidden_states[window_index]
        cos, sin = self.rotary_emb(position_ids[window_index])
        position_embeddings = (
            cos.to(self.dtype),
            sin.to(self.dtype),
        )

        metadata_by_type = {
            "full_attention": prepare_vision_attention_metadata(
                cu_seqlens, device=self.device
            ),
            "window_attention": prepare_vision_attention_metadata(
                cu_window_seqlens, device=self.device
            ),
        }
        cu_seqlens_by_type = {
            "full_attention": cu_seqlens,
            "window_attention": cu_window_seqlens,
        }

        hidden_states = hidden_states.unsqueeze(0)
        for i, layer in enumerate(self.layers):
            attention_type = self.attention_types[i]
            hidden_states = layer(
                hidden_states,
                cu_seqlens=cu_seqlens_by_type[attention_type],
                position_embeddings=position_embeddings,
                forward_metadata=metadata_by_type[attention_type],
            )
        hidden_states = hidden_states.squeeze(0)

        hidden_states = hidden_states[permute_inv(window_index)]
        hidden_states = self.ln_post(hidden_states)
        if pool_factor > 1:
            hidden_states, grid_thw = self._pool_video_features(
                hidden_states, grid_thw, pool_factor
            )
        return self.pixel_shuffle(hidden_states, grid_thw)

    def forward(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor, pool_factor: int = 1
    ) -> torch.Tensor:
        max_patches_per_chunk = 16384
        total_patches = int(pixel_values.shape[0])
        if total_patches <= max_patches_per_chunk:
            return self._forward_chunk(pixel_values, grid_thw, pool_factor=pool_factor)

        # Each temporal group attends only to itself; chunk along temporal-group
        # boundaries to bound peak VRAM on long videos without altering math.
        outputs = []
        offset = 0
        for t, h, w in grid_thw.tolist():
            t, h, w = int(t), int(h), int(w)
            patches_per_group = h * w
            groups_per_chunk = max(1, max_patches_per_chunk // patches_per_group)
            rem = t
            while rem > 0:
                g = min(rem, groups_per_chunk)
                n = g * patches_per_group
                chunk_grid = torch.tensor([[g, h, w]], dtype=grid_thw.dtype)
                outputs.append(
                    self._forward_chunk(
                        pixel_values[offset : offset + n],
                        chunk_grid,
                        pool_factor=pool_factor,
                    )
                )
                offset += n
                rem -= g
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)


class MuseGlimmerVisionAdapter(nn.Module):
    """Two-layer projector between the shuffled ViT output and the decoder width."""

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        sharded_size = config.padded_projector_hidden_size
        self.fc1 = ColumnParallelLinear(
            config.out_hidden_size,
            sharded_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("fc1", prefix),
        )
        self.fc2 = RowParallelLinear(
            sharded_size,
            config.projector_hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("fc2", prefix),
        )
        self.act = ACT2FN[config.projector_hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.fc1(x)
        x = self.act(x)
        x, _ = self.fc2(x)
        return self.act(x)


class MuseGlimmerForCausalLM(nn.Module):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    checkpoint_uses_vendor_names = False

    builds_vision_tower = False

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.checkpoint_norms_are_absolute = (
            quant_config is not None and quant_config.get_name() == "gguf"
        )

        if config.output_soft_cap_temp is not None:
            config.final_logit_softcapping = config.output_soft_cap_temp

        self.model = MuseGlimmerModel(
            config, quant_config=quant_config, prefix=add_prefix("model", prefix)
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            # Pad vocab to 128-align for the MXFP8 kernel.
            padding_size=128,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(
            config, logit_scale=config.output_multiplier
        )
        self.capture_aux_hidden_states = False

    def get_attention_sliding_window_size(self):
        return get_attention_sliding_window_size(self.config)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        hidden_states = self.model(input_ids, positions, forward_batch, input_embeds)

        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states

        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
        )

    def set_dflash_layers_to_capture(self, layer_ids: List[int]):
        if layer_ids is None:
            raise ValueError(
                "DFLASH requires explicit layer_ids for aux hidden capture."
            )
        num_layers = len(self.model.layers)
        bad = [i for i in layer_ids if not 0 <= i < num_layers]
        if bad:
            raise ValueError(
                f"DFLASH target layer ids {bad} are out of range for a "
                f"{num_layers}-layer Muse Glimmer target."
            )
        self.capture_aux_hidden_states = True
        self.model.layers_to_capture = list(layer_ids)

    def begin_full_weight_load(self) -> None:
        for layer in self.model.layers:
            attn = layer.self_attn
            if attn.qkvg_proj is not None:
                attn._qkvg_loaded.clear()
                attn._qkvg_finalized = False

    def validate_loaded_weights(self) -> None:
        missing = []
        for i, layer in enumerate(self.model.layers):
            attn = layer.self_attn
            if attn.qkvg_proj is None or attn._qkvg_finalized:
                continue
            for shard_id, shard_name in enumerate(_QKVG_SHARDS):
                for param_name in _QKVG_REQUIRED_PARAMS:
                    if (shard_id, param_name) not in attn._qkvg_loaded:
                        missing.append(
                            f"model.layers.{i}.self_attn.{shard_name}.{param_name}"
                        )
        if missing:
            raise ValueError(
                f"Incomplete packed QKVG weights for Muse Glimmer: {missing}"
            )

    def _normalize_weight_name(self, name: str) -> Optional[str]:
        # SGLang derives RoPE itself; the checkpoint ships a cached freqs buffer.
        if "rotary_emb.freqs" in name or "rotary_emb.inv_freq" in name:
            return None
        if not self.builds_vision_tower and any(
            fragment in name for fragment in _VISION_NAME_FRAGMENTS
        ):
            return None
        if self.checkpoint_uses_vendor_names:
            return _vendor_weight_name(name)
        return name

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        from sglang.srt.layers.quantization.modelopt_quant import (
            ModelOptNvFp4A16LinearMethod,
        )

        qkvg_attns = {}
        post_processed_qkvg: set[str] = set()
        post_processed_shards: set[str] = set()
        for i, layer in enumerate(self.model.layers):
            attn = layer.self_attn
            attn_prefix = f"model.layers.{i}.self_attn"
            if attn.qkvg_proj is not None:
                qkvg_name = f"{attn_prefix}.qkvg_proj"
                qkvg_attns[qkvg_name] = attn
                if (
                    "weight_scale_2" not in attn.qkvg_proj._parameters
                    or attn.qkvg_proj.weight.dtype != torch.uint8
                ):
                    post_processed_qkvg.add(qkvg_name)
            elif attn.unfused_qkv:
                for shard_name in _QKVG_SHARDS:
                    shard = attn._modules.get(shard_name)
                    if (
                        shard is not None
                        and isinstance(shard.quant_method, ModelOptNvFp4A16LinearMethod)
                        and (
                            "weight_scale_2" not in shard._parameters
                            or shard.weight.dtype != torch.uint8
                        )
                    ):
                        post_processed_shards.add(f"{attn_prefix}.{shard_name}")

        if post_processed_qkvg or post_processed_shards:
            weights = list(weights)
            for raw_name, _ in weights:
                name = self._normalize_weight_name(raw_name)
                if name is None or name.endswith((".k_scale", ".v_scale")):
                    continue
                module_name = name.rsplit(".", 1)[0]
                if (
                    module_name in post_processed_qkvg
                    or module_name in post_processed_shards
                ):
                    raise RuntimeError(
                        f"Cannot reload post-processed W4A16 NVFP4 attention weight {name}"
                    )
                for shard_name in _QKVG_SHARDS:
                    if f".{shard_name}." not in name:
                        continue
                    mapped = name.replace(f".{shard_name}.", ".qkvg_proj.")
                    if mapped.rsplit(".", 1)[0] in post_processed_qkvg:
                        raise RuntimeError(
                            f"Cannot reload post-processed W4A16 NVFP4 attention weight {name}"
                        )

        has_packed_qkvg = bool(qkvg_attns)
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            *(
                (("qkvg_proj", name, i) for i, name in enumerate(_QKVG_SHARDS))
                if has_packed_qkvg
                else ()
            ),
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        params_dict = dict(self.named_parameters())
        loaded = 0

        for name, loaded_weight in weights:
            name = self._normalize_weight_name(name)
            if name is None:
                continue

            # Fold the reference's +1; model.norm is exempt.
            if not self.checkpoint_norms_are_absolute and name.endswith(
                _OFFSET_NORM_SUFFIXES
            ):
                loaded_weight = loaded_weight + 1.0

            # ModelOpt holds KV scales on self_attn, not self_attn.attn.
            if name.endswith((".k_scale", ".v_scale")):
                remapped = maybe_remap_kv_scale_name(name, params_dict)
                if remapped is None:
                    continue
                name = remapped

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if param_name == "qkvg_proj":
                    if f".{weight_name}." not in name:
                        continue
                    mapped = name.replace(f".{weight_name}.", f".{param_name}.")
                    module_name, attr_name = mapped.rsplit(".", 1)
                    qkvg_attn = qkvg_attns.get(module_name)
                    if qkvg_attn is None:
                        continue
                else:
                    if weight_name not in name:
                        continue
                    if "output_gate_proj" in name:
                        continue
                    mapped = name.replace(weight_name, param_name)
                if mapped not in params_dict:
                    continue
                param = params_dict[mapped]
                param.weight_loader(param, loaded_weight, shard_id)
                if param_name == "qkvg_proj" and attr_name in _QKVG_REQUIRED_PARAMS:
                    qkvg_attn._qkvg_loaded.add((shard_id, attr_name))
                loaded += 1
                break
            else:
                if name not in params_dict:
                    logger.warning(
                        "Muse Glimmer: unexpected checkpoint weight %s", name
                    )
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded += 1

        logger.info("Muse Glimmer: loaded %d weight tensors", loaded)
        if has_packed_qkvg:
            finalized = [
                result
                for layer in self.model.layers
                if (result := layer.self_attn.finalize_qkvg()) is not None
            ]
            if finalized:
                logger.info("Muse Glimmer: packed QKVG in %d layers", sum(finalized))


class MuseGlimmerForConditionalGeneration(MuseGlimmerForCausalLM):
    """Vendor multimodal HF export: the MuseGlimmerForCausalLM decoder plus the image tower."""

    # Only this class reads vendor-named checkpoints, so only it needs the mapper.
    hf_to_sglang_mapper = _VENDOR_TO_SGLANG
    checkpoint_uses_vendor_names = True
    builds_vision_tower = True

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self.language_model_only = bool(config.language_model_only)
        if self.language_model_only:
            self.builds_vision_tower = False
            self.vision_tower = None
            self.vision_adapter = None
            self.vision_projection = None
            self.perception_emb_norm = None
            return
        if config.vision_config is None:
            raise ValueError(
                "MuseGlimmerForConditionalGeneration needs a vision_config; a checkpoint "
                "with no vision tower should declare MuseGlimmerForCausalLM instead."
            )
        self.vision_tower = MuseGlimmerVisionModel(
            config.vision_config,
            quant_config=quant_config,
            prefix=add_prefix("vision_tower", prefix),
        )
        self.vision_adapter = MuseGlimmerVisionAdapter(
            config,
            quant_config=quant_config,
            prefix=add_prefix("vision_adapter", prefix),
        )
        self.vision_projection = ReplicatedLinear(
            config.projector_hidden_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("vision_projection", prefix),
        )
        self.perception_emb_norm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, has_weight=False
        )

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        pixel_values = torch.cat([item.feature for item in items], dim=0)
        image_grid_thw = torch.cat([item.image_grid_thw for item in items], dim=0).cpu()
        assert pixel_values.dim() == 2, pixel_values.dim()
        assert image_grid_thw.dim() == 2, image_grid_thw.dim()

        features = self.vision_tower(pixel_values, image_grid_thw)
        features = self.vision_adapter(features)
        features, _ = self.vision_projection(features)
        return self.perception_emb_norm(features)

    def get_video_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        pixel_values = torch.cat([item.feature for item in items], dim=0)
        video_grid_thw = torch.cat([item.video_grid_thw for item in items], dim=0).cpu()
        assert pixel_values.dim() == 2, pixel_values.dim()
        assert video_grid_thw.dim() == 2, video_grid_thw.dim()

        features = self.vision_tower(
            pixel_values,
            video_grid_thw,
            pool_factor=self.vision_tower.video_pool_factor,
        )
        features = self.vision_adapter(features)
        features, _ = self.vision_projection(features)
        return self.perception_emb_norm(features)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        if self.language_model_only:
            # Embed here: prefill BCG captures input_embeds.
            if input_embeds is None:
                input_embeds = self.get_input_embeddings()(input_ids)
                if forward_batch.input_embeds is not None:
                    forward_batch.input_embeds.copy_(input_embeds)
                    input_embeds = forward_batch.input_embeds
            hidden_states = self.model(None, positions, forward_batch, input_embeds)
        else:
            hidden_states = general_mm_embed_routine(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self.model,
                multimodal_model=self,
                positions=positions,
            )

        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states

        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
        )


EntryClass = [MuseGlimmerForCausalLM, MuseGlimmerForConditionalGeneration]
