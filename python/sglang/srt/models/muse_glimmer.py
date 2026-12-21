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
from array import array
from typing import Iterable, List, Optional, Tuple

import torch
from torch import nn
from transformers.activations import ACT2FN
from transformers.vision_utils import (
    get_vision_cu_seqlens,
    get_vision_position_ids,
    get_vision_window_index,
)

from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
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
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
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
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.auto_loader import STANDARD_STACKED_MAPPING, WeightsMapper
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from sglang.srt.models.utils import permute_inv
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.runtime_context import (
    get_forward,
    get_parallel,
    should_skip_vision_tower,
)
from sglang.srt.utils import is_cpu, is_cuda, is_npu

_is_cuda = is_cuda()
_is_cpu = is_cpu()
_is_npu = is_npu()
# Imported after sglang.srt.layers.quantization to avoid its circular import
# through modelslim -> linear_method_npu.
from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (  # noqa: E402
    NPUMXFP8LinearMethod,
    can_fuse_npu_mxfp8_qkv,
    is_npu_mxfp8_act_linear,
    is_npu_w8a8_mxfp8_linear,
    resolve_npu_linear_method,
)
_has_fused_sigmoid_mul = _is_cuda or _is_cpu

if _is_cuda:
    from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
elif _is_cpu:
    _fused_sigmoid_mul_cpu = torch.ops.sgl_kernel.fused_sigmoid_mul_cpu

    def fused_sigmoid_mul(x, gate, inplace=True):
        if not inplace:
            x = x.clone()
        _fused_sigmoid_mul_cpu(x, gate)
        return x
elif _is_npu:
    try:
        from sgl_kernel_npu.operators.activation import (
            fused_sigmoid_mul as _fused_sigmoid_mul_npu,
        )

        def fused_sigmoid_mul(x, gate, inplace=True):
            return _fused_sigmoid_mul_npu(x, gate)

        _has_fused_sigmoid_mul = True
    except Exception:
        _has_fused_sigmoid_mul = False


_tl_split_qkv_qknorm_rope = None
_tl_split_qkv_qknorm_rope_kvcache = None
_tl_sigmoid_mul_mx_quant = None
_tl_postnorm_add_prenorm_mxquant = None
if _is_npu:
    _tl_mod = None
    try:
        from sgl_kernel_npu.operators.speculative import muse_glimmer as _sgl_mg

        if _sgl_mg.is_muse_glimmer_tilelang_available():
            _tl_mod = _sgl_mg
    except Exception:
        _tl_mod = None
    if _tl_mod is None:
        try:
            from sglang.srt.hardware_backend.npu.modules import (
                muse_glimmer_tilelang as _local_mg,
            )

            if _local_mg.is_tilelang_available():
                _tl_mod = _local_mg
        except Exception:
            _tl_mod = None
    if _tl_mod is not None:
        _tl_split_qkv_qknorm_rope = _tl_mod.fused_split_qkv_qknorm_rope
        _tl_split_qkv_qknorm_rope_kvcache = _tl_mod.fused_split_qkv_qknorm_rope_kvcache
        _tl_sigmoid_mul_mx_quant = _tl_mod.fused_sigmoid_mul_mx_quant
        _tl_postnorm_add_prenorm_mxquant = _tl_mod.fused_postnorm_add_prenorm_mxquant


logger = logging.getLogger(__name__)

# The four per-layer norms whose checkpoint weight is an offset from 1.0.
_OFFSET_NORM_SUFFIXES = (
    "input_layernorm.weight",
    "post_attn_norm.weight",
    "post_attention_layernorm.weight",
    "post_ffn_norm.weight",
)

_VISION_WEIGHT_PREFIXES = (
    "vision_encoder.",
    "vision_tower.",
    "vision_adapter.",
    "vision_projection.",
    "perception_emb_norm.",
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


def _can_consume_prequant_mxfp8(*linears: Optional[nn.Module]) -> bool:
    """Return True if all active consumer linears still accept pre-quantized MXFP8 tuples.

    Re-evaluated at forward time so LoRA wrappers (``base_layer``) installed
    after model construction dynamically disable pre-quantized tuple inputs.
    """
    return all(lin is None or not hasattr(lin, "base_layer") for lin in linears)


_NPU_W4A8_LINEAR_METHODS = (
    "NPUMXFP4W4A8LinearMethod",
    "NPUMXFP4W4A8OfflineLinearMethod",
)
# Above M=1024, fused W4A8 QKV+gate [8704, 6656] hits a large-M FRACTAL_NZ
# matmul regression vs separate projections; keep it enabled for decode/verify/short prefill.
_NPU_W4A8_QKV_GATE_MAX_TOKENS = 1024


def _is_npu_w4a8_linear(linear: Optional[nn.Module]) -> bool:
    """Return True for NPU W4A8 (packed-FP4 FRACTAL_NZ) linears."""
    if not _is_npu or linear is None or hasattr(linear, "base_layer"):
        return False
    qm = resolve_npu_linear_method(linear)
    return qm is not None and qm.__class__.__name__ in _NPU_W4A8_LINEAR_METHODS


def _can_fuse_npu_norm_mxfp8(norm: nn.Module, *linears: Optional[nn.Module]) -> bool:
    if not (_is_npu and is_npu_arch35()):
        return False
    npu_ops = getattr(torch.ops, "npu", None)
    if not (
        hasattr(npu_ops, "npu_rms_norm_dynamic_mx_quant")
        and hasattr(npu_ops, "npu_add_rms_norm_dynamic_mx_quant")
    ):
        return False
    if not (isinstance(norm, RMSNorm) and getattr(norm, "has_weight", True)):
        return False
    active = [lin for lin in linears if lin is not None]
    return bool(active) and all(is_npu_mxfp8_act_linear(lin) for lin in active)


def _run_npu_norm_mx_quant(
    norm: RMSNorm, x: torch.Tensor, residual: Optional[torch.Tensor]
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    w = norm.weight if norm.weight.dtype == x.dtype else norm.weight.to(x.dtype)
    if residual is None:
        qx, xs, _ = torch.ops.npu.npu_rms_norm_dynamic_mx_quant(
            x, w, epsilon=norm.variance_epsilon, dst_type=torch.float8_e4m3fn
        )
        return (qx, xs), x
    qx, residual, xs, _ = torch.ops.npu.npu_add_rms_norm_dynamic_mx_quant(
        residual, x, w, epsilon=norm.variance_epsilon, dst_type=torch.float8_e4m3fn
    )
    return (qx, xs), residual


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
        npu_ops = getattr(torch.ops, "npu", None) if _is_npu else None
        self._fuse_swiglu_mx_quant = bool(
            _is_npu
            and is_npu_arch35()
            and hasattr(npu_ops, "npu_swiglu_mx_quant")
            and is_npu_mxfp8_act_linear(self.down_proj)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        if (
            self._fuse_swiglu_mx_quant
            and _can_consume_prequant_mxfp8(self.down_proj)
            and gate_up.ndim == 2
            and gate_up.shape[0] > 0
            and gate_up.dtype == torch.bfloat16
            and gate_up.shape[-1] % 128 == 0
        ):
            qx, xs = torch.ops.npu.npu_swiglu_mx_quant(
                gate_up,
                activate_dim=-1,
                activate_left=True,
                dst_type=torch.float8_e4m3fn,
            )
            x, _ = self.down_proj((qx, xs))
            return x
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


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

        # Split q/k/v; one module holds one quant format.
        # Homogeneous NPU MXFP8/W4A8 uses one quant format across Q/K/V, so
        # keep qkv_proj fused to avoid 3x dynamic_mx_quant + tiny K/V GEMMs
        # whenever Q, K, V, and qkv_proj agree on quantization exclusion.
        self.unfused_qkv = quant_config is not None and not can_fuse_npu_mxfp8_qkv(
            quant_config, prefix
        )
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
        else:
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
        if self.use_output_gate:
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
        self._can_tilelang_qkv_rope = bool(
            _is_npu
            and _tl_split_qkv_qknorm_rope_kvcache is not None
            and not self.unfused_qkv
            and self.qk_norm is not None
            and not getattr(self.qk_norm, "has_weight", True)
            and self.head_dim == 128
            and (
                self.rotary_emb is None
                or (
                    self.rotary_emb.is_neox_style
                    and self.rotary_emb.rotary_dim == 128
                )
            )
        )
        self._qkv_gate_fused = False
        self._qkv_gate_fuse_checked = False
        self._fused_qkv_gate_weight: Optional[torch.Tensor] = None
        self._fused_qkv_gate_scale: Optional[torch.Tensor] = None
        self._fused_qkv_gate_weight_base: Optional[torch.Tensor] = None
        self._fused_qkv_gate_scale_base: Optional[torch.Tensor] = None
        self._qkv_gate_max_tokens: Optional[int] = None
        self._fuse_o_proj_mxfp8 = bool(
            _is_npu
            and is_npu_arch35()
            and _tl_sigmoid_mul_mx_quant is not None
            and is_npu_mxfp8_act_linear(self.o_proj)
        )

    def _build_fused_qkv_gate_tensors(
        self,
    ) -> Optional[
        Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            Optional[int],
        ]
    ]:
        if not (
            _is_npu
            and is_npu_arch35()
            and self._can_tilelang_qkv_rope
            and self._fuse_o_proj_mxfp8
            and self.use_output_gate
            and not self.unfused_qkv
            and self.q_size % 64 == 0
            and not getattr(self.qkv_proj, "gather_output", False)
            and not getattr(self.output_gate_proj, "gather_output", False)
            and self.qkv_proj.bias is None
            and self.output_gate_proj.bias is None
        ):
            return None
        is_w8a8 = (
            is_npu_w8a8_mxfp8_linear(self.qkv_proj)
            and is_npu_w8a8_mxfp8_linear(self.output_gate_proj)
            and hasattr(self.qkv_proj, "weight_scale_inv")
            and hasattr(self.output_gate_proj, "weight_scale_inv")
        )
        is_w4a8 = (
            not is_w8a8
            and _is_npu_w4a8_linear(self.qkv_proj)
            and _is_npu_w4a8_linear(self.output_gate_proj)
            and hasattr(self.qkv_proj, "weight_scale")
            and hasattr(self.output_gate_proj, "weight_scale")
        )
        if not (is_w8a8 or is_w4a8):
            return None
        wq = self.qkv_proj.weight.data
        wg = self.output_gate_proj.weight.data
        sq = (
            self.qkv_proj.weight_scale_inv.data
            if is_w8a8
            else self.qkv_proj.weight_scale.data
        )
        sg = (
            self.output_gate_proj.weight_scale_inv.data
            if is_w8a8
            else self.output_gate_proj.weight_scale.data
        )
        if (
            wq.ndim != 2
            or wg.ndim != 2
            or wq.shape[0] != wg.shape[0]
            or wq.shape[1] != self.q_size + 2 * self.kv_size
            or wg.shape[1] != self.q_size
            or sq.ndim != 3
            or sg.ndim != 3
        ):
            return None
        if is_w4a8:
            from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                concat_npu_w4a8_weights_nd_to_nz,
            )

            w_fused, s_fused, w_base, s_base = concat_npu_w4a8_weights_nd_to_nz(
                ((wq, None), (wg, None)),
                ((sq, None), (sg, None)),
            )
            return w_fused, s_fused, w_base, s_base, _NPU_W4A8_QKV_GATE_MAX_TOKENS
        with torch.inference_mode(False), torch.no_grad():
            wq_t = wq.detach().transpose(0, 1)
            wg_t = wg.detach().transpose(0, 1)
            sq_t = sq.detach().transpose(0, 1)
            sg_t = sg.detach().transpose(0, 1)
            if wq_t.is_inference():
                wq_t = wq_t.clone()
            if wg_t.is_inference():
                wg_t = wg_t.clone()
            if sq_t.is_inference():
                sq_t = sq_t.clone()
            if sg_t.is_inference():
                sg_t = sg_t.clone()
            w_base = torch.cat([wq_t, wg_t], dim=0).contiguous()
            s_base = torch.cat([sq_t, sg_t], dim=0).contiguous()
            w_fused = w_base.transpose(0, 1)
            s_fused = s_base.transpose(0, 1)
        return w_fused, s_fused, w_base, s_base, None

    def refresh_fused_qkv_gate(self) -> None:
        """Build or in-place refresh the packed QKV+gate MXFP8/W4A8 buffers without
        mutating canonical qkv_proj / output_gate_proj nn.Parameters."""
        if not _is_npu:
            self._qkv_gate_fuse_checked = True
            return
        if torch.get_device_module().is_current_stream_capturing():
            return
        self._qkv_gate_fuse_checked = True
        built = self._build_fused_qkv_gate_tensors()
        if built is None:
            self._qkv_gate_fused = False
            self._fused_qkv_gate_weight = None
            self._fused_qkv_gate_scale = None
            self._fused_qkv_gate_weight_base = None
            self._fused_qkv_gate_scale_base = None
            self._qkv_gate_max_tokens = None
            return
        w_fused, s_fused, w_base, s_base, max_tokens = built
        old_w_base = getattr(self, "_fused_qkv_gate_weight_base", None)
        old_s_base = getattr(self, "_fused_qkv_gate_scale_base", None)
        if (
            old_w_base is not None
            and old_s_base is not None
            and not old_w_base.is_inference()
            and not old_s_base.is_inference()
            and old_w_base.shape == w_base.shape
            and old_w_base.dtype == w_base.dtype
            and old_w_base.device == w_base.device
            and old_s_base.shape == s_base.shape
            and old_s_base.dtype == s_base.dtype
            and old_s_base.device == s_base.device
        ):
            with torch.inference_mode(False), torch.no_grad():
                old_w_base.copy_(w_base)
                old_s_base.copy_(s_base)
        else:
            self._fused_qkv_gate_weight = w_fused
            self._fused_qkv_gate_scale = s_fused
            self._fused_qkv_gate_weight_base = w_base
            self._fused_qkv_gate_scale_base = s_base
        self._qkv_gate_max_tokens = max_tokens
        self._qkv_gate_fused = True

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if not self._qkv_gate_fuse_checked:
            self.refresh_fused_qkv_gate()
        attn_out = None
        qkv = None
        num_tokens = (
            int(hidden_states[0].shape[0])
            if isinstance(hidden_states, tuple)
            else int(hidden_states.shape[0])
        )
        max_tokens = getattr(self, "_qkv_gate_max_tokens", None)
        use_fused_qkv_gate = False
        if self._can_tilelang_qkv_rope:
            qkv_kernel = (
                resolve_npu_linear_method(self.qkv_proj)
                if (
                    self._qkv_gate_fused
                    and self._fused_qkv_gate_weight is not None
                    and self._fused_qkv_gate_scale is not None
                    and self.use_output_gate
                    and _can_consume_prequant_mxfp8(self.output_gate_proj)
                    and (max_tokens is None or num_tokens <= max_tokens)
                )
                else None
            )
            use_fused_qkv_gate = bool(
                qkv_kernel is not None
                and (
                    isinstance(qkv_kernel, NPUMXFP8LinearMethod)
                    or qkv_kernel.__class__.__name__ in _NPU_W4A8_LINEAR_METHODS
                )
                and hasattr(qkv_kernel, "apply_with_weight")
            )
            if use_fused_qkv_gate:
                qkv = qkv_kernel.apply_with_weight(
                    hidden_states,
                    self._fused_qkv_gate_weight,
                    self._fused_qkv_gate_scale,
                )
            else:
                qkv, _ = self.qkv_proj(hidden_states)
            cos_sin_cache = (
                self.rotary_emb.cos_sin_cache
                if self.rotary_emb is not None
                and not hasattr(self.rotary_emb, "sin_cos_cache")
                else None
            )
            if self.rotary_emb is None or cos_sin_cache is not None:
                pos_arg = positions if cos_sin_cache is not None else None
                fm = forward_batch.forward_mode
                attn_backend = get_attn_backend()
                pool = getattr(attn_backend, "token_to_kv_pool", None)
                if (
                    (fm.is_decode() or fm.is_target_verify())
                    and not fm.is_idle()
                    and pool is not None
                    and not getattr(pool, "is_quantized_kv_cache", False)
                    and forward_batch.out_cache_loc is not None
                    and not getattr(attn_backend, "use_mla", False)
                    and not getattr(attn_backend, "use_quant_flash_attn", False)
                ):
                    layers_mapping = getattr(pool, "layers_mapping", None)
                    if (
                        layers_mapping is not None
                        and layers_mapping[self.layer_id][1]
                    ):
                        kv_loc = attn_backend.forward_metadata.swa_out_cache_loc
                    else:
                        kv_loc = forward_batch.out_cache_loc
                    if kv_loc is not None:
                        k_cache, v_cache = pool.get_kv_buffer(self.layer_id)
                        q_fused = _tl_split_qkv_qknorm_rope_kvcache(
                            qkv,
                            self.num_heads,
                            self.num_kv_heads,
                            self.head_dim,
                            self.qk_norm.variance_epsilon,
                            k_cache,
                            v_cache,
                            kv_loc,
                            positions=pos_arg,
                            cos_sin_cache=cos_sin_cache,
                        )
                        if q_fused is not None:
                            attn_out = self.attn(
                                q_fused,
                                None,
                                None,
                                forward_batch,
                                save_kv_cache=False,
                            )
                if attn_out is None:
                    qkv_fused = _tl_split_qkv_qknorm_rope(
                        qkv,
                        self.num_heads,
                        self.num_kv_heads,
                        self.head_dim,
                        self.qk_norm.variance_epsilon,
                        positions=pos_arg,
                        cos_sin_cache=cos_sin_cache,
                    )
                    if qkv_fused is not None:
                        q, k, v = qkv_fused
                        attn_out = self.attn(q, k, v, forward_batch)
            if attn_out is None:
                qkv_only = (
                    qkv[:, : self.q_size + 2 * self.kv_size]
                    if use_fused_qkv_gate
                    else qkv
                )
                q, k, v = qkv_only.split(
                    [self.q_size, self.kv_size, self.kv_size], dim=-1
                )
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
                attn_out = self.attn(q, k, v, forward_batch)
        else:
            if self.unfused_qkv:
                q, _ = self.q_proj(hidden_states)
                k, _ = self.k_proj(hidden_states)
                v, _ = self.v_proj(hidden_states)
            else:
                qkv, _ = self.qkv_proj(hidden_states)
                q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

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

            attn_out = self.attn(q, k, v, forward_batch)

        if self.use_output_gate:
            if use_fused_qkv_gate and qkv is not None:
                gate_off = self.q_size + 2 * self.kv_size
                if (
                    self._fuse_o_proj_mxfp8
                    and attn_out.dtype == torch.bfloat16
                    and _can_consume_prequant_mxfp8(self.o_proj)
                ):
                    sig_mx = _tl_sigmoid_mul_mx_quant(
                        attn_out, qkv, gate_offset=gate_off
                    )
                    if sig_mx is not None:
                        out, _ = self.o_proj(sig_mx)
                        return out
                gate = qkv[:, gate_off : gate_off + self.q_size].contiguous()
            else:
                gate, _ = self.output_gate_proj(hidden_states)
                if (
                    self._fuse_o_proj_mxfp8
                    and attn_out.dtype == torch.bfloat16
                    and _can_consume_prequant_mxfp8(self.o_proj)
                ):
                    sig_mx = _tl_sigmoid_mul_mx_quant(attn_out, gate, gate_offset=0)
                    if sig_mx is not None:
                        out, _ = self.o_proj(sig_mx)
                        return out
            if _has_fused_sigmoid_mul:
                attn_out = fused_sigmoid_mul(attn_out, gate, inplace=True)
            else:
                attn_out = torch.sigmoid(gate) * attn_out

        out, _ = self.o_proj(attn_out)
        return out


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
        self._fuse_attn_norm_mxfp8 = _can_fuse_npu_norm_mxfp8(
            self.input_layernorm, *self._attn_linears()
        )
        self._fuse_mlp_norm_mxfp8 = _can_fuse_npu_norm_mxfp8(
            self.post_attention_layernorm, self.mlp.gate_up_proj
        )
        self._fuse_tl_double_norm = bool(
            _is_npu and is_npu_arch35() and _tl_postnorm_add_prenorm_mxquant is not None
        )

    def _attn_linears(self) -> Tuple[nn.Module, ...]:
        attn = self.self_attn
        linears = (
            (attn.q_proj, attn.k_proj, attn.v_proj)
            if attn.unfused_qkv
            else (attn.qkv_proj,)
        )
        if attn.use_output_gate:
            return (*linears, attn.output_gate_proj)
        return linears

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor] = None,
        aux_capture_list: Optional[List[torch.Tensor]] = None,
        defer_residual: bool = False,
        prev_post_norm: Optional[RMSNorm] = None,
        defer_post_norm: bool = False,
    ):
        can_fuse_shape = (
            hidden_states.ndim == 2
            and hidden_states.shape[0] > 0
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.shape[-1] % 64 == 0
        )
        if (
            self._fuse_attn_norm_mxfp8
            and can_fuse_shape
            and _can_consume_prequant_mxfp8(*self._attn_linears())
        ):
            fused_in = None
            if (
                prev_post_norm is not None
                and residual is not None
                and self._fuse_tl_double_norm
            ):
                fused_in = _tl_postnorm_add_prenorm_mxquant(
                    hidden_states,
                    residual,
                    prev_post_norm.weight,
                    self.input_layernorm.weight,
                    prev_post_norm.variance_epsilon,
                    self.input_layernorm.variance_epsilon,
                )
            if fused_in is not None:
                normed_attn, residual = fused_in
            else:
                if prev_post_norm is not None:
                    hidden_states = prev_post_norm(hidden_states)
                normed_attn, residual = _run_npu_norm_mx_quant(
                    self.input_layernorm, hidden_states, residual
                )
            if aux_capture_list is not None:
                aux_capture_list.append(residual)
            attn_out = self.self_attn(positions, normed_attn, forward_batch)
        else:
            if prev_post_norm is not None:
                hidden_states = prev_post_norm(hidden_states)
            if residual is not None:
                hidden_states = residual + hidden_states
            if aux_capture_list is not None:
                aux_capture_list.append(hidden_states)
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            attn_out = self.self_attn(positions, hidden_states, forward_batch)

        if (
            self._fuse_mlp_norm_mxfp8
            and can_fuse_shape
            and attn_out.dtype == torch.bfloat16
            and _can_consume_prequant_mxfp8(self.mlp.gate_up_proj)
        ):
            fused_mlp = None
            if self._fuse_tl_double_norm:
                fused_mlp = _tl_postnorm_add_prenorm_mxquant(
                    attn_out,
                    residual,
                    self.post_attn_norm.weight,
                    self.post_attention_layernorm.weight,
                    self.post_attn_norm.variance_epsilon,
                    self.post_attention_layernorm.variance_epsilon,
                )
            if fused_mlp is not None:
                normed_mlp, residual = fused_mlp
            else:
                attn_out = self.post_attn_norm(attn_out)
                normed_mlp, residual = _run_npu_norm_mx_quant(
                    self.post_attention_layernorm, attn_out, residual
                )
            mlp_out = self.mlp(normed_mlp)
        else:
            attn_out = self.post_attn_norm(attn_out)
            hidden_states = residual + attn_out
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
            mlp_out = self.mlp(hidden_states)

        if defer_residual:
            if defer_post_norm:
                return mlp_out, residual, self.post_ffn_norm
            return self.post_ffn_norm(mlp_out), residual
        return residual + self.post_ffn_norm(mlp_out)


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
        self._has_fused_npu_mxfp8 = any(
            layer._fuse_attn_norm_mxfp8 for layer in self.layers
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
        if self._has_fused_npu_mxfp8 and not get_forward().sp_active:
            residual = None
            prev_post_norm = None
            last_idx = len(self.layers) - 1
            for i, layer in enumerate(self.layers):
                capture = aux_hidden_states if i in self.layers_to_capture else None
                defer_post = i < last_idx and layer._fuse_tl_double_norm
                res = layer(
                    positions,
                    hidden_states,
                    forward_batch,
                    residual=residual,
                    aux_capture_list=capture,
                    defer_residual=True,
                    prev_post_norm=prev_post_norm,
                    defer_post_norm=defer_post,
                )
                if defer_post:
                    hidden_states, residual, prev_post_norm = res
                else:
                    hidden_states, residual = res
                    prev_post_norm = None
            hidden_states, _ = self.norm(hidden_states, residual)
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
    grid_thw: torch.Tensor, num_grid_per_side: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bilinear resample of the position-embedding grid; returns (indices, weights) to gather-and-sum."""
    side = num_grid_per_side
    device = grid_thw.device
    index_parts: List[List[torch.Tensor]] = [[] for _ in range(4)]
    weight_parts: List[List[torch.Tensor]] = [[] for _ in range(4)]

    for t, h, w in grid_thw.tolist():
        # Matches the trainer reference, which samples the position grid with
        # `meshgrid(pos_h, pos_w, indexing="xy")`: height and width swap roles.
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
            grid_thw, self.num_grid_per_side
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

    def forward(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)
        hidden_states = self.patch_embedder(pixel_values, grid_thw)
        hidden_states = self.ln_pre(hidden_states)

        cu_seqlens_cpu = get_vision_cu_seqlens(grid_thw)
        window_index, cu_window_seqlens_cpu = get_vision_window_index(
            grid_thw,
            spatial_merge_size=1,
            window_size=self.window_size,
            patch_size=self.patch_size,
        )
        # Precompute host-side cumulative ends and max_seqlen before transferring
        # to NPU so prepare_vision_attention_metadata and Ascend FIA avoid 52
        # synchronous device-to-host copies per chunk.
        full_ends_cpu = cu_seqlens_cpu[1:].to(torch.int32).tolist()
        full_max_seqlen = int((cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]).max().item())
        win_ends_cpu = cu_window_seqlens_cpu[1:].to(torch.int32).tolist()
        win_max_seqlen = int(
            (cu_window_seqlens_cpu[1:] - cu_window_seqlens_cpu[:-1]).max().item()
        )
        cu_seqlens = cu_seqlens_cpu.to(self.device, non_blocking=True)
        window_index = window_index.to(self.device, non_blocking=True)
        cu_window_seqlens = cu_window_seqlens_cpu.to(self.device, non_blocking=True)

        # The reference offsets patch coordinates by 1 and orders them (w, h).
        position_ids = get_vision_position_ids(grid_thw, spatial_merge_size=1)
        position_ids = (position_ids.flip(-1) + 1).to(self.device, non_blocking=True)

        hidden_states = hidden_states[window_index]
        cos, sin = self.rotary_emb(position_ids[window_index])
        # Pre-duplicate cos/sin to full head_dim once instead of repeating 2x cat
        # inside every VisionAttention layer (100 ops/chunk for 50L ViT).
        cos = cos.to(self.dtype)
        sin = sin.to(self.dtype)
        cos = torch.cat([cos, cos], dim=-1)
        sin = torch.cat([sin, sin], dim=-1)
        position_embeddings = (cos, sin)

        metadata_by_type = {
            "full_attention": prepare_vision_attention_metadata(
                cu_seqlens,
                device=self.device,
                max_seqlen=full_max_seqlen,
                actual_seq_lengths_cpu=full_ends_cpu,
            ),
            "window_attention": prepare_vision_attention_metadata(
                cu_window_seqlens,
                device=self.device,
                max_seqlen=win_max_seqlen,
                actual_seq_lengths_cpu=win_ends_cpu,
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
        return self.pixel_shuffle(hidden_states, grid_thw)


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

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = STANDARD_STACKED_MAPPING.mappings
        params_dict = dict(self.named_parameters())
        loaded = 0

        for name, loaded_weight in weights:
            # SGLang derives RoPE itself; the checkpoint ships a cached freqs buffer.
            if "rotary_emb.freqs" in name or "rotary_emb.inv_freq" in name:
                continue
            if not self.builds_vision_tower and name.removeprefix("model.").startswith(
                _VISION_WEIGHT_PREFIXES
            ):
                continue

            if self.checkpoint_uses_vendor_names:
                name = _vendor_weight_name(name)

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
                if weight_name not in name:
                    continue
                if "output_gate_proj" in name:
                    continue
                mapped = name.replace(weight_name, param_name)
                if mapped not in params_dict:
                    continue
                param = params_dict[mapped]
                param.weight_loader(param, loaded_weight, shard_id)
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
        self._refresh_after_direct_weight_update()

    def _refresh_after_direct_weight_update(self) -> None:
        """Refresh derived NPU MXFP8 packed buffers after load/direct updates."""
        if not _is_npu:
            return
        for layer in self.model.layers:
            attn = getattr(layer, "self_attn", None)
            if attn is not None and hasattr(attn, "refresh_fused_qkv_gate"):
                if attn._qkv_gate_fuse_checked:
                    attn.refresh_fused_qkv_gate()
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            refresh_npu_mxfp8_weight_cache,
        )

        lm_head = getattr(self, "lm_head", None)
        if lm_head is not None:
            refresh_npu_mxfp8_weight_cache(getattr(lm_head, "weight", None))


class MuseGlimmerForConditionalGeneration(MuseGlimmerForCausalLM):
    """Vendor multimodal HF export: the MuseGlimmerForCausalLM decoder plus the image tower."""

    # Only this class reads vendor-named checkpoints, so only it needs the mapper.
    hf_to_sglang_mapper = _VENDOR_TO_SGLANG
    checkpoint_uses_vendor_names = True
    builds_vision_tower = True
    vision_weight_prefixes = _VISION_WEIGHT_PREFIXES

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self.language_model_only = bool(config.language_model_only)
        if should_skip_vision_tower(config):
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
        vision_tower = require_vision_tower(self.vision_tower, type(self).__name__)
        pixel_values = torch.cat([item.feature for item in items], dim=0)
        image_grid_thw = torch.cat([item.image_grid_thw for item in items], dim=0).cpu()
        assert pixel_values.dim() == 2, pixel_values.dim()
        assert image_grid_thw.dim() == 2, image_grid_thw.dim()

        features = vision_tower(pixel_values, image_grid_thw)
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
