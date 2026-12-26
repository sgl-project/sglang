# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# Copyright 2025 Black Forest Labs, The HuggingFace Team and The InstantX Team. All rights reserved.
#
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

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.attention import AttentionModuleMixin
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.normalization import (
    AdaLayerNormContinuous,
    AdaLayerNormZero,
    AdaLayerNormZeroSingle,
)
from torch.nn import LayerNorm as LayerNorm

from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_GELU,
    FUSED_LN_MODULATE,
    BitExactFusionGate,
    can_use_fused_layernorm_modulate,
    can_use_linear_gelu,
    can_use_ln_modulate,
    fused_layernorm_modulate,
    fused_linear_gelu_tanh,
    fused_ln_modulate,
    fused_scale_residual_norm_scale_shift,
    is_plain_layer_norm,
    modulate_scale_shift,
    residual_gate_add,
)
from sglang.multimodal_gen.configs.models.dits.flux import FluxConfig
from sglang.multimodal_gen.runtime.distributed import (
    divide,
    get_tp_world_size,
)
from sglang.multimodal_gen.runtime.distributed.parallelism.sequence import (
    build_shard_plan,
    join_seqs,
    shard_like,
    shard_seq_prefix,
    should_shard_text,
    split_seqs,
    tail_attn_meta,
)
from sglang.multimodal_gen.runtime.layers.attention import USPAttention
from sglang.multimodal_gen.runtime.layers.layernorm import (
    RMSNorm,
    apply_qk_norm_with_optional_rope,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
    pack_rows_into_one_buffer,
    rows_of_one_buffer,
)
from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA
from sglang.multimodal_gen.runtime.layers.mlp import FeedForward
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.nunchaku_config import (
    NunchakuConfig,
    is_nunchaku_available,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding.mrope import (
    FluxPosEmbed,
)
from sglang.multimodal_gen.runtime.layers.visual_embedding import (
    CombinedTimestepGuidanceTextProjEmbeddings,
    CombinedTimestepTextProjEmbeddings,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context,
    request_allows_lossless,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.models.dits.common import get_qkv_projections
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)  # pylint: disable=invalid-name

_get_qkv_projections = get_qkv_projections

_FLUX_LN_MOD = BitExactFusionGate("FLUX fused LN+modulate", per_signature=True)
# Keep the pre-refactor direct set lookup in this launch-sensitive hot path.
_FLUX_LN_MOD_SIGS = _FLUX_LN_MOD.verified_sigs
assert _FLUX_LN_MOD_SIGS is not None


def _flux_fused_ln_modulate(
    norm: nn.Module,
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Single-kernel ``LN(x) * (1 + scale) + shift``, bit-exact vs the eager
    chain, or ``None`` when the fast path does not apply.

    The Triton kernel replicates the aten LayerNorm kernel this dispatch
    selects for bf16 rows (PR #34008), but bit-exactness is a property of
    the live dispatch: every distinct (shape, stride, eps) combination is
    verified ``torch.equal`` against the eager chain on first sight, and any
    mismatch disables the fast path permanently.
    """
    if (
        _FLUX_LN_MOD.disabled
        or not x.is_cuda
        or not is_plain_layer_norm(norm, x.shape[-1])
        or not can_use_fused_layernorm_modulate(x.dtype, x.shape[-1])
    ):
        return None
    sig = (
        x.shape,
        x.stride(),
        scale.shape,
        scale.stride(),
        shift.shape,
        shift.stride(),
        norm.eps,
    )
    verified = sig in _FLUX_LN_MOD_SIGS
    if not verified and (
        torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()
    ):
        # The first-sight check needs the eager chain and a host sync; run
        # neither inside compile tracing nor CUDA graph capture.
        return None
    try:
        out = fused_layernorm_modulate(x, scale, shift, norm.eps)
    except Exception as exc:
        _FLUX_LN_MOD.on_exception(exc, logger=logger)
        return None
    if verified:
        return out
    ref = modulate_scale_shift(norm(x), scale, shift)
    return _FLUX_LN_MOD.accept_or_fallback(
        out,
        ref,
        sig=sig,
        logger=logger,
    )


def _flux_norm_modulate(
    site: nn.Module,
    norm: nn.Module,
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> torch.Tensor:
    """``norm(x) * (1 + scale) + shift`` for the FLUX adaLN sites.

    Priority: (1) the bit-exact single-kernel LN+modulate -- lossless, so it
    needs no quality gate and also supersedes the request-gated affine
    fold wherever it verifies; (2) when the site is mounted
    (``quality="lossless"`` or ``"high"``) and the bit-exact kernel is
    unavailable, the modulate folded into the LN affine (one aten kernel; not
    bit-exact);
    (3) affine-free LayerNorm + the bit-exact fused modulate.
    """
    out = _flux_fused_ln_modulate(norm, x, scale, shift)
    if out is not None:
        return out
    if FUSED_LN_MODULATE.is_enabled(site) and can_use_ln_modulate(x, scale, shift):
        return fused_ln_modulate(x, scale, shift, norm.eps)
    return modulate_scale_shift(norm(x), scale, shift)


# Track warmed (device_idx, B, S, D, dtype) signatures for fused residual+LN+modulate
# so cold CuTe-DSL JIT compilation never runs inside CUDA graph capture.
_FLUX_RESNORM_WARMED: set[tuple[int, int, int, int, torch.dtype]] = set()
_FLUX_RESNORM_DISABLED: bool = False
# Empirically, fused CuTe-DSL residual+LN+modulate beats the two-kernel chain
# up to 4608 tokens (1024x1024 single-stream), while at >=9216 tokens the
# two-kernel chain is faster on Blackwell SM120.
_FLUX_RESNORM_MAX_TOKENS = 4608
# Packed single-stream QKV beats three separate projections up to 8192 tokens;
# at larger sequence lengths (e.g. 1536x1536 M=9728) cuBLAS already saturates
# the GPU on individual 3072x3072 GEMMs.
_FLUX_SINGLE_PACKED_QKV_MAX_TOKENS = 8192


def _is_unquantized_plain_linear(layer: nn.Module, device: torch.device) -> bool:
    if isinstance(layer, BaseLayerWithLoRA) and layer.lora_active:
        return False
    if layer._forward_hooks or layer._forward_pre_hooks:
        return False
    if not isinstance(layer, ColumnParallelLinear):
        return False
    if not isinstance(layer.quant_method, UnquantizedLinearMethod):
        return False
    if layer.tp_size > 1 and layer.gather_output:
        return False
    w = getattr(layer, "weight", None)
    if (
        w is None
        or not w.is_cuda
        or w.device != device
        or w.dim() != 2
        or not w.is_contiguous()
    ):
        return False
    b = getattr(layer, "bias", None)
    if b is not None and (
        not b.is_cuda
        or b.device != device
        or b.dim() != 1
        or not b.is_contiguous()
        or b.dtype != w.dtype
    ):
        return False
    return True


def _get_or_pack_rows(
    layers: tuple[nn.Module, ...], device: torch.device
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """Return zero-copy packed ``(weight, bias)`` rows across unquantized linears.

    Packing shares one contiguous backing buffer across the layer parameters via
    ``pack_rows_into_one_buffer`` so each layer retains an exact view (zero
    extra weight memory, safe under ``quality="exact"``, LoRA, and offload).
    """
    if torch.compiler.is_compiling() or not layers:
        return None
    first = layers[0]
    if not _is_unquantized_plain_linear(first, device):
        return None
    in_features = first.weight.shape[1]
    dtype = first.weight.dtype
    has_bias = first.bias is not None
    for layer in layers[1:]:
        if not _is_unquantized_plain_linear(layer, device):
            return None
        if (
            layer.weight.shape[1] != in_features
            or layer.weight.dtype != dtype
            or (layer.bias is not None) != has_bias
        ):
            return None

    weights = [layer.weight.data for layer in layers]
    packed_w = rows_of_one_buffer(weights)
    if packed_w is None:
        if torch.cuda.is_current_stream_capturing() or torch.is_grad_enabled():
            return None
        pack_rows_into_one_buffer([layer.weight for layer in layers])
        if has_bias:
            pack_rows_into_one_buffer([layer.bias for layer in layers])
        packed_w = rows_of_one_buffer([layer.weight.data for layer in layers])
        if packed_w is None:
            return None

    if not has_bias:
        return packed_w, None

    biases = [layer.bias.data for layer in layers]
    packed_b = rows_of_one_buffer(biases)
    if packed_b is None:
        if torch.cuda.is_current_stream_capturing() or torch.is_grad_enabled():
            return None
        pack_rows_into_one_buffer([layer.bias for layer in layers])
        packed_b = rows_of_one_buffer([layer.bias.data for layer in layers])
        if packed_b is None:
            return None

    return packed_w, packed_b


def _try_flux_fused_resnorm(
    residual: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    norm: nn.Module,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused ``(LN(residual + gate * x) * (1 + scale) + shift, residual + gate * x)``.

    Returns ``(norm_out, updated_residual)`` or ``None`` when ineligible.
    """
    global _FLUX_RESNORM_DISABLED
    if (
        _FLUX_RESNORM_DISABLED
        or not request_allows_lossless()
        or torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.dim() != 3
        or residual.shape != x.shape
        or residual.dtype != x.dtype
        or not x.is_contiguous()
        or not residual.is_contiguous()
        or x.shape[0] * x.shape[1] > _FLUX_RESNORM_MAX_TOKENS
        or not is_plain_layer_norm(norm, x.shape[-1])
        or gate.dtype != x.dtype
        or scale.dtype != x.dtype
        or shift.dtype != x.dtype
    ):
        return None

    key = (x.device.index, x.shape[0], x.shape[1], x.shape[2], x.dtype)
    if key not in _FLUX_RESNORM_WARMED and torch.cuda.is_current_stream_capturing():
        return None
    try:
        norm_out, resi_out = fused_scale_residual_norm_scale_shift(
            residual, x, gate, None, None, scale, shift, "layer", norm.eps
        )
    except (ImportError, RuntimeError):
        _FLUX_RESNORM_DISABLED = True
        return None
    _FLUX_RESNORM_WARMED.add(key)
    return norm_out, resi_out


def _can_split_single_proj_out(proj_out: nn.Module, x: torch.Tensor) -> bool:
    if (
        not request_allows_lossless()
        or torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or not x.is_cuda
        or not isinstance(proj_out, ColumnParallelLinear)
        or proj_out.tp_size != 1
        or not isinstance(proj_out.quant_method, UnquantizedLinearMethod)
        or (isinstance(proj_out, BaseLayerWithLoRA) and proj_out.lora_active)
        or proj_out._forward_hooks
        or proj_out._forward_pre_hooks
    ):
        return False
    w = getattr(proj_out, "weight", None)
    if (
        w is None
        or not w.is_cuda
        or w.device != x.device
        or w.dtype != x.dtype
        or w.dim() != 2
        or not w.is_contiguous()
    ):
        return False
    b = getattr(proj_out, "bias", None)
    if b is not None and (
        not b.is_cuda or b.device != x.device or b.dtype != x.dtype or b.dim() != 1
    ):
        return False
    return True


class FluxAdaLayerNormZero(AdaLayerNormZero):
    """diffusers ``AdaLayerNormZero`` with the modulate routed through
    :func:`_flux_norm_modulate`; parameters match the parent."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        FUSED_LN_MODULATE.mark(self)

    def project_modulation(
        self,
        emb: Optional[torch.Tensor] = None,
        silu_emb: Optional[torch.Tensor] = None,
        timestep: Optional[torch.Tensor] = None,
        class_labels: Optional[torch.LongTensor] = None,
        hidden_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        if self.emb is not None:
            emb = self.emb(timestep, class_labels, hidden_dtype=hidden_dtype)
            silu_emb = self.silu(emb)
        elif silu_emb is None:
            silu_emb = self.silu(emb)
        proj = self.linear(silu_emb)
        return proj.chunk(6, dim=1)

    def forward(
        self,
        x: torch.Tensor,
        timestep: Optional[torch.Tensor] = None,
        class_labels: Optional[torch.LongTensor] = None,
        hidden_dtype: Optional[torch.dtype] = None,
        emb: Optional[torch.Tensor] = None,
        silu_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.project_modulation(
                emb=emb,
                silu_emb=silu_emb,
                timestep=timestep,
                class_labels=class_labels,
                hidden_dtype=hidden_dtype,
            )
        )
        x = _flux_norm_modulate(self, self.norm, x, scale_msa, shift_msa)
        return x, gate_msa, shift_mlp, scale_mlp, gate_mlp


class FluxAdaLayerNormZeroSingle(AdaLayerNormZeroSingle):
    """diffusers ``AdaLayerNormZeroSingle`` with the modulate routed through
    :func:`_flux_norm_modulate`; parameters match the parent."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        FUSED_LN_MODULATE.mark(self)

    def project_modulation(
        self,
        emb: Optional[torch.Tensor] = None,
        silu_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if silu_emb is None:
            silu_emb = self.silu(emb)
        proj = self.linear(silu_emb)
        return proj.chunk(3, dim=1)

    def forward(
        self,
        x: torch.Tensor,
        emb: Optional[torch.Tensor] = None,
        silu_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        shift_msa, scale_msa, gate_msa = self.project_modulation(
            emb=emb, silu_emb=silu_emb
        )
        x = _flux_norm_modulate(self, self.norm, x, scale_msa, shift_msa)
        return x, gate_msa


def _rope_cos_sin_cache(
    freqs_cis: Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor, None],
) -> Optional[torch.Tensor]:
    """Concatenate a ``(cos, sin)`` RoPE tuple into the fp32 cache layout that
    ``apply_qk_norm_with_optional_rope`` consumes; a prebuilt cache tensor
    passes through unchanged."""
    if freqs_cis is None or isinstance(freqs_cis, torch.Tensor):
        return freqs_cis
    cos, sin = freqs_cis
    return torch.cat(
        [
            cos.to(dtype=torch.float32).contiguous(),
            sin.to(dtype=torch.float32).contiguous(),
        ],
        dim=-1,
    )


def _rope_complex_freqs(
    freqs_cis: Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor, None],
) -> Optional[torch.Tensor]:
    """Complex-valued sibling of ``_rope_cos_sin_cache``: build [seq, dim//2]
    complex64 freqs for the (is_neox=False) NPU fast path in
    apply_qk_norm_with_optional_rope. Accepts the same inputs as
    _rope_cos_sin_cache — a raw (cos, sin) tuple, or its already-hoisted
    cat([cos, sin], dim=-1) cache tensor, split back in half."""
    if freqs_cis is None:
        return None
    if isinstance(freqs_cis, torch.Tensor):
        cos, sin = freqs_cis.chunk(2, dim=-1)
    else:
        cos, sin = freqs_cis
    return torch.complex(cos.to(torch.float32), sin.to(torch.float32))


try:
    from nunchaku.models.attention import NunchakuFeedForward  # type: ignore[import]
    from nunchaku.models.normalization import (  # type: ignore[import]
        NunchakuAdaLayerNormZero,
        NunchakuAdaLayerNormZeroSingle,
    )
    from nunchaku.ops.gemm import (
        svdq_gemm_w4a4_cuda as _svdq_gemm_w4a4,  # type: ignore[import]
    )
    from nunchaku.ops.quantize import (
        svdq_quantize_w4a4_act_fuse_lora_cuda as _svdq_quantize_w4a4,  # type: ignore[import]
    )

    _nunchaku_fused_ops_available = True
except Exception:
    NunchakuFeedForward = None
    NunchakuAdaLayerNormZero = None
    NunchakuAdaLayerNormZeroSingle = None
    _svdq_gemm_w4a4 = None
    _svdq_quantize_w4a4 = None
    _nunchaku_fused_ops_available = False


def _fused_gelu_mlp(
    x: torch.Tensor,
    fc1,
    fc2,
    pad_size: int = 256,
) -> torch.Tensor:
    """
    Fused GELU MLP matching nunchaku's fused_gelu_mlp kernel path.

    nunchaku's single-block MLP checkpoint is calibrated for the fused path where:
      1. fc1 GEMM + GELU + 0.171875 shift + unsigned re-quantization + fc2.lora_down
         are all done in a single fused kernel call
      2. fc2 GEMM then receives unsigned INT4 activations (act_unsigned=True)

    Using the sequential path (fc1 → GELU → fc2 with symmetric quantization) is
    fundamentally incompatible with these wscales, causing visually wrong outputs.
    """
    batch_size, seq_len, channels = x.shape
    x_2d = x.view(batch_size * seq_len, channels)

    quantized_x, ascales, lora_act = _svdq_quantize_w4a4(
        x_2d,
        lora_down=fc1.proj_down,
        smooth=fc1.smooth_factor,
        fp4=fc1.precision == "nvfp4",
        pad_size=pad_size,
    )

    batch_size_pad = (batch_size * seq_len + pad_size - 1) // pad_size * pad_size
    is_fp4 = fc2.precision == "nvfp4"

    qout_act = torch.empty(
        batch_size_pad,
        fc1.output_size_per_partition // 2,
        dtype=torch.uint8,
        device=x_2d.device,
    )
    if is_fp4:
        qout_ascales = torch.empty(
            fc1.output_size_per_partition // 16,
            batch_size_pad,
            dtype=torch.float8_e4m3fn,
            device=x_2d.device,
        )
    else:
        qout_ascales = torch.empty(
            fc1.output_size_per_partition // 64,
            batch_size_pad,
            dtype=x_2d.dtype,
            device=x_2d.device,
        )
    qout_lora_act = torch.empty(
        batch_size_pad, fc2.proj_down.shape[1], dtype=torch.float32, device=x_2d.device
    )

    # fused: fc1 GEMM + GELU + shift + unsigned quantize + fc2.lora_down
    _svdq_gemm_w4a4(
        act=quantized_x,
        wgt=fc1.qweight,
        qout=qout_act,
        ascales=ascales,
        wscales=fc1.wscales,
        oscales=qout_ascales,
        lora_act_in=lora_act,
        lora_up=fc1.proj_up,
        lora_down=fc2.proj_down,
        lora_act_out=qout_lora_act,
        bias=fc1.bias,
        smooth_factor=fc2.smooth_factor,
        fp4=is_fp4,
        alpha=getattr(fc1, "_nunchaku_alpha", None),
        wcscales=getattr(fc1, "wcscales", None),
    )

    output = torch.empty(
        batch_size * seq_len,
        fc2.output_size_per_partition,
        dtype=x_2d.dtype,
        device=x_2d.device,
    )
    # fc2 GEMM with unsigned INT4 activations (fused kernel shifted by 0.171875)
    _svdq_gemm_w4a4(
        act=qout_act,
        wgt=fc2.qweight,
        out=output,
        ascales=qout_ascales,
        wscales=fc2.wscales,
        lora_act_in=qout_lora_act,
        lora_up=fc2.proj_up,
        bias=fc2.bias,
        fp4=is_fp4,
        alpha=getattr(fc2, "_nunchaku_alpha", None),
        wcscales=getattr(fc2, "wcscales", None),
        act_unsigned=True,
    )

    return output.view(batch_size, seq_len, -1)


class FluxGELU(nn.Module):
    def __init__(
        self,
        dim: int,
        inner_dim: int,
        bias: bool = True,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.proj = ColumnParallelLinear(
            dim,
            inner_dim,
            bias=bias,
            gather_output=False,
            quant_config=quant_config,
            prefix=f"{prefix}.proj" if prefix else "proj",
        )
        self.gelu = nn.GELU(approximate="tanh")
        # lossless/high fusion site: up-proj GEMM + tanh-GELU in the cublasLt
        # epilogue. Off by default; mounted per batch by the denoising stage.
        FUSED_LINEAR_GELU.mark(self, "proj")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if FUSED_LINEAR_GELU.is_enabled(self) and can_use_linear_gelu(
            self.proj, hidden_states
        ):
            return fused_linear_gelu_tanh(
                hidden_states, self.proj.weight, self.proj.bias
            )
        hidden_states, _ = self.proj(hidden_states)
        return self.gelu(hidden_states)


class FluxFusedGELUProj(nn.Module):
    """tanh-GELU up-projection site for the shared (diffusers-style) FeedForward.

    Drop-in replacement for ``diffusers.models.activations.GELU`` with
    ``approximate="tanh"`` that keeps the ``net.0.proj`` parameter path. The
    default path is the bit-exact reference (plain Linear + tanh-GELU); the
    cublasLt GELU epilogue is mounted per batch by the denoising stage for
    requests with ``quality="lossless"`` or ``quality="high"`` only.
    """

    def __init__(self, proj: nn.Linear):
        super().__init__()
        self.proj = proj
        FUSED_LINEAR_GELU.mark(self, "proj")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if FUSED_LINEAR_GELU.is_enabled(self) and can_use_linear_gelu(
            self.proj, hidden_states
        ):
            return fused_linear_gelu_tanh(
                hidden_states, self.proj.weight, self.proj.bias
            )
        return F.gelu(self.proj(hidden_states), approximate="tanh")


class FluxParallelFeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_out: Optional[int] = None,
        mult: int = 4,
        inner_dim: Optional[int] = None,
        bias: bool = True,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        if inner_dim is None:
            inner_dim = int(dim * mult)
        dim_out = dim_out if dim_out is not None else dim

        self.net = nn.ModuleList(
            [
                FluxGELU(
                    dim,
                    inner_dim,
                    bias=bias,
                    quant_config=quant_config,
                    prefix=f"{prefix}.net.0" if prefix else "net.0",
                ),
                nn.Dropout(0.0),
                RowParallelLinear(
                    inner_dim,
                    dim_out,
                    bias=bias,
                    input_is_parallel=True,
                    quant_config=quant_config,
                    prefix=f"{prefix}.net.2" if prefix else "net.2",
                ),
            ]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.net[0](hidden_states)
        hidden_states = self.net[1](hidden_states)
        hidden_states, _ = self.net[2](hidden_states)
        return hidden_states


class FluxAttention(torch.nn.Module, AttentionModuleMixin):
    def __init__(
        self,
        query_dim: int,
        num_heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        bias: bool = False,
        added_kv_proj_dim: Optional[int] = None,
        added_proj_bias: Optional[bool] = True,
        out_bias: bool = True,
        eps: float = 1e-5,
        out_dim: int = None,
        context_pre_only: Optional[bool] = None,
        pre_only: bool = False,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()

        self.head_dim = dim_head
        self.inner_dim = out_dim if out_dim is not None else dim_head * num_heads
        self.query_dim = query_dim
        self.use_bias = bias
        self.dropout = dropout
        self.out_dim = out_dim if out_dim is not None else query_dim
        self.context_pre_only = context_pre_only
        self.pre_only = pre_only
        self.heads = out_dim // dim_head if out_dim is not None else num_heads
        self.tp_size = get_tp_world_size()
        self.shard_qkv = self.tp_size > 1 and not isinstance(
            quant_config, NunchakuConfig
        )
        self.local_heads = divide(self.heads, self.tp_size)
        self.added_kv_proj_dim = added_kv_proj_dim

        self.use_fused_qkv = isinstance(quant_config, NunchakuConfig)
        self.use_fused_added_qkv = isinstance(quant_config, NunchakuConfig)

        self.norm_q = RMSNorm(dim_head, eps=eps)
        self.norm_k = RMSNorm(dim_head, eps=eps)

        if self.use_fused_qkv:
            self.to_qkv = MergedColumnParallelLinear(
                query_dim,
                [self.inner_dim] * 3,
                bias=bias,
                gather_output=not self.shard_qkv,
                quant_config=quant_config,
                prefix=f"{prefix}.to_qkv" if prefix else "to_qkv",
            )
        else:
            self.to_q = ColumnParallelLinear(
                query_dim,
                self.inner_dim,
                bias=bias,
                gather_output=not self.shard_qkv,
                quant_config=quant_config,
                prefix=f"{prefix}.to_q" if prefix else "to_q",
            )
            self.to_k = ColumnParallelLinear(
                query_dim,
                self.inner_dim,
                bias=bias,
                gather_output=not self.shard_qkv,
                quant_config=quant_config,
                prefix=f"{prefix}.to_k" if prefix else "to_k",
            )
            self.to_v = ColumnParallelLinear(
                query_dim,
                self.inner_dim,
                bias=bias,
                gather_output=not self.shard_qkv,
                quant_config=quant_config,
                prefix=f"{prefix}.to_v" if prefix else "to_v",
            )
        if not self.pre_only:
            self.to_out = torch.nn.ModuleList([])
            out_proj_cls = RowParallelLinear if self.shard_qkv else ColumnParallelLinear
            out_proj_kwargs = (
                {"input_is_parallel": True}
                if self.shard_qkv
                else {"gather_output": True}
            )
            self.to_out.append(
                out_proj_cls(
                    self.inner_dim,
                    self.out_dim,
                    bias=out_bias,
                    **out_proj_kwargs,
                    quant_config=quant_config,
                    prefix=f"{prefix}.to_out.0" if prefix else "",
                )
            )
            if dropout != 0.0:
                self.to_out.append(torch.nn.Dropout(dropout))

        if added_kv_proj_dim is not None:
            self.norm_added_q = RMSNorm(dim_head, eps=eps)
            self.norm_added_k = RMSNorm(dim_head, eps=eps)
            if self.use_fused_added_qkv:
                self.to_added_qkv = MergedColumnParallelLinear(
                    added_kv_proj_dim,
                    [self.inner_dim] * 3,
                    bias=added_proj_bias,
                    gather_output=not self.shard_qkv,
                    quant_config=quant_config,
                    prefix=f"{prefix}.to_added_qkv" if prefix else "to_added_qkv",
                )
            else:
                self.add_q_proj = ColumnParallelLinear(
                    added_kv_proj_dim,
                    self.inner_dim,
                    bias=added_proj_bias,
                    gather_output=not self.shard_qkv,
                    quant_config=quant_config,
                    prefix=f"{prefix}.add_q_proj" if prefix else "add_q_proj",
                )
                self.add_k_proj = ColumnParallelLinear(
                    added_kv_proj_dim,
                    self.inner_dim,
                    bias=added_proj_bias,
                    gather_output=not self.shard_qkv,
                    quant_config=quant_config,
                    prefix=f"{prefix}.add_k_proj" if prefix else "add_k_proj",
                )
                self.add_v_proj = ColumnParallelLinear(
                    added_kv_proj_dim,
                    self.inner_dim,
                    bias=added_proj_bias,
                    gather_output=not self.shard_qkv,
                    quant_config=quant_config,
                    prefix=f"{prefix}.add_v_proj" if prefix else "add_v_proj",
                )
            add_out_proj_cls = (
                RowParallelLinear if self.shard_qkv else ColumnParallelLinear
            )
            add_out_proj_kwargs = (
                {"input_is_parallel": True}
                if self.shard_qkv
                else {"gather_output": True}
            )
            self.to_add_out = add_out_proj_cls(
                self.inner_dim,
                query_dim,
                bias=out_bias,
                **add_out_proj_kwargs,
                quant_config=quant_config,
                prefix=f"{prefix}.to_add_out" if prefix else "",
            )

        quant_description = getattr(quant_config, "quant_description", {})
        self.use_offline_qk_rotation = (
            quant_description.get(f"{prefix}.q_rot") == "FLOAT"
            and quant_description.get(f"{prefix}.k_rot") == "FLOAT"
        )
        if self.use_offline_qk_rotation:
            self.register_buffer(
                "q_rot",
                torch.empty(
                    self.head_dim,
                    self.head_dim,
                    dtype=torch.bfloat16,
                ),
                persistent=True,
            )
            self.register_buffer(
                "k_rot",
                torch.empty(
                    self.head_dim,
                    self.head_dim,
                    dtype=torch.bfloat16,
                ),
                persistent=True,
            )

        self.attn = USPAttention(
            num_heads=self.local_heads if self.shard_qkv else num_heads,
            global_num_heads=self.heads,
            head_size=self.head_dim,
            dropout_rate=0,
            softmax_scale=None,
            causal=False,
            quant_config=quant_config,
            capture_dense_attention=True,
            get_rotation_buffer=(
                self.get_buffer if self.use_offline_qk_rotation else None
            ),
        )

    def forward(
        self,
        x: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        freqs_cis=None,
        complex_freqs: Optional[torch.Tensor] = None,
        num_replicated_prefix: int = 0,
        attn_mask: Optional[torch.Tensor] = None,
        attn_mask_meta: Optional[Dict[str, int]] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        num_heads = self.local_heads if self.shard_qkv else self.heads
        # Raw (cos, sin) tuple, or the cache prebuilt by the transformer forward.
        cos_sin_cache = _rope_cos_sin_cache(freqs_cis)
        sp_txt_pad = (attn_mask_meta or {}).get("local_pad", 0)

        used_packed_qkv = False
        if (
            request_allows_lossless()
            and not self.use_fused_qkv
            and not self.use_offline_qk_rotation
            and x.is_cuda
        ):
            if (
                self.added_kv_proj_dim is not None
                and encoder_hidden_states is not None
                and not self.use_fused_added_qkv
            ):
                packed_img = _get_or_pack_rows(
                    (self.to_q, self.to_k, self.to_v), x.device
                )
                packed_txt = _get_or_pack_rows(
                    (self.add_q_proj, self.add_k_proj, self.add_v_proj),
                    encoder_hidden_states.device,
                )
                if packed_img is not None and packed_txt is not None:
                    img_w, img_b = packed_img
                    txt_w, txt_b = packed_txt
                    text_seq_len = encoder_hidden_states.shape[1]
                    img_seq_len = x.shape[1]
                    text_freqs_complex = (
                        complex_freqs[:text_seq_len]
                        if complex_freqs is not None
                        else None
                    )
                    img_freqs_complex = (
                        complex_freqs[text_seq_len : text_seq_len + img_seq_len]
                        if complex_freqs is not None
                        else None
                    )
                    if (
                        x.shape[0] == 1
                        and sp_txt_pad == 0
                        and cos_sin_cache is not None
                    ):
                        # Project text and image directly into contiguous halves
                        # of one pre-joined [1, T+I, 3*D] buffer, then run
                        # in-place strided QK-Norm + RoPE to eliminate all three
                        # join_seqs concatenations and contiguous copies.
                        qkv = torch.empty(
                            (1, text_seq_len + img_seq_len, img_w.shape[0]),
                            device=x.device,
                            dtype=x.dtype,
                        )
                        enc_2d = encoder_hidden_states.reshape(
                            -1, encoder_hidden_states.shape[-1]
                        )
                        img_2d = x.reshape(-1, x.shape[-1])
                        if txt_b is not None:
                            torch.addmm(
                                txt_b, enc_2d, txt_w.t(), out=qkv[0, :text_seq_len]
                            )
                        else:
                            torch.mm(enc_2d, txt_w.t(), out=qkv[0, :text_seq_len])
                        if img_b is not None:
                            torch.addmm(
                                img_b, img_2d, img_w.t(), out=qkv[0, text_seq_len:]
                            )
                        else:
                            torch.mm(img_2d, img_w.t(), out=qkv[0, text_seq_len:])
                        query, key, value = (
                            t.unflatten(-1, (num_heads, self.head_dim))
                            for t in qkv.chunk(3, dim=-1)
                        )
                        qt_view = query[0, :text_seq_len].unsqueeze(0)
                        kt_view = key[0, :text_seq_len].unsqueeze(0)
                        qt_out, kt_out = apply_qk_norm_with_optional_rope(
                            q=qt_view,
                            k=kt_view,
                            q_norm=self.norm_added_q,
                            k_norm=self.norm_added_k,
                            head_dim=self.head_dim,
                            cos_sin_cache=cos_sin_cache,
                            freqs_complex=text_freqs_complex,
                            is_neox=False,
                            allow_inplace=True,
                            allow_strided_qk=True,
                        )
                        if qt_out.data_ptr() != qt_view.data_ptr():
                            qt_view.copy_(qt_out)
                        if kt_out.data_ptr() != kt_view.data_ptr():
                            kt_view.copy_(kt_out)

                        qi_view = query[0, text_seq_len:].unsqueeze(0)
                        ki_view = key[0, text_seq_len:].unsqueeze(0)
                        qi_out, ki_out = apply_qk_norm_with_optional_rope(
                            q=qi_view,
                            k=ki_view,
                            q_norm=self.norm_q,
                            k_norm=self.norm_k,
                            head_dim=self.head_dim,
                            cos_sin_cache=cos_sin_cache,
                            freqs_complex=img_freqs_complex,
                            is_neox=False,
                            position_offset=text_seq_len,
                            allow_inplace=True,
                            allow_strided_qk=True,
                        )
                        if qi_out.data_ptr() != qi_view.data_ptr():
                            qi_view.copy_(qi_out)
                        if ki_out.data_ptr() != ki_view.data_ptr():
                            ki_view.copy_(ki_out)
                        used_packed_qkv = True
                    else:
                        qkv_txt = F.linear(encoder_hidden_states, txt_w, txt_b)
                        qkv_img = F.linear(x, img_w, img_b)
                        encoder_query, encoder_key, encoder_value = (
                            t.unflatten(-1, (num_heads, self.head_dim))
                            for t in qkv_txt.chunk(3, dim=-1)
                        )
                        query, key, value = (
                            t.unflatten(-1, (num_heads, self.head_dim))
                            for t in qkv_img.chunk(3, dim=-1)
                        )
                        encoder_query, encoder_key = apply_qk_norm_with_optional_rope(
                            q=encoder_query,
                            k=encoder_key,
                            q_norm=self.norm_added_q,
                            k_norm=self.norm_added_k,
                            head_dim=self.head_dim,
                            cos_sin_cache=cos_sin_cache,
                            freqs_complex=text_freqs_complex,
                            is_neox=False,
                            allow_inplace=True,
                            allow_strided_qk=True,
                        )
                        query, key = apply_qk_norm_with_optional_rope(
                            q=query,
                            k=key,
                            q_norm=self.norm_q,
                            k_norm=self.norm_k,
                            head_dim=self.head_dim,
                            cos_sin_cache=cos_sin_cache,
                            freqs_complex=img_freqs_complex,
                            is_neox=False,
                            position_offset=text_seq_len,
                            allow_inplace=True,
                            allow_strided_qk=True,
                        )
                        query = join_seqs(encoder_query, query, sp_txt_pad)
                        key = join_seqs(encoder_key, key, sp_txt_pad)
                        value = join_seqs(encoder_value, value, sp_txt_pad)
                        used_packed_qkv = True
            elif (
                self.added_kv_proj_dim is None
                and x.shape[0] * x.shape[1] <= _FLUX_SINGLE_PACKED_QKV_MAX_TOKENS
            ):
                packed_img = _get_or_pack_rows(
                    (self.to_q, self.to_k, self.to_v), x.device
                )
                if packed_img is not None:
                    img_w, img_b = packed_img
                    qkv = F.linear(x, img_w, img_b)
                    query, key, value = (
                        t.unflatten(-1, (num_heads, self.head_dim))
                        for t in qkv.chunk(3, dim=-1)
                    )
                    seq_len = query.shape[1]
                    joint_freqs_complex = (
                        complex_freqs[:seq_len] if complex_freqs is not None else None
                    )
                    query, key = apply_qk_norm_with_optional_rope(
                        q=query,
                        k=key,
                        q_norm=self.norm_q,
                        k_norm=self.norm_k,
                        head_dim=self.head_dim,
                        cos_sin_cache=cos_sin_cache,
                        freqs_complex=joint_freqs_complex,
                        is_neox=False,
                        allow_inplace=True,
                        allow_strided_qk=True,
                    )
                    used_packed_qkv = True

        if not used_packed_qkv:
            (
                query,
                key,
                value,
                encoder_query,
                encoder_key,
                encoder_value,
            ) = _get_qkv_projections(self, x, encoder_hidden_states)

            query = query.unflatten(-1, (num_heads, -1))
            key = key.unflatten(-1, (num_heads, -1))
            value = value.unflatten(-1, (num_heads, -1))

            if self.added_kv_proj_dim is not None:
                encoder_query = encoder_query.unflatten(-1, (num_heads, -1))
                encoder_key = encoder_key.unflatten(-1, (num_heads, -1))
                encoder_value = encoder_value.unflatten(-1, (num_heads, -1))

                text_seq_len = encoder_query.shape[1]
                # complex_freqs covers [text, image] positions in order (same
                # table cos_sin_cache/positions index into); slice per call the
                # same way position_offset selects rows below — the class's
                # complex_freqs path does not do positional indexing itself.
                text_freqs_complex = (
                    complex_freqs[:text_seq_len] if complex_freqs is not None else None
                )
                encoder_query, encoder_key = apply_qk_norm_with_optional_rope(
                    q=encoder_query,
                    k=encoder_key,
                    q_norm=self.norm_added_q,
                    k_norm=self.norm_added_k,
                    head_dim=self.head_dim,
                    cos_sin_cache=cos_sin_cache,
                    freqs_complex=text_freqs_complex,
                    is_neox=False,
                    allow_inplace=True,
                )
                img_seq_len = query.shape[1]
                img_freqs_complex = (
                    complex_freqs[text_seq_len : text_seq_len + img_seq_len]
                    if complex_freqs is not None
                    else None
                )
                query, key = apply_qk_norm_with_optional_rope(
                    q=query,
                    k=key,
                    q_norm=self.norm_q,
                    k_norm=self.norm_k,
                    head_dim=self.head_dim,
                    cos_sin_cache=cos_sin_cache,
                    freqs_complex=img_freqs_complex,
                    is_neox=False,
                    position_offset=text_seq_len,
                    allow_inplace=True,
                )

                # join_seqs relocates any SP text tail-pad behind the image (see
                # sp_shard.join_seqs for why).
                query = join_seqs(encoder_query, query, sp_txt_pad)
                key = join_seqs(encoder_key, key, sp_txt_pad)
                value = join_seqs(encoder_value, value, sp_txt_pad)
            else:
                seq_len = query.shape[1]
                joint_freqs_complex = (
                    complex_freqs[:seq_len] if complex_freqs is not None else None
                )
                query, key = apply_qk_norm_with_optional_rope(
                    q=query,
                    k=key,
                    q_norm=self.norm_q,
                    k_norm=self.norm_k,
                    head_dim=self.head_dim,
                    cos_sin_cache=cos_sin_cache,
                    freqs_complex=joint_freqs_complex,
                    is_neox=False,
                    allow_inplace=True,
                )

        x = self.attn(
            query,
            key,
            value,
            attn_mask=attn_mask,
            attn_mask_meta=attn_mask_meta,
            num_replicated_prefix=num_replicated_prefix,
        )
        x = x.flatten(2, 3)
        x = x.to(query.dtype)

        if encoder_hidden_states is not None:
            encoder_hidden_states, x = split_seqs(
                x, encoder_hidden_states.shape[1], sp_txt_pad
            )
            if not self.pre_only:
                x, _ = self.to_out[0](x)
                if len(self.to_out) == 2:
                    x = self.to_out[1](x)
            encoder_hidden_states, _ = self.to_add_out(encoder_hidden_states)

            return x, encoder_hidden_states
        else:
            if not self.pre_only:
                x, _ = self.to_out[0](x)
                if len(self.to_out) == 2:
                    x = self.to_out[1](x)
            return x


class FluxSingleTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        mlp_ratio: float = 4.0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.mlp_hidden_dim = int(dim * mlp_ratio)
        self.use_nunchaku_structure = isinstance(quant_config, NunchakuConfig)
        self.tp_size = get_tp_world_size()
        self.local_mlp_hidden_dim = divide(self.mlp_hidden_dim, self.tp_size)
        self.local_dim = divide(dim, self.tp_size)

        self.norm = FluxAdaLayerNormZeroSingle(dim)

        if self.use_nunchaku_structure:
            self.mlp_fc1 = ColumnParallelLinear(
                dim,
                self.mlp_hidden_dim,
                bias=True,
                gather_output=True,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp_fc1" if prefix else "mlp_fc1",
            )
            self.act_mlp = nn.GELU(approximate="tanh")
            self.mlp_fc2 = ColumnParallelLinear(
                self.mlp_hidden_dim,
                dim,
                bias=True,
                gather_output=True,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp_fc2" if prefix else "mlp_fc2",
            )

            self.attn = FluxAttention(
                query_dim=dim,
                dim_head=attention_head_dim,
                num_heads=num_attention_heads,
                out_dim=dim,
                bias=True,
                eps=1e-6,
                pre_only=False,
                quant_config=quant_config,
                prefix=f"{prefix}.attn" if prefix else "attn",
            )
            if is_nunchaku_available():
                self.norm = NunchakuAdaLayerNormZeroSingle(self.norm, scale_shift=0)
        else:
            shard_single_block = self.tp_size > 1
            self.proj_mlp = ColumnParallelLinear(
                dim,
                self.mlp_hidden_dim,
                bias=True,
                gather_output=not shard_single_block,
                quant_config=quant_config,
                prefix=f"{prefix}.proj_mlp" if prefix else "proj_mlp",
            )
            self.act_mlp = nn.GELU(approximate="tanh")
            # lossless/high fusion site: proj_mlp GEMM + tanh-GELU in the
            # cublasLt epilogue (mounted per batch by the denoising stage).
            FUSED_LINEAR_GELU.mark(self, "proj_mlp")
            proj_out_cls = (
                RowParallelLinear if shard_single_block else ColumnParallelLinear
            )
            proj_out_kwargs = (
                {"input_is_parallel": True, "input_sizes": [dim, self.mlp_hidden_dim]}
                if shard_single_block
                else {"gather_output": True}
            )
            self.proj_out = proj_out_cls(
                dim + self.mlp_hidden_dim,
                dim,
                bias=True,
                **proj_out_kwargs,
                quant_config=quant_config,
                prefix=f"{prefix}.proj_out" if prefix else "proj_out",
            )
            self.attn = FluxAttention(
                query_dim=dim,
                dim_head=attention_head_dim,
                num_heads=num_attention_heads,
                out_dim=dim,
                bias=True,
                eps=1e-6,
                pre_only=True,
                quant_config=quant_config,
                prefix=f"{prefix}.attn" if prefix else "attn",
            )

    def _compute_proj_out(
        self,
        norm_hidden_states: torch.Tensor,
        freqs_cis: Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor, None],
        complex_freqs: Optional[torch.Tensor],
        joint_attention_kwargs: Dict[str, Any],
        num_replicated_prefix: int,
    ) -> torch.Tensor:
        if FUSED_LINEAR_GELU.is_enabled(self) and can_use_linear_gelu(
            self.proj_mlp, norm_hidden_states
        ):
            mlp_hidden_states = fused_linear_gelu_tanh(
                norm_hidden_states, self.proj_mlp.weight, self.proj_mlp.bias
            )
        else:
            proj_hidden_states, _ = self.proj_mlp(norm_hidden_states)
            mlp_hidden_states = self.act_mlp(proj_hidden_states)

        attn_output = self.attn(
            x=norm_hidden_states,
            freqs_cis=freqs_cis,
            complex_freqs=complex_freqs,
            num_replicated_prefix=num_replicated_prefix,
            **joint_attention_kwargs,
        )

        if _can_split_single_proj_out(self.proj_out, attn_output):
            w = self.proj_out.weight
            b = self.proj_out.bias
            attn_dim = attn_output.shape[-1]
            a2d = attn_output.reshape(-1, attn_dim)
            m2d = mlp_hidden_states.reshape(-1, mlp_hidden_states.shape[-1])
            if b is not None:
                proj_2d = torch.addmm(b, a2d, w[:, :attn_dim].t())
            else:
                proj_2d = torch.mm(a2d, w[:, :attn_dim].t())
            proj_2d.addmm_(m2d, w[:, attn_dim:].t())
            return proj_2d.view_as(attn_output)

        hidden_states = torch.cat([attn_output, mlp_hidden_states], dim=2)
        proj_out, _ = self.proj_out(hidden_states)
        return proj_out

    def forward_joined(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        freqs_cis: Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor, None] = None,
        complex_freqs: Optional[torch.Tensor] = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        num_replicated_prefix: int = 0,
        *,
        silu_temb: Optional[torch.Tensor] = None,
        pre_norm_hidden_states: Optional[torch.Tensor] = None,
        pre_gate: Optional[torch.Tensor] = None,
        next_block: Optional["FluxSingleTransformerBlock"] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        joint_attention_kwargs = joint_attention_kwargs or {}
        residual = hidden_states
        if pre_norm_hidden_states is not None and pre_gate is not None:
            norm_hidden_states, gate = pre_norm_hidden_states, pre_gate
        elif isinstance(self.norm, FluxAdaLayerNormZeroSingle):
            norm_hidden_states, gate = self.norm(
                hidden_states, emb=temb, silu_emb=silu_temb
            )
        else:
            norm_hidden_states, gate = self.norm(hidden_states, emb=temb)

        next_norm_out: Optional[torch.Tensor] = None
        next_gate_out: Optional[torch.Tensor] = None

        if self.use_nunchaku_structure:
            if _nunchaku_fused_ops_available:
                mlp_hidden_states = _fused_gelu_mlp(
                    norm_hidden_states, self.mlp_fc1, self.mlp_fc2
                )
            else:
                mlp_out, _ = self.mlp_fc1(norm_hidden_states)
                mlp_hidden_states = self.act_mlp(mlp_out)
                mlp_hidden_states, _ = self.mlp_fc2(mlp_hidden_states)

            attn_output = self.attn(
                x=norm_hidden_states,
                freqs_cis=freqs_cis,
                complex_freqs=complex_freqs,
                num_replicated_prefix=num_replicated_prefix,
                **joint_attention_kwargs,
            )
            if isinstance(attn_output, tuple):
                attn_output = attn_output[0]

            hidden_states = attn_output + mlp_hidden_states
            gate = gate.unsqueeze(1)
            hidden_states = gate * hidden_states
            hidden_states = residual + hidden_states
        else:
            proj_out = self._compute_proj_out(
                norm_hidden_states=norm_hidden_states,
                freqs_cis=freqs_cis,
                complex_freqs=complex_freqs,
                joint_attention_kwargs=joint_attention_kwargs,
                num_replicated_prefix=num_replicated_prefix,
            )
            fused_next = None
            if (
                next_block is not None
                and request_allows_lossless()
                and not _FLUX_RESNORM_DISABLED
                and residual.shape[0] * residual.shape[1] <= _FLUX_RESNORM_MAX_TOKENS
                and not next_block.use_nunchaku_structure
                and isinstance(next_block.norm, FluxAdaLayerNormZeroSingle)
            ):
                next_shift, next_scale, next_gate = next_block.norm.project_modulation(
                    emb=temb, silu_emb=silu_temb
                )
                fused_next = _try_flux_fused_resnorm(
                    residual,
                    proj_out,
                    gate,
                    next_block.norm.norm,
                    next_scale,
                    next_shift,
                )
                if fused_next is not None:
                    next_norm_out, hidden_states = fused_next
                    next_gate_out = next_gate
            if fused_next is None:
                hidden_states = residual_gate_add(residual, proj_out, gate.unsqueeze(1))

        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)

        return hidden_states, next_norm_out, next_gate_out

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        freqs_cis: Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor, None] = None,
        complex_freqs: Optional[torch.Tensor] = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        num_replicated_prefix: int = 0,
        silu_temb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        text_seq_len = encoder_hidden_states.shape[1]
        joint_attention_kwargs = joint_attention_kwargs or {}
        # join_seqs relocates any SP text tail-pad behind the image; the caller
        # hands single blocks a RoPE cache reordered the same way.
        sp_txt_pad = (joint_attention_kwargs.get("attn_mask_meta") or {}).get(
            "local_pad", 0
        )
        hidden_states = join_seqs(encoder_hidden_states, hidden_states, sp_txt_pad)
        hidden_states, _, _ = self.forward_joined(
            hidden_states=hidden_states,
            temb=temb,
            freqs_cis=freqs_cis,
            complex_freqs=complex_freqs,
            joint_attention_kwargs=joint_attention_kwargs,
            num_replicated_prefix=num_replicated_prefix,
            silu_temb=silu_temb,
        )
        encoder_hidden_states, hidden_states = split_seqs(
            hidden_states, text_seq_len, sp_txt_pad
        )
        return encoder_hidden_states, hidden_states


class FluxTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        qk_norm: str = "rms_norm",
        eps: float = 1e-6,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()

        self.norm1 = FluxAdaLayerNormZero(dim)
        self.norm1_context = FluxAdaLayerNormZero(dim)

        self.attn = FluxAttention(
            query_dim=dim,
            added_kv_proj_dim=dim,
            dim_head=attention_head_dim,
            num_heads=num_attention_heads,
            out_dim=dim,
            context_pre_only=False,
            bias=True,
            eps=eps,
            quant_config=quant_config,
            prefix=f"{prefix}.attn" if prefix else "attn",
        )

        self.norm2 = LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.norm2_context = LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        # lossless/high site: norm2/norm2_context modulate folds into the
        # LN affine when mounted.
        FUSED_LN_MODULATE.mark(self)

        nunchaku_enabled = (
            quant_config is not None
            and hasattr(quant_config, "get_name")
            and quant_config.get_name() == "svdquant"
            and is_nunchaku_available()
        )
        self.use_nunchaku_structure = nunchaku_enabled
        self.tp_size = get_tp_world_size()
        if nunchaku_enabled:
            self.ff = FeedForward(
                dim=dim, dim_out=dim, activation_fn="gelu-approximate"
            )
            self.ff_context = FeedForward(
                dim=dim,
                dim_out=dim,
                activation_fn="gelu-approximate",
            )
            nunchaku_kwargs = {
                "precision": quant_config.precision,
                "rank": quant_config.rank,
                "act_unsigned": quant_config.act_unsigned,
            }
            self.ff = NunchakuFeedForward(self.ff, **nunchaku_kwargs)
            self.ff_context = NunchakuFeedForward(self.ff_context, **nunchaku_kwargs)
            self.norm1 = NunchakuAdaLayerNormZero(self.norm1, scale_shift=0)
            self.norm1_context = NunchakuAdaLayerNormZero(
                self.norm1_context, scale_shift=0
            )
        elif self.tp_size > 1:
            self.ff = FluxParallelFeedForward(
                dim=dim,
                dim_out=dim,
                quant_config=quant_config,
                prefix=f"{prefix}.ff" if prefix else "ff",
            )
            self.ff_context = FluxParallelFeedForward(
                dim=dim,
                dim_out=dim,
                quant_config=quant_config,
                prefix=f"{prefix}.ff_context" if prefix else "ff_context",
            )
        else:
            self.ff = FeedForward(
                dim=dim, dim_out=dim, activation_fn="gelu-approximate"
            )
            self.ff_context = FeedForward(
                dim=dim,
                dim_out=dim,
                activation_fn="gelu-approximate",
            )
            # Re-home each FF's tanh-GELU up-projection onto a marked
            # lossless/high fusion site (bit-exact reference by default).
            self.ff.net[0] = FluxFusedGELUProj(self.ff.net[0].proj)
            self.ff_context.net[0] = FluxFusedGELUProj(self.ff_context.net[0].proj)

    def _project_modulations(
        self,
        temb: torch.Tensor,
        silu_temb: Optional[torch.Tensor] = None,
    ) -> Tuple[
        Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
    ]:
        img_mod = self.norm1.project_modulation(emb=temb, silu_emb=silu_temb)
        txt_mod = self.norm1_context.project_modulation(emb=temb, silu_emb=silu_temb)
        return img_mod, txt_mod

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        freqs_cis: Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor, None] = None,
        complex_freqs: Optional[torch.Tensor] = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        num_replicated_prefix: int = 0,
        silu_temb: Optional[torch.Tensor] = None,
        pre_norm_state: Optional[Tuple[Any, ...]] = None,
        next_block: Optional["FluxTransformerBlock"] = None,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[Any, ...]]],
    ]:
        if pre_norm_state is not None:
            (
                norm_hidden_states,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                norm_encoder_hidden_states,
                c_gate_msa,
                c_shift_mlp,
                c_scale_mlp,
                c_gate_mlp,
            ) = pre_norm_state
        elif (
            isinstance(self.norm1, FluxAdaLayerNormZero)
            and isinstance(self.norm1_context, FluxAdaLayerNormZero)
            and self.norm1.emb is None
            and self.norm1_context.emb is None
        ):
            (
                (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp),
                (
                    c_shift_msa,
                    c_scale_msa,
                    c_gate_msa,
                    c_shift_mlp,
                    c_scale_mlp,
                    c_gate_mlp,
                ),
            ) = self._project_modulations(temb, silu_temb)
            norm_hidden_states = _flux_norm_modulate(
                self.norm1, self.norm1.norm, hidden_states, scale_msa, shift_msa
            )
            norm_encoder_hidden_states = _flux_norm_modulate(
                self.norm1_context,
                self.norm1_context.norm,
                encoder_hidden_states,
                c_scale_msa,
                c_shift_msa,
            )
        else:
            norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(
                hidden_states, emb=temb
            )
            (
                norm_encoder_hidden_states,
                c_gate_msa,
                c_shift_mlp,
                c_scale_mlp,
                c_gate_mlp,
            ) = self.norm1_context(encoder_hidden_states, emb=temb)

        joint_attention_kwargs = joint_attention_kwargs or {}
        # Attention.
        attn_output, context_attn_output = self.attn(
            x=norm_hidden_states,
            encoder_hidden_states=norm_encoder_hidden_states,
            freqs_cis=freqs_cis,
            complex_freqs=complex_freqs,
            num_replicated_prefix=num_replicated_prefix,
            **joint_attention_kwargs,
        )

        # Process attention outputs for the `hidden_states`.
        if self.use_nunchaku_structure:
            hidden_states = residual_gate_add(
                hidden_states, attn_output, gate_msa.unsqueeze(1)
            )
            norm_hidden_states = self.norm2(hidden_states)
            norm_hidden_states = (
                norm_hidden_states * scale_mlp[:, None] + shift_mlp[:, None]
            )
        else:
            fused_img = _try_flux_fused_resnorm(
                hidden_states, attn_output, gate_msa, self.norm2, scale_mlp, shift_mlp
            )
            if fused_img is not None:
                norm_hidden_states, hidden_states = fused_img
            else:
                hidden_states = residual_gate_add(
                    hidden_states, attn_output, gate_msa.unsqueeze(1)
                )
                norm_hidden_states = _flux_norm_modulate(
                    self, self.norm2, hidden_states, scale_mlp, shift_mlp
                )

        ff_output = self.ff(norm_hidden_states)

        # Process attention outputs for the `encoder_hidden_states`.
        if self.use_nunchaku_structure:
            encoder_hidden_states = residual_gate_add(
                encoder_hidden_states, context_attn_output, c_gate_msa.unsqueeze(1)
            )
            norm_encoder_hidden_states = self.norm2_context(encoder_hidden_states)
            norm_encoder_hidden_states = (
                norm_encoder_hidden_states * c_scale_mlp[:, None] + c_shift_mlp[:, None]
            )
        else:
            fused_txt = _try_flux_fused_resnorm(
                encoder_hidden_states,
                context_attn_output,
                c_gate_msa,
                self.norm2_context,
                c_scale_mlp,
                c_shift_mlp,
            )
            if fused_txt is not None:
                norm_encoder_hidden_states, encoder_hidden_states = fused_txt
            else:
                encoder_hidden_states = residual_gate_add(
                    encoder_hidden_states, context_attn_output, c_gate_msa.unsqueeze(1)
                )
                norm_encoder_hidden_states = _flux_norm_modulate(
                    self,
                    self.norm2_context,
                    encoder_hidden_states,
                    c_scale_mlp,
                    c_shift_mlp,
                )

        context_ff_output = self.ff_context(norm_encoder_hidden_states)

        next_pre_norm_state: Optional[Tuple[Any, ...]] = None
        if (
            next_block is not None
            and request_allows_lossless()
            and not _FLUX_RESNORM_DISABLED
            and hidden_states.shape[0] * hidden_states.shape[1]
            <= _FLUX_RESNORM_MAX_TOKENS
            and not next_block.use_nunchaku_structure
            and isinstance(next_block.norm1, FluxAdaLayerNormZero)
            and isinstance(next_block.norm1_context, FluxAdaLayerNormZero)
            and next_block.norm1.emb is None
            and next_block.norm1_context.emb is None
            and hidden_states.dtype == torch.bfloat16
        ):
            (
                (
                    n_shift_msa,
                    n_scale_msa,
                    n_gate_msa,
                    n_shift_mlp,
                    n_scale_mlp,
                    n_gate_mlp,
                ),
                (
                    nc_shift_msa,
                    nc_scale_msa,
                    nc_gate_msa,
                    nc_shift_mlp,
                    nc_scale_mlp,
                    nc_gate_mlp,
                ),
            ) = next_block._project_modulations(temb, silu_temb)
            fused_next_img = _try_flux_fused_resnorm(
                hidden_states,
                ff_output,
                gate_mlp,
                next_block.norm1.norm,
                n_scale_msa,
                n_shift_msa,
            )
            fused_next_txt = _try_flux_fused_resnorm(
                encoder_hidden_states,
                context_ff_output,
                c_gate_mlp,
                next_block.norm1_context.norm,
                nc_scale_msa,
                nc_shift_msa,
            )
            if fused_next_img is not None and fused_next_txt is not None:
                n_norm_h, hidden_states = fused_next_img
                n_norm_e, encoder_hidden_states = fused_next_txt
                next_pre_norm_state = (
                    n_norm_h,
                    n_gate_msa,
                    n_shift_mlp,
                    n_scale_mlp,
                    n_gate_mlp,
                    n_norm_e,
                    nc_gate_msa,
                    nc_shift_mlp,
                    nc_scale_mlp,
                    nc_gate_mlp,
                )
            else:
                if fused_next_img is not None:
                    _, hidden_states = fused_next_img
                else:
                    hidden_states = residual_gate_add(
                        hidden_states, ff_output, gate_mlp.unsqueeze(1)
                    )
                if fused_next_txt is not None:
                    _, encoder_hidden_states = fused_next_txt
                else:
                    encoder_hidden_states = residual_gate_add(
                        encoder_hidden_states,
                        context_ff_output,
                        c_gate_mlp.unsqueeze(1),
                    )
        else:
            hidden_states = residual_gate_add(
                hidden_states, ff_output, gate_mlp.unsqueeze(1)
            )
            encoder_hidden_states = residual_gate_add(
                encoder_hidden_states, context_ff_output, c_gate_mlp.unsqueeze(1)
            )

        if encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)

        if next_block is not None:
            return encoder_hidden_states, hidden_states, next_pre_norm_state
        return encoder_hidden_states, hidden_states


def _add_control_residual(hidden_states, residuals, index):
    # Residuals are the image-token shard on the compute dtype; None skips a block.
    if index < len(residuals) and residuals[index] is not None:
        return hidden_states + residuals[index]
    return hidden_states


class FluxTransformer2DModel(CachableDiT, LayerwiseOffloadableModuleMixin):
    """
    The Transformer model introduced in Flux.

    Reference: https://blackforestlabs.ai/announcing-black-forest-labs/
    """

    _compile_conditions = [
        lambda name, module: isinstance(
            module, (FluxTransformerBlock, FluxSingleTransformerBlock)
        )
    ]
    param_names_mapping = FluxConfig().arch_config.param_names_mapping

    @classmethod
    def get_nunchaku_quant_rules(cls) -> dict[str, list[str]]:
        return {
            "skip": [
                "norm",
                "embed",
                "rotary",
                "pos_embed",
            ],
            "svdq_w4a4": [
                "attn.to_qkv",
                "attn.to_out",
                "attn.add_qkv_proj",
                "attn.to_added_qkv",
                "attn.to_add_out",
                "img_mlp",
                "txt_mlp",
                "attention.to_qkv",
                "attention.to_out",
                "proj_mlp",
                "proj_out",
                "mlp_fc1",
                "mlp_fc2",
                "ff.net",
                "ff_context.net",
            ],
            "awq_w4a16": [
                "img_mod",
                "txt_mod",
            ],
        }

    def __init__(
        self,
        config: FluxConfig,
        hf_config: dict[str, Any],
        quant_config: Optional[QuantizationConfig] = None,
    ) -> None:
        super().__init__(config=config, hf_config=hf_config)

        self.out_channels = (
            getattr(self.config, "out_channels", None) or self.config.in_channels
        )
        self.inner_dim = (
            self.config.num_attention_heads * self.config.attention_head_dim
        )

        self.rotary_emb = FluxPosEmbed(theta=10000, axes_dim=self.config.axes_dims_rope)

        text_time_guidance_cls = (
            CombinedTimestepGuidanceTextProjEmbeddings
            if self.config.guidance_embeds
            else CombinedTimestepTextProjEmbeddings
        )
        self.time_text_embed = text_time_guidance_cls(
            embedding_dim=self.inner_dim,
            pooled_projection_dim=self.config.pooled_projection_dim,
        )

        self.context_embedder = ColumnParallelLinear(
            self.config.joint_attention_dim,
            self.inner_dim,
            bias=True,
            gather_output=True,
        )
        self.x_embedder = ColumnParallelLinear(
            self.config.in_channels, self.inner_dim, bias=True, gather_output=True
        )
        self.transformer_blocks = nn.ModuleList(
            [
                FluxTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=self.config.num_attention_heads,
                    attention_head_dim=self.config.attention_head_dim,
                    quant_config=quant_config,
                    prefix=f"transformer_blocks.{i}",
                )
                for i in range(self.config.num_layers)
            ]
        )

        self.single_transformer_blocks = nn.ModuleList(
            [
                FluxSingleTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=self.config.num_attention_heads,
                    attention_head_dim=self.config.attention_head_dim,
                    quant_config=quant_config,
                    prefix=f"single_transformer_blocks.{i}",
                )
                for i in range(self.config.num_single_layers)
            ]
        )

        self.norm_out = AdaLayerNormContinuous(
            self.inner_dim, self.inner_dim, elementwise_affine=False, eps=1e-6
        )
        self.proj_out = ColumnParallelLinear(
            self.inner_dim,
            self.config.patch_size * self.config.patch_size * self.out_channels,
            bias=True,
            gather_output=True,
        )

        self.layer_names = [
            "transformer_blocks",
            "single_transformer_blocks",
        ]

    def _maybe_pack_qkv_weights(self, device: torch.device) -> None:
        if (
            getattr(self, "_flux_qkv_packed_device", None) == device
            or not request_allows_lossless()
            or torch.compiler.is_compiling()
            or torch.is_grad_enabled()
            or not device.type == "cuda"
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        packed_any = False
        for block in self.transformer_blocks:
            attn = getattr(block, "attn", None)
            if attn is None or attn.use_fused_qkv or attn.use_offline_qk_rotation:
                continue
            qkv = (attn.to_q, attn.to_k, attn.to_v)
            if rows_of_one_buffer([l.weight.data for l in qkv]) is None:
                if _get_or_pack_rows(qkv, device) is not None:
                    packed_any = True
            if attn.added_kv_proj_dim is not None and not attn.use_fused_added_qkv:
                aqkv = (attn.add_q_proj, attn.add_k_proj, attn.add_v_proj)
                if rows_of_one_buffer([l.weight.data for l in aqkv]) is None:
                    if _get_or_pack_rows(aqkv, device) is not None:
                        packed_any = True
        for block in self.single_transformer_blocks:
            attn = getattr(block, "attn", None)
            if attn is None or attn.use_fused_qkv or attn.use_offline_qk_rotation:
                continue
            qkv = (attn.to_q, attn.to_k, attn.to_v)
            if rows_of_one_buffer([l.weight.data for l in qkv]) is None:
                if _get_or_pack_rows(qkv, device) is not None:
                    packed_any = True
        self._flux_qkv_packed_device = device
        if packed_any:
            # Release the freed per-projection weight blocks from the caching
            # allocator before graph capture allocates its private memory pool.
            torch.cuda.empty_cache()

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        pooled_projections: torch.Tensor = None,
        timestep: torch.LongTensor = None,
        guidance: torch.Tensor = None,
        freqs_cis: torch.Tensor = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        controlnet_block_samples: Optional[List[Optional[torch.Tensor]]] = None,
        controlnet_single_block_samples: Optional[List[Optional[torch.Tensor]]] = None,
    ) -> Union[torch.Tensor, Transformer2DModelOutput]:
        """
        The [`FluxTransformer2DModel`] forward method.

        Args:
            hidden_states (`torch.Tensor` of shape `(batch_size, image_sequence_length, in_channels)`):
                Input `hidden_states`.
            encoder_hidden_states (`torch.Tensor` of shape `(batch_size, text_sequence_length, joint_attention_dim)`):
                Conditional embeddings (embeddings computed from the input conditions such as prompts) to use.
            pooled_projections (`torch.Tensor` of shape `(batch_size, projection_dim)`): Embeddings projected
                from the embeddings of input conditions.
            timestep ( `torch.LongTensor`):
                Used to indicate denoising step.
            guidance (`torch.Tensor`):
                Guidance embeddings.
            joint_attention_kwargs (`dict`, *optional*):
                Internal attention metadata (such as `attn_mask_meta`) passed along to the attention layers.

        """
        hidden_states, _ = self.x_embedder(hidden_states)

        # Only pass guidance to time_text_embed if the model supports it
        if self.config.guidance_embeds and guidance is not None:
            temb = self.time_text_embed(timestep, guidance, pooled_projections)
        else:
            temb = self.time_text_embed(timestep, pooled_projections)

        num_txt_tokens = encoder_hidden_states.shape[1]
        encoder_hidden_states, _ = self.context_embedder(encoder_hidden_states)

        # Shard the replicated text stream across SP ranks (image latents are
        # already sharded); non-divisible lengths tail-pad the last rank and the
        # per-request tail meta lets attention skip the pad for free.
        num_replicated_prefix = num_txt_tokens
        singles_freqs_cis = freqs_cis
        if should_shard_text(num_txt_tokens):
            txt_shard = build_shard_plan(num_txt_tokens)
            encoder_hidden_states = shard_like(encoder_hidden_states, txt_shard)
            if freqs_cis is not None:
                cos, sin = freqs_cis
                cos = shard_seq_prefix(cos, num_txt_tokens, txt_shard)
                sin = shard_seq_prefix(sin, num_txt_tokens, txt_shard)
                freqs_cis = (cos, sin)
                singles_freqs_cis = freqs_cis
            num_replicated_prefix = 0
            tail_meta = tail_attn_meta(
                txt_shard,
                encoder_hidden_states.shape[0],
                hidden_states.device,
                image_seq_len=hidden_states.shape[1],
            )
            if tail_meta is not None:
                joint_attention_kwargs = (
                    joint_attention_kwargs.copy() if joint_attention_kwargs else {}
                )
                joint_attention_kwargs["attn_mask_meta"] = tail_meta
                # Single blocks apply RoPE on the relocated [txt_real, img, pad]
                # layout, so hand them a cache reordered the same way.
                if freqs_cis is not None:
                    t_loc = txt_shard.local_len
                    pad = txt_shard.local_pad
                    singles_freqs_cis = (
                        join_seqs(cos[:t_loc], cos[t_loc:], pad, dim=0),
                        join_seqs(sin[:t_loc], sin[t_loc:], pad, dim=0),
                    )

        # Build the RoPE cos/sin cache and complex_freqs once per step; every
        # attention call below reuses the same tensors.
        complex_freqs = _rope_complex_freqs(freqs_cis)
        singles_complex_freqs = (
            complex_freqs
            if singles_freqs_cis is freqs_cis
            else _rope_complex_freqs(singles_freqs_cis)
        )
        hoisted_freqs_cis = _rope_cos_sin_cache(freqs_cis)
        singles_freqs_cis = (
            hoisted_freqs_cis
            if singles_freqs_cis is freqs_cis
            else _rope_cos_sin_cache(singles_freqs_cis)
        )
        freqs_cis = hoisted_freqs_cis

        forward_batch = get_forward_context().forward_batch
        spectrum_enabled = forward_batch is not None and forward_batch.enable_spectrum
        run_transformer_blocks = (
            self.begin_spectrum_step() if spectrum_enabled else True
        )
        if (
            controlnet_block_samples is not None
            or controlnet_single_block_samples is not None
        ) and (
            len(self.transformer_blocks) != self.config.num_layers
            or len(self.single_transformer_blocks) != self.config.num_single_layers
        ):
            # Block wrappers (e.g. cache-dit) break the index mapping.
            raise ValueError("ControlNet residuals need the unwrapped block lists")
        if run_transformer_blocks:
            self._maybe_pack_qkv_weights(hidden_states.device)
            silu_temb = F.silu(temb)
            num_double = len(self.transformer_blocks)
            can_fuse_double_cross = controlnet_block_samples is None and all(
                type(b) is FluxTransformerBlock for b in self.transformer_blocks
            )
            pre_double_state = None
            for index, block in enumerate(self.transformer_blocks):
                next_dbl = (
                    self.transformer_blocks[index + 1]
                    if (can_fuse_double_cross and index + 1 < num_double)
                    else None
                )
                if type(block) is FluxTransformerBlock:
                    res = block(
                        hidden_states=hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        temb=temb,
                        freqs_cis=freqs_cis,
                        complex_freqs=complex_freqs,
                        joint_attention_kwargs=joint_attention_kwargs,
                        num_replicated_prefix=num_replicated_prefix,
                        silu_temb=silu_temb,
                        pre_norm_state=pre_double_state,
                        next_block=next_dbl,
                    )
                    if next_dbl is not None:
                        encoder_hidden_states, hidden_states, pre_double_state = res
                    else:
                        encoder_hidden_states, hidden_states = res
                        pre_double_state = None
                else:
                    encoder_hidden_states, hidden_states = block(
                        hidden_states=hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        temb=temb,
                        freqs_cis=freqs_cis,
                        complex_freqs=complex_freqs,
                        joint_attention_kwargs=joint_attention_kwargs,
                        num_replicated_prefix=num_replicated_prefix,
                    )
                    pre_double_state = None
                if controlnet_block_samples is not None:
                    hidden_states = _add_control_residual(
                        hidden_states, controlnet_block_samples, index
                    )

            num_single = len(self.single_transformer_blocks)
            can_join_single_loop = (
                controlnet_single_block_samples is None
                and num_single > 0
                and all(
                    type(b) is FluxSingleTransformerBlock
                    for b in self.single_transformer_blocks
                )
            )
            if can_join_single_loop:
                text_seq_len = encoder_hidden_states.shape[1]
                sp_txt_pad = (
                    (joint_attention_kwargs or {}).get("attn_mask_meta") or {}
                ).get("local_pad", 0)
                joined_states = join_seqs(
                    encoder_hidden_states, hidden_states, sp_txt_pad
                )
                pre_norm_s: Optional[torch.Tensor] = None
                pre_gate_s: Optional[torch.Tensor] = None
                for index, block in enumerate(self.single_transformer_blocks):
                    next_sgl = (
                        self.single_transformer_blocks[index + 1]
                        if index + 1 < num_single
                        else None
                    )
                    joined_states, pre_norm_s, pre_gate_s = block.forward_joined(
                        hidden_states=joined_states,
                        temb=temb,
                        freqs_cis=singles_freqs_cis,
                        complex_freqs=singles_complex_freqs,
                        joint_attention_kwargs=joint_attention_kwargs,
                        num_replicated_prefix=num_replicated_prefix,
                        silu_temb=silu_temb,
                        pre_norm_hidden_states=pre_norm_s,
                        pre_gate=pre_gate_s,
                        next_block=next_sgl,
                    )
                encoder_hidden_states, hidden_states = split_seqs(
                    joined_states, text_seq_len, sp_txt_pad
                )
            else:
                for index, block in enumerate(self.single_transformer_blocks):
                    encoder_hidden_states, hidden_states = block(
                        hidden_states=hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        temb=temb,
                        freqs_cis=singles_freqs_cis,
                        complex_freqs=singles_complex_freqs,
                        joint_attention_kwargs=joint_attention_kwargs,
                        num_replicated_prefix=num_replicated_prefix,
                    )
                    if controlnet_single_block_samples is not None:
                        hidden_states = _add_control_residual(
                            hidden_states, controlnet_single_block_samples, index
                        )
            if spectrum_enabled:
                self.spectrum_record_features(hidden_states)
        else:
            if spectrum_enabled:
                hidden_states = self.spectrum_predict_features(hidden_states)

        hidden_states = self.norm_out(hidden_states, temb)

        output, _ = self.proj_out(hidden_states)

        return output


EntryClass = FluxTransformer2DModel
