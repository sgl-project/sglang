# SPDX-License-Identifier: Apache-2.0
"""FlashInfer batch-invariant MoE runner on Blackwell / Rubin (SM100/103/107).

Drives FlashInfer's unified ``MoELayer`` batch-invariant configs (``BF16`` on
``>= 0.7.7``, plus ``FP8PerTensor``, ``DeepSeekFp8``, ``MXFP8``, ``NVFP4``, and
``MXFP4`` W4A4 / W4A8 on ``>= 0.7.8``) with ``RoutingInputMode.UnpackedPrecomputed``
on SGLang's deterministic top-k routing output.
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.srt.batch_invariant_ops.flashinfer_support import (
    flashinfer_bi_supported,
    has_flashinfer_bi_moe_bf16,
    has_flashinfer_bi_moe_quant,
)
from sglang.srt.layers.moe.moe_runner.base import (
    DispatchMoeRunnerCore,
    MoeQuantInfo,
    MoeRunnerConfig,
)
from sglang.srt.layers.moe.token_dispatcher.standard import (
    StandardCombineInput,
    StandardDispatchOutput,
)
from sglang.srt.layers.moe.topk import TopKOutputChecker
from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_moe_a2a_backend
from sglang.srt.runtime_context import (
    cutedsl_moe_max_num_tokens,
    get_context,
    get_parallel,
)

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher.base import CombineInput, DispatchOutput

logger = logging.getLogger(__name__)

_DEFAULT_TUNE_MAX_TOKENS = 8192
_INTERLEAVE_GROUP = 8

DIRECT_WEIGHT_UPDATE_ERROR = (
    "Direct weight updates (load_format='direct') are not supported with "
    "flashinfer_batch_invariant MoE because gated W13 weights are stored in "
    "an 8-row interleaved layout; use the default load_format between "
    "begin_weight_update() and end_weight_update()."
)

SUPPORTED_BI_MOE_MODES = (
    "bf16",
    "fp8_per_tensor",
    "deepseek_fp8",
    "mxfp8",
    "nvfp4_static",
    "nvfp4_per_token",
    "mxfp4_mxfp8",
    "mxfp4",
)


@dataclass
class FlashInferBatchInvariantMoeQuantInfo(MoeQuantInfo):
    w13_weight: torch.Tensor
    w2_weight: torch.Tensor
    mode: str = "bf16"
    w13_scale: Optional[torch.Tensor] = None
    w2_scale: Optional[torch.Tensor] = None
    s_x: Optional[torch.Tensor] = None
    s_inter: Optional[torch.Tensor] = None
    m_x: Optional[torch.Tensor] = None
    m_inter: Optional[torch.Tensor] = None
    g1_alpha: Optional[torch.Tensor] = None
    g2_alpha: Optional[torch.Tensor] = None
    a2_scale: Optional[torch.Tensor] = None
    a2_gscale: Optional[torch.Tensor] = None


def _interleave_indices(two_inter: int, device: torch.device) -> torch.Tensor:
    inter = two_inter // 2
    blocks = inter // _INTERLEAVE_GROUP
    base = torch.arange(blocks, device=device).unsqueeze(
        1
    ) * _INTERLEAVE_GROUP + torch.arange(_INTERLEAVE_GROUP, device=device)
    return torch.stack((base + inter, base), dim=1).reshape(two_inter)


def _swap_halves(t: torch.Tensor) -> torch.Tensor:
    half = t.shape[1] // 2
    return torch.cat([t[:, half:], t[:, :half]], dim=1).contiguous()


def interleave_w13_gate_up_inplace(w13: torch.Tensor) -> None:
    """Permute ``w13 [E, 2I, X]`` in place from ``[gate; up]`` to FlashInfer's
    8-row interleaved ``[u_0..u_7, g_0..g_7, ...]`` layout."""
    num_experts, two_inter, _ = w13.shape
    if two_inter % (2 * _INTERLEAVE_GROUP) != 0:
        raise ValueError(
            f"intermediate size {two_inter // 2} must be a multiple of {_INTERLEAVE_GROUP}"
        )
    idx = _interleave_indices(two_inter, w13.device)
    view_t = w13 if w13.is_floating_point() else w13.view(torch.uint8)
    for e in range(num_experts):
        view_t[e] = view_t[e].index_select(0, idx)


def restore_w13_gate_up_inplace(w13: torch.Tensor) -> None:
    """Inverse of :func:`interleave_w13_gate_up_inplace`, restoring ``[gate; up]``
    in place before an online weight update."""
    num_experts, two_inter, _ = w13.shape
    inv_idx = torch.argsort(_interleave_indices(two_inter, w13.device))
    view_t = w13 if w13.is_floating_point() else w13.view(torch.uint8)
    for e in range(num_experts):
        view_t[e] = view_t[e].index_select(0, inv_idx)


def _fi_quant_and_backend(mode: str) -> tuple[Any, Any]:
    from flashinfer.fused_moe import (
        BatchInvariantBf16Config,
        BatchInvariantFp4Config,
        BatchInvariantFp8BlockConfig,
        BatchInvariantFp8PerTensorConfig,
        QuantConfig,
        QuantFormat,
    )

    if mode == "bf16":
        return (
            QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            BatchInvariantBf16Config(),
        )
    if mode == "fp8_per_tensor":
        return (
            QuantConfig(
                weight=QuantFormat.FP8PerTensor,
                activation=QuantFormat.FP8PerTensor,
            ),
            BatchInvariantFp8PerTensorConfig(),
        )
    if mode == "deepseek_fp8":
        return (
            QuantConfig(
                weight=QuantFormat.DeepSeekFp8,
                activation=QuantFormat.DeepSeekFp8,
            ),
            BatchInvariantFp8BlockConfig(),
        )
    if mode == "mxfp8":
        return (
            QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8),
            BatchInvariantFp8BlockConfig(),
        )
    if mode in ("nvfp4_static", "nvfp4_per_token"):
        inter = "static" if mode == "nvfp4_static" else "per_token"
        return (
            QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            BatchInvariantFp4Config(intermediate=inter),
        )
    if mode == "mxfp4_mxfp8":
        return (
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
            BatchInvariantFp4Config(),
        )
    if mode == "mxfp4":
        return (
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP4),
            BatchInvariantFp4Config(),
        )
    raise ValueError(f"Unsupported FlashInfer BI MoE mode={mode!r}")


def flashinfer_bi_activation(config: MoeRunnerConfig) -> Any:
    """Map ``MoeRunnerConfig`` to FlashInfer's typed ``ActivationConfig``."""
    from flashinfer.fused_moe import (
        GELU,
        GeGLU,
        GeGLUTanh,
        ReLU2,
        SiLU,
        SiTU,
        SwiGLU,
        SwiGLUStep,
    )

    act = config.activation
    if config.is_gated:
        if act == "silu":
            if config.gemm1_alpha is not None:
                limit = (
                    config.gemm1_clamp_limit
                    if config.gemm1_clamp_limit is not None
                    else config.swiglu_limit
                )
                if limit is None:
                    raise ValueError(
                        "SwiGLU with gemm1_alpha requires gemm1_clamp_limit or swiglu_limit"
                    )
                beta = 1.0 if config.gemm1_beta is None else float(config.gemm1_beta)
                return SwiGLU(
                    alpha=float(config.gemm1_alpha),
                    beta=beta,
                    limit=float(limit),
                )
            if config.gemm1_beta is not None:
                raise ValueError("gemm1_beta requires gemm1_alpha")
            if config.gemm1_clamp_limit is not None and config.swiglu_limit is not None:
                raise ValueError(
                    "gemm1_clamp_limit and swiglu_limit cannot both be set"
                )
            if config.gemm1_clamp_limit is not None:
                return SwiGLUStep(limit=float(config.gemm1_clamp_limit))
            if config.swiglu_limit is not None:
                return SwiGLU(limit=float(config.swiglu_limit))
            return SwiGLU()
        if act == "situ":
            if config.gemm1_alpha is None:
                raise ValueError("situ activation requires gemm1_alpha (situ_beta)")
            lin = config.gemm1_clamp_limit
            linear_scale = None if lin is None or float(lin) <= 0.0 else float(lin)
            clamp = None if config.swiglu_limit is None else float(config.swiglu_limit)
            return SiTU(
                gate_scale=float(config.gemm1_alpha),
                linear_scale=linear_scale,
                clamp_limit=clamp,
            )
        if act == "gelu":
            return GeGLU()
        if act == "gelu_tanh":
            return GeGLUTanh()
    else:
        if act == "relu2":
            return ReLU2()
        if act == "silu":
            return SiLU()
        if act == "gelu":
            return GELU()
    raise ValueError(
        f"Unsupported activation={act!r} (is_gated={config.is_gated}) "
        "for flashinfer_batch_invariant MoE"
    )


def _check_static_shape_078(
    mode: str,
    arch: int,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    inter_size: int,
    gated: bool,
) -> None:
    from flashinfer.fused_moe.batch_invariant.api import MAX_E
    from flashinfer.fused_moe.batch_invariant.spec import MAX_TOP_K

    if not 1 <= num_experts <= MAX_E:
        raise ValueError(f"num_experts={num_experts} is outside 1..{MAX_E}")
    if not 1 <= top_k <= min(num_experts, MAX_TOP_K):
        raise ValueError(f"top_k={top_k} is outside 1..min({num_experts}, {MAX_TOP_K})")
    if hidden_size <= 0 or inter_size <= 0:
        raise ValueError(
            f"hidden_size={hidden_size} and intermediate_size={inter_size} must be positive"
        )
    if mode == "bf16":
        if hidden_size % 8 != 0 or inter_size % 8 != 0:
            raise ValueError(
                f"hidden_size={hidden_size} and intermediate_size_per_partition="
                f"{inter_size} must be multiples of 8"
            )
        return
    if mode == "fp8_per_tensor":
        from flashinfer.fused_moe.batch_invariant.api_fp8 import check_shape_e4m3

        check_shape_e4m3(hidden_size, inter_size, num_experts)
        return
    if mode == "deepseek_fp8":
        from flashinfer.fused_moe.batch_invariant.api_fp8bs import check_shape_fp8bs

        check_shape_fp8bs(hidden_size, inter_size, num_experts, top_k, block=128)
        return
    if mode == "mxfp8":
        from flashinfer.fused_moe.batch_invariant.api_mxfp8 import check_shape_mxfp8

        check_shape_mxfp8(hidden_size, inter_size, num_experts, top_k, gated=gated)
        if arch != 107 and (hidden_size % 128 != 0 or inter_size % 128 != 0):
            raise ValueError(
                "MXFP8 batch-invariant MoE on SM100/SM103 requires hidden_size and "
                f"intermediate_size multiples of 128, got ({hidden_size}, {inter_size})"
            )
        return
    from flashinfer.fused_moe.batch_invariant.api_fp4 import (
        MXFP4,
        MXFP4W8A,
        NVFP4,
        check_shape_fp4,
    )

    if mode in ("nvfp4_static", "nvfp4_per_token"):
        check_shape_fp4(NVFP4, hidden_size, inter_size, num_experts, top_k, gated=gated)
    elif mode == "mxfp4":
        check_shape_fp4(MXFP4, hidden_size, inter_size, num_experts, top_k, gated=gated)
    else:
        assert mode == "mxfp4_mxfp8", mode
        in_fmt = "mxfp8_k64" if arch == 107 else "mxfp4w8a"
        check_shape_fp4(
            MXFP4W8A,
            hidden_size,
            inter_size,
            num_experts,
            top_k,
            gated=gated,
            in_fmt=in_fmt,
        )


def flashinfer_bi_layer_unsupported_reason(
    *,
    moe_runner_config: MoeRunnerConfig,
    mode: str = "bf16",
    with_bias: bool = False,
    device: Optional[torch.device] = None,
    weight_block_size: Optional[list[int]] = None,
) -> Optional[str]:
    """Return why a ``FusedMoE`` layer cannot run ``flashinfer_batch_invariant``
    under ``mode``, or ``None`` when supported."""
    if mode == "bf16":
        if not has_flashinfer_bi_moe_bf16():
            return "FlashInfer batch-invariant BF16 MoE symbols are unavailable"
    elif not has_flashinfer_bi_moe_quant():
        return "FlashInfer quantized batch-invariant MoE (>= 0.7.8) is unavailable"
    if mode not in SUPPORTED_BI_MOE_MODES:
        return f"unsupported quantization mode={mode!r}"

    if device is not None and device.type not in ("cuda", "cpu", "meta"):
        return f"requires a CUDA device, got {device}"
    if not torch.cuda.is_available():
        return "CUDA is not available"
    dev_idx = (
        device.index
        if (device is not None and device.type == "cuda" and device.index is not None)
        else torch.cuda.current_device()
    )
    if not flashinfer_bi_supported(dev_idx, "moe_bf16"):
        return "device compute capability is not supported by FlashInfer BI MoE"

    if moe_runner_config.params_dtype != torch.bfloat16:
        return f"requires bfloat16 activations, got {moe_runner_config.params_dtype}"
    if mode == "deepseek_fp8" and weight_block_size not in (None, [128, 128]):
        return (
            "DeepSeekFp8 batch-invariant MoE requires weight_block_size=[128, 128], "
            f"got {weight_block_size}"
        )
    if with_bias:
        return "expert biases are not supported"
    if not get_moe_a2a_backend().is_none():
        return f"requires --moe-a2a-backend none, got {get_moe_a2a_backend().value}"
    if moe_runner_config.layer is not None and moe_runner_config.moe_ep_size > 1:
        return f"expert parallelism (ep_size={moe_runner_config.moe_ep_size}) is not supported"
    if (moe_runner_config.num_fused_shared_experts or 0) > 0:
        return "fused shared experts are not supported"
    if moe_runner_config.no_combine:
        return "no_combine is not supported"

    top_k = moe_runner_config.top_k or 0
    if moe_runner_config.apply_router_weight_on_input and top_k != 1:
        return f"apply_router_weight_on_input requires top_k=1, got {top_k}"

    for limit_name, limit_val in (
        ("gemm1_clamp_limit", moe_runner_config.gemm1_clamp_limit),
        ("swiglu_limit", moe_runner_config.swiglu_limit),
    ):
        if limit_val is not None and moe_runner_config.activation != "situ":
            fval = float(limit_val)
            if not (math.isfinite(fval) and fval > 0.0):
                return f"{limit_name}={limit_val} must be finite and positive"

    try:
        _ = flashinfer_bi_activation(moe_runner_config)
        major, minor = torch.cuda.get_device_capability(dev_idx)
        _check_static_shape_078(
            mode,
            major * 10 + minor,
            moe_runner_config.num_experts or 0,
            top_k,
            moe_runner_config.hidden_size or 0,
            moe_runner_config.intermediate_size_per_partition or 0,
            moe_runner_config.is_gated,
        )
    except Exception as exc:
        return str(exc)
    return None


def flashinfer_bi_bf16_layer_unsupported_reason(
    *,
    moe_runner_config: MoeRunnerConfig,
    with_bias: bool,
    device: Optional[torch.device] = None,
) -> Optional[str]:
    return flashinfer_bi_layer_unsupported_reason(
        moe_runner_config=moe_runner_config,
        mode="bf16",
        with_bias=with_bias,
        device=device,
    )


def _initial_tune_max_tokens() -> int:
    ctx = get_context()
    if (
        ctx.is_config_namespace_published("schedule")
        and ctx.is_config_namespace_published("spec")
        and ctx.is_config_namespace_published("exec")
    ):
        num_dp_ranks = max(1, get_parallel().num_dp_ranks)
        return max(
            _DEFAULT_TUNE_MAX_TOKENS, cutedsl_moe_max_num_tokens() * num_dp_ranks
        )
    return _DEFAULT_TUNE_MAX_TOKENS


def _upsert_nonpersistent_buffer(
    layer: torch.nn.Module, name: str, value: torch.Tensor
) -> torch.Tensor:
    existing = layer._buffers.get(name)
    if (
        isinstance(existing, torch.Tensor)
        and existing.shape == value.shape
        and existing.dtype == value.dtype
        and existing.device == value.device
    ):
        if existing.data_ptr() != value.data_ptr():
            existing.copy_(value)
        return existing
    buf = value.clone(memory_format=torch.contiguous_format)
    layer.register_buffer(name, buf, persistent=False)
    return buf


class FlashInferBiLayerState:
    """Manages in-place W13 interleaving, symmetric restoration, and fixed-address
    derived buffers on a quantized or BF16 ``FusedMoE`` layer (FlashInfer ``>= 0.7.8``)."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self._interleaved = False
        self._pending_post_load = False
        self._lock = threading.Lock()

    def prepare_after_loading(
        self,
        layer: torch.nn.Module,
        runner_config: MoeRunnerConfig,
        *,
        gate_up_interleaved: bool = False,
    ) -> None:
        from flashinfer.batch_invariant.quantization.layout import swizzle_sf
        from flashinfer.fused_moe import (
            BatchInvariantFp4Config,
            ReLU2,
            SwiGLU,
        )
        from flashinfer.fused_moe.batch_invariant.api import interleave_fc1

        fi_quant, _ = _fi_quant_and_backend(self.mode)
        gated = runner_config.is_gated
        act_stub = SwiGLU() if gated else ReLU2()

        with self._lock:
            self._pending_post_load = False
            if self.mode == "bf16":
                if gated and not self._interleaved:
                    interleave_w13_gate_up_inplace(layer.w13_weight.data)
                    self._interleaved = True
                return

            if self.mode == "fp8_per_tensor":
                num_experts = layer.w13_weight.shape[0]
                w13_s = layer.w13_weight_scale.data.to(torch.float32).reshape(-1)
                if w13_s.numel() == 1:
                    w13_s = w13_s.expand(num_experts)
                w2_s = layer.w2_weight_scale.data.to(torch.float32).reshape(-1)
                if w2_s.numel() == 1:
                    w2_s = w2_s.expand(num_experts)
                sx = layer.w13_input_scale.data.max().to(torch.float32).reshape(1)
                si = layer.w2_input_scale.data.max().to(torch.float32).reshape(1)
                if not self._interleaved and gated:
                    interleave_w13_gate_up_inplace(layer.w13_weight.data)
                    self._interleaved = True
                _upsert_nonpersistent_buffer(layer, "_fi_bi_s_w1", w13_s.contiguous())
                _upsert_nonpersistent_buffer(layer, "_fi_bi_s_w2", w2_s.contiguous())
                _upsert_nonpersistent_buffer(layer, "_fi_bi_s_x", sx.contiguous())
                _upsert_nonpersistent_buffer(layer, "_fi_bi_s_inter", si.contiguous())
                _upsert_nonpersistent_buffer(
                    layer, "_fi_bi_m_x", torch.reciprocal(sx).contiguous()
                )
                _upsert_nonpersistent_buffer(
                    layer, "_fi_bi_m_inter", torch.reciprocal(si).contiguous()
                )
                return

            if self.mode == "deepseek_fp8":
                if not self._interleaved and gated:
                    interleave_w13_gate_up_inplace(layer.w13_weight.data)
                    self._interleaved = True
                s1 = (
                    _swap_halves(layer.w13_weight_scale_inv.data.to(torch.float32))
                    if gated
                    else layer.w13_weight_scale_inv.data.to(torch.float32).contiguous()
                )
                s2 = layer.w2_weight_scale_inv.data.to(torch.float32).contiguous()
                _upsert_nonpersistent_buffer(layer, "_fi_bi_w13_sf", s1)
                _upsert_nonpersistent_buffer(layer, "_fi_bi_w2_sf", s2)
                return

            if self.mode == "mxfp8":
                num_experts, n1, h = layer.w13_weight.shape
                inter = layer.w2_weight.shape[2]
                if not self._interleaved and gated:
                    interleave_w13_gate_up_inplace(layer.w13_weight.data)
                    self._interleaved = True
                s1_lin = (
                    interleave_fc1(
                        _swap_halves(layer.w13_weight_scale_inv.data.view(torch.uint8))
                    )
                    if gated
                    else layer.w13_weight_scale_inv.data.view(torch.uint8).contiguous()
                )
                s2_lin = layer.w2_weight_scale_inv.data.view(torch.uint8).contiguous()
                w1_sf = torch.stack(
                    [
                        swizzle_sf(s1_lin[e], n1, h, 32, "128x4")
                        for e in range(num_experts)
                    ]
                ).contiguous()
                w2_sf = torch.stack(
                    [
                        swizzle_sf(s2_lin[e], h, inter, 32, "128x4")
                        for e in range(num_experts)
                    ]
                ).contiguous()
                _upsert_nonpersistent_buffer(layer, "_fi_bi_w13_sf", w1_sf)
                _upsert_nonpersistent_buffer(layer, "_fi_bi_w2_sf", w2_sf)
                return

            if self.mode in ("nvfp4_static", "nvfp4_per_token"):
                num_experts, n1, h_packed = layer.w13_weight.shape
                h = h_packed * 2
                inter = layer.w2_weight.shape[2] * 2
                s2_param = layer.w13_weight_scale_2.data.to(torch.float32)
                ratios: Optional[torch.Tensor] = None
                if s2_param.dim() == 2 and s2_param.shape[1] >= 2:
                    g1_gate, g1_up = s2_param[:, 0], s2_param[:, 1]
                    shared = torch.maximum(g1_gate, g1_up)
                    if not torch.equal(g1_gate, g1_up):
                        ratios = torch.stack([g1_gate, g1_up], dim=1) / shared[:, None]
                    g1_vec = shared.contiguous()
                else:
                    g1_vec = s2_param.reshape(-1).expand(num_experts).contiguous()
                g2_vec = (
                    layer.w2_weight_scale_2.data.to(torch.float32)
                    .reshape(-1)
                    .expand(num_experts)
                    .contiguous()
                )
                inter_mode = "static" if self.mode == "nvfp4_static" else "per_token"
                inter_scales: Optional[torch.Tensor] = None
                if inter_mode == "static":
                    w2_in = layer.w2_input_scale.data.to(torch.float32).reshape(-1)
                    if w2_in.numel() == num_experts:
                        a2_s = w2_in.contiguous()
                    elif w2_in.numel() == 1:
                        a2_s = w2_in.expand(num_experts).contiguous()
                    else:
                        start = layer.moe_ep_rank * num_experts
                        a2_s = w2_in[start : start + num_experts].contiguous()
                    inter_scales = torch.reciprocal(a2_s).contiguous()
                    _upsert_nonpersistent_buffer(layer, "_fi_bi_a2_scale", a2_s)
                    _upsert_nonpersistent_buffer(
                        layer, "_fi_bi_a2_gscale", inter_scales
                    )
                s1_src = layer.w13_weight_scale.data
                if ratios is not None:
                    s1_src = (
                        s1_src.unflatten(1, (2, -1))
                        .float()
                        .mul_(ratios[:, :, None, None])
                        .to(s1_src.dtype)
                        .flatten(1, 2)
                    )
                s1_src = _swap_halves(s1_src) if gated else s1_src.contiguous()
                if not self._interleaved:
                    w13_u8 = layer.w13_weight.data.view(torch.uint8)
                    if gated:
                        w13_u8.copy_(_swap_halves(w13_u8))
                    view = BatchInvariantFp4Config.prepare_quantized_weights(
                        w13_u8,
                        s1_src,
                        layer.w2_weight.data.view(torch.uint8),
                        layer.w2_weight_scale.data.contiguous(),
                        quant=fi_quant,
                        w1_global_scale=g1_vec,
                        w2_global_scale=g2_vec,
                        intermediate=inter_mode,
                        intermediate_scales=inter_scales,
                        activation=act_stub,
                        inplace=True,
                    )
                    self._interleaved = gated
                    w1_sf = view["gemm1_weights_scale"]
                    w2_sf = view["gemm2_weights_scale"]
                else:
                    s1_lin = interleave_fc1(s1_src.view(torch.uint8))
                    s2_lin = layer.w2_weight_scale.data.view(torch.uint8).contiguous()
                    w1_sf = torch.stack(
                        [
                            swizzle_sf(s1_lin[e], n1, h, 16, "128x4")
                            for e in range(num_experts)
                        ]
                    ).contiguous()
                    w2_sf = torch.stack(
                        [
                            swizzle_sf(s2_lin[e], h, inter, 16, "128x4")
                            for e in range(num_experts)
                        ]
                    ).contiguous()
                _upsert_nonpersistent_buffer(layer, "_fi_bi_w13_sf", w1_sf)
                _upsert_nonpersistent_buffer(layer, "_fi_bi_w2_sf", w2_sf)
                _upsert_nonpersistent_buffer(layer, "_fi_bi_g1", g1_vec)
                _upsert_nonpersistent_buffer(layer, "_fi_bi_g2", g2_vec)
                return

            assert self.mode in ("mxfp4_mxfp8", "mxfp4"), self.mode
            num_experts, n1, h_packed = layer.w13_weight.shape
            h = h_packed * 2
            inter = layer.w2_weight.shape[2] * 2
            s1_u8 = layer.w13_weight_scale.data.view(torch.uint8)
            if gated and gate_up_interleaved:
                s1_src = torch.cat([s1_u8[:, 1::2], s1_u8[:, 0::2]], dim=1).contiguous()
            elif gated:
                s1_src = _swap_halves(s1_u8)
            else:
                s1_src = s1_u8.contiguous()
            if not self._interleaved:
                w13_u8 = layer.w13_weight.data.view(torch.uint8)
                if gated and gate_up_interleaved:
                    w13_u8.copy_(torch.cat([w13_u8[:, 1::2], w13_u8[:, 0::2]], dim=1))
                elif gated:
                    w13_u8.copy_(_swap_halves(w13_u8))
                view = BatchInvariantFp4Config.prepare_quantized_weights(
                    w13_u8,
                    s1_src,
                    layer.w2_weight.data.view(torch.uint8),
                    layer.w2_weight_scale.data.view(torch.uint8).contiguous(),
                    quant=fi_quant,
                    activation=act_stub,
                    inplace=True,
                )
                self._interleaved = gated
                w1_sf = view["gemm1_weights_scale"]
                w2_sf = view["gemm2_weights_scale"]
            else:
                s1_lin = interleave_fc1(s1_src)
                s2_lin = layer.w2_weight_scale.data.view(torch.uint8).contiguous()
                w1_sf = torch.stack(
                    [
                        swizzle_sf(s1_lin[e], n1, h, 32, "128x4")
                        for e in range(num_experts)
                    ]
                ).contiguous()
                w2_sf = torch.stack(
                    [
                        swizzle_sf(s2_lin[e], h, inter, 32, "128x4")
                        for e in range(num_experts)
                    ]
                ).contiguous()
            _upsert_nonpersistent_buffer(layer, "_fi_bi_w13_sf", w1_sf)
            _upsert_nonpersistent_buffer(layer, "_fi_bi_w2_sf", w2_sf)

    def restore_before_loading(
        self,
        layer: torch.nn.Module,
        runner_config: MoeRunnerConfig,
        *,
        gate_up_interleaved: bool = False,
    ) -> None:
        gated = runner_config.is_gated
        with self._lock:
            self._pending_post_load = True
            if not self._interleaved:
                return
            if gated:
                restore_w13_gate_up_inplace(layer.w13_weight.data)
                if gate_up_interleaved and self.mode in ("mxfp4_mxfp8", "mxfp4"):
                    w13_u8 = layer.w13_weight.data.view(torch.uint8)
                    half = w13_u8.shape[1] // 2
                    interleaved_pairs = (
                        torch.stack([w13_u8[:, :half], w13_u8[:, half:]], dim=2)
                        .flatten(1, 2)
                        .contiguous()
                    )
                    w13_u8.copy_(interleaved_pairs)
            self._interleaved = False

    def maybe_restore_for_param_load(
        self,
        layer: torch.nn.Module,
        param: torch.nn.Parameter,
        runner_config: MoeRunnerConfig,
        *,
        gate_up_interleaved: bool = False,
    ) -> None:
        if param is layer.w13_weight:
            self.restore_before_loading(
                layer, runner_config, gate_up_interleaved=gate_up_interleaved
            )
        elif "_parameters" in layer.__dict__ and any(
            param is p for p in layer._parameters.values()
        ):
            with self._lock:
                self._pending_post_load = True

    def build_quant_info(
        self, layer: torch.nn.Module
    ) -> FlashInferBatchInvariantMoeQuantInfo:
        if self._pending_post_load:
            raise RuntimeError(
                "FlashInfer batch-invariant MoE weights were modified without "
                "calling process_weights_after_loading()"
            )
        bufs = layer._buffers
        return FlashInferBatchInvariantMoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            mode=self.mode,
            w13_scale=bufs.get("_fi_bi_w13_sf", bufs.get("_fi_bi_s_w1")),
            w2_scale=bufs.get("_fi_bi_w2_sf", bufs.get("_fi_bi_s_w2")),
            s_x=bufs.get("_fi_bi_s_x"),
            s_inter=bufs.get("_fi_bi_s_inter"),
            m_x=bufs.get("_fi_bi_m_x"),
            m_inter=bufs.get("_fi_bi_m_inter"),
            g1_alpha=bufs.get("_fi_bi_g1"),
            g2_alpha=bufs.get("_fi_bi_g2"),
            a2_scale=bufs.get("_fi_bi_a2_scale"),
            a2_gscale=bufs.get("_fi_bi_a2_gscale"),
        )


class FlashInferBatchInvariantRunnerCore(DispatchMoeRunnerCore):
    """MoE runner core backed by FlashInfer's unified ``MoELayer`` BI backends."""

    def __init__(self, config: MoeRunnerConfig):
        super().__init__(config)
        self._fi_activation = flashinfer_bi_activation(config)
        self._tune_max_tokens = _initial_tune_max_tokens()
        self._layers: dict[tuple[torch.device, str], tuple[Any, Any]] = {}
        self._weights_key: Optional[tuple[Any, ...]] = None
        self._weights: Any = None

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT

    def _get_layer(
        self, device: torch.device, mode: str, num_tokens: int
    ) -> tuple[Any, Any]:
        cache_key = (device, mode)
        if num_tokens > self._tune_max_tokens:
            self._tune_max_tokens = max(num_tokens, 2 * self._tune_max_tokens)
            self._layers.clear()
        cached = self._layers.get(cache_key)
        if cached is None:
            from flashinfer.fused_moe import (
                BackendOptions,
                ExecutionConfig,
                ExpertConfig,
                MoEConfig,
                MoEFinalizeConfig,
                MoELayer,
                RoutingConfig,
            )

            fi_quant, fi_backend_cfg = _fi_quant_and_backend(mode)
            layer = MoELayer(
                MoEConfig(
                    routing=RoutingConfig(
                        num_experts=int(self.config.num_experts or 0),
                        top_k=int(self.config.top_k or 0),
                    ),
                    quant=fi_quant,
                    experts=ExpertConfig(
                        intermediate_size=int(
                            self.config.intermediate_size_per_partition or 0
                        )
                    ),
                    activation=self._fi_activation,
                    backend=BackendOptions((fi_backend_cfg,)),
                    execution=ExecutionConfig(
                        tune_max_num_tokens=self._tune_max_tokens
                    ),
                    finalize=MoEFinalizeConfig(do_finalize=True),
                ),
                device=device,
            )
            cached = (layer, fi_quant)
            self._layers[cache_key] = cached
        return cached

    def _weight_pack(self, quant_info: FlashInferBatchInvariantMoeQuantInfo) -> Any:
        from flashinfer.fused_moe import MoEWeightPack
        from flashinfer.fused_moe.batch_invariant.spec import activation_of

        mode = quant_info.mode
        w1 = quant_info.w13_weight
        w2 = quant_info.w2_weight
        s1 = quant_info.w13_scale
        s2 = quant_info.w2_scale
        ptrs: tuple[Any, ...] = (
            mode,
            w1.data_ptr(),
            w2.data_ptr(),
            None if s1 is None else s1.data_ptr(),
            None if s2 is None else s2.data_ptr(),
            None if quant_info.s_x is None else quant_info.s_x.data_ptr(),
            None if quant_info.s_inter is None else quant_info.s_inter.data_ptr(),
            None if quant_info.m_x is None else quant_info.m_x.data_ptr(),
            None if quant_info.m_inter is None else quant_info.m_inter.data_ptr(),
            None if quant_info.g1_alpha is None else quant_info.g1_alpha.data_ptr(),
            None if quant_info.g2_alpha is None else quant_info.g2_alpha.data_ptr(),
            None if quant_info.a2_scale is None else quant_info.a2_scale.data_ptr(),
            None if quant_info.a2_gscale is None else quant_info.a2_gscale.data_ptr(),
        )
        if ptrs == self._weights_key:
            return self._weights

        chain = activation_of(self._fi_activation)
        pack = MoEWeightPack({})
        if mode == "bf16":
            from flashinfer.fused_moe.batch_invariant.api import MoEWeights

            view = MoEWeights(
                w1i=w1,
                w2=w2,
                gated=chain.gated,
                act=chain.act,
                params=chain.params,
            ).view()
            pack.prepare_for("batch_invariant_bf16", view)
        elif mode == "fp8_per_tensor":
            from flashinfer.fused_moe.batch_invariant.api_fp8 import MoEWeightsE4M3

            assert (
                s1 is not None
                and s2 is not None
                and quant_info.s_x is not None
                and quant_info.s_inter is not None
                and quant_info.m_x is not None
                and quant_info.m_inter is not None
            )
            view = MoEWeightsE4M3(
                w1q=w1,
                w2q=w2,
                s_w1=s1,
                s_w2=s2,
                s_x=quant_info.s_x,
                s_inter=quant_info.s_inter,
                m_inter=quant_info.m_inter,
                m_x=quant_info.m_x,
                gated=chain.gated,
                act=chain.act,
                params=chain.params,
            ).view()
            pack.prepare_for("batch_invariant_fp8_per_tensor", view)
        elif mode == "deepseek_fp8":
            from flashinfer.fused_moe.batch_invariant.api_fp8bs import MoEWeightsE4M3BS

            assert s1 is not None and s2 is not None
            view = MoEWeightsE4M3BS(
                w1=w1,
                w1_sf=s1,
                w2=w2,
                w2_sf=s2,
                gated=chain.gated,
                act=chain.act,
                params=chain.params,
                block=128,
            ).view()
            pack.prepare_for("batch_invariant_fp8_block", view)
        elif mode == "mxfp8":
            from flashinfer.fused_moe.batch_invariant.api_mxfp8 import MoEWeightsMXFP8

            assert s1 is not None and s2 is not None
            view = MoEWeightsMXFP8(
                w1=w1,
                w1_sf=s1,
                w2=w2,
                w2_sf=s2,
                gated=chain.gated,
                act=chain.act,
                params=chain.params,
            ).view()
            pack.prepare_for("batch_invariant_fp8_block", view)
        else:
            from flashinfer.fused_moe.batch_invariant.api_fp4 import (
                MXFP4,
                MXFP4W8A,
                NVFP4,
                MoEWeightsFp4,
            )

            assert s1 is not None and s2 is not None
            hidden_size = int(self.config.hidden_size or 0)
            inter_size = int(self.config.intermediate_size_per_partition or 0)
            if mode in ("mxfp4", "mxfp4_mxfp8"):
                pair = MXFP4W8A if mode == "mxfp4_mxfp8" else MXFP4
                view = MoEWeightsFp4(
                    pair=pair,
                    w1=w1.view(torch.uint8),
                    w1_sf=s1.view(torch.uint8),
                    w2=w2.view(torch.uint8),
                    w2_sf=s2.view(torch.uint8),
                    hidden_size=hidden_size,
                    intermediate_size=inter_size,
                    gated=chain.gated,
                    act=chain.act,
                    params=chain.params,
                ).view()
            else:
                assert mode in ("nvfp4_static", "nvfp4_per_token"), mode
                assert (
                    quant_info.g1_alpha is not None and quant_info.g2_alpha is not None
                )
                inter = "static" if mode == "nvfp4_static" else "per_token"
                view = MoEWeightsFp4(
                    pair=NVFP4,
                    w1=w1.view(torch.uint8),
                    w1_sf=s1.view(torch.uint8),
                    w2=w2.view(torch.uint8),
                    w2_sf=s2.view(torch.uint8),
                    hidden_size=hidden_size,
                    intermediate_size=inter_size,
                    gated=chain.gated,
                    act=chain.act,
                    params=chain.params,
                    w1_alpha=quant_info.g1_alpha,
                    w2_alpha=quant_info.g2_alpha,
                    intermediate=inter,
                    gs2=quant_info.a2_gscale if inter == "static" else None,
                    inv2=quant_info.a2_scale if inter == "static" else None,
                ).view()
            pack.prepare_for("batch_invariant_fp4", view)
        self._weights_key, self._weights = ptrs, pack
        return pack

    def _pack_activations(
        self,
        hidden_states: torch.Tensor,
        quant_info: FlashInferBatchInvariantMoeQuantInfo,
        fi_quant: Any,
    ) -> tuple[torch.Tensor, Any]:
        mode = quant_info.mode
        x = hidden_states.contiguous()
        if mode == "fp8_per_tensor":
            from flashinfer.fused_moe import BatchInvariantFp8PerTensorConfig

            assert quant_info.m_x is not None
            return BatchInvariantFp8PerTensorConfig.prepare_activations(
                x, hidden_states_scale_global=quant_info.m_x
            )
        if mode == "mxfp8":
            from flashinfer.fused_moe import BatchInvariantFp8BlockConfig

            return BatchInvariantFp8BlockConfig.prepare_activations(x, quant=fi_quant)
        if mode == "mxfp4_mxfp8":
            from flashinfer.fused_moe import BatchInvariantFp4Config

            return BatchInvariantFp4Config.prepare_activations(x, quant=fi_quant)
        return x, None

    @torch.compiler.disable
    def run_from_dispatch(
        self,
        dispatch_output: DispatchOutput,
        quant_info: MoeQuantInfo,
        runner_config: MoeRunnerConfig,
        hooks: Any = None,
    ) -> CombineInput:
        from flashinfer.fused_moe import MoEActivationPack, RoutingInputMode

        assert hooks is None, (
            "FlashInferBatchInvariantRunnerCore does not support MoE LoRA hooks"
        )
        assert isinstance(dispatch_output, StandardDispatchOutput)
        assert isinstance(quant_info, FlashInferBatchInvariantMoeQuantInfo)

        hidden_states = dispatch_output.hidden_states
        num_tokens = hidden_states.shape[0]
        if num_tokens == 0:
            return StandardCombineInput(hidden_states=torch.empty_like(hidden_states))

        topk_output = dispatch_output.topk_output
        if TopKOutputChecker.format_is_bypassed(topk_output):
            topk_output = topk_output.to_standard()
        topk_weights, topk_ids = topk_output.topk_weights, topk_output.topk_ids

        topk_weights_f32 = topk_weights.to(torch.float32)
        if runner_config.apply_router_weight_on_input:
            assert topk_weights_f32.dim() == 2 and topk_weights_f32.shape[-1] == 1, (
                "apply_router_weight_on_input requires top_k=1"
            )
            hidden_states = hidden_states * topk_weights_f32.to(hidden_states.dtype)
            token_final_scales = torch.ones_like(topk_weights_f32)
        else:
            token_final_scales = topk_weights_f32.contiguous()

        layer, fi_quant = self._get_layer(
            hidden_states.device, quant_info.mode, num_tokens
        )
        act_q, act_scale = self._pack_activations(hidden_states, quant_info, fi_quant)
        result = layer(
            MoEActivationPack(
                act_q,
                act_scale,
                topk_ids=topk_ids.to(torch.int32).contiguous(),
                topk_weights=token_final_scales,
                routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
            ),
            self._weight_pack(quant_info),
        )
        return StandardCombineInput(hidden_states=result)
