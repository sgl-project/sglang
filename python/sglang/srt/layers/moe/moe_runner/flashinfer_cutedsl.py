from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    register_fused_func,
)
from sglang.srt.model_executor.cuda_graph_config import cuda_graph_fully_disabled
from sglang.srt.runtime_context import (
    cutedsl_moe_max_num_tokens,
    get_parallel,
)
from sglang.srt.utils.log_utils import log_info_on_rank0, print_warning_once

if TYPE_CHECKING:
    from sglang.srt.batch_overlap.single_batch_overlap import DownGemmOverlapArgs
    from sglang.srt.layers.moe.token_dispatcher import (
        DeepEPLLCombineInput,
        DeepEPLLDispatchOutput,
        StandardCombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
        FlashinferCombineInput,
        FlashinferDispatchOutput,
    )

logger = logging.getLogger(__name__)

_FP4_SF_VEC_SIZE = 16
_cutedsl_logged_scalarize: set = set()
_firefly_active_logged: bool = False
_firefly_fallback_logged: set = set()

_DEFAULT_FIREFLY_PATH = "/aria-firefly"


# ---------------------------------------------------------------------------
# Weight / scale preparation utilities (called from modelopt_quant.py during
# process_weights_after_loading and lazy wrapper init)
# ---------------------------------------------------------------------------


def interleave_w13_halves(
    tensor: torch.Tensor, group_size: int = 64, dim: int = 1
) -> torch.Tensor:
    """Interleave the two logical W13 halves for CuteDSL's SwiGLU GEMM1 layout.

    The caller is responsible for loading W13 in the expected two-half order.
    This helper only rewrites the first and second halves into alternating
    `group_size` chunks along `dim`.
    """
    if tensor.shape[dim] % 2 != 0:
        raise ValueError(
            "Expected even size on interleave dimension for W13 half split."
        )
    split = tensor.shape[dim] // 2
    if split % group_size != 0:
        raise ValueError(
            f"Expected split dim divisible by group_size={group_size}, got {split}."
        )
    first_half = tensor.narrow(dim, 0, split)
    second_half = tensor.narrow(dim, split, split)
    first_half_groups = first_half.split(group_size, dim=dim)
    second_half_groups = second_half.split(group_size, dim=dim)
    interleaved = [
        item for pair in zip(first_half_groups, second_half_groups) for item in pair
    ]
    return torch.cat(interleaved, dim=dim)


def cutedsl_quant_scale_to_scalar(
    quant_scale: torch.Tensor,
    *,
    name: str,
) -> torch.Tensor:
    """Reduce per-expert quant-domain scale vector to a single scalar.

    The quant domain is the reciprocal of the raw checkpoint scale:
        quant_scale = 1 / raw_scale

    Returns min(quant_scale) = 1/max(raw_scale), which is the TRTLLM CuteDSL
    convention for global scalar activation scales (see TRTLLM quantization.py
    lines 2137-2141: fc2_input_scale = tmp_fc2_input_scale.max().reciprocal()).

    If quant_scale is already scalar (numel==1), returns it unchanged.
    """
    quant_scale = quant_scale.to(torch.float32)
    if quant_scale.numel() == 0:
        print_warning_once(
            f"CuteDSL got empty {name}; using 1.0 fallback.",
        )
        return torch.ones(1, device=quant_scale.device, dtype=torch.float32)
    if quant_scale.numel() == 1:
        return quant_scale.reshape(1)
    if name not in _cutedsl_logged_scalarize:
        log_info_on_rank0(
            logger,
            f"CuteDSL: reducing per-expert {name} to scalar via "
            "min(quant_scale) = 1/max(raw_scale), matching TRTLLM convention.",
        )
        _cutedsl_logged_scalarize.add(name)
    return quant_scale.min().reshape(1)


def _to_fp32_tensor(x: torch.Tensor | float, ref: torch.Tensor) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x, device=ref.device)
    return x.to(device=ref.device, dtype=torch.float32)


def _align_scale_to_alpha(
    layer: torch.nn.Module,
    scale: torch.Tensor,
    alpha: torch.Tensor,
    scale_name: str,
) -> torch.Tensor:
    scale = scale.to(device=alpha.device, dtype=torch.float32)
    alpha = alpha.to(torch.float32)
    if scale.ndim == 0:
        return scale
    # Gated weight scales may be (num_experts, 2) with separate gate/up
    # columns. Collapse to 1D by taking the first column (gate == up for
    # well-formed checkpoints; mismatch is warned in process_weights_after_loading).
    if scale.ndim == 2 and scale.shape[1] <= 2:
        scale = scale[:, 0]
    if scale.numel() == alpha.numel():
        return scale
    if scale.numel() == 1:
        return scale.reshape(())

    # Some EP setups may carry global-per-expert scale vectors while alphas are
    # local-per-expert vectors. Slice to this rank's local expert range.
    num_local_experts = getattr(layer, "num_local_experts", None)
    num_experts = getattr(layer, "num_experts", None)
    moe_ep_rank = getattr(layer, "moe_ep_rank", 0)
    if (
        num_local_experts is not None
        and num_experts is not None
        and scale.numel() == num_experts
        and alpha.numel() == num_local_experts
    ):
        start = moe_ep_rank * num_local_experts
        end = start + num_local_experts
        return scale[start:end]

    raise ValueError(
        f"Unable to align {scale_name} shape={tuple(scale.shape)} "
        f"to alpha shape={tuple(alpha.shape)} for CuteDSL standard scale resolution."
    )


def resolve_cutedsl_standard_scales(
    layer: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve standard-path CuteDSL scales (baseline: scalar fc2/w13 input scales).

    Returns (w1_alpha, fc2_input_scale, w2_alpha, used_input_scale).
    used_input_scale is the scalarized w13 input scale for FP4 quantize and GEMM1.
    """

    def _resolve_w1_alpha_from_scalar_input_scale(
        used_input_scale: torch.Tensor,
    ) -> torch.Tensor:
        """Resolve GEMM1 alpha consistent with scalarized activation quant scale.

        CuteDSL pre-quantizes x with a single scalar (used_input_scale), but
        g1_alphas was derived with per-expert activation scales:
            g1_alphas[e] = (1/w13_isq[e]) * w13_ws2[e]
        Correct alpha for scalar quantization:
            w1_alpha[e] = w13_ws2[e] / used_input_scale
                        = g1_alphas[e] * w13_isq[e] / used_input_scale
        When w13_isq is already scalar, this is a no-op (ratio = 1).
        """
        eps = 1e-12
        scalar = torch.clamp(used_input_scale.to(torch.float32).reshape(()), min=eps)

        if hasattr(layer, "w13_weight_scale_2"):
            w13_weight_scale_2 = _align_scale_to_alpha(
                layer, layer.w13_weight_scale_2, layer.g1_alphas, "w13_weight_scale_2"
            )
            return w13_weight_scale_2.to(torch.float32) / scalar

        w13_isq = _align_scale_to_alpha(
            layer, layer.w13_input_scale_quant, layer.g1_alphas, "w13_input_scale_quant"
        )
        w13_isq = torch.clamp(_to_fp32_tensor(w13_isq, layer.g1_alphas), min=eps)
        return (layer.g1_alphas.to(torch.float32) * w13_isq / scalar).to(torch.float32)

    def _resolve_w2_alpha_from_scalar_fc2_input_scale(
        fc2_input_scale: torch.Tensor,
    ) -> torch.Tensor:
        """Resolve GEMM2 alpha consistent with scalarized FC2 input scale.

        CuteDSL standard path uses a scalar global scale for GEMM1 FP4 output
        quantization (`fc2_input_scale`). GEMM2 alpha must use the same scalar
        convention: alpha2 = w2_weight_scale_2 / fc2_input_scale.
        """
        eps = 1e-12
        fc2_input_scale = fc2_input_scale.to(torch.float32)
        fc2_scalar = torch.clamp(fc2_input_scale.reshape(-1)[:1], min=eps).reshape(())

        if hasattr(layer, "w2_weight_scale_2"):
            w2_weight_scale_2 = _align_scale_to_alpha(
                layer, layer.w2_weight_scale_2, layer.g2_alphas, "w2_weight_scale_2"
            )
            w2_weight_scale_2 = w2_weight_scale_2.to(torch.float32)
            return w2_weight_scale_2 / fc2_scalar

        w2_q_for_w2 = _align_scale_to_alpha(
            layer, layer.w2_input_scale_quant, layer.g2_alphas, "w2_input_scale_quant"
        )
        w2_q_for_w2 = torch.clamp(
            _to_fp32_tensor(w2_q_for_w2, layer.g2_alphas), min=eps
        )
        w2_weight_scale_2 = layer.g2_alphas.to(torch.float32) * w2_q_for_w2
        return w2_weight_scale_2 / fc2_scalar

    fc2_input_scale = cutedsl_quant_scale_to_scalar(
        layer.w2_input_scale_quant,
        name="w2_input_scale_quant",
    )
    w2_alpha = _resolve_w2_alpha_from_scalar_fc2_input_scale(fc2_input_scale)
    used_input_scale = cutedsl_quant_scale_to_scalar(
        layer.w13_input_scale_quant,
        name="w13_input_scale_quant",
    )
    w1_alpha = _resolve_w1_alpha_from_scalar_input_scale(used_input_scale)
    return w1_alpha, fc2_input_scale, w2_alpha, used_input_scale


def resolve_firefly_w2_gs(layer: torch.nn.Module) -> torch.Tensor:
    """Resolve Firefly GEMM2 per-expert global scales (`w2_weight_scale_2`).

    Unlike CuteDSL (which quantizes the SwiGLU intermediate with a static
    `fc2_input_scale` and passes `w2_alpha = w2_weight_scale_2 / fc2_input_scale`),
    Firefly's gate/up epilogue quantizes the SwiGLU intermediate dynamically with
    E4M3 block scales and unit global scale (1.0). Thus Firefly expects raw
    `w2_gs = w2_weight_scale_2` (NOT divided by `a2_scale`).
    """
    eps = 1e-12
    num_local = int(layer.num_local_experts)
    if hasattr(layer, "w2_weight_scale_2"):
        w2_gs = _align_scale_to_alpha(
            layer, layer.w2_weight_scale_2, layer.g2_alphas, "w2_weight_scale_2"
        )
        w2_gs = w2_gs.to(torch.float32)
    else:
        w2_q = _align_scale_to_alpha(
            layer, layer.w2_input_scale_quant, layer.g2_alphas, "w2_input_scale_quant"
        )
        w2_q = torch.clamp(_to_fp32_tensor(w2_q, layer.g2_alphas), min=eps)
        w2_gs = (layer.g2_alphas.to(torch.float32) * w2_q).to(torch.float32)

    if w2_gs.ndim == 0 or w2_gs.numel() == 1:
        w2_gs = w2_gs.reshape(1).expand(num_local).contiguous()
    else:
        w2_gs = w2_gs.reshape(num_local).contiguous()
    return w2_gs


def _cutedsl_wrapper_activation_type(activation: str, activation_type_cls: Any) -> Any:
    # FlashInfer selects SiTU as the gated Swiglu path plus situ_beta.
    if activation in ("silu", "situ"):
        return activation_type_cls.Swiglu
    if activation == "relu2":
        return activation_type_cls.Relu2
    raise ValueError(
        f"CuteDSL MoE wrapper supports 'silu'/'situ' (gated) or 'relu2' "
        f"(non-gated) activation, got {activation!r}."
    )


def _make_per_token_global_scale(input_tensor: torch.Tensor) -> torch.Tensor:
    from flashinfer.quantization.nvfp4_quantization_utils import (
        current_nvfp4_4over6_config,
        make_nvfp4_global_scale,
    )

    return make_nvfp4_global_scale(
        input_tensor,
        per_token_activation=True,
        nvfp4_4over6_config=current_nvfp4_4over6_config(),
    )


# ---------------------------------------------------------------------------
# Firefly SM107 NVFP4 MoE integration (guarded by SGLANG_PREFILL_FIREFLY_SM107=1)
# ---------------------------------------------------------------------------


def _firefly_env_enabled() -> bool:
    return os.environ.get("SGLANG_PREFILL_FIREFLY_SM107", "0") == "1"


def _firefly_localize_mode() -> str | bool:
    raw = os.environ.get("SGLANG_PREFILL_FIREFLY_LOCALIZE", "none").strip().lower()
    if raw in ("", "0", "false", "none", "off", "ord", "ordinary"):
        return False
    if raw in ("1", "true", "split"):
        return "split"
    if raw == "copy":
        return "copy"
    print_warning_once(
        f"Unknown SGLANG_PREFILL_FIREFLY_LOCALIZE={raw!r}; defaulting to False (ordinary)."
    )
    return False


def _firefly_fused_finalize() -> bool:
    # Default ON for Firefly SM107 Prefill (1,092.2 us vs 2,014 us unfused CuteDSL
    # at M=16384 on VR200). Set SGLANG_PREFILL_FIREFLY_FUSED_FINALIZE=0 for
    # deterministic unfused ReduceRoutes (~1,179 us).
    return os.environ.get("SGLANG_PREFILL_FIREFLY_FUSED_FINALIZE", "1") == "1"


_BUNDLED_FIREFLY_PATH = os.path.join(os.path.dirname(__file__), "_firefly_vendor")


def _import_firefly() -> tuple[Any, Any]:
    """Import (firefly.moe, firefly.weights).

    Search order:
      1. Explicit ``SGLANG_FIREFLY_PATH`` env var (if set and directory exists).
      2. Any pre-installed ``firefly`` on ``sys.path``.
      3. ``/aria-firefly`` container path (if present).
      4. Bundled ``_firefly_vendor/`` alongside this module.
    """
    env_path = os.environ.get("SGLANG_FIREFLY_PATH", "").strip()
    if env_path and os.path.isdir(env_path) and env_path not in sys.path:
        sys.path.insert(0, env_path)
    for candidate in (_DEFAULT_FIREFLY_PATH, _BUNDLED_FIREFLY_PATH):
        if candidate and os.path.isdir(candidate) and candidate not in sys.path:
            sys.path.append(candidate)
    from firefly import moe as ff_moe
    from firefly import weights as ff_weights

    return ff_moe, ff_weights


def cutedsl64_to_firefly8_rows(tensor: torch.Tensor) -> torch.Tensor:
    """Convert `[E, 2*I, K]` from CuteDSL 64-row `[Up, Gate]` to Firefly 8-row `[Gate, Up]`.

    In CuteDSL v2 (`modelopt_quant.py` with `load_up_proj_weight_first=True`),
    each 128-row block holds `[Up[0..63], Gate[0..63]]`.
    Firefly's `interleave_gate_up(swap_halves(...))` expects the same 128-row
    block ordered as `[Gate[0..7], Up[0..7], Gate[8..15], Up[8..15], ...]`.
    """
    if tensor.ndim != 3:
        raise ValueError(f"Expected 3D W13 tensor, got shape {tuple(tensor.shape)}")
    e, n, k = tensor.shape
    if n % 128 != 0:
        raise ValueError(f"Expected W13 row dim divisible by 128, got {n}")
    return (
        tensor.reshape(e, n // 128, 2, 8, 8, k)
        .flip(dims=(2,))
        .transpose(2, 3)
        .reshape(e, n, k)
        .contiguous()
    )


def swizzle_blockscale_128x4(scale: torch.Tensor) -> torch.Tensor:
    """Exact 128x4 tcgen05 blockscale swizzle (matches both SGLang and Firefly)."""
    e, m, k = scale.shape
    if m % 128 != 0 or k % 4 != 0:
        raise ValueError(
            f"Expected blockscale shape divisible by (128, 4), got {(e, m, k)}"
        )
    return (
        scale.reshape(e, m // 128, 4, 32, k // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(e, m, k)
    )


def unswizzle_blockscale_128x4(swizzled: torch.Tensor) -> torch.Tensor:
    """Exact inverse of `swizzle_blockscale_128x4` for `[E, M, K]` (`M%128==0, K%4==0`)."""
    e, m, k = swizzled.shape
    if m % 128 != 0 or k % 4 != 0:
        raise ValueError(
            f"Expected swizzled blockscale shape divisible by (128, 4), got {(e, m, k)}"
        )
    return (
        swizzled.reshape(e, m // 128, k // 4, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(e, m, k)
    )


def repack_w13_cutedsl_to_firefly_inplace(
    layer: torch.nn.Module,
    *,
    chunk_experts: int = 32,
    force: bool = False,
) -> None:
    """Repack `layer.w13_weight` and `layer.w13_blockscale_swizzled` in-place from
    CuteDSL 64-row `[Up, Gate]` layout to Firefly 8-row `[Gate, Up]` layout.

    Runs in small expert chunks to keep peak temporary memory minimal (~400 MiB)
    and net extra VRAM at 0 bytes. `w2_weight` and `w2_blockscale_swizzled` are
    already bit-identical to Firefly's layout and require zero copying.
    Dead CuteDSL `*_blockscale_mma` tensors are freed if present.
    """
    if getattr(layer, "_firefly_w13_repacked", False) and not force:
        return

    w13 = layer.w13_weight.data
    w13_sf = layer.w13_blockscale_swizzled.data
    num_e = int(w13.shape[0])

    with torch.no_grad():
        for e0 in range(0, num_e, chunk_experts):
            e1 = min(e0 + chunk_experts, num_e)
            w_chunk = cutedsl64_to_firefly8_rows(w13[e0:e1].view(torch.uint8))
            w13[e0:e1].copy_(w_chunk.view(w13.dtype))

            sf_lin = unswizzle_blockscale_128x4(w13_sf[e0:e1])
            sf_ff = swizzle_blockscale_128x4(cutedsl64_to_firefly8_rows(sf_lin))
            w13_sf[e0:e1].copy_(sf_ff)

    # Free unused CuteDSL MMA blockscale buffers (~550 MiB/layer on GLM-5.2) so
    # modelopt_quant.py's `getattr(layer, "w*_blockscale_mma", layer.w*_blockscale_swizzled)`
    # passes Firefly's swizzled blockscales directly into CuteDslFp4MoeQuantInfo.
    for dead_attr in ("w13_blockscale_mma", "w2_blockscale_mma"):
        if hasattr(layer, dead_attr):
            delattr(layer, dead_attr)

    layer._firefly_w13_repacked = True


def _check_firefly_eligibility(
    layer: torch.nn.Module,
    *,
    quant_mode: str,
    top_k: int,
) -> tuple[bool, str]:
    """Return `(eligible, reason)` for activating Firefly SM107 on `layer`."""
    if not _firefly_env_enabled():
        return False, "env disabled"
    if quant_mode != "w4a4":
        return False, f"quant_mode={quant_mode!r} (requires 'w4a4')"
    if getattr(layer.quant_config, "use_per_token_activation", False):
        return False, "use_per_token_activation=True (requires per-tensor NVFP4)"

    cfg = layer.moe_runner_config
    if cfg.params_dtype != torch.bfloat16:
        return False, f"params_dtype={cfg.params_dtype} (requires bfloat16)"
    if cfg.activation != "silu" or not getattr(cfg, "is_gated", True):
        return (
            False,
            f"activation={cfg.activation!r} is_gated={getattr(cfg, 'is_gated', True)}",
        )
    if (
        getattr(cfg, "gemm1_alpha", None) is not None
        or getattr(cfg, "gemm1_clamp_limit", None) is not None
        or getattr(cfg, "swiglu_limit", None) is not None
    ):
        return False, "non-plain SwiGLU params present"

    w13 = getattr(layer, "w13_weight", None)
    w2 = getattr(layer, "w2_weight", None)
    w13_sf = getattr(layer, "w13_blockscale_swizzled", None)
    w2_sf = getattr(layer, "w2_blockscale_swizzled", None)
    if (
        w13 is None
        or w2 is None
        or w13_sf is None
        or w2_sf is None
        or w13.dtype != torch.uint8
        or w2.dtype != torch.uint8
    ):
        return False, "missing NVFP4 uint8 weights or swizzled blockscales"

    if not w13.is_cuda:
        return False, f"device={w13.device} (requires SM107 CUDA)"
    try:
        cap = torch.cuda.get_device_capability(w13.device)
    except Exception as exc:  # noqa: BLE001
        return False, f"failed to query compute capability: {exc}"
    if cap != (10, 7):
        return False, f"compute_capability={cap} (requires SM107 (10, 7))"

    num_experts = int(layer.num_experts)
    num_local = int(layer.num_local_experts)
    hidden = int(layer.hidden_size)
    inter = int(layer.intermediate_size_per_partition)
    if (
        hidden % 256 != 0
        or inter % 128 != 0
        or not (1 <= top_k <= min(num_experts, 32))
        or num_experts > 1024
    ):
        return (
            False,
            f"unsupported shape E={num_experts} K={top_k} H={hidden} I={inter}",
        )
    if tuple(w13.shape) != (num_local, 2 * inter, hidden // 2):
        return False, f"unexpected w13 shape {tuple(w13.shape)}"
    if tuple(w2.shape) != (num_local, hidden, inter // 2):
        return False, f"unexpected w2 shape {tuple(w2.shape)}"
    if w13_sf.ndim != 3 or w13_sf.shape != (num_local, 2 * inter, hidden // 16):
        return False, f"unexpected w13_blockscale_swizzled shape {tuple(w13_sf.shape)}"
    if w2_sf.ndim != 3 or w2_sf.shape != (num_local, hidden, inter // 16):
        return False, f"unexpected w2_blockscale_swizzled shape {tuple(w2_sf.shape)}"

    return True, "ok"


class _FireflyMoEWrapper:
    """Drop-in CuteDslMoEWrapper replacement backed by Firefly SM107 CuteMoE.

    - Shares one `CuteMoE` workspace per shape/device across all layers via
      `firefly.moe.shared_moe` (~310 MiB total instead of per-layer buffers).
    - Default `localize=False` uses SGLang's existing weight tensors in-place
      with zero extra weight VRAM (matching `rhea:248659` `ff(ord)` at 1,092 us
      for M=16384, 1.473x vs fused CuteDSL / 1.84x vs unfused CuteDSL).
    - Keeps `SGLANG_MOE_FOLD_SHARED=1` safe: does not invoke `moe_finalize`, so
      `moe_finalize.take_fold_consumed()` returns False and `DeepseekV2MoE`
      cleanly adds `shared_output` via `maybe_fuse_routed_scale_and_shared_add`.
    """

    def __init__(
        self,
        *,
        moe: Any,
        kernel_weights_cls: Any,
        hidden_size: int,
        output_dtype: torch.dtype,
        w2_gs: torch.Tensor,
        use_fused_finalize: bool,
        localize_mode: str | bool = False,
        localized_weights: Any = None,
    ) -> None:
        self.quant_mode = "w4a4"
        self._moe = moe
        self._KernelWeights = kernel_weights_cls
        self.hidden_size = int(hidden_size)
        self.num_local_experts = int(w2_gs.shape[0])
        self.output_dtype = output_dtype
        self._w2_gs = w2_gs
        self.use_fused_finalize = bool(use_fused_finalize)
        self.localize_mode = localize_mode
        self._localized_weights = localized_weights

    def _build_weights(
        self,
        *,
        w1_weight: torch.Tensor,
        w1_weight_sf: torch.Tensor,
        w1_alpha: torch.Tensor,
        fc2_input_scale: Optional[torch.Tensor],
        w2_weight: torch.Tensor,
        w2_weight_sf: torch.Tensor,
        w2_alpha: torch.Tensor,
    ) -> Any:
        w1_gs = w1_alpha.to(torch.float32)
        if w1_gs.ndim == 0 or w1_gs.numel() == 1:
            w1_gs = w1_gs.reshape(1).expand(self.num_local_experts).contiguous()
        elif not w1_gs.is_contiguous():
            w1_gs = w1_gs.contiguous()

        if self._w2_gs is not None:
            w2_gs = self._w2_gs
        else:
            if fc2_input_scale is None:
                w2_gs = w2_alpha.to(torch.float32).contiguous()
            else:
                fc2_s = fc2_input_scale.to(torch.float32).reshape(())
                w2_gs = (w2_alpha.to(torch.float32) * fc2_s).contiguous()
            if w2_gs.ndim == 0 or w2_gs.numel() == 1:
                w2_gs = w2_gs.reshape(1).expand(self.num_local_experts).contiguous()

        if self._localized_weights is not None:
            lw = self._localized_weights
            return self._KernelWeights(
                w1=lw.w1,
                w1_sf=lw.w1_sf,
                w1_gs=w1_gs,
                w2=lw.w2,
                w2_sf=lw.w2_sf,
                w2_gs=w2_gs,
                w1d=lw.w1d,
                w1d_sf=lw.w1d_sf,
                w2d=lw.w2d,
                w2d_sf=lw.w2d_sf,
            )

        return self._KernelWeights(
            w1=w1_weight.view(torch.uint8),
            w1_sf=w1_weight_sf,
            w1_gs=w1_gs,
            w2=w2_weight.view(torch.uint8),
            w2_sf=w2_weight_sf,
            w2_gs=w2_gs,
        )

    def run(
        self,
        *,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        token_selected_experts: torch.Tensor,
        token_final_scales: torch.Tensor,
        w1_weight: torch.Tensor,
        w1_weight_sf: torch.Tensor,
        w1_alpha: torch.Tensor,
        fc2_input_scale: Optional[torch.Tensor],
        w2_weight: torch.Tensor,
        w2_weight_sf: torch.Tensor,
        w2_alpha: torch.Tensor,
        per_token_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if per_token_scale is not None:
            raise ValueError(
                "Firefly SM107 Prefill MoE hook expects per_token_scale=None "
                "(ModelOpt per-tensor NVFP4 activations)."
            )

        m = int(x.shape[0])
        if m == 0:
            return torch.empty(
                (0, self.hidden_size), dtype=self.output_dtype, device=x.device
            )

        x_q = x.view(torch.uint8).reshape(m, self.hidden_size // 2)
        x_sf_fp8 = x_sf.view(torch.float8_e4m3fn).reshape(
            m, self.hidden_size // _FP4_SF_VEC_SIZE
        )
        kw = self._build_weights(
            w1_weight=w1_weight,
            w1_weight_sf=w1_weight_sf,
            w1_alpha=w1_alpha,
            fc2_input_scale=fc2_input_scale,
            w2_weight=w2_weight,
            w2_weight_sf=w2_weight_sf,
            w2_alpha=w2_alpha,
        )

        max_t = int(self._moe.max_tokens)
        if m <= max_t:
            return self._moe(
                x_q,
                x_sf_fp8,
                None,
                kw,
                topk_ids=token_selected_experts,
                topk_weights=token_final_scales,
            )

        out = torch.empty(
            (m, self.hidden_size), dtype=self.output_dtype, device=x.device
        )
        for start in range(0, m, max_t):
            end = min(start + max_t, m)
            self._moe(
                x_q[start:end],
                x_sf_fp8[start:end],
                None,
                kw,
                topk_ids=token_selected_experts[start:end],
                topk_weights=token_final_scales[start:end],
                out=out[start:end],
            )
        return out


def refresh_cutedsl_standard_scales_for_weight_update(
    layer: torch.nn.Module,
) -> None:
    w1_alpha, fc2_input_scale, w2_alpha, used_input_scale = (
        resolve_cutedsl_standard_scales(layer)
    )
    if (
        layer.quant_config.use_per_token_activation
        and layer._cutedsl_wrapper.quant_mode == "w4a4"
    ):
        used_input_scale = _make_per_token_global_scale(used_input_scale)

    new_scales = (w1_alpha, fc2_input_scale, w2_alpha)
    current_scales = layer._cutedsl_scales
    current_input_scale = layer._cutedsl_input_scale

    # Decode CUDA graphs capture these tensor addresses, so reloads must update
    # their values without replacing the tensors.
    if (
        not isinstance(current_scales, tuple)
        or len(current_scales) != len(new_scales)
        or not isinstance(current_input_scale, torch.Tensor)
    ):
        raise RuntimeError(
            "CuTe DSL scale metadata changed during weight reload; "
            "CUDA graph recapture is required."
        )
    scale_pairs = (
        *zip(current_scales, new_scales),
        (current_input_scale, used_input_scale),
    )
    for current, new in scale_pairs:
        if (
            not isinstance(current, torch.Tensor)
            or current.shape != new.shape
            or current.dtype != new.dtype
            or current.device != new.device
        ):
            raise RuntimeError(
                "CuTe DSL scale metadata changed during weight reload; "
                "CUDA graph recapture is required."
            )

    with torch.no_grad():
        for current, new in scale_pairs:
            current.copy_(new)

    wrapper = getattr(layer, "_cutedsl_wrapper", None)
    if isinstance(wrapper, _FireflyMoEWrapper):
        new_w2_gs = resolve_firefly_w2_gs(layer)
        with torch.no_grad():
            wrapper._w2_gs.copy_(new_w2_gs)
        # modelopt_quant.py just re-interleaved w13 in 64-row CuteDSL order;
        # repack back to Firefly's 8-row [Gate, Up] layout.
        repack_w13_cutedsl_to_firefly_inplace(layer, force=True)
        if wrapper.localize_mode in ("split", "copy"):
            _, ff_weights = _import_firefly()
            kw = wrapper._KernelWeights(
                w1=layer.w13_weight.data.view(torch.uint8),
                w1_sf=layer.w13_blockscale_swizzled.data,
                w1_gs=layer._cutedsl_scales[0],
                w2=layer.w2_weight.data.view(torch.uint8),
                w2_sf=layer.w2_blockscale_swizzled.data,
                w2_gs=wrapper._w2_gs,
            )
            wrapper._localized_weights = ff_weights.localize_weights(
                kw, localize=wrapper.localize_mode
            )


def _try_init_firefly_wrapper(
    layer: torch.nn.Module,
    *,
    quant_mode: str,
    top_k: int,
    max_num_tokens: int,
) -> bool:
    """Attempt to initialize `_FireflyMoEWrapper` on `layer`. Returns True on success."""
    global _firefly_active_logged

    eligible, reason = _check_firefly_eligibility(
        layer, quant_mode=quant_mode, top_k=top_k
    )
    if not eligible:
        if _firefly_env_enabled() and reason not in _firefly_fallback_logged:
            _firefly_fallback_logged.add(reason)
            logger.warning(
                "Firefly SM107 Prefill MoE fallback to CuteDslMoEWrapper: %s", reason
            )
        return False

    try:
        ff_moe, ff_weights = _import_firefly()
    except Exception as exc:  # noqa: BLE001
        key = f"import:{exc}"
        if key not in _firefly_fallback_logged:
            _firefly_fallback_logged.add(key)
            logger.warning(
                "Firefly SM107 Prefill MoE import failed (%s); falling back to CuteDslMoEWrapper.",
                exc,
            )
        return False

    use_fused_finalize = _firefly_fused_finalize()
    localize_mode = _firefly_localize_mode()
    max_tokens = max(int(max_num_tokens), 1)
    device = layer.w13_weight.device
    local_offset = int(layer.moe_ep_rank) * int(layer.num_local_experts)

    with torch.inference_mode(False):
        w1_alpha, fc2_input_scale, w2_alpha, used_input_scale = (
            resolve_cutedsl_standard_scales(layer)
        )
        w2_gs = resolve_firefly_w2_gs(layer)

        repack_w13_cutedsl_to_firefly_inplace(layer)

        moe = ff_moe.shared_moe(
            num_experts=int(layer.num_experts),
            topk=int(top_k),
            hidden_size=int(layer.hidden_size),
            intermediate_size=int(layer.intermediate_size_per_partition),
            max_tokens=max_tokens,
            use_fused_finalize=use_fused_finalize,
            enable_pdl=True,
            per_token_scale=False,
            local_expert_offset=local_offset,
            local_num_experts=int(layer.num_local_experts),
            device=device,
        )

        localized_weights = None
        if localize_mode in ("split", "copy"):
            kw_ord = ff_weights.KernelWeights(
                w1=layer.w13_weight.data.view(torch.uint8),
                w1_sf=layer.w13_blockscale_swizzled.data,
                w1_gs=w1_alpha.contiguous(),
                w2=layer.w2_weight.data.view(torch.uint8),
                w2_sf=layer.w2_blockscale_swizzled.data,
                w2_gs=w2_gs,
            )
            localized_weights = ff_weights.localize_weights(
                kw_ord, localize=localize_mode
            )

        layer._cutedsl_wrapper = _FireflyMoEWrapper(
            moe=moe,
            kernel_weights_cls=ff_weights.KernelWeights,
            hidden_size=int(layer.hidden_size),
            output_dtype=layer.moe_runner_config.params_dtype,
            w2_gs=w2_gs,
            use_fused_finalize=use_fused_finalize,
            localize_mode=localize_mode,
            localized_weights=localized_weights,
        )
        layer._cutedsl_scales = (w1_alpha, fc2_input_scale, w2_alpha)
        layer._cutedsl_input_scale = used_input_scale

    if not _firefly_active_logged:
        _firefly_active_logged = True
        logger.info(
            "Firefly SM107 Prefill MoE active: E=%d E_local=%d offset=%d K=%d H=%d I=%d "
            "max_tokens=%d fused_finalize=%s localize=%s device=%s",
            int(layer.num_experts),
            int(layer.num_local_experts),
            local_offset,
            int(top_k),
            int(layer.hidden_size),
            int(layer.intermediate_size_per_partition),
            max_tokens,
            use_fused_finalize,
            localize_mode if localize_mode else "none",
            device,
        )
    return True


def ensure_cutedsl_wrapper(layer: torch.nn.Module) -> None:
    """Lazily create CuteDslMoEWrapper (or Firefly SM107 wrapper) and resolve scales.

    The wrapper is created lazily (not in __init__ / create_weights) because
    it depends on final weight shapes and EP configuration.  The wrapper's
    CUDA-graph buffers are allocated inside CuteDslMoEWrapper.__init__, which
    typically runs during the autotune dummy forward under inference_mode().
    We wrap the creation in inference_mode(False) so that those pre-allocated
    buffers are normal tensors -- inference tensors cannot be inplace-updated
    during later CUDA graph capture, which runs outside inference_mode. The
    resolved scale tensors share this scope because reload updates them in place.
    """
    if layer._cutedsl_wrapper is not None:
        return

    quant_mode = "w4a16" if envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get() else "w4a4"

    assert layer.intermediate_size_per_partition > 0, (
        f"CuteDSL MoE: intermediate_size_per_partition must be > 0, "
        f"got {layer.intermediate_size_per_partition}. Check EP/TP configuration."
    )

    # Size the wrapper's buffers for the largest number of tokens a
    # single forward can route through this layer.
    dispatcher = getattr(layer, "dispatcher", None)
    if hasattr(dispatcher, "max_num_tokens"):
        # A2A path: bounded by the dispatcher's own workspace limit.
        max_num_tokens = dispatcher.max_num_tokens * getattr(dispatcher, "ep_size", 1)
    else:
        # Standard allgather path: the MoE sees up to num_dp_ranks local forwards
        # gathered together, so scale the per-rank forward bound by num_dp_ranks.
        max_num_tokens = get_parallel().num_dp_ranks * cutedsl_moe_max_num_tokens()
    top_k = layer.top_k if layer.top_k is not None else layer.moe_runner_config.top_k

    # Fast path: VR200 SM107 Firefly NVFP4 MoE (when explicitly enabled & eligible)
    if _try_init_firefly_wrapper(
        layer,
        quant_mode=quant_mode,
        top_k=top_k,
        max_num_tokens=max_num_tokens,
    ):
        return

    try:
        from flashinfer import ActivationType, CuteDslMoEWrapper
    except ImportError as e:
        raise ImportError(
            "flashinfer_cutedsl backend requires FlashInfer with CuteDSL support. "
            "Install with: pip install flashinfer"
        ) from e

    # CuteDSL wrapper preallocates CG buffers used by any captured graph
    # that routes through this MoE — decode and prefill alike.
    use_cuda_graph = not cuda_graph_fully_disabled()

    # inference_mode(False) ensures the wrapper's pre-allocated CUDA-graph
    # buffers are normal tensors.  This call typically happens inside
    # _dummy_run which runs under inference_mode(); inference tensors cannot
    # be inplace-updated during later CUDA graph capture (which runs outside
    # inference_mode), so we must opt out here.
    situ_kwargs = {}
    if layer.moe_runner_config.activation == "situ":
        # SiTU's beta / linear beta, applied in the GEMM1 epilogue.
        situ_kwargs = dict(
            situ_beta=layer.moe_runner_config.gemm1_alpha,
            situ_linear_beta=layer.moe_runner_config.gemm1_clamp_limit,
        )
    with torch.inference_mode(False):
        layer._cutedsl_wrapper = CuteDslMoEWrapper(
            num_experts=layer.num_experts,
            top_k=top_k,
            hidden_size=layer.hidden_size,
            intermediate_size=layer.intermediate_size_per_partition,
            use_cuda_graph=use_cuda_graph,
            max_num_tokens=max_num_tokens,
            num_local_experts=layer.num_local_experts,
            local_expert_offset=layer.moe_ep_rank * layer.num_local_experts,
            output_dtype=layer.moe_runner_config.params_dtype,
            device=str(layer.w13_weight.device),
            use_fused_finalize=envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.get(),
            activation_type=_cutedsl_wrapper_activation_type(
                layer.moe_runner_config.activation, ActivationType
            ),
            quant_mode=quant_mode,
            **situ_kwargs,
        )

        w1_alpha, fc2_input_scale, w2_alpha, used_input_scale = (
            resolve_cutedsl_standard_scales(layer)
        )
        if layer.quant_config.use_per_token_activation and quant_mode == "w4a4":
            used_input_scale = _make_per_token_global_scale(used_input_scale)
    layer._cutedsl_scales = (w1_alpha, fc2_input_scale, w2_alpha)
    layer._cutedsl_input_scale = used_input_scale


# ---------------------------------------------------------------------------
# Dataclass + fused function for moe_runner dispatch
# ---------------------------------------------------------------------------


@dataclass
class CuteDslFp4MoeQuantInfo(MoeQuantInfo):
    """Quantization payload for FlashInfer CuteDSL FP4 MoE kernels.

    Shared by the two CuteDSL runner entries:

    * "v2" standard path (a2a=none/flashinfer): consumed by the
      @register_fused_func("none", "flashinfer_cutedsl") entry, which
      drives CuteDslMoEWrapper.run (or _FireflyMoEWrapper.run on SM107).
      Weights are [Up, Gate] interleaved with MMA-layout blockscales
      (or repacked in-place to Firefly's 8-row [Gate, Up] + swizzled
      blockscales when SGLANG_PREFILL_FIREFLY_SM107=1). wrapper is set;
      w*_scale are scalarized.

    * "v1" DeepEP low-latency path (a2a=deepep): consumed by the
      @register_fused_func("deepep", "flashinfer_cutedsl") entry,
      which drives flashinfer_cutedsl_moe_masked. Weights are
      [Gate, Up] non-interleaved with swizzled blockscales.
      wrapper is None; w*_scale are per-expert.
    """

    # FP4 packed weights (uint8)
    w13_weight: torch.Tensor
    w2_weight: torch.Tensor

    # Block-scale factors (MMA layout for v2, swizzled for v1 / Firefly)
    w13_weight_sf: torch.Tensor
    w2_weight_sf: torch.Tensor

    # Per-expert GEMM dequant alphas (scalarized for v2, per-expert for v1)
    w1_alpha: torch.Tensor
    w2_alpha: torch.Tensor

    # Activation quant scales (1 / raw_input_scale).
    #   - a1_scale: quantizes hidden_states before GEMM1
    #   - a2_scale: quantizes GEMM1 output before GEMM2 (a.k.a. fc2 input)
    a1_scale: torch.Tensor
    a2_scale: torch.Tensor

    # v2 only: lazily-created CuteDslMoEWrapper or _FireflyMoEWrapper (None on v1).
    wrapper: Optional[Any] = None

    # v1 only: True when DeepEP pre-quantizes activations to NVFP4.
    use_nvfp4_dispatch: bool = False

    # v2 only: quantize hidden states with per-token dynamic activation scales.
    use_per_token_activation: bool = False

    # v2 only: FlashInfer CuTe DSL activation/weight quantization mode.
    quant_mode: str = "w4a4"

    # v1 only: SBO down-GEMM overlap args.
    down_gemm_overlap_args: Optional[DownGemmOverlapArgs] = None


@register_fused_func("none", "flashinfer_cutedsl")
def fused_experts_none_to_flashinfer_cutedsl_fp4(
    dispatch_output: StandardDispatchOutput,
    quant_info: CuteDslFp4MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
    from sglang.srt.layers.moe.topk import TopKOutputChecker
    from sglang.srt.layers.quantization.fp4_utils import fp4_quantize

    assert runner_config.activation in (
        "silu",
        "situ",
        "relu2",
    ), (
        f"CuteDSL MoE supports 'silu'/'situ' (gated) or 'relu2' (non-gated), got {runner_config.activation!r}."
    )
    assert quant_info.wrapper is not None, "CuteDSL v2 path requires CuteDslMoEWrapper."

    hidden_states = dispatch_output.hidden_states
    topk_output = dispatch_output.topk_output
    assert TopKOutputChecker.format_is_standard(topk_output)

    topk_ids = topk_output.topk_ids
    topk_weights = topk_output.topk_weights
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)

    if quant_info.use_per_token_activation:
        from flashinfer import SfLayout, nvfp4_quantize

        x_fp4, x_sf, per_token_scale = nvfp4_quantize(
            hidden_states,
            quant_info.a1_scale,
            sfLayout=SfLayout.layout_linear,
            per_token_activation=True,
            backend="cute-dsl",
        )
    elif quant_info.quant_mode == "w4a16":
        x_fp4 = hidden_states
        x_sf = None
        per_token_scale = None
    else:
        x_fp4, x_sf = fp4_quantize(
            hidden_states,
            quant_info.a1_scale,
            sf_vec_size=_FP4_SF_VEC_SIZE,
            is_sf_swizzled_layout=False,
        )
        per_token_scale = None

    if quant_info.quant_mode != "w4a16":
        seq_len, hidden_size = hidden_states.shape
        x_fp4 = x_fp4.reshape(seq_len, hidden_size // 2)
        x_sf = x_sf.view(torch.float8_e4m3fn).reshape(
            seq_len, hidden_size // _FP4_SF_VEC_SIZE
        )

    output = quant_info.wrapper.run(
        x=x_fp4,
        x_sf=x_sf,
        token_selected_experts=topk_ids,
        token_final_scales=topk_weights,
        w1_weight=quant_info.w13_weight,
        w1_weight_sf=quant_info.w13_weight_sf,
        w1_alpha=quant_info.w1_alpha,
        fc2_input_scale=(
            None if quant_info.quant_mode == "w4a16" else quant_info.a2_scale
        ),
        w2_weight=quant_info.w2_weight,
        w2_weight_sf=quant_info.w2_weight_sf,
        w2_alpha=quant_info.w2_alpha,
        per_token_scale=per_token_scale,
    )

    return StandardCombineInput(hidden_states=output)


@register_fused_func("flashinfer", "flashinfer_cutedsl")
def fused_experts_flashinfer_to_flashinfer_cutedsl_fp4(
    dispatch_output: FlashinferDispatchOutput | StandardDispatchOutput,
    quant_info: CuteDslFp4MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> FlashinferCombineInput | StandardCombineInput:
    """CuteDSL fused func for flashinfer alltoall dispatcher.

    Two cases depending on whether the dispatcher did FP4 quantization:
    - bf16 input (SGLANG_MOE_NVFP4_DISPATCH=0): quantize with cutedsl's scale
    - FP4 input (SGLANG_MOE_NVFP4_DISPATCH=1): pass through (same fp4_quantize params)
    """
    from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
        FlashinferCombineInput,
    )
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import TopKOutputChecker
    from sglang.srt.layers.quantization.fp4_utils import fp4_quantize

    # Eager prefill uses all-gather, including idle ranks in a prefill batch.
    # Preserve the standard combine format so the dispatcher reduce-scatters it.
    if isinstance(dispatch_output, StandardDispatchOutput):
        return fused_experts_none_to_flashinfer_cutedsl_fp4(
            dispatch_output, quant_info, runner_config
        )

    assert runner_config.activation in (
        "silu",
        "situ",
        "relu2",
    ), (
        f"CuteDSL MoE supports 'silu'/'situ' (gated) or 'relu2' (non-gated), got {runner_config.activation!r}."
    )
    assert quant_info.wrapper is not None, "CuteDSL v2 path requires CuteDslMoEWrapper."

    hidden_states = dispatch_output.hidden_states
    x_sf = dispatch_output.hidden_states_scale
    topk_output = dispatch_output.topk_output
    assert TopKOutputChecker.format_is_standard(topk_output)

    topk_ids = topk_output.topk_ids
    topk_weights = topk_output.topk_weights
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)

    if x_sf is not None:
        if quant_info.use_per_token_activation:
            raise ValueError(
                "flashinfer_cutedsl per-token activation requires BF16 dispatch "
                "so the runner can forward per_token_scale to FlashInfer."
            )
        # NVFP4 dispatch, inputs are already quantized.
        x_fp4 = hidden_states
        per_token_scale = None
    elif quant_info.quant_mode == "w4a16":
        x_fp4 = hidden_states
        per_token_scale = None
    else:
        if quant_info.use_per_token_activation:
            from flashinfer import SfLayout, nvfp4_quantize

            x_fp4, x_sf, per_token_scale = nvfp4_quantize(
                hidden_states,
                quant_info.a1_scale,
                sfLayout=SfLayout.layout_linear,
                per_token_activation=True,
                backend="cute-dsl",
            )
        else:
            x_fp4, x_sf = fp4_quantize(
                hidden_states,
                quant_info.a1_scale,
                sf_vec_size=_FP4_SF_VEC_SIZE,
                is_sf_swizzled_layout=False,
            )
            per_token_scale = None

        seq_len, hidden_size = hidden_states.shape
        x_fp4 = x_fp4.reshape(seq_len, hidden_size // 2)
        x_sf = x_sf.view(torch.float8_e4m3fn).reshape(
            seq_len, hidden_size // _FP4_SF_VEC_SIZE
        )

    output = quant_info.wrapper.run(
        x=x_fp4,
        x_sf=x_sf,
        token_selected_experts=topk_ids,
        token_final_scales=topk_weights,
        w1_weight=quant_info.w13_weight,
        w1_weight_sf=quant_info.w13_weight_sf,
        w1_alpha=quant_info.w1_alpha,
        fc2_input_scale=(
            None if quant_info.quant_mode == "w4a16" else quant_info.a2_scale
        ),
        w2_weight=quant_info.w2_weight,
        w2_weight_sf=quant_info.w2_weight_sf,
        w2_alpha=quant_info.w2_alpha,
        per_token_scale=per_token_scale,
    )

    # Note: output contains routed expert results; shared_expert is handled separately

    # Write into pre-allocated workspace buffer if available
    if dispatch_output.moe_output is not None:
        dispatch_output.moe_output.copy_(output)
        output = dispatch_output.moe_output

    return FlashinferCombineInput(hidden_states=output)


@register_fused_func("deepep", "flashinfer_cutedsl")
def fused_experts_deepep_to_flashinfer_cutedsl_fp4(
    dispatch_output: DeepEPLLDispatchOutput,
    quant_info: CuteDslFp4MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> DeepEPLLCombineInput:
    from sglang.srt.layers.moe.flashinfer_cutedsl_moe import (
        flashinfer_cutedsl_moe_masked,
    )
    from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPLLCombineInput

    assert runner_config.activation in (
        "silu",
        "relu2",
    ), (
        f"CuteDSL masked MoE supports 'silu' or 'relu2', got {runner_config.activation!r}."
    )
    assert not runner_config.apply_router_weight_on_input, (
        "apply_router_weight_on_input is not supported for Flashinfer"
    )

    hidden_states, hidden_states_scale, _, _, masked_m, _ = dispatch_output

    # flashinfer_cutedsl_moe_masked reinterprets scales as float8_e4m3fn.
    # Same-dtype .view is a no-op; only wider dtypes (e.g. int32-packed
    # UE8M0) need stride(-1)==1.
    if (
        quant_info.use_nvfp4_dispatch
        and hidden_states_scale is not None
        and hidden_states_scale.element_size() != 1
        and hidden_states_scale.stride(-1) != 1
    ):
        raise AssertionError(
            f"NVFP4 dispatch scale has stride(-1)={hidden_states_scale.stride(-1)}, "
            f"dtype={hidden_states_scale.dtype}; .view(float8_e4m3fn) requires stride(-1)==1. "
            "Try SGLANG_MOE_NVFP4_DISPATCH=0 or check DeepEP version."
        )

    overlap = quant_info.down_gemm_overlap_args
    output = flashinfer_cutedsl_moe_masked(
        hidden_states=(hidden_states, hidden_states_scale),
        input_global_scale=(
            None if quant_info.use_nvfp4_dispatch else quant_info.a1_scale
        ),
        w1=quant_info.w13_weight,
        w1_blockscale=quant_info.w13_weight_sf,
        w1_alpha=quant_info.w1_alpha,
        w2=quant_info.w2_weight,
        a2_global_scale=quant_info.a2_scale,
        w2_blockscale=quant_info.w2_weight_sf,
        w2_alpha=quant_info.w2_alpha,
        masked_m=masked_m,
        activation=runner_config.activation,
        **(
            dict(
                down_sm_count=overlap.num_sms,
                down_signals=overlap.signal,
                down_start_event=overlap.start_event,
            )
            if overlap is not None
            else {}
        ),
    )

    return DeepEPLLCombineInput(
        hidden_states=output,
        topk_ids=dispatch_output.topk_ids,
        topk_weights=dispatch_output.topk_weights,
    )
