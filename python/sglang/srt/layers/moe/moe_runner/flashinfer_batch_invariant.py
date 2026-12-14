# SPDX-License-Identifier: Apache-2.0
"""FlashInfer batch-invariant BF16 MoE runner on Blackwell / Rubin (SM100/103/107).

Drives FlashInfer's ``BatchInvariantBf16Config`` through its unified ``MoELayer``
with ``RoutingInputMode.UnpackedPrecomputed`` on SGLang's top-k routing output.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.srt.batch_invariant_ops.flashinfer_support import (
    flashinfer_bi_supported,
    has_flashinfer_bi_moe_bf16,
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


@dataclass
class FlashInferBatchInvariantMoeQuantInfo(MoeQuantInfo):
    w13_weight: torch.Tensor
    w2_weight: torch.Tensor
    apply_routed_scaling_factor: bool = False


def _interleave_indices(two_inter: int, device: torch.device) -> torch.Tensor:
    inter = two_inter // 2
    blocks = inter // _INTERLEAVE_GROUP
    base = torch.arange(blocks, device=device).unsqueeze(
        1
    ) * _INTERLEAVE_GROUP + torch.arange(_INTERLEAVE_GROUP, device=device)
    return torch.stack((base + inter, base), dim=1).reshape(two_inter)


def interleave_w13_gate_up_inplace(w13: torch.Tensor) -> None:
    """Permute ``w13 [E, 2I, H]`` in place from ``[gate; up]`` to FlashInfer's
    8-row interleaved ``[u_0..u_7, g_0..g_7, ...]`` layout."""
    num_experts, two_inter, _ = w13.shape
    if two_inter % (2 * _INTERLEAVE_GROUP) != 0:
        raise ValueError(
            f"intermediate size {two_inter // 2} must be a multiple of {_INTERLEAVE_GROUP}"
        )
    idx = _interleave_indices(two_inter, w13.device)
    for e in range(num_experts):
        w13[e] = w13[e].index_select(0, idx)


def restore_w13_gate_up_inplace(w13: torch.Tensor) -> None:
    """Inverse of :func:`interleave_w13_gate_up_inplace`, restoring ``[gate; up]``
    in place before an online weight update."""
    num_experts, two_inter, _ = w13.shape
    inv_idx = torch.argsort(_interleave_indices(two_inter, w13.device))
    for e in range(num_experts):
        w13[e] = w13[e].index_select(0, inv_idx)


def flashinfer_bi_activation(config: MoeRunnerConfig) -> Any:
    """Map ``MoeRunnerConfig`` to FlashInfer's typed ``ActivationConfig``.

    - ``gemm1_clamp_limit`` (post-SiLU clamp: ``min(silu(g), L) * clamp(u, -L, L)``)
      maps to ``SwiGLUStep(limit=L)``.
    - ``swiglu_limit`` (pre-SiLU clamp: ``silu(min(g, L)) * clamp(u, -L, L)``)
      maps to ``SwiGLU(limit=L)``.
    """
    from flashinfer.fused_moe import ReLU2, SwiGLU, SwiGLUStep

    if config.is_gated and config.activation == "silu":
        if config.gemm1_clamp_limit is not None and config.swiglu_limit is not None:
            raise ValueError("gemm1_clamp_limit and swiglu_limit cannot both be set")
        if config.gemm1_clamp_limit is not None:
            return SwiGLUStep(limit=float(config.gemm1_clamp_limit))
        if config.swiglu_limit is not None:
            return SwiGLU(limit=float(config.swiglu_limit))
        return SwiGLU()
    if not config.is_gated and config.activation == "relu2":
        return ReLU2()
    raise ValueError(
        f"Unsupported activation={config.activation!r} (is_gated={config.is_gated}) "
        "for flashinfer_batch_invariant MoE"
    )


def flashinfer_bi_bf16_layer_unsupported_reason(
    *,
    moe_runner_config: MoeRunnerConfig,
    with_bias: bool,
    device: Optional[torch.device] = None,
) -> Optional[str]:
    """Return why a BF16 ``FusedMoE`` layer cannot run ``flashinfer_batch_invariant``,
    or ``None`` when supported."""
    if not has_flashinfer_bi_moe_bf16():
        return "FlashInfer batch-invariant BF16 MoE symbols are unavailable"

    # At FusedMoE.__init__ time, parameters may still sit on CPU or meta before
    # DefaultModelLoader / .cuda() moves the module to the target GPU.
    if device is not None and device.type not in ("cuda", "cpu", "meta"):
        return f"requires a CUDA device, got {device}"
    if torch.cuda.is_available():
        dev_idx = (
            device.index
            if (
                device is not None
                and device.type == "cuda"
                and device.index is not None
            )
            else torch.cuda.current_device()
        )
        if not flashinfer_bi_supported(dev_idx, "moe_bf16"):
            return (
                "device compute capability is not supported by BatchInvariantBf16Config"
            )
    else:
        return "CUDA is not available"

    if moe_runner_config.params_dtype != torch.bfloat16:
        return f"requires bfloat16 weights, got {moe_runner_config.params_dtype}"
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

    act = moe_runner_config.activation
    if moe_runner_config.is_gated:
        if act != "silu":
            return f"gated activation={act!r} is not supported (expected 'silu')"
        if (
            moe_runner_config.gemm1_alpha is not None
            or moe_runner_config.gemm1_beta is not None
        ):
            return (
                f"SwiGLU alpha={moe_runner_config.gemm1_alpha} / "
                f"beta={moe_runner_config.gemm1_beta} is not supported"
            )
        if (
            moe_runner_config.gemm1_clamp_limit is not None
            and moe_runner_config.swiglu_limit is not None
        ):
            return "setting both gemm1_clamp_limit and swiglu_limit is not supported"
        for limit_name, limit_val in (
            ("gemm1_clamp_limit", moe_runner_config.gemm1_clamp_limit),
            ("swiglu_limit", moe_runner_config.swiglu_limit),
        ):
            if limit_val is not None:
                fval = float(limit_val)
                if not (math.isfinite(fval) and fval > 0.0):
                    return f"{limit_name}={limit_val} must be finite and positive"
    elif act != "relu2":
        return f"ungated activation={act!r} is not supported (expected 'relu2')"

    from flashinfer.fused_moe.batch_invariant.api import MAX_E
    from flashinfer.fused_moe.batch_invariant.spec import MAX_TOP_K

    num_experts = moe_runner_config.num_experts or 0
    top_k = moe_runner_config.top_k or 0
    hidden_size = moe_runner_config.hidden_size or 0
    inter_size = moe_runner_config.intermediate_size_per_partition or 0

    if not 1 <= num_experts <= MAX_E:
        return f"num_experts={num_experts} is outside 1..{MAX_E}"
    if not 1 <= top_k <= min(num_experts, MAX_TOP_K):
        return f"top_k={top_k} is outside 1..min({num_experts}, {MAX_TOP_K})"
    if moe_runner_config.apply_router_weight_on_input and top_k != 1:
        return f"apply_router_weight_on_input requires top_k=1, got {top_k}"
    if hidden_size <= 0 or hidden_size % 8 != 0:
        return f"hidden_size={hidden_size} must be a positive multiple of 8"
    if inter_size <= 0 or inter_size % 8 != 0:
        return (
            f"intermediate_size_per_partition={inter_size} must be a positive "
            "multiple of 8"
        )
    return None


def _initial_tune_max_tokens() -> int:
    ctx = get_context()
    if (
        ctx.is_config_namespace_published("schedule")
        and ctx.is_config_namespace_published("spec")
        and ctx.is_config_namespace_published("exec")
    ):
        dp_size = max(1, get_parallel().dp_size)
        return max(_DEFAULT_TUNE_MAX_TOKENS, cutedsl_moe_max_num_tokens() * dp_size)
    return _DEFAULT_TUNE_MAX_TOKENS


class FlashInferBatchInvariantRunnerCore(DispatchMoeRunnerCore):
    """BF16 MoE runner core backed by FlashInfer's ``BatchInvariantBf16Config``."""

    def __init__(self, config: MoeRunnerConfig):
        super().__init__(config)
        self._fi_activation = flashinfer_bi_activation(config)
        self._tune_max_tokens = _initial_tune_max_tokens()
        self._layer: Any = None
        self._layer_device: Optional[torch.device] = None
        self._weights_key: Optional[tuple[int, int]] = None
        self._weights: Any = None

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT

    def _get_layer(self, device: torch.device, num_tokens: int) -> Any:
        if (
            self._layer is None
            or self._layer_device != device
            or num_tokens > self._tune_max_tokens
        ):
            from flashinfer.fused_moe import (
                BackendOptions,
                BatchInvariantBf16Config,
                ExecutionConfig,
                ExpertConfig,
                MoEConfig,
                MoEFinalizeConfig,
                MoELayer,
                QuantConfig,
                RoutingConfig,
            )

            if num_tokens > self._tune_max_tokens:
                self._tune_max_tokens = max(num_tokens, 2 * self._tune_max_tokens)
            self._layer = MoELayer(
                MoEConfig(
                    routing=RoutingConfig(
                        num_experts=int(self.config.num_experts),
                        top_k=int(self.config.top_k),
                    ),
                    quant=QuantConfig(),
                    experts=ExpertConfig(
                        intermediate_size=int(
                            self.config.intermediate_size_per_partition
                        )
                    ),
                    activation=self._fi_activation,
                    backend=BackendOptions((BatchInvariantBf16Config(),)),
                    execution=ExecutionConfig(
                        tune_max_num_tokens=self._tune_max_tokens
                    ),
                    finalize=MoEFinalizeConfig(do_finalize=True),
                ),
                device=device,
            )
            self._layer_device = device
        return self._layer

    def _weight_pack(self, w13: torch.Tensor, w2: torch.Tensor) -> Any:
        key = (w13.data_ptr(), w2.data_ptr())
        if key != self._weights_key:
            from flashinfer.fused_moe import MoEWeightPack
            from flashinfer.fused_moe.batch_invariant.api import MoEWeights
            from flashinfer.fused_moe.batch_invariant.runner import (
                BatchInvariantMoeRunner,
            )
            from flashinfer.fused_moe.batch_invariant.spec import activation_of

            chain = activation_of(self._fi_activation)
            pack = MoEWeightPack({})
            pack.prepare_for(
                BatchInvariantMoeRunner.backend_key,
                MoEWeights.prepare(
                    w13,
                    w2,
                    interleaved=True,
                    gated=chain.gated,
                    act=chain.act,
                    params=chain.params,
                ).view(),
            )
            self._weights_key, self._weights = key, pack
        return self._weights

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
        if (
            quant_info.apply_routed_scaling_factor
            and runner_config.routed_scaling_factor is not None
            and runner_config.routed_scaling_factor != 1.0
        ):
            topk_weights_f32 = topk_weights_f32 * runner_config.routed_scaling_factor

        if runner_config.apply_router_weight_on_input:
            assert topk_weights_f32.dim() == 2 and topk_weights_f32.shape[-1] == 1, (
                "apply_router_weight_on_input requires top_k=1"
            )
            hidden_states = hidden_states * topk_weights_f32.to(hidden_states.dtype)
            token_final_scales = torch.ones_like(topk_weights_f32)
        else:
            token_final_scales = topk_weights_f32.contiguous()

        layer = self._get_layer(hidden_states.device, num_tokens)
        result = layer(
            MoEActivationPack(
                hidden_states.contiguous(),
                None,
                topk_ids=topk_ids.to(torch.int32).contiguous(),
                topk_weights=token_final_scales,
                routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
            ),
            self._weight_pack(quant_info.w13_weight, quant_info.w2_weight),
        )
        return StandardCombineInput(hidden_states=result)
