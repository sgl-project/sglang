from __future__ import annotations

import functools
import inspect
import logging
import os
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, NamedTuple, Optional, Union

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import zero_copy_context
from sglang.srt.layers.dp_attention import deployment_attn_dp_size
from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    MoeRunnerCore,
    RunnerInput,
    RunnerOutput,
    register_post_permute,
    register_pre_permute,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    max_prefill_buffer_tokens,
)
from sglang.srt.utils import get_bool_env_var, is_gfx95_supported, is_gfx1250_supported

_SMALLM_MOE_ON = envs.SGLANG_ROCM_SMALLM_MOE.get()
_MOE_DOWN_PREFILL_ON = envs.SGLANG_ROCM_MOE_DOWN_PREFILL.get()
_MOE_DECODE_I256_ON = envs.SGLANG_ROCM_MOE_DECODE_I256.get()

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher.base import CombineInput
    from sglang.srt.layers.moe.token_dispatcher.deepep import (
        DeepEPLLDispatchOutput,
        DeepEPNormalDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.moriep import (
        MoriEPLLDispatchOutput,
        MoriEPNormalDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        StandardCombineInput,
        StandardDispatchOutput,
    )


logger = logging.getLogger(__name__)

_MOE_SORTING_DISPATCH_POLICY = envs.SGLANG_AITER_MOE_SORTING_DISPATCH_POLICY.get()


class AiterQuantType(str, Enum):
    NONE = "No"
    PER_TOKEN = "per_Token"
    PER_128X128 = "per_128x128"
    PER_1X32 = "per_1x32"


@dataclass
class AiterMoeQuantInfo(MoeQuantInfo):
    w13_weight: torch.Tensor
    w2_weight: torch.Tensor
    quant_type: AiterQuantType = AiterQuantType.NONE
    w13_scale: Optional[torch.Tensor] = None
    w2_scale: Optional[torch.Tensor] = None
    a13_scale: Optional[torch.Tensor] = None
    a2_scale: Optional[torch.Tensor] = None
    b13: Optional[torch.Tensor] = None
    b2: Optional[torch.Tensor] = None
    expert_mask: Optional[torch.Tensor] = None
    doweight_stage1: bool = False
    hidden_pad: int = 0
    intermediate_pad: int = 0
    swiglu_limit: float = 0.0
    # Quantize the activations of MXFP4 experts to MXFP8 at any token count
    fp8_activations: bool = False
    fused_moe_kwargs: Optional[dict[str, Any]] = None


@dataclass
class AiterRunnerInput(RunnerInput):
    hidden_states: torch.Tensor
    topk_ids: torch.Tensor  # int32
    topk_weights: torch.Tensor  # float32
    # Effective activation quant_type (may differ from quant_info.quant_type
    # after the dispatch-aware decision in mori pre_permute).
    quant_type: AiterQuantType
    # Per-token activation scale produced by an EP dispatcher (mori). Falls
    # back to quant_info.a13_scale when None.
    a1_scale: Optional[torch.Tensor] = None
    # Mori-only fused_moe kwargs.
    num_local_tokens: Optional[torch.Tensor] = None
    output_dtype: Optional[torch.dtype] = None
    # Optional MORI EPv2 combine staging view for fused_moe output.
    output: Optional[torch.Tensor] = None

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.AITER


@dataclass
class AiterRunnerOutput(RunnerOutput):
    hidden_states: torch.Tensor

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.AITER


_AITER_ACTIVATIONS = {
    "silu": "Silu",
    "swiglu": "Swiglu",
    "situ": "Situv2",
    "relu2": "Relu2",
}


# aiter's ActivationType.Swiglu is SwiGLU-OAI with alpha and the (up + beta) bias baked in
_AITER_SWIGLU_OAI_ALPHA = 1.702
_AITER_SWIGLU_OAI_BETA = 1.0


def aiter_swiglu_oai_limit(config: MoeRunnerConfig) -> Optional[float]:
    """Return the clamp limit for matching SwiGLU-OAI configs on gfx95."""
    if not is_gfx95_supported():
        return None
    if config.activation != "silu" or not config.is_gated:
        return None
    if config.gemm1_alpha != _AITER_SWIGLU_OAI_ALPHA:
        return None
    if config.gemm1_beta not in (None, _AITER_SWIGLU_OAI_BETA):
        return None
    if config.gemm1_clamp_limit is None:
        return None
    return float(config.gemm1_clamp_limit)


def aiter_deterministic_moe_covers(config: MoeRunnerConfig) -> bool:
    """Whether AITER's fused_moe(deterministic=True) can run these experts: SwiGLU
    (incl. SwiGLU-OAI) or gated SiLU, with an AITER build that has the option."""
    if not (
        _AITER_ACTIVATIONS.get(config.activation) == "Swiglu"
        or aiter_swiglu_oai_limit(config) is not None
        or (config.activation == "silu" and config.is_gated)
    ):
        return False
    if not _aiter_fused_moe_supports_deterministic():
        _warn_no_deterministic_moe()
        return False
    return True


def _aiter_activation(config: MoeRunnerConfig):
    from aiter import ActivationType

    if aiter_swiglu_oai_limit(config) is not None:
        return ActivationType.Swiglu
    return getattr(ActivationType, _AITER_ACTIVATIONS.get(config.activation, "Gelu"))


def _aiter_quant_type(quant_type: AiterQuantType):
    from aiter import QuantType

    return getattr(QuantType, quant_type.value)


@functools.cache
def _aiter_fused_moe_supports_no_combine() -> bool:
    """Probe whether the installed aiter.fused_moe accepts a `no_combine` kwarg.

    Older wheels don't expose it, so feature-detect once and forward
    conditionally, matching the existing `**extra` conditional-kwarg pattern
    used for `num_local_tokens` / `dtype`.
    """
    from aiter.fused_moe import fused_moe

    return "no_combine" in inspect.signature(fused_moe).parameters


@functools.cache
def _aiter_fused_moe_supports_output() -> bool:
    from aiter.fused_moe import fused_moe

    return "output" in inspect.signature(fused_moe).parameters


@functools.cache
def _aiter_fused_moe_supports_deterministic() -> bool:
    from aiter.fused_moe import fused_moe

    return "deterministic" in inspect.signature(fused_moe).parameters


@functools.cache
def _warn_no_deterministic_moe() -> None:
    logger.warning(
        "This AITER build's fused_moe has no deterministic option, so MXFP4 MoE "
        "results can depend on the batch in deterministic mode."
    )


# AITER's limits for fused_moe(deterministic=True) (_check_deterministic_supported in
# aiter/fused_moe.py): hidden sizes are validated in multiples of 512 only, and the
# fused MXFP8 quantize-and-sort kernel it uses takes at most 8,192 columns.
_AITER_DETERMINISTIC_MOE_HIDDEN_MULTIPLE = 512
_AITER_DETERMINISTIC_MOE_MAX_COLS = 8192


def aiter_deterministic_moe_fits(
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    *,
    hidden_pad: int,
    intermediate_pad: int,
    has_b13: bool,
    has_b2: bool,
) -> bool:
    """Whether MXFP4 experts of these shapes are within the limits of AITER's
    fused_moe(deterministic=True); w2 is [experts, hidden, intermediate / 2]."""
    from aiter.fhmoe_contract import FHMOE_BUFFER_MAX_BYTES

    hidden_size = w2_weight.shape[1]
    intermediate_size = w2_weight.shape[2] * 2
    max_weight_bytes = max(
        w.numel() * w.element_size() for w in (w13_weight, w2_weight)
    )
    return (
        hidden_size % _AITER_DETERMINISTIC_MOE_HIDDEN_MULTIPLE == 0
        and max(hidden_size, intermediate_size) <= _AITER_DETERMINISTIC_MOE_MAX_COLS
        # padded output columns are stored only with a stage-2 bias
        and not (hidden_pad > 0 and not has_b2)
        and not (intermediate_pad > 0 and has_b2 and not has_b13)
        # each weight is addressed through one 32-bit buffer descriptor
        and max_weight_bytes <= FHMOE_BUFFER_MAX_BYTES
    )


def deterministic_inference_enabled() -> bool:
    """Whether the server runs --enable-deterministic-inference; False for a runner
    driven without one (kernel tests, tools), which publishes no exec namespace."""
    return (
        get_context().is_config_namespace_published("exec")
        and get_exec().deterministic.enable_deterministic_inference
    )


def _max_prefill_batch_tokens() -> int:
    """Tokens of the server's largest prefill batch, the chunks of all attention-DP ranks together; 0 without a server
    or a bound."""
    if not get_context().is_config_namespace_published("schedule"):
        return 0
    return max_prefill_buffer_tokens() * deployment_attn_dp_size()


def _use_aiter_deterministic_moe(
    config: MoeRunnerConfig,
    quant_info: AiterMoeQuantInfo,
    *,
    gate_mode: Optional[str],
    a1_scale: Optional[torch.Tensor],
    output_dtype: torch.dtype,
    stage2_scatter: Optional[torch.Tensor],
) -> bool:
    """Whether to run these experts with AITER's fused_moe(deterministic=True).

    That option uses one fixed configuration with no atomics and no split-K, so a
    token's result does not depend on its batch. It runs MXFP4 SwiGLU and gated SiLU
    experts preshuffled gate/up-interleaved, with bf16 output, activations it
    quantizes itself and no expert-parallel masking; other experts keep the
    default path.
    """
    if not (
        quant_info.quant_type == AiterQuantType.PER_1X32
        and gate_mode is not None
        and a1_scale is None
        and quant_info.a2_scale is None
        and stage2_scatter is None
        and quant_info.expert_mask is None
        and not quant_info.doweight_stage1
        and output_dtype == torch.bfloat16
        and deterministic_inference_enabled()
        and is_gfx95_supported()
    ):
        return False
    from aiter import dtypes
    from aiter.ops.flydsl.moe_common import GateMode

    return (
        quant_info.w13_weight.dtype == dtypes.fp4x2
        and gate_mode == GateMode.INTERLEAVE.value
        and aiter_deterministic_moe_covers(config)
        and aiter_deterministic_moe_fits(
            quant_info.w13_weight,
            quant_info.w2_weight,
            hidden_pad=quant_info.hidden_pad,
            intermediate_pad=quant_info.intermediate_pad,
            has_b13=quant_info.b13 is not None,
            has_b2=quant_info.b2 is not None,
        )
    )


class AiterRunnerCore(MoeRunnerCore):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from sglang.kernels.ops.moe.moe_sorting_small import (
            apply_aiter_small_moe_sort_patch,
        )

        apply_aiter_small_moe_sort_patch()

    def run(
        self,
        runner_input: AiterRunnerInput,
        quant_info: AiterMoeQuantInfo,
        running_state: dict,
        hooks: Optional[Any] = None,
    ) -> AiterRunnerOutput:
        if (
            self.config.activation == "relu2"
            and not self.config.is_gated
            and quant_info.quant_type == AiterQuantType.PER_1X32
        ):
            return self._run_relu2_routes(runner_input, quant_info)

        if self.config.no_combine and not _aiter_fused_moe_supports_no_combine():
            raise NotImplementedError(
                "no_combine=True requested but the installed aiter.fused_moe does "
                "not accept a `no_combine` kwarg. Install an aiter build that "
                "supports fused_moe no_combine output."
            )

        if runner_input.hidden_states.shape[0] == 0:
            if self.config.no_combine:
                topk = runner_input.topk_ids.shape[-1]
                hidden_size = runner_input.hidden_states.shape[-1]
                return AiterRunnerOutput(
                    hidden_states=runner_input.hidden_states.new_empty(
                        (0, topk, hidden_size)
                    )
                )
            return AiterRunnerOutput(hidden_states=runner_input.hidden_states)

        from aiter.fused_moe import fused_moe

        a1_scale = (
            runner_input.a1_scale
            if runner_input.a1_scale is not None
            else quant_info.a13_scale
        )

        is_gfx95 = is_gfx95_supported()
        extra: dict = {}
        if quant_info.fused_moe_kwargs:
            extra.update(quant_info.fused_moe_kwargs)
        if runner_input.num_local_tokens is not None:
            extra["num_local_tokens"] = runner_input.num_local_tokens
        if runner_input.output_dtype is not None:
            extra["dtype"] = runner_input.output_dtype
        if self.config.activation == "situ":
            from aiter.ops.flydsl.moe_common import GateMode

            # gfx95, gfx1250: a GU-interleaved w13 passes INTERLEAVE in fused_moe_kwargs
            if not ((is_gfx95 or is_gfx1250_supported()) and "gate_mode" in extra):
                extra["gate_mode"] = GateMode.SEPARATED.value
            if self.config.gemm1_alpha is not None:
                extra["beta"] = float(self.config.gemm1_alpha)
            if self.config.gemm1_clamp_limit is not None:
                extra["linear_beta"] = float(self.config.gemm1_clamp_limit)
        elif is_gfx95 and quant_info.swiglu_limit > 0 and "gate_mode" in extra:
            extra["swiglu_limit"] = quant_info.swiglu_limit
        elif quant_info.swiglu_limit > 0:
            # GateMode is only needed for the gpt-oss MXFP4 swiglu_limit path.
            # Import lazily so models that don't use it (e.g. DeepSeek-V3 fp8,
            # swiglu_limit==0) still run on aiter builds where this module
            # lives elsewhere / is absent.
            from aiter.ops.flydsl.moe_common import GateMode

            # a gate_mode from fused_moe_kwargs wins; else gfx95 honors the weight layout,
            # and SGLANG_USE_AITER_MOE_GU_ITLV=0 selects SEPARATED (gpt-oss MXFP4 layout)
            extra.setdefault(
                "gate_mode",
                (
                    GateMode.INTERLEAVE.value
                    if (not is_gfx95 or self.config.gate_up_interleaved)
                    and envs.SGLANG_USE_AITER_MOE_GU_ITLV.get()
                    else GateMode.SEPARATED.value
                ),
            )
            extra["swiglu_limit"] = quant_info.swiglu_limit
        if _use_aiter_deterministic_moe(
            self.config,
            quant_info,
            gate_mode=extra.get("gate_mode"),
            a1_scale=a1_scale,
            output_dtype=extra.get("dtype", runner_input.hidden_states.dtype),
            stage2_scatter=extra.get("stage2_scatter"),
        ):
            from aiter import dtypes

            extra["deterministic"] = True
            # Deterministic mode takes one activation dtype for every token
            # count from the caller: MXFP8.
            extra["quant_dtype_a"] = dtypes.fp8
        if self.config.no_combine:
            extra["no_combine"] = True
        elif (
            "output" not in extra
            and extra.get("stage2_scatter") is None
            and _aiter_fused_moe_supports_output()
        ):
            # Pass MORI EPv2's arena view when set, else a matching published buffer.
            output = runner_input.output
            if output is None:
                output = zero_copy_context.get_moe_output_spec(
                    torch.Size(
                        (
                            runner_input.hidden_states.shape[0],
                            quant_info.w2_weight.shape[1],
                        )
                    ),
                    (
                        runner_input.output_dtype
                        if runner_input.output_dtype is not None
                        else runner_input.hidden_states.dtype
                    ),
                    runner_input.hidden_states.device,
                )
            if output is not None:
                extra["output"] = output
        extra["moe_sorting_dispatch_policy"] = _MOE_SORTING_DISPATCH_POLICY

        # gfx950 small-M MXFP4 kernel (on by default, SGLANG_ROCM_SMALLM_MOE=0 disables): same layouts as aiter, bf16 activations.
        if (
            _SMALLM_MOE_ON
            and quant_info.w13_weight.element_size() == 1
            and not quant_info.fp8_activations
            and not extra.get("deterministic")
        ):
            from sglang.kernels.ops.moe import smallm_moe_gfx950 as _smallm

            try:
                if (
                    _smallm.smallm_moe_supported(
                        runner_input.hidden_states,
                        quant_info.w13_weight,
                        quant_info.w2_weight,
                        runner_input.topk_ids,
                        quant_info.expert_mask,
                        quant_info.doweight_stage1,
                        self.config.activation == "silu",
                        quant_info.b13 is not None or quant_info.b2 is not None,
                        a1_scale,
                        quant_info.w13_scale,
                        quant_info.w2_scale,
                    )
                    and not extra.get("no_combine")
                    and runner_input.num_local_tokens is None
                ):
                    out = _smallm.smallm_moe_fwd(
                        runner_input.hidden_states,
                        quant_info.w13_weight,
                        quant_info.w2_weight,
                        runner_input.topk_weights,
                        runner_input.topk_ids,
                        quant_info.w13_scale,
                        quant_info.w2_scale,
                        swiglu_limit=quant_info.swiglu_limit,
                    )
                    if out is not None:
                        return AiterRunnerOutput(hidden_states=out)
            except _smallm.SmallMMoeUnavailable:
                pass

        if (
            quant_info.fp8_activations
            and is_gfx95
            and (
                runner_input.hidden_states.dtype == torch.bfloat16
                or runner_input.a1_scale is not None
            )
        ):
            from aiter import dtypes
            from aiter.ops.flydsl.moe_common import GateMode

            # aiter's A8W4 kernels take interleaved gate/up rows only
            if extra.get("gate_mode") == GateMode.INTERLEAVE.value:
                extra.setdefault("quant_dtype_a", dtypes.fp8)

        activation = extra.pop("activation", None) if is_gfx95 else None
        if activation is None:
            activation = _aiter_activation(self.config)

        # gfx950 decode gate/up + down GEMMs for block-scale FP8 at per-rank intermediate 256
        # (on by default, SGLANG_ROCM_MOE_DECODE_I256=0 disables):
        if (
            _MOE_DECODE_I256_ON
            and is_gfx95
            and quant_info.w2_weight.dtype == torch.float8_e4m3fn
            and not quant_info.fp8_activations
        ):
            from sglang.kernels.ops.moe import decode_i256_gfx950 as _dec256

            try:
                if _dec256.decode_i256_supported(
                    runner_input.hidden_states,
                    quant_info.w13_weight,
                    quant_info.w2_weight,
                    runner_input.topk_weights,
                    runner_input.topk_ids,
                    quant_info.w13_scale,
                    quant_info.w2_scale,
                    a1_scale,
                    quant_info.a2_scale,
                    quant_info.expert_mask,
                    quant_info.doweight_stage1,
                    quant_info.b13 is not None or quant_info.b2 is not None,
                    bool(quant_info.hidden_pad or quant_info.intermediate_pad),
                    runner_input.num_local_tokens,
                    _aiter_quant_type(runner_input.quant_type),
                    activation,
                    extra,
                ):
                    out = _dec256.fused_moe_decode_i256(
                        runner_input.hidden_states,
                        quant_info.w13_weight,
                        quant_info.w2_weight,
                        runner_input.topk_weights,
                        runner_input.topk_ids,
                        quant_info.w13_scale,
                        quant_info.w2_scale,
                        extra,
                    )
                    if out is not None:
                        return AiterRunnerOutput(hidden_states=out)
            except _dec256.DecodeI256Unavailable:
                pass

        # gfx950 prefill GEMMs for block-scale FP8 (on by default, SGLANG_ROCM_MOE_DOWN_PREFILL=0 disables):
        # aiter still sorts the routes. The last slot of every token has to be the fused shared expert.
        if (
            _MOE_DOWN_PREFILL_ON
            and is_gfx95
            and quant_info.w2_weight.dtype == torch.float8_e4m3fn
            and not quant_info.fp8_activations
            and self.config.num_fused_shared_experts == 1
        ):
            from sglang.kernels.ops.moe import down_prefill_gfx950 as _down

            try:
                if _down.down_prefill_supported(
                    runner_input.hidden_states,
                    quant_info.w13_weight,
                    quant_info.w2_weight,
                    runner_input.topk_ids,
                    quant_info.w2_scale,
                    quant_info.expert_mask,
                    quant_info.doweight_stage1,
                    quant_info.b13 is not None or quant_info.b2 is not None,
                    bool(quant_info.hidden_pad or quant_info.intermediate_pad),
                    extra,
                ):
                    out = _down.fused_moe_down_prefill(
                        runner_input.hidden_states,
                        quant_info.w13_weight,
                        quant_info.w2_weight,
                        runner_input.topk_weights,
                        runner_input.topk_ids,
                        _aiter_quant_type(runner_input.quant_type),
                        activation,
                        quant_info.w13_scale,
                        quant_info.w2_scale,
                        a1_scale,
                        quant_info.a2_scale,
                        extra,
                        max_tokens=_max_prefill_batch_tokens(),
                    )
                    if out is not None:
                        return AiterRunnerOutput(hidden_states=out)
            except _down.DownPrefillUnavailable:
                pass

        output = fused_moe(
            hidden_states=runner_input.hidden_states,
            w1=quant_info.w13_weight,
            w2=quant_info.w2_weight,
            topk_weight=runner_input.topk_weights,
            topk_ids=runner_input.topk_ids,
            quant_type=_aiter_quant_type(runner_input.quant_type),
            activation=activation,
            w1_scale=quant_info.w13_scale,
            w2_scale=quant_info.w2_scale,
            a1_scale=a1_scale,
            a2_scale=quant_info.a2_scale,
            bias1=quant_info.b13,
            bias2=quant_info.b2,
            expert_mask=quant_info.expert_mask,
            doweight_stage1=quant_info.doweight_stage1,
            hidden_pad=quant_info.hidden_pad,
            intermediate_pad=quant_info.intermediate_pad,
            **extra,
        )
        return AiterRunnerOutput(hidden_states=output)

    def _run_relu2_routes(
        self, runner_input: AiterRunnerInput, quant_info: AiterMoeQuantInfo
    ) -> AiterRunnerOutput:
        """Non-gated ReLU² MXFP4 experts (Ergo): one unweighted row per route.

        The caller normalizes every route with its expert's scale before the weighted
        top-k sum, so the sum cannot happen inside the GEMM and ``no_combine`` is required.
        """
        if not self.config.no_combine:
            raise NotImplementedError(
                "AITER ReLU² MXFP4 experts return one row per route; the model must "
                "combine them (no_combine=True)."
            )
        hidden_states = runner_input.hidden_states
        if hidden_states.shape[0] == 0:
            return AiterRunnerOutput(
                hidden_states=hidden_states.new_empty(
                    (0, runner_input.topk_ids.shape[-1], hidden_states.shape[-1])
                )
            )
        if (
            hidden_states.dtype != torch.bfloat16
            or quant_info.b13 is not None
            or quant_info.b2 is not None
            or runner_input.a1_scale is not None
            or quant_info.hidden_pad
            or quant_info.intermediate_pad
        ):
            raise NotImplementedError(
                "AITER ReLU² MXFP4 experts need bf16 activations, no bias and no "
                "hidden/intermediate padding."
            )
        from sglang.kernels.ops.moe.ergo_relu2_routes import relu2_mxfp4_routes

        routes = relu2_mxfp4_routes(
            hidden_states.contiguous(),
            quant_info.w13_weight,
            quant_info.w2_weight,
            quant_info.w13_scale,
            quant_info.w2_scale,
            runner_input.topk_ids,
            quant_info.expert_mask,
        )
        return AiterRunnerOutput(hidden_states=routes)

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.AITER


# ---------------------------------------------------------------------------
# Pre-permute: dispatch_output -> AiterRunnerInput
# ---------------------------------------------------------------------------


@register_pre_permute("standard", "aiter")
def pre_permute_standard_to_aiter(
    dispatch_output: StandardDispatchOutput,
    quant_info: AiterMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> AiterRunnerInput:
    hidden_states = dispatch_output.hidden_states
    topk_weights, topk_ids, _ = dispatch_output.topk_output
    topk_weights = topk_weights.to(torch.float32)

    if runner_config.apply_router_weight_on_input and not quant_info.doweight_stage1:
        # Pre-scale at the Python level for kernels that don't honor doweight_stage1.
        assert topk_weights.dim() == 2 and topk_weights.shape[-1] == 1, (
            "apply_router_weight_on_input requires topk=1"
        )
        hidden_states = hidden_states * topk_weights.to(hidden_states.dtype)
        topk_weights = torch.ones_like(topk_weights)

    # MXFP8 rows (fp8 + group-32 e8m0 scales) take aiter's activation passthrough.
    mxfp8_scale = dispatch_output.hidden_states_scale
    mxfp8_rows = (
        mxfp8_scale is not None
        and quant_info.quant_type == AiterQuantType.PER_1X32
        and hidden_states.element_size() == 1
        and mxfp8_scale.dtype == torch.float8_e8m0fnu
    )
    return AiterRunnerInput(
        hidden_states=hidden_states,
        topk_ids=topk_ids.to(torch.int32),
        topk_weights=topk_weights,
        quant_type=quant_info.quant_type,
        a1_scale=mxfp8_scale if mxfp8_rows else None,
        output_dtype=torch.bfloat16 if mxfp8_rows else None,
    )


def _is_mori_dispatch_output(dispatch_output: Any) -> bool:
    # MORI EP dispatch outputs carry the origin_topk_* tensors for combine,
    # which the standard DeepEP outputs lack.
    return hasattr(dispatch_output, "origin_topk_ids")


class AiterDispatchFormat(str, Enum):
    """What the dispatcher should send, i.e. what AITER's MoE will consume.
    BF16 doubles as "unknown": the receive path always accepts it."""

    FP8 = "fp8"  # fp8 + fp32 scale per 128
    MXFP8 = "mxfp8"  # fp8 + e8m0 scale per 32
    MXFP4 = "mxfp4"  # fp4x2 + e8m0 scale per 32
    BF16 = "bf16"


class AiterDispatchChoice(NamedTuple):
    format: AiterDispatchFormat
    reason: str
    # Worth a warning: config can lift it. The rest follow from hardware or model.
    actionable: bool = False


@functools.cache
def _aiter_dispatch_dtype_api():
    """AITER's `resolve_activation_dtype`, on builds that expose it."""
    try:
        from aiter import dtypes
        from aiter.fused_moe import resolve_activation_dtype
        from aiter.ops.flydsl.moe_common import GateMode
    except ImportError:
        return None

    # (quant type, dtype AITER resolves to) -> wire format. Both fp8 rows carry
    # the same payload and differ only in scale layout, which is why the quant
    # type has to be part of the key. Both fp8 variants appear because AITER
    # returns the weight dtype itself for per_1x128. Anything absent -- per_Token
    # fp8 above all -- has no MoRI format.
    fp8 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
    wire_format = {
        **{(AiterQuantType.PER_128X128, d): AiterDispatchFormat.FP8 for d in fp8},
        **{(AiterQuantType.PER_1X32, d): AiterDispatchFormat.MXFP8 for d in fp8},
        (AiterQuantType.PER_1X32, dtypes.fp4x2): AiterDispatchFormat.MXFP4,
    }
    return resolve_activation_dtype, GateMode, dtypes.bf16, wire_format


def resolve_aiter_dispatch_format(
    quant_type: Optional[AiterQuantType],
    weight_dtype: Optional[torch.dtype],
    runner_config: Optional[MoeRunnerConfig] = None,
    swiglu_limit: Optional[float] = None,
    gate_up_interleaved: Optional[bool] = None,
    use_mxfp8: bool = False,
) -> AiterDispatchChoice:
    """Which activation format AITER's fused_moe will consume for this layer.

    AITER's answer can depend on the token count M, but a dispatch format is
    fixed when the all-to-all buffers are sized, so M is not passed and AITER
    returns None wherever it would have mattered. Anything not committed to a
    format answers BF16, which the receive path always accepts.
    """
    if quant_type is None or weight_dtype is None:
        return AiterDispatchChoice(
            AiterDispatchFormat.BF16, "quant method did not report the MoE numerics"
        )

    api = _aiter_dispatch_dtype_api()
    if api is None:
        return AiterDispatchChoice(
            AiterDispatchFormat.BF16,
            "AITER does not expose resolve_activation_dtype; upgrade it to let "
            "the dispatch format follow what the MoE consumes",
            actionable=True,
        )
    resolve_activation_dtype, GateMode, aiter_bf16, wire_format = api

    if runner_config is None:
        return AiterDispatchChoice(
            AiterDispatchFormat.BF16, "quant method did not report the runner config"
        )
    swiglu_limit = aiter_swiglu_oai_limit(runner_config) or swiglu_limit or 0.0
    interleave = (
        bool(swiglu_limit > 0)
        and (not is_gfx95_supported() or runner_config.gate_up_interleaved)
        and envs.SGLANG_USE_AITER_MOE_GU_ITLV.get()
    )
    if gate_up_interleaved is not None:
        interleave = gate_up_interleaved
    if runner_config.activation == "situ":
        interleave = False

    activation = _aiter_activation(runner_config)
    if use_mxfp8 and is_gfx95_supported():
        from aiter import ActivationType

        activation = ActivationType.Swiglu

    q_dtype_a = resolve_activation_dtype(
        _aiter_quant_type(quant_type),
        weight_dtype,
        activation=activation,
        gate_mode=GateMode.INTERLEAVE if interleave else GateMode.SEPARATED,
    )
    if q_dtype_a is None:
        # bf16 where fp8 was wanted costs a quantize on the receive side; fp8
        # where bf16 was wanted raises, or returns garbage at small M.
        bound = int(os.getenv("AITER_BF16_FP8_MOE_BOUND", "256"))
        return AiterDispatchChoice(
            AiterDispatchFormat.BF16,
            "MoE activation dtype varies with batch size and a dispatch format "
            f"cannot (AITER_BF16_FP8_MOE_BOUND={bound}); set it to 0 to pin fp8 "
            "and allow mxfp8 dispatch",
            actionable=True,
        )
    if q_dtype_a == aiter_bf16:
        return AiterDispatchChoice(AiterDispatchFormat.BF16, "MoE consumes bf16")

    fmt = wire_format.get((quant_type, q_dtype_a))
    if fmt is None:
        return AiterDispatchChoice(
            AiterDispatchFormat.BF16,
            f"no MoRI wire format carries {q_dtype_a} for {quant_type.value}",
        )
    return AiterDispatchChoice(fmt, f"MoE consumes {q_dtype_a} ({quant_type.value})")


def _resolve_mori_quant_type(
    dispatch_a1_dtype: torch.dtype,
    dispatch_scale: Optional[torch.Tensor],
    weight_quant: AiterQuantType,
) -> AiterQuantType:
    """Pick the activation quant_type for AITER when the dispatch path may have
    pre-quantized hidden_states. Mirrors the original MoriEPMoE.run_moe_core
    decision tree."""
    is_fp8_quant = weight_quant in (
        AiterQuantType.PER_128X128,
        AiterQuantType.PER_TOKEN,
    )
    is_w4a4 = weight_quant == AiterQuantType.PER_1X32
    is_fp4_dispatch = dispatch_a1_dtype == torch.float4_e2m1fn_x2
    has_dispatch_scale = dispatch_scale is not None

    if is_w4a4:
        # W4A4 weights always run as per_1x32; FP8 dispatch is upscaled to BF16
        # before this point so dispatch_scale won't conflict.
        return AiterQuantType.PER_1X32
    if is_fp8_quant:
        return weight_quant
    # BF16 weights: lift to the dispatch-side quant type when scales are provided.
    if has_dispatch_scale and is_fp4_dispatch:
        return AiterQuantType.PER_1X32
    if has_dispatch_scale and not is_fp4_dispatch:
        return AiterQuantType.PER_128X128
    return AiterQuantType.NONE


def _pre_permute_deepep_to_aiter(
    dispatch_output: Union[
        DeepEPNormalDispatchOutput,
        DeepEPLLDispatchOutput,
        MoriEPNormalDispatchOutput,
        MoriEPLLDispatchOutput,
    ],
    quant_info: AiterMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> AiterRunnerInput:
    is_mori = _is_mori_dispatch_output(dispatch_output)

    hidden_states = dispatch_output.hidden_states
    topk_ids = dispatch_output.topk_ids.to(torch.int32)
    topk_weights = dispatch_output.topk_weights.to(torch.float32)
    a1_scale: Optional[torch.Tensor] = None
    num_local_tokens: Optional[torch.Tensor] = None
    output_dtype: Optional[torch.dtype] = None
    output: Optional[torch.Tensor] = None
    quant_type = quant_info.quant_type

    if is_mori:
        from sglang.kernels.ops.quantization.rocm_upscale import upscale, upscale_mxfp4

        a1_scale = dispatch_output.hidden_states_scale
        num_local_tokens = dispatch_output.num_recv_tokens_per_expert
        output_dtype = dispatch_output.out_dtype
        output = getattr(dispatch_output, "expert_output", None)
        mori_max = dispatch_output.recv_cap

        # Truncate dispatch tensors to the configured cap; MORI EP combine only
        # reads [0, totalRecvTokenNum), so the truncated result needs no
        # padding back. Slice the optional EPv2 output to the same row count,
        # retaining the physical arena and routing stride.
        if 0 < mori_max < hidden_states.shape[0]:
            hidden_states = hidden_states[:mori_max]
            if a1_scale is not None:
                a1_scale = a1_scale[:mori_max]
            topk_ids = topk_ids[:mori_max]
            topk_weights = topk_weights[:mori_max]
            if output is not None:
                output = output[:mori_max]

        # Upscale dispatched activations when there is no AITER kernel for the
        # weight/activation dtype pair.
        weight_quant = quant_info.quant_type
        is_fp8_quant = weight_quant in (
            AiterQuantType.PER_128X128,
            AiterQuantType.PER_TOKEN,
        )
        is_w4a4 = weight_quant == AiterQuantType.PER_1X32
        is_fp4_dispatch = hidden_states.dtype == torch.float4_e2m1fn_x2

        # INTERLEAVE makes AITER consume bf16/fp8 activations instead of the
        # packed FP4 payload, including unclamped models whose quant method
        # supplies the effective gate mode explicitly.
        gate_mode = (quant_info.fused_moe_kwargs or {}).get("gate_mode")
        swiglu_interleave = (
            str(getattr(gate_mode, "value", gate_mode)).lower() == "interleave"
            if gate_mode is not None
            else quant_info.swiglu_limit > 0
            and get_bool_env_var("SGLANG_USE_AITER_MOE_GU_ITLV", "true")
        )

        # MXFP8 dispatch already carries fp8 data with group-32 e8m0 scales,
        # which is what per_1x32 wants, so hand it straight to fused_moe. Only
        # fp8 dispatch's group-128/fp32 scales need the dequant round trip; it is
        # distinguishable by scale dtype (fp32 there, e8m0 here).
        is_mx_fp8_dispatch = (
            a1_scale is not None
            and a1_scale.dtype == torch.float8_e8m0fnu
            and not is_fp4_dispatch
        )
        if (
            is_w4a4
            and a1_scale is not None
            and not is_fp4_dispatch
            and not is_mx_fp8_dispatch
        ):
            # W4A4 weights with FP8 dispatch: dequant FP8->BF16 first; the
            # FP4 per_1x32 path needs BF16 input.
            hidden_states = upscale(
                hidden_states, a1_scale, num_local_tokens, output_dtype
            )
            a1_scale = None
        elif is_w4a4 and is_fp4_dispatch and a1_scale is not None and swiglu_interleave:
            # W4A4 weights + FP4 dispatch on the clamped-SwiGLU/INTERLEAVE
            # path: AITER expects a bf16/fp8 activation here, not fp4x2.
            # Dequant FP4->BF16 and let fused_moe re-quantize internally.
            hidden_states = upscale_mxfp4(
                hidden_states, a1_scale, num_local_tokens, output_dtype
            )
            a1_scale = None
        elif is_fp8_quant and is_fp4_dispatch and a1_scale is not None:
            # FP8 weights + FP4 dispatch: no kernel for the fp4x2/fp8 pair;
            # dequant FP4->BF16 and let fused_moe re-quantize to FP8.
            hidden_states = upscale_mxfp4(
                hidden_states, a1_scale, num_local_tokens, output_dtype
            )
            a1_scale = None

        quant_type = _resolve_mori_quant_type(
            hidden_states.dtype, a1_scale, weight_quant
        )

        running_state["aiter_combine_topk_ids"] = dispatch_output.origin_topk_ids
        running_state["aiter_combine_topk_weights"] = (
            dispatch_output.origin_topk_weights
        )
    else:
        # DeepEP marks invalid topk slots with idx == -1; AITER cannot accept
        # negative ids, so reroute them to the sink slot at index
        # num_local_experts (masked off by quant_info.expert_mask which has
        # shape (num_local_experts + 1,)).
        topk_ids = torch.where(
            topk_ids == -1,
            torch.full_like(topk_ids, runner_config.num_local_experts),
            topk_ids,
        )
        running_state["aiter_combine_topk_ids"] = dispatch_output.topk_ids
        running_state["aiter_combine_topk_weights"] = dispatch_output.topk_weights

    running_state["aiter_combine_is_mori"] = is_mori

    return AiterRunnerInput(
        hidden_states=hidden_states,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        quant_type=quant_type,
        a1_scale=a1_scale,
        num_local_tokens=num_local_tokens,
        output_dtype=output_dtype,
        output=output,
    )


register_pre_permute("deepep_normal", "aiter")(_pre_permute_deepep_to_aiter)
register_pre_permute("deepep_ll", "aiter")(_pre_permute_deepep_to_aiter)


# ---------------------------------------------------------------------------
# Post-permute: AiterRunnerOutput -> CombineInput
# ---------------------------------------------------------------------------


@register_post_permute("aiter", "standard")
def post_permute_aiter_to_standard(
    runner_output: AiterRunnerOutput,
    quant_info: AiterMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> StandardCombineInput:
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    return StandardCombineInput(hidden_states=runner_output.hidden_states)


def _post_permute_aiter_to_deepep(
    runner_output: AiterRunnerOutput,
    running_state: dict,
    is_normal: bool,
) -> CombineInput:
    if running_state.get("aiter_combine_is_mori"):
        from sglang.srt.layers.moe.token_dispatcher.moriep import (
            MoriEPLLCombineInput,
            MoriEPNormalCombineInput,
        )

        cls = MoriEPNormalCombineInput if is_normal else MoriEPLLCombineInput
    else:
        from sglang.srt.layers.moe.token_dispatcher.deepep import (
            DeepEPLLCombineInput,
            DeepEPNormalCombineInput,
        )

        cls = DeepEPNormalCombineInput if is_normal else DeepEPLLCombineInput

    return cls(
        hidden_states=runner_output.hidden_states,
        topk_ids=running_state["aiter_combine_topk_ids"],
        topk_weights=running_state["aiter_combine_topk_weights"],
    )


@register_post_permute("aiter", "deepep_normal")
def post_permute_aiter_to_deepep_normal(
    runner_output: AiterRunnerOutput,
    quant_info: AiterMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> CombineInput:
    return _post_permute_aiter_to_deepep(runner_output, running_state, is_normal=True)


@register_post_permute("aiter", "deepep_ll")
def post_permute_aiter_to_deepep_ll(
    runner_output: AiterRunnerOutput,
    quant_info: AiterMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> CombineInput:
    return _post_permute_aiter_to_deepep(runner_output, running_state, is_normal=False)
