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
# ==============================================================================
"""Generic FlashInfer MegaMOE backend (moe_ep.MoEEpMegaLayer).

Wraps FlashInfer's fused EP all-to-all + expert-compute mega kernel so it can
be selected as a model-agnostic MoE runner backend through the standard
FusedMoE dispatch -> run_moe_core -> combine flow. The mega kernel does its EP
communication internally via the deep_gemm symmetric buffer, so the dispatcher
and combine stay pure no-ops; this module owns the layer build + forward.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.flashinfer_megamoe_autotune import (
    MegaMoeTunedForward,
    forward_megamoe,
)
from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    register_fused_func,
)

logger = logging.getLogger(__name__)


def _format_megakernel_config(config: Any) -> str:
    """Readable one-line repr of a mega kernel config.

    The config dataclasses carry per-expert tensor fields (e.g. fc1_alpha /
    fc2_alpha / fc1_norm_const); their default repr dumps every element, so
    abbreviate tensors to shape/dtype/device instead.
    """
    import dataclasses

    if not dataclasses.is_dataclass(config):
        return repr(config)

    parts = []
    for field, value in zip(dataclasses.fields(config), dataclasses.astuple(config)):
        if isinstance(value, torch.Tensor):
            value = (
                f"Tensor(shape={tuple(value.shape)}, dtype={value.dtype}, "
                f"device={value.device})"
            )
        else:
            value = repr(value)
        parts.append(f"{field.name}={value}")
    return f"{type(config).__name__}({', '.join(parts)})"


if TYPE_CHECKING:
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.token_dispatcher import (
        DispatchOutput,
        StandardCombineInput,
    )


@contextmanager
def _capture_safe_ue8m0_pack() -> Generator[None, None, None]:
    """Make deep_gemm's UE8M0 scale packing safe under CUDA graph capture.

    The deep_gemm mega staging path (block-FP8 models such as DeepSeek-V4-Flash)
    runs ``per_token_cast_to_fp8(..., use_packed_ue8m0=True)`` on every forward,
    which calls ``deep_gemm.utils.math.pack_ue8m0_to_int``. Its upstream
    implementation carries two debug assertions::

        assert (x_int >= 0).all() and (x_int & 0x7fffff == 0).all()

    ``.all()`` forces a device->host sync, which is illegal while a CUDA graph is
    capturing. Replace the helper only around the mega forward that runs during
    capture, then restore the exact upstream function.

    TODO(deepseek-ai/DeepGEMM#414): remove once upstream provides a capture-safe
    helper: https://github.com/deepseek-ai/DeepGEMM/issues/414
    """
    if not torch.cuda.is_available() or not torch.cuda.is_current_stream_capturing():
        yield
        return

    try:
        import deep_gemm.utils.math as _dgm
    except ImportError:
        # deep_gemm is only needed by the block-FP8 mega path; NVFP4/MXFP8 mega
        # runs on cutedsl and does not import it. Nothing to patch here.
        yield
        return

    def _pack_ue8m0_to_int(x: torch.Tensor) -> torch.Tensor:
        x_int = x.view(torch.int)
        return (x_int >> 23).to(torch.uint8).view(torch.int)

    original = _dgm.pack_ue8m0_to_int
    _dgm.pack_ue8m0_to_int = _pack_ue8m0_to_int
    try:
        yield
    finally:
        _dgm.pack_ue8m0_to_int = original


@dataclass
class FlashInferMegaMoeQuantInfo(MoeQuantInfo):
    mega: Any
    mega_forward: Callable[[Any, Any], torch.Tensor] | None = None
    fc1_alpha: torch.Tensor | None = None
    fc2_alpha: torch.Tensor | None = None
    fc1_norm_const: torch.Tensor | None = None
    apply_routed_scaling_factor: bool = False

    def __post_init__(self) -> None:
        if self.mega_forward is None:
            self.mega_forward = forward_megamoe


def _forward_megamoe_bucketed(mega: Any, tensors: Any) -> torch.Tensor:
    # The row bucket must match on every EP rank; the DP token counts are global,
    # so no per-call routing exchange (host sync) is needed and graphs can capture it.
    from sglang.srt.layers.dp_attention import get_dp_global_num_tokens

    counts = get_dp_global_num_tokens()
    if counts is None:
        raise RuntimeError(
            "FlashInfer SM120 MegaMOE requires the DP-attention token counts "
            "of the current step."
        )
    # The cake kernel takes int64 expert ids; -1 marks a padded row.
    tensors.topk_ids = tensors.topk_ids.to(torch.int64)
    mega.stage_inputs(tensors, compile_tokens_per_rank=max(counts, default=0))
    return mega.compute_staged(output=None)


def _resolve_max_tokens_per_rank() -> int:
    """Per-rank symmetric-buffer sizing for the mega kernel.

    Honors the explicit env override; otherwise derives the largest per-(DP)rank
    token count a single MoE forward can route (same bound the cutedsl A2A path
    uses), falling back to 1024 if it cannot be determined.
    """
    configured = envs.SGLANG_FLASHINFER_MEGAMOE_MAX_TOKENS_PER_RANK.get()
    if configured > 0:
        return configured

    from sglang.srt.runtime_context import cutedsl_moe_max_num_tokens

    derived = cutedsl_moe_max_num_tokens()
    return derived if derived > 0 else 1024


def _resolve_decode_max_tokens_per_rank(max_tokens_per_rank: int) -> int:
    """Capacity of the optional decode-only workspace; 0 means none."""
    configured = envs.SGLANG_FLASHINFER_MEGAMOE_DECODE_MAX_TOKENS_PER_RANK.get()
    if configured == 0:
        return 0
    if not 0 < configured < max_tokens_per_rank:
        raise ValueError(
            "SGLANG_FLASHINFER_MEGAMOE_DECODE_MAX_TOKENS_PER_RANK="
            f"{configured} must be 0 (off) or below the main MegaMoE capacity "
            f"of {max_tokens_per_rank} tokens per rank."
        )
    return configured


def resolve_flashinfer_megamoe_combine_dtype() -> str:
    combine_dtype = envs.SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE.get().strip().lower()
    if combine_dtype not in ("bf16", "mxfp8", "nvfp4"):
        raise ValueError(
            "SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE must be one of "
            f"'bf16', 'mxfp8', or 'nvfp4', got {combine_dtype!r}."
        )
    if (
        combine_dtype != "bf16"
        and envs.SGLANG_FLASHINFER_MEGAMOE_IN_KERNEL_FC2_REDUCE.get()
    ):
        raise ValueError(
            "SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE="
            f"{combine_dtype!r} is incompatible with "
            "SGLANG_FLASHINFER_MEGAMOE_IN_KERNEL_FC2_REDUCE=1."
        )
    return combine_dtype


def _layer_ep_world_rank(layer: FusedMoE) -> tuple[int, int]:
    world_size = int(layer.moe_ep_size)
    rank = int(layer.moe_ep_rank)
    if world_size <= 0:
        raise ValueError(f"moe_ep_size must be positive, got {world_size}.")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"moe_ep_rank must be in [0, {world_size}), got {rank}.")
    return world_size, rank


def _scalar_float(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().to(torch.float32).max())
    return float(value)


def _local_expert_vector(value: torch.Tensor, num_local_experts: int) -> torch.Tensor:
    value = value.detach().to(torch.float32)
    if value.dim() == 0:
        return value.expand(num_local_experts).contiguous()
    if value.shape != (num_local_experts,):
        raise ValueError(
            f"expected per-local-expert vector of shape ({num_local_experts},), "
            f"got {tuple(value.shape)}"
        )
    return value.contiguous()


def _validate_nvfp4_fc1_alpha(layer: FusedMoE) -> None:
    """MegaMOE reuses ``g1_alphas`` as fc1_alpha; the kernel takes one alpha per
    expert, so the gate and up FC1 alphas must agree."""
    if not layer.moe_runner_config.is_gated:
        return
    gate_alpha = _local_expert_vector(layer.g1_alphas, layer.num_local_experts)
    up_alpha = _local_expert_vector(layer.g1_alphas_up, layer.num_local_experts)
    if not torch.allclose(gate_alpha, up_alpha):
        raise ValueError(
            "FlashInfer NVFP4 MegaMOE requires matching gate/up FC1 alpha "
            "values because the kernel accepts one alpha per expert."
        )


def _bind_transformed_weights(
    layer: FusedMoE,
    transformed_weights: Any,
    *,
    w13_scale_name: str,
    w2_scale_name: str,
) -> None:
    from sglang.srt.layers.utils.common import copy_or_rebind_param

    (w13_weight, w13_scale), (w2_weight, w2_scale) = transformed_weights
    copy_or_rebind_param(layer, "w13_weight", w13_weight)
    copy_or_rebind_param(layer, w13_scale_name, w13_scale)
    copy_or_rebind_param(layer, "w2_weight", w2_weight)
    copy_or_rebind_param(layer, w2_scale_name, w2_scale)


def _init_flashinfer_megamoe_layer_state(layer: FusedMoE) -> None:
    layer._flashinfer_megamoe_layer = None
    layer._flashinfer_megamoe_forward = None
    layer._flashinfer_megamoe_input_norm_const = None
    layer._flashinfer_megamoe_cake_weights = None


def _get_or_init_flashinfer_megamoe_layer_state(layer: FusedMoE) -> Any:
    if not hasattr(layer, "_flashinfer_megamoe_layer"):
        _init_flashinfer_megamoe_layer_state(layer)
    return layer._flashinfer_megamoe_layer


def _ensure_flashinfer_megamoe_layer(
    layer: FusedMoE,
    *,
    megakernel_config: Any,
    w13_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    with_decode_workspace: bool = False,
    transformed_weights: Any = None,
    bucketed_forward: bool = False,
) -> Any:
    mega = _get_or_init_flashinfer_megamoe_layer_state(layer)
    if mega is not None:
        return mega

    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpMegaLayer,
    )

    if transformed_weights is None:
        transformed_weights = (
            (layer.w13_weight.data, w13_scale.data),
            (layer.w2_weight.data, w2_scale.data),
        )
    world_size, rank = _layer_ep_world_rank(layer)

    max_tokens_per_rank = _resolve_max_tokens_per_rank()
    logger.debug(
        "FlashInfer MegaMOE layer[%s] build: megakernel_config=%s "
        "(world_size=%d, num_experts=%d, max_tokens_per_rank=%d, hidden_size=%d)",
        layer.layer_id,
        _format_megakernel_config(megakernel_config),
        world_size,
        layer.num_experts,
        max_tokens_per_rank,
        layer.hidden_size,
    )

    process_group = None
    if world_size > 1:
        from sglang.srt.runtime_context import get_parallel

        process_group = get_parallel().moe_ep_group.device_group
    bootstrap = BootstrapConfig(
        world_size=world_size,
        rank=rank,
        device=torch.cuda.current_device(),
        process_group=process_group,
    )
    fleet_params = FleetParams(
        num_experts=layer.num_experts,
        max_tokens_per_rank=max_tokens_per_rank,
        token_hidden_size=layer.hidden_size,
    )
    backend = MegaConfig(
        megakernel=megakernel_config,
        preprocess_weights=False,
        transformed_weights=transformed_weights,
    )
    mega = MoEEpMegaLayer(
        bootstrap=bootstrap,
        fleet_params=fleet_params,
        # weights already preprocessed in prepare_*; with transformed_weights set
        # the kernel never reads `weights` (see MoEEpMegaLayer), so pass None.
        weights=None,
        backend=backend,
    )
    layer._flashinfer_megamoe_layer = mega
    if bucketed_forward:
        # One workspace serves every bucket; startup tuning would build one
        # compiled kernel and NCCL window set per profiled capacity.
        layer._flashinfer_megamoe_forward = _forward_megamoe_bucketed
    elif hasattr(megakernel_config, "knobs"):
        layer._flashinfer_megamoe_forward = MegaMoeTunedForward(
            bootstrap,
            fleet_params,
            backend,
            decode_max_tokens_per_rank=(
                _resolve_decode_max_tokens_per_rank(max_tokens_per_rank)
                if with_decode_workspace
                else 0
            ),
        )
    else:
        layer._flashinfer_megamoe_forward = forward_megamoe
    return mega


def ensure_fp4_moe_layer_for_flashinfer_megamoe(layer: FusedMoE) -> Any:
    mega = _get_or_init_flashinfer_megamoe_layer_state(layer)
    if mega is not None:
        return mega

    if _uses_sm120_cake():
        return _ensure_flashinfer_megamoe_layer(
            layer,
            megakernel_config=_sm120_cake_megamoe_config(layer),
            transformed_weights=layer._flashinfer_megamoe_cake_weights,
            bucketed_forward=True,
        )

    if _uses_mxfp4_w4a4(layer):
        from flashinfer.moe_ep import Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig

        return _ensure_flashinfer_megamoe_layer(
            layer,
            megakernel_config=Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig(
                intermediate_size=layer.intermediate_size_per_partition,
                top_k=layer.top_k,
                gate_up_clamp=layer.moe_runner_config.swiglu_limit,
            ),
            # FlashInfer's own tensors; the layer's parameters are byte views
            # of them (see _prepare_mxfp4_w4a4_weights).
            transformed_weights=layer._flashinfer_megamoe_mxfp4_weights,
        )

    from flashinfer.moe_ep import DeepGemmMegaMoeConfig

    return _ensure_flashinfer_megamoe_layer(
        layer,
        megakernel_config=DeepGemmMegaMoeConfig(
            intermediate_size=layer.intermediate_size_per_partition,
            top_k=layer.top_k,
            activation_clamp=layer.moe_runner_config.swiglu_limit,
        ),
        w13_scale=layer.w13_weight_scale_inv,
        w2_scale=layer.w2_weight_scale_inv,
    )


def _nvfp4_megamoe_activation_kwargs(config: MoeRunnerConfig) -> dict[str, Any]:
    if config.is_gated and config.activation == "silu":
        return {"activation": "swiglu", "gate_up_clamp": config.swiglu_limit}
    if config.is_gated and config.activation == "situ":
        # Kimi K3 stores SiTU's tanh constants in the existing GEMM1 fields.
        # The up-branch tanh scale is not a SwiGLU hard-clamp limit.
        return {
            "activation": "situ",
            "situ_beta": config.gemm1_alpha,
            "situ_linear_beta": config.gemm1_clamp_limit,
            "gate_up_clamp": None,
        }
    raise ValueError("FlashInfer NVFP4 MegaMOE only supports gated SiLU or SiTU.")


def ensure_nvfp4_moe_layer_for_flashinfer_megamoe(layer: FusedMoE) -> Any:
    mega = _get_or_init_flashinfer_megamoe_layer_state(layer)
    if mega is not None:
        return mega

    activation_kwargs = _nvfp4_megamoe_activation_kwargs(layer.moe_runner_config)
    if envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get():
        from flashinfer.moe_ep import Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig

        megakernel_config = Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
            intermediate_size=layer.intermediate_size_per_partition,
            top_k=layer.top_k,
            enable_in_kernel_fc2_reduce=envs.SGLANG_FLASHINFER_MEGAMOE_IN_KERNEL_FC2_REDUCE.get(),
            **activation_kwargs,
        )
    else:
        from flashinfer.moe_ep import Nvfp4CutedslMegaMoeConfig

        input_norm_const = layer._flashinfer_megamoe_input_norm_const
        if input_norm_const is None:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "FlashInfer NVFP4 MegaMOE layer must be initialized before "
                    "CUDA graph capture."
                )
            logger.warning(
                "FlashInfer NVFP4 MegaMOE layer[%s]: input_norm_const was not "
                "precomputed at weight-load time; computing it lazily now via a "
                "blocking device sync. This should only happen once per layer, "
                "but if it happens during warmup it will look like a stall.",
                layer.layer_id,
            )
            input_norm_const = _scalar_float(layer.w13_input_scale_quant)
            layer._flashinfer_megamoe_input_norm_const = input_norm_const

        megakernel_config = Nvfp4CutedslMegaMoeConfig(
            intermediate_size=layer.intermediate_size_per_partition,
            top_k=layer.top_k,
            apply_topk_in_fc1=True,
            enable_in_kernel_fc2_reduce=envs.SGLANG_FLASHINFER_MEGAMOE_IN_KERNEL_FC2_REDUCE.get(),
            combine_dtype=resolve_flashinfer_megamoe_combine_dtype(),
            input_norm_const=input_norm_const,
            **activation_kwargs,
        )

    return _ensure_flashinfer_megamoe_layer(
        layer,
        megakernel_config=megakernel_config,
        w13_scale=layer.w13_weight_scale,
        w2_scale=layer.w2_weight_scale,
        # Only ModelOptNvFp4FusedMoEMethod (and its nvfp4_online subclass) gets
        # the decode workspace; MXFP8 and FP4-expert layers never request it.
        with_decode_workspace=True,
    )


def ensure_mxfp8_moe_layer_for_flashinfer_megamoe(layer: FusedMoE) -> Any:
    mega = _get_or_init_flashinfer_megamoe_layer_state(layer)
    if mega is not None:
        return mega

    from flashinfer.moe_ep import Mxfp8CutedslMegaMoeConfig

    return _ensure_flashinfer_megamoe_layer(
        layer,
        megakernel_config=Mxfp8CutedslMegaMoeConfig(
            intermediate_size=layer.intermediate_size_per_partition,
            top_k=layer.top_k,
            kind="mxfp8_e4m3",
            gate_up_clamp=layer.moe_runner_config.swiglu_limit,
            enable_in_kernel_fc2_reduce=envs.SGLANG_FLASHINFER_MEGAMOE_IN_KERNEL_FC2_REDUCE.get(),
        ),
        w13_scale=layer.w13_weight_scale_inv,
        w2_scale=layer.w2_weight_scale_inv,
    )


def _uses_sm120_cake() -> bool:
    from sglang.srt.runtime_context import get_platform

    return get_platform().is_sm120


def _cake_swiglu_limit(swiglu_limit: float | None) -> int:
    # The cake kernel compiles the clamp in as an integer; 0 = off.
    if swiglu_limit is None:
        return 0
    if swiglu_limit != int(swiglu_limit):
        raise ValueError(
            "FlashInfer SM120 MegaMOE supports only an integral swiglu_limit, "
            f"got {swiglu_limit}."
        )
    return int(swiglu_limit)


def _sm120_cake_megamoe_config(layer: FusedMoE) -> Any:
    from flashinfer.moe_ep import Sm120_Mxfp4_Mxfp8_Bf16_Cake_MegaMoeConfig

    return Sm120_Mxfp4_Mxfp8_Bf16_Cake_MegaMoeConfig(
        intermediate_size=layer.intermediate_size_per_partition,
        top_k=layer.top_k,
        swiglu_limit=_cake_swiglu_limit(layer.moe_runner_config.swiglu_limit),
        transport_table=envs.SGLANG_FLASHINFER_MEGAMOE_SM120_TRANSPORT_TABLE.get(),
    )


def _prepare_sm120_cake_weights(layer: FusedMoE) -> None:
    import dataclasses

    from flashinfer.moe_ep import (
        MoEWeightPack,
        preprocess_sm120_mxfp4_mxfp8_cake_mega_weights,
    )

    from sglang.srt.layers.utils.common import copy_or_rebind_param

    w13 = layer.w13_weight.data.view(torch.uint8)
    w2 = layer.w2_weight.data.view(torch.uint8)
    transformed = preprocess_sm120_mxfp4_mxfp8_cake_mega_weights(
        MoEWeightPack(
            w13=w13,
            w2=w2,
            # Checkpoint block scales are UE8M0 widened to float32: exact cast.
            w13_scale=layer.w13_weight_scale_inv.data.to(torch.float8_e8m0fnu).view(
                torch.uint8
            ),
            w2_scale=layer.w2_weight_scale_inv.data.to(torch.float8_e8m0fnu).view(
                torch.uint8
            ),
        ),
        hidden_size=layer.hidden_size,
        intermediate_size=layer.intermediate_size_per_partition,
    )
    # FC1 is a gate/up row permutation of w13 and FC2 is w2 itself: write FC1
    # back into w13 so the experts stay resident only once.
    w13.copy_(transformed.w1_fp4)
    copy_or_rebind_param(layer, "w13_weight_scale_inv", transformed.w1_sfb)
    copy_or_rebind_param(layer, "w2_weight_scale_inv", transformed.w2_sfb)
    layer._flashinfer_megamoe_cake_weights = dataclasses.replace(
        transformed, w1_fp4=w13
    )


def prepare_fp4_moe_weights_for_flashinfer_megamoe(
    layer: FusedMoE,
) -> None:
    """Prepare loaded FP4 weights for MegaMOE.

    SGLang loads FP4-packed expert weights plus raw block scales. FlashInfer's
    current moe_ep API owns backend-specific weight preprocessing, including
    DeepGEMM scale layout transforms. With --enable-w4a4-mxfp4-megamoe the
    layer runs FlashInfer's SM107 MXFP4 x MXFP4 kernel instead of DeepGEMM's
    FP8 x FP4 one.
    """
    if (
        not layer.moe_runner_config.is_gated
        or layer.moe_runner_config.activation != "silu"
    ):
        raise ValueError("FlashInfer DeepGEMM MegaMOE only supports gated SiLU.")
    _init_flashinfer_megamoe_layer_state(layer)
    if _uses_sm120_cake():
        _prepare_sm120_cake_weights(layer)
        return
    if _uses_mxfp4_w4a4(layer):
        _prepare_mxfp4_w4a4_weights(layer)
        return

    from flashinfer.moe_ep import (
        MoEWeightPack,
        preprocess_mega_weights,
    )

    weights = MoEWeightPack(
        w13=layer.w13_weight.data,
        w2=layer.w2_weight.data,
        w13_scale=layer.w13_weight_scale_inv.data,
        w2_scale=layer.w2_weight_scale_inv.data,
    )
    transformed_weights = preprocess_mega_weights(
        weights,
        intermediate_size=layer.intermediate_size_per_partition,
        hidden_size=layer.hidden_size,
    )
    _bind_transformed_weights(
        layer,
        transformed_weights,
        w13_scale_name="w13_weight_scale_inv",
        w2_scale_name="w2_weight_scale_inv",
    )


def _uses_mxfp4_w4a4(layer: FusedMoE) -> bool:
    """FP4-expert layers built with --enable-w4a4-mxfp4-megamoe (MXFP4 weights,
    E8M0 scales per 32 values) quantize activations to MXFP4 as well."""
    return bool(getattr(layer, "_mega_moe_w4a4", False))


def _as_e8m0(sf: torch.Tensor) -> torch.Tensor:
    """Per-32 block scales as float8_e8m0fnu. FP32 / BF16 scales must be
    non-negative powers of two (E8M0 holds only the exponent)."""
    if sf.dtype == torch.float8_e8m0fnu:
        return sf
    if sf.dtype in (torch.uint8, torch.int8):
        return sf.view(torch.uint8).view(torch.float8_e8m0fnu)
    bits = sf.float().contiguous().view(torch.int32)
    if bool((bits & 0x7FFFFF).any()) or bool((bits < 0).any()):
        raise ValueError("MXFP4 block scales are not powers of two")
    return ((bits >> 23) & 0xFF).to(torch.uint8).view(torch.float8_e8m0fnu)


def _expert_byte_slabs(t: torch.Tensor, num_local: int, name: str) -> torch.Tensor:
    """A one-byte (E, ...) tensor whose expert slices are each one gapless block
    (any inner stride order), viewed as a contiguous (E, bytes) uint8 tensor over
    the same memory."""
    if t.element_size() != 1 or t.shape[0] != num_local:
        raise ValueError(f"{name}: unexpected {t.dtype} {tuple(t.shape)}")
    u = t.view(torch.uint8)
    slab = u[0]
    expected = 1
    for stride, size in sorted(zip(slab.stride(), slab.shape)):
        if size == 1:
            continue
        if stride != expected:
            raise ValueError(
                f"{name}: expert slice {tuple(slab.shape)} {slab.stride()} is not dense"
            )
        expected *= size
    if num_local > 1 and u.stride(0) < slab.numel():
        raise ValueError(f"{name}: expert slices overlap")
    return torch.as_strided(
        u, (num_local, slab.numel()), (u.stride(0), 1), u.storage_offset()
    )


def _prepare_mxfp4_w4a4_weights(layer: FusedMoE) -> None:
    try:
        from flashinfer.moe_ep import PrequantizedMoEWeights
        from flashinfer.moe_ep.backends.mega.kernel.sm107.mxfp4_mxfp4_bf16_cutedsl.weights import (
            preprocess_mega_weights,
        )
    except ImportError as e:
        raise ImportError(
            "--enable-w4a4-mxfp4-megamoe with --moe-a2a-backend flashinfer_megamoe "
            "needs FlashInfer's SM107 MXFP4 MegaMoE "
            "(Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig, FlashInfer 0.7.5 or later)."
        ) from e

    num_local = layer.w13_weight.shape[0]
    hidden = layer.hidden_size
    intermediate = layer.intermediate_size_per_partition
    w13 = layer.w13_weight.data.view(torch.uint8)
    w2 = layer.w2_weight.data.view(torch.uint8)
    if tuple(w13.shape) != (num_local, 2 * intermediate, hidden // 2) or tuple(
        w2.shape
    ) != (num_local, hidden, intermediate // 2):
        raise ValueError(
            f"MXFP4 expert shapes {tuple(w13.shape)} / {tuple(w2.shape)} do not "
            f"match hidden {hidden}, intermediate {intermediate}"
        )
    transformed = preprocess_mega_weights(
        PrequantizedMoEWeights(
            w13,
            w2,
            _as_e8m0(layer.w13_weight_scale_inv.data),
            _as_e8m0(layer.w2_weight_scale_inv.data),
        ),
        intermediate_size=intermediate,
        hidden_size=hidden,
    )
    del w13, w2
    # The kernel reads FlashInfer's tensors. Each routed-expert parameter becomes
    # a per-expert byte view of the matching tensor, so EPLB rebalancing moves the
    # kernel's weights in place, and SGLang's original copies are freed.
    layer._flashinfer_megamoe_mxfp4_weights = transformed
    (l1_w, l1_sf), (l2_w, l2_sf) = transformed
    for name, t in (
        ("w13_weight", l1_w),
        ("w13_weight_scale_inv", l1_sf),
        ("w2_weight", l2_w),
        ("w2_weight_scale_inv", l2_sf),
    ):
        getattr(layer, name).data = _expert_byte_slabs(t, num_local, name)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def make_nvfp4_megamoe_weight_loader(
    layer: FusedMoE, weight_loader: Callable
) -> Callable:
    def load_weights(*args, **kwargs):
        # Reload into canonical views of the existing prepared allocations.
        # The online loader also writes block scales through its inner loader,
        # so restore all four planes before handing it the first source tensor.
        for name, (load_view, _) in getattr(
            layer, "_flashinfer_megamoe_weight_views", {}
        ).items():
            getattr(layer, name).data = load_view
        return weight_loader(*args, **kwargs)

    return load_weights


def prepare_nvfp4_moe_weights_for_flashinfer_megamoe(
    layer: FusedMoE,
) -> None:
    use_w4a16 = envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get()
    # Both NVFP4 modes reload into the same prepared allocations. Preserve the
    # live layer, tuned profiles and pooled workspace owner for CUDA graphs.
    mega = _get_or_init_flashinfer_megamoe_layer_state(layer)

    from flashinfer.moe_ep import MoEWeightPack

    activation_kwargs = _nvfp4_megamoe_activation_kwargs(layer.moe_runner_config)
    if layer.moe_runner_config.apply_router_weight_on_input:
        raise ValueError(
            "FlashInfer NVFP4 MegaMOE does not support routing weights on input."
        )

    hidden_alignment = 32 if use_w4a16 else 128
    intermediate_alignment = 64 if use_w4a16 else 128
    if layer.hidden_size % hidden_alignment != 0:
        raise ValueError(
            "FlashInfer NVFP4 MegaMOE requires hidden_size to be a multiple "
            f"of {hidden_alignment}, got {layer.hidden_size}."
        )
    if layer.quant_config.use_per_token_activation and not use_w4a16:
        raise ValueError(
            "FlashInfer NVFP4 MegaMOE does not support per-token activation "
            "scaling. Use flashinfer_trtllm/flashinfer_trtllm_routed for "
            "ModelOpt NVFP4 per-token activation."
        )
    if layer.intermediate_size_per_partition % intermediate_alignment != 0:
        raise ValueError(
            "FlashInfer NVFP4 MegaMOE requires intermediate_size_per_partition "
            f"to be a multiple of {intermediate_alignment}, "
            f"got {layer.intermediate_size_per_partition}."
        )
    if layer.num_experts % layer.moe_ep_size != 0:
        raise ValueError(
            "FlashInfer NVFP4 MegaMOE requires num_experts to be divisible by "
            f"ep_size, got {layer.num_experts=} and {layer.moe_ep_size=}."
        )

    _validate_nvfp4_fc1_alpha(layer)
    weight_views = getattr(layer, "_flashinfer_megamoe_weight_views", None)
    if weight_views is None:
        load_layouts = {}
        for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
            param = getattr(layer, name)
            load_layouts[name] = (param.shape, param.stride(), param.dtype)
    weights = MoEWeightPack(
        w13=layer.w13_weight.data,
        w2=layer.w2_weight.data,
        w13_scale=layer.w13_weight_scale.data,
        w2_scale=layer.w2_weight_scale.data,
    )
    if use_w4a16:
        from flashinfer.moe_ep import preprocess_bf16_nvfp4_cutedsl_mega_weights

        transformed_weights = preprocess_bf16_nvfp4_cutedsl_mega_weights(
            weights,
            intermediate_size=layer.intermediate_size_per_partition,
            hidden_size=layer.hidden_size,
        )
    else:
        from flashinfer.moe_ep import preprocess_nvfp4_cutedsl_mega_weights

        input_norm_const = _scalar_float(layer.w13_input_scale_quant)
        if (
            mega is not None
            and input_norm_const != layer._flashinfer_megamoe_input_norm_const
        ):
            # FlashInfer captures this scalar by value; updating Python config
            # would leave existing CUDA graphs using the old normalization.
            raise ValueError(
                "FlashInfer NVFP4 W4A4 MegaMOE weight reload requires an unchanged "
                "input activation scale. Restart the server to change it."
            )
        layer._flashinfer_megamoe_input_norm_const = input_norm_const
        transformed_weights = preprocess_nvfp4_cutedsl_mega_weights(
            weights,
            intermediate_size=layer.intermediate_size_per_partition,
            hidden_size=layer.hidden_size,
            gate_up_clamp=activation_kwargs["gate_up_clamp"],
            activation_clamp=None,
        )
    if weight_views is not None:
        for name, (_, prepared_view) in weight_views.items():
            getattr(layer, name).data = prepared_view
    _bind_transformed_weights(
        layer,
        transformed_weights,
        w13_scale_name="w13_weight_scale",
        w2_scale_name="w2_weight_scale",
    )
    if weight_views is None:
        # Padded scale storage can exceed the canonical load shape. as_strided
        # exposes only the original extent without allocating another copy.
        layer._flashinfer_megamoe_weight_views = {}
        for name, (shape, stride, dtype) in load_layouts.items():
            prepared_view = getattr(layer, name).data
            load_view = torch.as_strided(prepared_view.view(dtype), shape, stride)
            layer._flashinfer_megamoe_weight_views[name] = (load_view, prepared_view)


def prepare_mxfp8_moe_weights_for_flashinfer_megamoe(
    layer: FusedMoE,
) -> None:
    if (
        not layer.moe_runner_config.is_gated
        or layer.moe_runner_config.activation != "silu"
    ):
        raise ValueError("FlashInfer MXFP8 MegaMOE only supports gated SiLU.")
    _init_flashinfer_megamoe_layer_state(layer)

    from flashinfer.moe_ep import (
        MoEWeightPack,
        preprocess_mxfp8_cutedsl_mega_weights,
    )

    if layer.hidden_size % 128 != 0:
        raise ValueError(
            "FlashInfer MXFP8 MegaMOE requires hidden_size to be a multiple "
            f"of 128, got {layer.hidden_size}."
        )
    if layer.intermediate_size_per_partition % 128 != 0:
        raise ValueError(
            "FlashInfer MXFP8 MegaMOE requires intermediate_size_per_partition "
            f"to be a multiple of 128, got {layer.intermediate_size_per_partition}."
        )
    if layer.num_experts % layer.moe_ep_size != 0:
        raise ValueError(
            "FlashInfer MXFP8 MegaMOE requires num_experts to be divisible by "
            f"ep_size, got {layer.num_experts=} and {layer.moe_ep_size=}."
        )

    weights = MoEWeightPack(
        w13=layer.w13_weight.data,
        w2=layer.w2_weight.data,
        w13_scale=layer.w13_weight_scale_inv.data,
        w2_scale=layer.w2_weight_scale_inv.data,
    )
    transformed_weights = preprocess_mxfp8_cutedsl_mega_weights(
        weights,
        intermediate_size=layer.intermediate_size_per_partition,
        hidden_size=layer.hidden_size,
        kind="mxfp8_e4m3",
        gate_up_clamp=layer.moe_runner_config.swiglu_limit,
        activation_clamp=None,
    )
    _bind_transformed_weights(
        layer,
        transformed_weights,
        w13_scale_name="w13_weight_scale_inv",
        w2_scale_name="w2_weight_scale_inv",
    )


@register_fused_func("flashinfer_megamoe", "flashinfer_megamoe")
def run_flashinfer_megamoe(
    dispatch_output: DispatchOutput,
    quant_info: MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    """Run the fused mega kernel and return per-rank outputs (no combine)."""
    from flashinfer.moe_ep import MoEEpTensors

    from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

    assert isinstance(quant_info, FlashInferMegaMoeQuantInfo), (
        f"Unexpected quant_info type for flashinfer_megamoe: {type(quant_info)}"
    )

    x = dispatch_output.hidden_states
    topk_output = dispatch_output.topk_output
    topk_weights = topk_output.topk_weights
    topk_ids = topk_output.topk_ids
    mega = quant_info.mega

    t = MoEEpTensors(
        hidden_states=x.to(torch.bfloat16),
        # FlashInfer's fused staging accepts the int32 router output and widens
        # directly into its final int64 workspace buffer (SM100). Keep this path copy-free.
        topk_ids=topk_ids,
        topk_weights=topk_weights.to(torch.float32),
        # Stage per-layer scales on every call so FlashInfer can share its
        # reference-counted workspace across layers and observe weight reloads.
        fc1_alpha=quant_info.fc1_alpha,
        fc2_alpha=quant_info.fc2_alpha,
        fc1_norm_const=quant_info.fc1_norm_const,
    )
    with _capture_safe_ue8m0_pack():
        assert quant_info.mega_forward is not None
        y = quant_info.mega_forward(mega, t)

    if quant_info.apply_routed_scaling_factor:
        rsf = runner_config.routed_scaling_factor
        if rsf is not None and rsf != 1.0:
            y.mul_(rsf)

    return StandardCombineInput(hidden_states=y)


def warmup_all_flashinfer_megamoe_layers(model: torch.nn.Module) -> None:
    """Force every FlashInfer MegaMOE layer to build before CUDA graph capture.
    ``ensure_*_moe_layer_for_flashinfer_megamoe`` builds a layer's state
    lazily on its first forward; if that first forward instead happens inside
    a CUDA graph capture, the lazy build's blocking device sync isn't allowed
    and it raises rather than silently recovering. Call this once, explicitly,
    right before capture begins (see ``ModelRunner.init_cuda_graphs``) so
    every layer is built eagerly outside any graph.
    Only the nvfp4 path is wired up below; extend the dispatch if fp4/mxfp8
    MegaMOE hits the same gap.
    """
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

    n_built = 0
    for module in model.modules():
        if not isinstance(module, FusedMoE):
            continue
        if not hasattr(module, "_flashinfer_megamoe_layer"):
            # This layer's quant method never went through one of the
            # prepare_*_moe_weights_for_flashinfer_megamoe hooks -- not a
            # MegaMOE layer (or not on the flashinfer_megamoe backend).
            continue
        if getattr(module, "_flashinfer_megamoe_layer", None) is not None:
            continue  # already built (e.g. warmup's dummy batch hit it)

        # Dispatch mirrors modelopt_quant.py's apply(): only the nvfp4
        # method is wired up here today.
        if type(module.quant_method).__name__ == "ModelOptNvFp4FusedMoEMethod":
            ensure_nvfp4_moe_layer_for_flashinfer_megamoe(module)
            n_built += 1
        else:
            logger.warning(
                "warmup_all_flashinfer_megamoe_layers: layer[%s] uses "
                "quant_method=%s, which this eager pre-capture warmup does "
                "not know how to build. If capture then fails with "
                "'must be initialized before CUDA graph capture', add a "
                "branch here for that quant method.",
                getattr(module, "layer_id", "?"),
                type(module.quant_method).__name__,
            )

    if n_built:
        logger.info(
            "warmup_all_flashinfer_megamoe_layers: eagerly built %d "
            "FlashInfer MegaMOE layer(s) before CUDA graph capture.",
            n_built,
        )
