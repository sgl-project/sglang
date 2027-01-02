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
FusedMoE dispatch -> run_moe_core -> combine flow. The mega kernel handles EP
communication internally, so the dispatcher and combine stay pure no-ops.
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
from sglang.srt.live_update.lifecycle import Stage, mark_stage
from sglang.srt.utils.device import get_device_sm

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


# Cold-L2 crossover (tokens/rank) where SM120 Cake overtakes Split-CuTeDSL / Nosync:
# on 8-rank dual-switch PCIe P2P, Split-CuTeDSL leads through 64 rows/rank (1.39x-2.37x)
# and Cake leads at >=128 rows/rank; on <=4-rank intra-switch P2P, Split-CuTeDSL leads
# through 512 rows/rank (1.81x-2.66x).
def _sm120_low_batch_max_tokens(world_size: int, max_tokens_per_rank: int) -> int:
    if world_size <= 1 or max_tokens_per_rank <= 0:
        return 0
    cap = 64 if world_size >= 8 else 512
    return min(cap, max_tokens_per_rank)


def _make_sm120_hybrid_megamoe_forward(
    low_mega: Any,
    *,
    low_max_tokens: int,
    low_widen_ids: bool = False,
) -> Callable[[Any, Any], torch.Tensor]:
    from sglang.srt.layers.dp_attention import get_dp_global_num_tokens

    def _forward(cake_mega: Any, tensors: Any) -> torch.Tensor:
        counts = get_dp_global_num_tokens()
        if counts is None:
            raise RuntimeError(
                "FlashInfer SM120 MegaMOE requires the DP-attention token counts "
                "of the current step."
            )
        max_tokens = max(counts, default=0)
        if 0 < max_tokens <= low_max_tokens:
            if low_widen_ids:
                tensors.topk_ids = tensors.topk_ids.to(torch.int64)
            low_mega.stage_inputs(tensors, compile_tokens_per_rank=max_tokens)
            return low_mega.compute_staged(output=None)
        tensors.topk_ids = tensors.topk_ids.to(torch.int64)
        cake_mega.stage_inputs(tensors, compile_tokens_per_rank=max_tokens)
        return cake_mega.compute_staged(output=None)

    return _forward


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
    copy_or_rebind_param(layer, "w13_weight", w13_weight, match_stride=True)
    copy_or_rebind_param(layer, w13_scale_name, w13_scale, match_stride=True)
    copy_or_rebind_param(layer, "w2_weight", w2_weight, match_stride=True)
    copy_or_rebind_param(layer, w2_scale_name, w2_scale, match_stride=True)


def _init_flashinfer_megamoe_layer_state(layer: FusedMoE) -> None:
    layer._flashinfer_megamoe_layer = None
    layer._flashinfer_megamoe_low_layer = None
    layer._flashinfer_megamoe_forward = None
    layer._flashinfer_megamoe_input_norm_const = None
    layer._flashinfer_megamoe_cake_weights = None
    layer._flashinfer_megamoe_low_kind = None
    layer._flashinfer_megamoe_low_weights = None
    layer._flashinfer_megamoe_mxfp4_weights = None


def _get_or_init_flashinfer_megamoe_layer_state(layer: FusedMoE) -> Any:
    if not hasattr(layer, "_flashinfer_megamoe_layer"):
        _init_flashinfer_megamoe_layer_state(layer)
    return layer._flashinfer_megamoe_layer


@mark_stage(Stage.CONSTRUCT)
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
        return _ensure_sm120_fp4_megamoe_layer(layer)

    if layer._mega_moe_w4a4:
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

    if get_device_sm() == 107:
        from flashinfer.moe_ep import Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig

        megakernel_config = Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig(
            intermediate_size=layer.intermediate_size_per_partition,
            top_k=layer.top_k,
            gate_up_clamp=layer.moe_runner_config.swiglu_limit,
        )
    else:
        from flashinfer.moe_ep import DeepGemmMegaMoeConfig

        megakernel_config = DeepGemmMegaMoeConfig(
            intermediate_size=layer.intermediate_size_per_partition,
            top_k=layer.top_k,
            activation_clamp=layer.moe_runner_config.swiglu_limit,
        )

    return _ensure_flashinfer_megamoe_layer(
        layer,
        megakernel_config=megakernel_config,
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

        config_kwargs = dict(
            intermediate_size=layer.intermediate_size_per_partition,
            top_k=layer.top_k,
            combine_dtype=resolve_flashinfer_megamoe_combine_dtype(),
            input_norm_const=input_norm_const,
            **activation_kwargs,
        )
        in_kernel_reduce = envs.SGLANG_FLASHINFER_MEGAMOE_IN_KERNEL_FC2_REDUCE.get()
        if get_device_sm() == 107:
            from flashinfer.moe_ep import Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig

            megakernel_config = Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
                apply_routing_weights_before_fc2=True,
                in_kernel_fc2_reduce=in_kernel_reduce,
                **config_kwargs,
            )
        else:
            megakernel_config = Nvfp4CutedslMegaMoeConfig(
                apply_topk_in_fc1=True,
                enable_in_kernel_fc2_reduce=in_kernel_reduce,
                **config_kwargs,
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

    config_kwargs = dict(
        intermediate_size=layer.intermediate_size_per_partition,
        top_k=layer.top_k,
        kind="mxfp8_e4m3",
        gate_up_clamp=layer.moe_runner_config.swiglu_limit,
    )
    in_kernel_reduce = envs.SGLANG_FLASHINFER_MEGAMOE_IN_KERNEL_FC2_REDUCE.get()
    if get_device_sm() == 107:
        from flashinfer.moe_ep import Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig

        megakernel_config = Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
            in_kernel_fc2_reduce=in_kernel_reduce, **config_kwargs
        )
    else:
        from flashinfer.moe_ep import Mxfp8CutedslMegaMoeConfig

        megakernel_config = Mxfp8CutedslMegaMoeConfig(
            enable_in_kernel_fc2_reduce=in_kernel_reduce, **config_kwargs
        )
    return _ensure_flashinfer_megamoe_layer(
        layer,
        megakernel_config=megakernel_config,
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


def _detect_sm120_low_batch_kind(layer: FusedMoE) -> str | None:
    import importlib.util

    import flashinfer.moe_ep as moe_ep

    world_size = int(getattr(layer, "moe_ep_size", 1))
    if (
        world_size <= 1
        or layer.hidden_size % 128 != 0
        or layer.intermediate_size_per_partition % 32 != 0
        or layer.num_experts % world_size != 0
    ):
        return None
    if (
        hasattr(moe_ep, "Sm120_Mxfp4_Mxfp8_Bf16_Cutedsl_MegaMoeConfig")
        and hasattr(moe_ep, "preprocess_sm120_mxfp4_mxfp8_cutedsl_mega_weights")
        and hasattr(moe_ep, "PrequantizedMoEWeights")
        and importlib.util.find_spec("nvshmem") is not None
        and importlib.util.find_spec("nvshmem.core") is not None
    ):
        return "cutedsl"
    if hasattr(moe_ep, "Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig") and hasattr(
        moe_ep, "preprocess_sm120_mxfp4_mxfp8_nosync_mega_weights"
    ):
        return "nosync"
    return None


def _sm120_low_batch_megamoe_config(layer: FusedMoE, kind: str) -> Any:
    import flashinfer.moe_ep as moe_ep

    world_size, _ = _layer_ep_world_rank(layer)
    if kind == "cutedsl":
        return moe_ep.Sm120_Mxfp4_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
            intermediate_size=layer.intermediate_size_per_partition,
            top_k=layer.top_k,
            gate_up_clamp=layer.moe_runner_config.swiglu_limit,
            data_parallel_size=world_size,
            tensor_parallel_size=max(1, int(getattr(layer, "moe_tp_size", 1))),
        )
    if kind == "nosync":
        return moe_ep.Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig(
            intermediate_size=layer.intermediate_size_per_partition,
            top_k=layer.top_k,
            swiglu_limit=_cake_swiglu_limit(layer.moe_runner_config.swiglu_limit),
            transport_table=envs.SGLANG_FLASHINFER_MEGAMOE_SM120_TRANSPORT_TABLE.get(),
        )
    raise ValueError(f"Unsupported SM120 low-batch MegaMOE kind: {kind!r}")


@mark_stage(Stage.CONSTRUCT)
def _ensure_sm120_fp4_megamoe_layer(layer: FusedMoE) -> Any:
    cake_mega = _ensure_flashinfer_megamoe_layer(
        layer,
        megakernel_config=_sm120_cake_megamoe_config(layer),
        transformed_weights=layer._flashinfer_megamoe_cake_weights,
        bucketed_forward=True,
    )
    low_kind = getattr(layer, "_flashinfer_megamoe_low_kind", None)
    low_weights = getattr(layer, "_flashinfer_megamoe_low_weights", None)
    if not low_kind or low_weights is None:
        return cake_mega

    world_size, rank = _layer_ep_world_rank(layer)
    max_tokens_per_rank = _resolve_max_tokens_per_rank()
    low_max_tokens = _sm120_low_batch_max_tokens(world_size, max_tokens_per_rank)
    if low_max_tokens <= 0:
        return cake_mega

    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpMegaLayer,
    )

    process_group = None
    ep_group = None
    if world_size > 1:
        from sglang.srt.runtime_context import get_parallel

        ep_group = get_parallel().moe_ep_group
        process_group = ep_group.device_group

    low_mega = None
    try:
        low_cfg = _sm120_low_batch_megamoe_config(layer, low_kind)
        low_mega = MoEEpMegaLayer(
            bootstrap=BootstrapConfig(
                world_size=world_size,
                rank=rank,
                device=torch.cuda.current_device(),
                process_group=process_group,
            ),
            fleet_params=FleetParams(
                num_experts=layer.num_experts,
                max_tokens_per_rank=low_max_tokens,
                token_hidden_size=layer.hidden_size,
            ),
            weights=None,
            backend=MegaConfig(
                megakernel=low_cfg,
                preprocess_weights=False,
                transformed_weights=low_weights,
            ),
        )
    except Exception as exc:
        logger.warning(
            "FlashInfer SM120 low-batch MegaMOE (%s) unavailable on layer[%s] (%s); "
            "using Cake for all token buckets.",
            low_kind,
            getattr(layer, "layer_id", "?"),
            exc,
        )

    if world_size > 1 and torch.distributed.is_initialized():
        ok_tensor = torch.tensor(
            [1 if low_mega is not None else 0], dtype=torch.int32, device="cpu"
        )
        torch.distributed.all_reduce(
            ok_tensor,
            op=torch.distributed.ReduceOp.MIN,
            group=ep_group.cpu_group,
        )
        if int(ok_tensor.item()) == 0:
            if low_mega is not None and hasattr(low_mega, "destroy"):
                low_mega.destroy()
            return cake_mega
    elif low_mega is None:
        return cake_mega

    layer._flashinfer_megamoe_low_layer = low_mega
    layer._flashinfer_megamoe_forward = _make_sm120_hybrid_megamoe_forward(
        low_mega,
        low_max_tokens=low_max_tokens,
        low_widen_ids=(low_kind != "cutedsl"),
    )
    return cake_mega


def _alias_if_matching_bytes(
    candidate: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    cand_bytes = candidate.view(torch.uint8)
    target_bytes = target.view(torch.uint8)
    if cand_bytes.shape == target_bytes.shape and torch.equal(cand_bytes, target_bytes):
        return target_bytes.view(candidate.dtype).view(candidate.shape)
    return candidate


def _prepare_sm120_cake_weights(layer: FusedMoE) -> None:
    import dataclasses

    import flashinfer.moe_ep as moe_ep
    from flashinfer.moe_ep import (
        MoEWeightPack,
        preprocess_sm120_mxfp4_mxfp8_cake_mega_weights,
    )

    from sglang.srt.layers.utils.common import copy_or_rebind_param

    w13 = layer.w13_weight.data.view(torch.uint8)
    w2 = layer.w2_weight.data.view(torch.uint8)
    # Checkpoint block scales are UE8M0 widened to float32: exact cast.
    w13_scale_e8m0 = layer.w13_weight_scale_inv.data.to(torch.float8_e8m0fnu)
    w2_scale_e8m0 = layer.w2_weight_scale_inv.data.to(torch.float8_e8m0fnu)

    low_kind = _detect_sm120_low_batch_kind(layer)
    low_fc1_meta = None
    low_scales = None
    low_nosync = None
    if low_kind == "cutedsl":
        (fc1, fc1_sf), (fc2, fc2_sf) = (
            moe_ep.preprocess_sm120_mxfp4_mxfp8_cutedsl_mega_weights(
                moe_ep.PrequantizedMoEWeights(w13, w2, w13_scale_e8m0, w2_scale_e8m0),
                hidden_size=layer.hidden_size,
                intermediate_size=layer.intermediate_size_per_partition,
            )
        )
        low_fc1_meta = ((fc1.dtype, fc1.shape), (fc2.dtype, fc2.shape))
        low_scales = (fc1_sf, fc2_sf)
        del fc1, fc2
    elif low_kind == "nosync":
        low_nosync = moe_ep.preprocess_sm120_mxfp4_mxfp8_nosync_mega_weights(
            MoEWeightPack(
                w13=w13,
                w2=w2,
                w13_scale=w13_scale_e8m0.view(torch.uint8),
                w2_scale=w2_scale_e8m0.view(torch.uint8),
            ),
            hidden_size=layer.hidden_size,
            intermediate_size=layer.intermediate_size_per_partition,
        )

    transformed = preprocess_sm120_mxfp4_mxfp8_cake_mega_weights(
        MoEWeightPack(
            w13=w13,
            w2=w2,
            w13_scale=w13_scale_e8m0.view(torch.uint8),
            w2_scale=w2_scale_e8m0.view(torch.uint8),
        ),
        hidden_size=layer.hidden_size,
        intermediate_size=layer.intermediate_size_per_partition,
    )
    # FC1 is a gate/up 8-row permutation of w13 shared identically by Cake,
    # Split-CuTeDSL, and Nosync, and FC2 is w2 itself: write FC1 back into w13
    # so the packed FP4 experts stay resident in VRAM only once.
    w13.copy_(transformed.w1_fp4)
    copy_or_rebind_param(layer, "w13_weight_scale_inv", transformed.w1_sfb)
    copy_or_rebind_param(layer, "w2_weight_scale_inv", transformed.w2_sfb)
    cake_weights = dataclasses.replace(transformed, w1_fp4=w13)
    layer._flashinfer_megamoe_cake_weights = cake_weights

    if low_kind == "cutedsl" and low_fc1_meta is not None and low_scales is not None:
        (fc1_dtype, fc1_shape), (fc2_dtype, fc2_shape) = low_fc1_meta
        fc1_sf, fc2_sf = low_scales
        fc1_sf = _alias_if_matching_bytes(fc1_sf, cake_weights.w1_sfb)
        fc2_sf = _alias_if_matching_bytes(fc2_sf, cake_weights.w2_sfb)
        layer._flashinfer_megamoe_low_kind = "cutedsl"
        layer._flashinfer_megamoe_low_weights = (
            (w13.view(fc1_dtype).view(fc1_shape), fc1_sf),
            (w2.view(fc2_dtype).view(fc2_shape), fc2_sf),
        )
    elif low_kind == "nosync" and low_nosync is not None:
        w1_sfb = _alias_if_matching_bytes(low_nosync.w1_sfb, cake_weights.w1_sfb)
        w2_sfb = _alias_if_matching_bytes(low_nosync.w2_sfb, cake_weights.w2_sfb)
        layer._flashinfer_megamoe_low_kind = "nosync"
        layer._flashinfer_megamoe_low_weights = dataclasses.replace(
            low_nosync,
            w1_fp4=w13,
            w2_fp4=w2,
            w1_sfb=w1_sfb,
            w2_sfb=w2_sfb,
        )


def _as_e8m0_scale(scale: torch.Tensor) -> torch.Tensor:
    if scale.dtype == torch.uint8:
        return scale.view(torch.float8_e8m0fnu)
    return scale.to(torch.float8_e8m0fnu)


def prepare_fp4_moe_weights_for_flashinfer_megamoe(
    layer: FusedMoE,
) -> None:
    """Prepare packed FP4 weights and their scales for the selected kernel."""
    if (
        not layer.moe_runner_config.is_gated
        or layer.moe_runner_config.activation != "silu"
    ):
        raise ValueError("FlashInfer FP4-expert MegaMOE only supports gated SiLU.")
    _init_flashinfer_megamoe_layer_state(layer)
    if _uses_sm120_cake():
        _prepare_sm120_cake_weights(layer)
        return
    if layer._mega_moe_w4a4:
        _prepare_mxfp4_w4a4_weights(layer)
        return

    from flashinfer.moe_ep import MoEWeightPack

    w13, w2 = layer.w13_weight.data, layer.w2_weight.data
    w13_scale = layer.w13_weight_scale_inv.data
    w2_scale = layer.w2_weight_scale_inv.data
    if get_device_sm() == 107:
        from flashinfer.moe_ep import preprocess_sm107_mxfp4_mega_weights as preprocess

        # SGLang stores packed FP4 experts as int8 and can load numeric FP32 scales.
        weights = MoEWeightPack(
            w13=w13.view(torch.uint8),
            w2=w2.view(torch.uint8),
            w13_scale=_as_e8m0_scale(w13_scale),
            w2_scale=_as_e8m0_scale(w2_scale),
        )
    else:
        from flashinfer.moe_ep import preprocess_mega_weights as preprocess

        weights = MoEWeightPack(w13=w13, w2=w2, w13_scale=w13_scale, w2_scale=w2_scale)
    transformed_weights = preprocess(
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


def _prepare_mxfp4_w4a4_weights(layer: FusedMoE) -> None:
    from flashinfer.moe_ep import (
        PrequantizedMoEWeights,
        preprocess_sm107_mxfp4_mega_weights,
    )

    transformed = preprocess_sm107_mxfp4_mega_weights(
        PrequantizedMoEWeights(
            layer.w13_weight.data.view(torch.uint8),
            layer.w2_weight.data.view(torch.uint8),
            layer.w13_weight_scale_inv.data.to(torch.float8_e8m0fnu),
            layer.w2_weight_scale_inv.data.to(torch.float8_e8m0fnu),
        ),
        intermediate_size=layer.intermediate_size_per_partition,
        hidden_size=layer.hidden_size,
    )
    layer._flashinfer_megamoe_mxfp4_weights = transformed
    # Undo FlashInfer's logical weight transpose for EPLB. Scales are already
    # flat per expert. All four views share storage with the kernel.
    (w13, s13), (w2, s2) = transformed
    num_local = w13.shape[0]
    layer.w13_weight.data = w13.transpose(1, 2).view(torch.uint8).view(num_local, -1)
    layer.w2_weight.data = w2.transpose(1, 2).view(torch.uint8).view(num_local, -1)
    layer.w13_weight_scale_inv.data = s13.view(torch.uint8)
    layer.w2_weight_scale_inv.data = s2.view(torch.uint8)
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
        if get_device_sm() == 107:
            from flashinfer.moe_ep import preprocess_sm107_nvfp4_mega_weights

            transformed_weights = preprocess_sm107_nvfp4_mega_weights(
                weights,
                intermediate_size=layer.intermediate_size_per_partition,
                hidden_size=layer.hidden_size,
            )
        else:
            from flashinfer.moe_ep import preprocess_nvfp4_cutedsl_mega_weights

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

    from flashinfer.moe_ep import MoEWeightPack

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

    w13_scale = layer.w13_weight_scale_inv.data
    w2_scale = layer.w2_weight_scale_inv.data
    is_rubin = get_device_sm() == 107
    weights = MoEWeightPack(
        w13=layer.w13_weight.data,
        w2=layer.w2_weight.data,
        w13_scale=_as_e8m0_scale(w13_scale) if is_rubin else w13_scale,
        w2_scale=_as_e8m0_scale(w2_scale) if is_rubin else w2_scale,
    )
    if is_rubin:
        from flashinfer.moe_ep import preprocess_sm107_mxfp8_mega_weights

        transformed_weights = preprocess_sm107_mxfp8_mega_weights(
            weights,
            intermediate_size=layer.intermediate_size_per_partition,
            hidden_size=layer.hidden_size,
        )
    else:
        from flashinfer.moe_ep import preprocess_mxfp8_cutedsl_mega_weights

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

        qm_name = type(module.quant_method).__name__
        if qm_name == "ModelOptNvFp4FusedMoEMethod":
            ensure_nvfp4_moe_layer_for_flashinfer_megamoe(module)
            n_built += 1
        elif qm_name == "Fp8MoEMethod" and getattr(
            module.quant_method, "use_mxfp8", False
        ):
            ensure_mxfp8_moe_layer_for_flashinfer_megamoe(module)
            n_built += 1
        elif qm_name == "Fp8MoEMethod" and getattr(
            module.quant_method, "is_fp4_expert", False
        ):
            ensure_fp4_moe_layer_for_flashinfer_megamoe(module)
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
