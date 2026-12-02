"""SAIL MegaMoE runtime: precision ABI, SM budget and symmetric workspaces.

Supports SM80 INT8, SM89 channelwise FP8, and three MXFP4 precisions on SM89+.
Shared experts run outside the vendor kernel. Empty ranks still enter dispatch
and compute so peers can complete the collective.
"""

from __future__ import annotations

import functools
import logging
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
from sglang.srt.layers.dp_attention import get_dp_global_num_tokens
from sglang.srt.layers.moe.mega_gate import run_mega_gate, should_use_mega_gate
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.models.deepseek_common.utils import _device_sm
from sglang.srt.multimodal.dsv41.vl_routing import vision_topk
from sglang.srt.runtime_context import get_exec, get_parallel

if TYPE_CHECKING:
    from deep_gemm import SymmBuffer

_MEGA_MOE_SYMM_BUFFER: dict = {}
_MEGA_HIT_LOGGER = logging.getLogger("mega_moe")

# Require only the entry points for the selected precision.
_PPU_MEGA_MOE_DEEP_GEMM_APIS = (
    "get_symm_buffer_for_mega_moe",
    "mega_moe_pre_dispatch",
)


# One-shot feature marker, owned by the runtime context rather than the model.
def _mega_moe_hit_state():
    from sglang.srt.runtime_context import get_buffer

    return get_buffer("mega_moe.hit_marker", lambda: {"logged": False})


def _log_mega_moe_hit(moe) -> None:
    state = _mega_moe_hit_state()
    if state["logged"]:
        return
    state["logged"] = True
    experts = moe.experts
    _MEGA_HIT_LOGGER.warning(
        "MEGA_MOE_HIT MegaMoE path is live (one-shot marker, per rank): "
        "first_hit_layer=%s experts=%s mma=%s n_shared_experts=%s",
        getattr(moe, "prefix", "?"),
        getattr(experts, "num_experts", "?"),
        _mega_moe_mma_type(experts),
        getattr(moe, "n_shared_experts", "?"),
    )


def _ppu_mega_moe_mma_type(mma_type: str) -> str:
    """Translate per-layer precision labels to the PPU DeepGEMM API."""
    return {
        "mxf4xmxf4": "fp4xfp4",
        "fp8xmxfp4": "fp8xfp4",
        "bf16xmxfp4": "bf16xfp4",
    }.get(mma_type, mma_type)


def _mega_moe_mma_type(experts) -> str:
    if getattr(experts, "_mega_moe_nvfp4", False):
        return "nvfp4xnvfp4"
    mma_type = getattr(experts, "_mega_moe_mma_type", None)
    if mma_type is not None:
        return mma_type
    if getattr(experts, "_mega_moe_w4a4", False):
        return "mxf4xmxf4"
    return "fp8xfp8" if experts.w13_weight.dtype == torch.float8_e4m3fn else "fp8xfp4"


@functools.lru_cache(maxsize=1)
def _mega_moe_max_num_sms() -> Optional[int]:
    if _device_sm == 80:
        return None
    # Use the physical count so an outer DeepGEMM context does not compound reserves.
    num_sms = torch.cuda.get_device_properties(device="cuda").multi_processor_count
    reserved_num_sms = max(envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS.get(), 0)
    return max(2, num_sms - reserved_num_sms)


@contextmanager
def _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
    if _device_sm == 80:
        yield
        return
    current_num_sms = deep_gemm.get_num_sms()
    target_num_sms = min(_mega_moe_max_num_sms(), current_num_sms)
    # SM89 permits odd CTA counts; newer kernels retain the even-count contract.
    if _device_sm != 89:
        target_num_sms -= target_num_sms % 2
    if target_num_sms == current_num_sms:
        yield
        return
    deep_gemm.set_num_sms(target_num_sms)
    try:
        yield
    finally:
        deep_gemm.set_num_sms(current_num_sms)


def _get_mega_moe_symm_buffer(
    group,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_shared_experts: int = 0,
    *,
    mma_type: str,
    activation: str = "swiglu",
) -> SymmBuffer:
    import deep_gemm

    mma_type = _ppu_mega_moe_mma_type(mma_type)
    if activation == "swigluoai":
        activation = "swiglu_oai"
    quantization = "channelwise" if mma_type == "fp8xfp8" else None
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        key = (
            id(group),
            num_max_tokens_per_rank,
            num_experts,
            num_topk,
            hidden,
            intermediate_hidden,
            mma_type,
            activation,
            num_shared_experts,
            None if _device_sm == 80 else deep_gemm.get_num_sms(),
            quantization,
            torch.cuda.current_stream() if quantization else None,
        )
        buf = _MEGA_MOE_SYMM_BUFFER.get(key)
        if buf is None:
            buf = deep_gemm.get_symm_buffer_for_mega_moe(
                group,
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden,
                intermediate_hidden,
                num_shared_experts=num_shared_experts,
                mma_type=mma_type,
                activation=activation,
                **({"quantization": quantization} if quantization else {}),
            )
            _MEGA_MOE_SYMM_BUFFER[key] = buf
    return buf


def is_mega_moe_experts_ready(experts) -> bool:
    if not getattr(experts, "_mega_moe_weights_built", False):
        return False
    mma_type = _mega_moe_mma_type(experts)
    if mma_type == "int8xint8":
        return _device_sm == 80
    if mma_type == "fp8xfp8":
        return _device_sm == 89
    return (
        experts._mega_moe_weights_built
        and _device_sm >= 89
        and _mega_moe_mma_type(experts)
        in (
            "mxf4xmxf4",
            "fp8xmxfp4",
            "bf16xmxfp4",
        )
    )


def run_mega_routed_experts(
    experts,
    hidden_states: torch.Tensor,
    topk_ids: Optional[torch.Tensor],
    topk_weights: Optional[torch.Tensor],
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_tokens: int,
    activation_clamp: Optional[float] = None,
    routed_scaling_factor: float = 1.0,
    activation: str = "swiglu",
    activation_alpha: Optional[float] = None,
    num_shared_experts: int = 0,
    shared_l1_weights=None,
    shared_l2_weights=None,
    routing_in_buffer: bool = False,
    buf: Optional[SymmBuffer] = None,
    eplb_load_row: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    import deep_gemm

    from sglang.srt.runtime_context import get_parallel

    num_max_tokens_per_rank = (
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    )
    mma_type = _mega_moe_mma_type(experts)
    validate_execution(experts, num_tokens, num_max_tokens_per_rank)
    assert num_tokens <= num_max_tokens_per_rank, (
        f"mega MoE: num_tokens={num_tokens} exceeds cap "
        f"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK="
        f"{num_max_tokens_per_rank}; raise the env var or lower "
        f"--cuda-graph-max-bs-decode / --chunked-prefill-size accordingly"
    )
    fp8_channelwise = mma_type == "fp8xfp8"
    if fp8_channelwise and (
        num_shared_experts
        or shared_l1_weights is not None
        or shared_l2_weights is not None
    ):
        raise ValueError("PPU FP8 MegaMoE requires separate shared experts.")
    if activation == "swigluoai":
        activation = "swiglu_oai"
    if buf is None:
        buf = _get_mega_moe_symm_buffer(
            get_parallel().moe_ep_group.device_group,
            num_experts=experts.num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=top_k,
            hidden=hidden_size,
            intermediate_hidden=intermediate_size,
            num_shared_experts=num_shared_experts,
            mma_type=mma_type,
            activation=activation,
        )
    # The supported SAIL precisions do not consume CUDA's in-buffer TopK handoff.
    assert not routing_in_buffer
    if num_tokens > 0:
        topk_ids_in = topk_ids.to(torch.int64)
        topk_weights_in = topk_weights.to(torch.float32)
    else:
        topk_ids_in = hidden_states.new_empty((0, top_k), dtype=torch.int64)
        topk_weights_in = hidden_states.new_empty((0, top_k), dtype=torch.float32)
    if routed_scaling_factor != 1.0 and not fp8_channelwise:
        topk_weights_in = topk_weights_in * routed_scaling_factor
    deep_gemm.mega_moe_pre_dispatch(
        hidden_states.contiguous(),
        topk_ids_in.contiguous(),
        topk_weights_in.contiguous(),
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        num_tokens=num_tokens,
        group_size=0 if mma_type in ("fp8xfp8", "int8xint8") else 32,
        mma_type=_ppu_mega_moe_mma_type(mma_type),
    )
    mega_kwargs = {"recipe": (1, 1, 32)} if mma_type == "mxf4xmxf4" else {}
    if eplb_load_row is not None:
        mega_kwargs["cumulative_local_expert_recv_stats"] = eplb_load_row
    if activation_alpha is not None:
        mega_kwargs["activation_alpha"] = activation_alpha
    y = torch.empty(
        (max(num_tokens, 1) if fp8_channelwise else num_tokens, hidden_size),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    if mma_type == "int8xint8":
        l1 = (experts.w13_weight, experts.w13_weight_scale)
        l2 = (experts.w2_weight, experts.w2_weight_scale)
    else:
        l1, l2 = experts.mega_l1_weights, experts.mega_l2_weights
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        mega_moe_kernel = getattr(
            deep_gemm,
            {
                "mxf4xmxf4": "fp4_fp4_mega_moe",
                "fp8xmxfp4": "fp8_fp4_mega_moe",
                "bf16xmxfp4": "bf16_fp4_mega_moe",
                "fp8xfp8": "fp8_fp8_mega_moe",
                "int8xint8": "int8_int8_mega_moe",
            }[mma_type],
        )
        mega_moe_kernel(
            y,
            l1,
            l2,
            buf,
            activation=activation,
            activation_clamp=activation_clamp,
            fast_math=True,
            **mega_kwargs,
        )
    y = y[:num_tokens]
    if fp8_channelwise and routed_scaling_factor != 1.0:
        y.mul_(routed_scaling_factor)
    return y


def validate_execution(experts, num_tokens=None, cap=None, *, capturing=None):
    mma_type = getattr(experts, "_mega_moe_mma_type", None)
    if mma_type not in ("fp8xfp8", "int8xint8"):
        return
    if not is_mega_moe_experts_ready(experts):
        raise RuntimeError(
            f"PPU {mma_type} MegaMoE requires packed weights on the supported SM."
        )
    if mma_type == "fp8xfp8":
        if capturing is None:
            from sglang.srt.model_executor.runner_utils.capture_mode import (
                get_is_capture_mode,
            )

            capturing = (
                get_is_capture_mode() or torch.cuda.is_current_stream_capturing()
            )
        if capturing:
            raise RuntimeError("PPU channelwise FP8 MegaMoE requires eager execution.")
    if num_tokens is not None and num_tokens > cap:
        raise RuntimeError(
            f"PPU {mma_type} MegaMoE has no unpacked fallback: {num_tokens} tokens "
            f"exceed SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK={cap}."
        )


def validate_lora(experts):
    if getattr(experts, "_mega_moe_mma_type", None) in (
        "int8xint8",
        "fp8xfp8",
    ) or getattr(getattr(experts, "quant_method", None), "use_sail_mega_moe", False):
        raise ValueError("Packed PPU MegaMoE does not support routed-expert LoRA.")


def mask_fp8_input(experts, hidden_states, bound):
    valid_rows = None
    if getattr(experts, "_mega_moe_mma_type", None) == "fp8xfp8" and bound is not None:
        valid_rows = (
            torch.arange(hidden_states.shape[0], device=hidden_states.device) < bound
        )
        hidden_states = hidden_states.masked_fill(~valid_rows[:, None], 0)
    return hidden_states, valid_rows


def mask_routes(topk_ids, topk_weights, valid_rows):
    if valid_rows is not None and topk_ids is not None:
        topk_ids = topk_ids.masked_fill(~valid_rows[:, None], -1)
        topk_weights = topk_weights.masked_fill(~valid_rows[:, None], 0)
    return topk_ids, topk_weights


def mega_moe_buffer_kimi(moe):
    return _get_mega_moe_symm_buffer(
        get_parallel().moe_ep_group.device_group,
        num_experts=moe.experts.num_experts,
        num_max_tokens_per_rank=envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get(),
        num_topk=moe._mega_top_k,
        hidden=moe.moe_hidden_size,
        intermediate_hidden=moe._mega_intermediate_size,
        mma_type=_mega_moe_mma_type(moe.experts),
        activation="situ",
    )


def forward_mega_experts_kimi(
    moe,
    routed_input: torch.Tensor,
    topk_output,
    *,
    valid_token_count: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run three SAIL precisions, masking padded NaNs before and after dispatch."""
    import deep_gemm

    num_tokens = routed_input.shape[0]
    num_max_tokens_per_rank = (
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    )
    assert num_tokens <= num_max_tokens_per_rank, (
        f"mega MoE: num_tokens={num_tokens} exceeds "
        f"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK="
        f"{num_max_tokens_per_rank}; K3 has no non-mega fallback — raise "
        f"the env var to cover the per-rank rows"
    )
    mma_type = _mega_moe_mma_type(moe.experts)
    buf = moe._mega_moe_buffer()
    if num_tokens > 0:
        topk_ids_in = topk_output.topk_ids.to(torch.int64)
        topk_weights_in = topk_output.topk_weights.to(torch.float32)
    else:
        topk_ids_in = routed_input.new_empty((0, moe._mega_top_k), dtype=torch.int64)
        topk_weights_in = routed_input.new_empty(
            (0, moe._mega_top_k), dtype=torch.float32
        )
    valid_rows = None
    if valid_token_count is not None:
        valid_rows = (
            torch.arange(num_tokens, device=routed_input.device) < valid_token_count
        )
        routed_input = routed_input.masked_fill(~valid_rows[:, None], 0)
        topk_ids_in = topk_ids_in.masked_fill(~valid_rows[:, None], -1)
        topk_weights_in = topk_weights_in.masked_fill(~valid_rows[:, None], 0)
    deep_gemm.mega_moe_pre_dispatch(
        routed_input.contiguous(),
        topk_ids_in.contiguous(),
        topk_weights_in.contiguous(),
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        num_tokens=num_tokens,
        group_size=32,
        mma_type=_ppu_mega_moe_mma_type(mma_type),
    )
    y = torch.empty(
        (num_tokens, moe.moe_hidden_size),
        dtype=torch.bfloat16,
        device=routed_input.device,
    )
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        mega_moe_kernel = getattr(
            deep_gemm,
            {
                "mxf4xmxf4": "fp4_fp4_mega_moe",
                "fp8xmxfp4": "fp8_fp4_mega_moe",
                "bf16xmxfp4": "bf16_fp4_mega_moe",
            }[mma_type],
        )
        situ_kwargs = {
            "situ_beta": moe.experts.moe_runner_config.gemm1_alpha,
            "situ_linear_beta": moe.experts.moe_runner_config.gemm1_clamp_limit,
        }
        if mma_type == "mxf4xmxf4":
            situ_kwargs["recipe"] = (1, 1, 32)
        mega_moe_kernel(
            y,
            moe.experts.mega_l1_weights,
            moe.experts.mega_l2_weights,
            buf,
            activation="situ",
            fast_math=True,
            **situ_kwargs,
        )
    y = y[:num_tokens]
    if valid_rows is not None:
        y.masked_fill_(~valid_rows[:, None], 0)
    if not moe.experts.should_fuse_routed_scaling_factor_in_topk:
        if moe.routed_scaling_factor is not None and moe.routed_scaling_factor != 1.0:
            y.mul_(moe.routed_scaling_factor)
    return y


def require_precision_apis(precision: Optional[str]) -> None:
    try:
        import deep_gemm
    except ImportError as exc:
        raise ValueError(
            "--moe-a2a-backend megamoe on PPU requires the PPU DeepGEMM build"
        ) from exc

    precision_apis = (
        ()
        if precision is None
        else {
            "mxf4xmxf4": ("fp4_fp4_mega_moe", "transform_weights_for_mega_moe"),
            "fp8xmxfp4": ("fp8_fp4_mega_moe", "transform_weights_for_w4a8_mega_moe"),
            "bf16xmxfp4": ("bf16_fp4_mega_moe", "transform_weights_for_w4a16_mega_moe"),
            "fp8xfp8": ("fp8_fp8_mega_moe", "transform_weights_for_fp8_mega_moe"),
            "int8xint8": ("int8_int8_mega_moe", "transform_weights_for_mega_moe"),
        }[precision]
    )
    missing = [
        name
        for name in (*_PPU_MEGA_MOE_DEEP_GEMM_APIS, *precision_apis)
        if not callable(getattr(deep_gemm, name, None))
    ]
    if missing:
        raise ValueError(
            "--moe-a2a-backend megamoe on PPU requires a DeepGEMM build with the "
            "PPU MegaMoE entry points; missing: " + ", ".join(missing)
        )


def _require_ppu_mega_moe_deep_gemm_apis(*, common_only: bool = False) -> None:
    if common_only:
        require_precision_apis(None)
        return
    from sglang.srt.hardware_backend.sail.quantization.mxfp4 import mega_moe_precision

    require_precision_apis(mega_moe_precision())


def validate_mega_moe(device_sm: int) -> None:
    if device_sm == 80:
        return
    if device_sm < 89:
        raise ValueError("--moe-a2a-backend megamoe on PPU requires SM89 or newer.")
    # Check precision-specific APIs after resolving quantization; check common APIs here.
    _require_ppu_mega_moe_deep_gemm_apis(common_only=True)


def should_use_mega_moe(moe, hidden_states: torch.Tensor) -> bool:
    if not get_moe_a2a_backend().is_megamoe():
        return False
    validate_execution(moe.experts, capturing=get_is_capture_mode())
    if not is_mega_moe_experts_ready(moe.experts):
        return False
    if get_is_capture_mode():
        return True

    global_num_tokens = get_dp_global_num_tokens()
    if global_num_tokens and not is_dsa_enable_prefill_cp():
        max_tokens_per_rank = max(global_num_tokens)
    else:
        max_tokens_per_rank = hidden_states.shape[0]
    cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    validate_execution(moe.experts, max_tokens_per_rank, cap, capturing=False)
    if max_tokens_per_rank <= cap:
        _log_mega_moe_hit(moe)
        return True
    assert not getattr(moe.experts, "_mega_moe_weights_localized", False), (
        f"mega MoE: {max_tokens_per_rank} tokens per rank exceed "
        f"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK={cap}; localized "
        f"weights have no non-mega fallback — raise the env var to cover the "
        f"per-rank rows"
    )
    return False


def forward_mega_moe(moe, hidden_states, forward_batch=None, input_ids_global=None):
    from sglang.srt.layers.moe.mega_moe import _local_eplb_load_row

    num_tokens = hidden_states.shape[0]
    valid_rows = None
    if getattr(moe.experts, "_mega_moe_mma_type", None) == "fp8xfp8":
        bound = (
            forward_batch.moe_num_token_non_padded()
            if forward_batch is not None
            else None
        )
        hidden_states, valid_rows = mask_fp8_input(moe.experts, hidden_states, bound)
    fused_shared = moe.mega_shared_l1_weights is not None
    fork_mega_moe = (
        moe.alt_stream is not None
        and (fused_shared or moe.num_fused_shared_experts == 0)
        and num_tokens > 0
        and get_is_capture_mode()
    )

    if fork_mega_moe:
        current_stream = torch.cuda.current_stream()
        moe.alt_stream.wait_stream(current_stream)
        mega_stream_ctx = torch.cuda.stream(moe.alt_stream)
    else:
        mega_stream_ctx = nullcontext()

    shared_output = None if fused_shared else moe._forward_shared_experts(hidden_states)

    # MegaMoE counts the layer's EPLB load in-kernel; the router must not count it too.
    eplb_load_row = _local_eplb_load_row(moe)
    with (
        mega_stream_ctx,
        (
            get_global_expert_distribution_recorder().disable_this_region()
            if eplb_load_row is not None
            else nullcontext()
        ),
    ):
        y = _run_mega_routed(
            moe,
            hidden_states,
            forward_batch,
            input_ids_global,
            num_tokens,
            eplb_load_row=eplb_load_row,
            valid_rows=valid_rows,
        )

    if fork_mega_moe:
        current_stream.wait_stream(moe.alt_stream)

    if shared_output is not None:
        y.add_(shared_output)
    if valid_rows is not None:
        y.masked_fill_(~valid_rows[:, None], 0)
    return y


def _run_mega_routed(
    moe,
    hidden_states,
    forward_batch,
    input_ids_global,
    num_tokens,
    eplb_load_row=None,
    valid_rows=None,
):
    from sglang.srt.layers.moe.mega_moe import _mega_moe_buffer

    hidden_size = moe.config.hidden_size
    buf = _mega_moe_buffer(moe)

    routing = None
    if should_use_mega_gate(moe, hidden_states, forward_batch):
        import deep_gemm

        with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
            routing = run_mega_gate(
                moe,
                hidden_states,
                input_ids_global,
                # Only the fp8xfp4 pre-dispatch can skip its top-k copy (kCopyTopk).
                buf if _mega_moe_mma_type(moe.experts) == "fp8xfp4" else None,
                forward_batch,
            )

    if routing is not None:
        topk_ids = routing.topk_ids
        topk_weights = routing.topk_weights
        routed_scaling_factor = routing.routed_scaling_factor
    elif num_tokens > 0:
        router_logits = moe.gate(hidden_states, forward_batch=forward_batch)
        topk_kwargs = {"input_ids": input_ids_global} if moe.is_hash else {}
        if (
            not moe.is_hash
            and getattr(moe.gate, "e_score_correction_bias_vl", None) is not None
        ):
            topk_output = vision_topk(
                moe,
                router_logits,
                input_ids_global,
            )
        else:
            topk_output = moe.topk(
                hidden_states,
                router_logits,
                **topk_kwargs,
            )
        topk_ids = topk_output.topk_ids
        topk_weights = topk_output.topk_weights
    else:
        topk_ids = None
        topk_weights = None
    topk_ids, topk_weights = mask_routes(topk_ids, topk_weights, valid_rows)
    if routing is None:
        routed_scaling_factor = (
            1.0
            if moe.routed_scaling_factor_fused_in_topk
            else float(moe.routed_scaling_factor)
        )

    return run_mega_routed_experts(
        moe.experts,
        hidden_states,
        topk_ids,
        topk_weights,
        hidden_size=hidden_size,
        intermediate_size=moe.config.moe_intermediate_size,
        top_k=moe.config.num_experts_per_tok + moe.num_fused_shared_experts,
        num_tokens=num_tokens,
        activation_clamp=moe.experts.moe_runner_config.swiglu_limit,
        routed_scaling_factor=routed_scaling_factor,
        num_shared_experts=(
            0 if moe.mega_shared_l1_weights is None else moe.n_shared_experts
        ),
        shared_l1_weights=moe.mega_shared_l1_weights,
        shared_l2_weights=moe.mega_shared_l2_weights,
        routing_in_buffer=routing is not None and routing.in_buffer,
        buf=buf,
        eplb_load_row=eplb_load_row,
    )


def forward_mega_moe_minimax(self, hidden_states, forward_batch):
    from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo

    if not is_mega_moe_experts_ready(self.experts):
        raise RuntimeError("M3.1 MegaMoE weights are not ready on this device")
    num_tokens = hidden_states.shape[0]
    validate_execution(self.experts)
    hidden_states, valid_rows = mask_fp8_input(
        self.experts, hidden_states, forward_batch.num_token_non_padded
    )
    # Overlap with the router and MegaMoE in any capture. Breakable capture
    # joins forked streams before each segment ends, so a break stays correct.
    fork_shared = (
        self.alt_stream is not None
        and self.shared_experts is not None
        and num_tokens > 0
        and get_is_capture_mode()
    )
    if fork_shared:
        self.alt_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.alt_stream):
            shared = self._forward_shared_experts(hidden_states)
    else:
        shared = self._forward_shared_experts(hidden_states) if num_tokens else None
    topk_ids = topk_weights = None
    if num_tokens:
        output = self.topk(
            hidden_states,
            self._compute_router_logits(hidden_states),
            num_token_non_padded=forward_batch.num_token_non_padded,
            expert_location_dispatch_info=(
                ExpertLocationDispatchInfo.init_new(layer_id=self.layer_id)
                if get_exec().moe.enable_eplb
                else None
            ),
        )
        topk_ids, topk_weights = output.topk_ids, output.topk_weights
        if valid_rows is not None:
            topk_ids, topk_weights = mask_routes(topk_ids, topk_weights, valid_rows)
    if self.trtllm_decode_with_mega_moe and forward_batch.forward_mode.is_decode():
        if not num_tokens:
            return hidden_states
        output = self._forward_trtllm_decode(hidden_states, topk_ids, topk_weights)
        return self._add_shared(output, shared, fork_shared)
    output = run_mega_routed_experts(
        self.experts,
        hidden_states,
        topk_ids,
        topk_weights,
        hidden_size=self.config.hidden_size,
        intermediate_size=self.config.intermediate_size,
        top_k=self.config.num_experts_per_tok,
        num_tokens=num_tokens,
        activation=self.experts._minimax_activation,
        activation_clamp=self.config.swiglu_limit,
        **(
            {"activation_alpha": self.config.swiglu_alpha}
            if self.experts._minimax_activation == "swigluoai"
            else {}
        ),
    )
    output = self._add_shared(output, shared, fork_shared)
    if valid_rows is not None:
        output.masked_fill_(~valid_rows[:, None], 0)
    return output
