"""SAIL MegaMoE runtime: precision ABI, SM budget and symmetric workspaces.

Supports SM80 INT8, SM89 channelwise FP8, and three MXFP4 precisions on SM89+.
Shared experts run outside the vendor kernel. Empty ranks still enter dispatch
and compute so peers can complete the collective.
"""

from __future__ import annotations

import functools
import logging
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
from sglang.srt.layers.dp_attention import get_dp_global_num_tokens
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.runtime_context import get_buffer
from sglang.srt.utils import get_device_sm

if TYPE_CHECKING:
    from deep_gemm import SymmBuffer


class _WorkspaceKey(NamedTuple):
    layout: tuple
    stream: torch.cuda.Stream | None


_device_sm = get_device_sm()
_MEGA_HIT_LOGGER = logging.getLogger("mega_moe")

# Require only the entry points for the selected precision.
_PPU_MEGA_MOE_DEEP_GEMM_APIS = (
    "get_symm_buffer_for_mega_moe",
    "mega_moe_pre_dispatch",
)


# One-shot feature marker, owned by the runtime context rather than the model.
def _mega_moe_hit_state():
    return get_buffer("mega_moe.hit_marker", lambda: {"logged": False})


def _workspaces() -> dict[_WorkspaceKey, SymmBuffer]:
    """Keep writable scratch in its owning runtime, including embedded models."""
    return get_buffer("sail.mega_moe.workspaces", dict)


def _log_mega_moe_hit(moe) -> None:
    state = _mega_moe_hit_state()
    if state["logged"]:
        return
    state["logged"] = True
    experts = moe.experts
    _MEGA_HIT_LOGGER.info(
        "MEGA_MOE_HIT MegaMoE path is live (one-shot marker, per rank): "
        "first_hit_layer=%s experts=%s mma=%s n_shared_experts=%s",
        getattr(moe, "prefix", "?"),
        experts.num_experts,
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


def reserved_num_sms() -> int:
    """Resolve the implicit SAIL budget in each worker, including spawned ranks."""
    field = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS
    return max(field.get(), 0) if field.is_set() else 0


@functools.lru_cache(maxsize=1)
def _physical_num_sms() -> int:
    return torch.cuda.get_device_properties(device="cuda").multi_processor_count


def _mega_moe_max_num_sms() -> Optional[int]:
    if _device_sm == 80:
        return None
    # Keep the physical device count cached, not the caller's current reservation.
    return max(2, _physical_num_sms() - reserved_num_sms())


def _mega_moe_sm_budget(deep_gemm):
    """Read the outer budget once, without changing the process-wide SM count."""
    if _device_sm == 80:
        return None, None
    current_num_sms = deep_gemm.get_num_sms()
    target_num_sms = min(_mega_moe_max_num_sms(), current_num_sms)
    # SM89 permits odd CTA counts; newer kernels retain the even-count contract.
    if _device_sm != 89:
        target_num_sms -= target_num_sms % 2
    return current_num_sms, target_num_sms


@contextmanager
def _configure_mega_moe_deep_gemm_num_sms(deep_gemm, budget=None):
    current_num_sms, target_num_sms = budget or _mega_moe_sm_budget(deep_gemm)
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
    mma_type: str,
    num_shared_experts: int = 0,
    activation: str = "swiglu",
) -> SymmBuffer:
    import deep_gemm

    mma_type = _ppu_mega_moe_mma_type(mma_type)
    if activation == "swigluoai":
        activation = "swiglu_oai"
    quantization = "channelwise" if mma_type == "fp8xfp8" else None
    budget = _mega_moe_sm_budget(deep_gemm)
    layout = (
        id(group),
        num_max_tokens_per_rank,
        num_experts,
        num_topk,
        hidden,
        intermediate_hidden,
        mma_type,
        activation,
        num_shared_experts,
        budget[1],
        quantization,
    )
    key = _WorkspaceKey(layout, torch.cuda.current_stream() if quantization else None)
    workspaces = _workspaces()
    buf = workspaces.get(key)
    if buf is None:
        with _configure_mega_moe_deep_gemm_num_sms(deep_gemm, budget):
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
        workspaces[key] = buf
    return buf


@contextmanager
def mega_moe_allocation_stream(forward_stream):
    """Preallocate on the execution stream to avoid a second post-KV FP8 workspace."""
    if forward_stream is None:
        yield
        return
    current_stream = torch.cuda.current_stream()
    forward_stream.wait_stream(current_stream)
    try:
        with torch.cuda.stream(forward_stream):
            yield
    finally:
        current_stream.wait_stream(forward_stream)


def pp_warmup_stream(forward_stream):
    """Reuse channelwise FP8 workspaces already charged to the pre-KV budget."""
    if any(key.stream == forward_stream for key in _workspaces()):
        return mega_moe_allocation_stream(forward_stream)
    return nullcontext()


def is_mega_moe_experts_ready(experts) -> bool:
    if not experts._mega_moe_weights_built:
        return False
    mma_type = _mega_moe_mma_type(experts)
    if mma_type == "int8xint8":
        return _device_sm == 80
    if mma_type == "fp8xfp8":
        return _device_sm == 89
    return _device_sm >= 89 and mma_type in ("mxf4xmxf4", "fp8xmxfp4", "bf16xmxfp4")


def require_packed_experts(experts) -> None:
    """Check the actual bank after loading, including per-layer quantization exceptions."""
    if not is_mega_moe_experts_ready(experts):
        raise RuntimeError(
            "PPU MegaMoE requires packed routed experts on this device. "
            "Check the expert quantization and any per-layer exclusions."
        )


def reserve_expert_workspace(block):
    """Catch unpacked EP banks and size the Qwen2/3 family from its forward layout."""
    if callable(getattr(block, "mega_moe_buffer", None)):
        # The collector skipped this block because it has no packed weights.
        _check_local_fallback(block.experts)
    if not getattr(block, "_use_mega_moe", False) or not hasattr(
        block, "_mega_hidden_size"
    ):
        return None
    from sglang.srt.layers.moe.mega_moe import mega_moe_symm_buffer

    require_packed_experts(block.experts)
    return mega_moe_symm_buffer(
        block.experts,
        hidden_size=block._mega_hidden_size,
        intermediate_size=block._mega_intermediate_size,
        top_k=block._mega_top_k,
    )


def _check_local_fallback(experts):
    # StandardDispatcher drops remote ids and does not combine EP partials.
    if experts.moe_ep_size > 1:
        raise RuntimeError(
            "PPU MegaMoE with expert parallelism requires packed routed experts "
            "on every sparse layer. Check target and draft quantization exclusions."
        )


def _local_eplb_load_row(moe):
    # All SAIL precisions report local receives in physical expert order.
    # Extra rank-local shared slots are outside the recorder's expert layout.
    if moe.num_fused_shared_experts:
        return None
    from sglang.srt.eplb.expert_distribution import (
        get_global_expert_distribution_recorder,
    )
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().moe_ep_group.device_group
    return (
        get_global_expert_distribution_recorder().get_current_pass_local_count_buffer(
            num_experts=moe.experts.num_experts,
            ep_rank=group.rank(),
            ep_size=group.size(),
        )
    )


def forward_mega_moe(moe, hidden_states, forward_batch=None, input_ids_global=None):
    from sglang.srt.layers.moe.mega_moe import _forward_mega_moe

    hidden_states, valid_rows = prepare_mega_moe_input(
        moe.experts, hidden_states, forward_batch
    )
    y = _forward_mega_moe(
        moe,
        hidden_states,
        forward_batch,
        input_ids_global,
        functools.partial(_run_mega_routed, valid_rows=valid_rows),
        _local_eplb_load_row,
    )
    mask_output_(y, valid_rows)
    return y


def _run_mega_routed(
    moe,
    hidden_states,
    forward_batch,
    input_ids_global,
    num_tokens,
    eplb_load_row,
    valid_rows,
):
    from sglang.srt.hardware_backend.sail.moe.mega_gate import try_mega_gate
    from sglang.srt.layers.moe.mega_moe import _select_mega_moe_routes

    routing = try_mega_gate(moe, hidden_states, forward_batch, input_ids_global)
    topk_ids, topk_weights, routed_scaling_factor = _select_mega_moe_routes(
        moe, hidden_states, forward_batch, input_ids_global, num_tokens, routing
    )
    topk_ids, topk_weights = mask_routes(topk_ids, topk_weights, valid_rows)
    return run_mega_routed_experts(
        moe.experts,
        hidden_states,
        topk_ids,
        topk_weights,
        hidden_size=moe.config.hidden_size,
        intermediate_size=moe.config.moe_intermediate_size,
        top_k=moe.config.num_experts_per_tok + moe.num_fused_shared_experts,
        num_tokens=num_tokens,
        activation_clamp=moe.experts.moe_runner_config.swiglu_limit,
        routed_scaling_factor=routed_scaling_factor,
        eplb_load_row=eplb_load_row,
    )


def run_mega_routed_experts(
    experts,
    hidden_states: torch.Tensor,
    topk_ids: Optional[torch.Tensor],
    topk_weights: Optional[torch.Tensor],
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_tokens: int,
    activation_clamp: Optional[float] = None,
    routed_scaling_factor: float = 1.0,
    activation: str = "swiglu",
    num_shared_experts: int = 0,
    shared_l1_weights=None,
    shared_l2_weights=None,
    routing_in_buffer: bool = False,
    buf: Optional[SymmBuffer] = None,
    eplb_load_row: Optional[torch.Tensor] = None,
    min_reserved_num_sms: int = 0,
    combine_epilogue=None,
    inputs_staged: bool = False,
) -> torch.Tensor:
    if min_reserved_num_sms or combine_epilogue is not None or inputs_staged:
        raise ValueError(
            "SAIL MegaMoE does not support min_reserved_num_sms, "
            "combine_epilogue or inputs_staged."
        )
    if routing_in_buffer:
        raise ValueError("SAIL MegaMoE cannot consume in-buffer TopK routing.")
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
    if mma_type in ("fp8xfp8", "int8xint8") and (
        num_shared_experts
        or shared_l1_weights is not None
        or shared_l2_weights is not None
    ):
        raise ValueError(f"PPU {mma_type} MegaMoE requires separate shared experts.")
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
    # The SITU pre-dispatch accepts the router's native int32 ids.
    id_dtype = torch.int32 if activation == "situ" else torch.int64
    if num_tokens > 0:
        topk_ids_in = topk_ids.to(id_dtype)
        topk_weights_in = topk_weights.to(torch.float32)
    else:
        topk_ids_in = hidden_states.new_empty((0, top_k), dtype=id_dtype)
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
    if not num_tokens:
        # The compute API takes its row count from y. A zero-row pre-dispatch
        # leaves the previous batch in the workspace. Invalidate its first row
        # so the idle placeholder cannot contribute any routes or EPLB counts.
        buf.x[:1].zero_()
        buf.topk_idx[:1].fill_(-1)
        buf.topk_weights[:1].zero_()
    mega_kwargs = {"recipe": (1, 1, 32)} if mma_type == "mxf4xmxf4" else {}
    if eplb_load_row is not None:
        mega_kwargs["cumulative_local_expert_recv_stats"] = eplb_load_row
    if activation == "situ":
        mega_kwargs["situ_beta"] = experts.moe_runner_config.gemm1_alpha
        mega_kwargs["situ_linear_beta"] = experts.moe_runner_config.gemm1_clamp_limit
    else:
        mega_kwargs["activation_clamp"] = activation_clamp
    if activation == "swiglu_oai":
        mega_kwargs["activation_alpha"] = experts.moe_runner_config.gemm1_alpha
    # An idle rank still joins the collective with a non-null output pointer.
    y = torch.empty(
        (max(num_tokens, 1), hidden_size),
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
            fast_math=True,
            **mega_kwargs,
        )
    y = y[:num_tokens]
    if fp8_channelwise and routed_scaling_factor != 1.0:
        y.mul_(routed_scaling_factor)
    return y


def validate_execution(experts, num_tokens=None, cap=None, capturing=None):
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


def mask_input(hidden_states, bound):
    if bound is None:
        return hidden_states, None
    valid_rows = (
        torch.arange(hidden_states.shape[0], device=hidden_states.device) < bound
    )
    return hidden_states.masked_fill(~valid_rows[:, None], 0), valid_rows


def prepare_mega_moe_input(experts, hidden_states, forward_batch):
    if forward_batch is None or getattr(experts, "_mega_moe_mma_type", None) not in (
        "fp8xfp8",
        "int8xint8",
    ):
        return hidden_states, None
    return mask_input(hidden_states, forward_batch.moe_num_token_non_padded())


def mask_output_(output, valid_rows):
    if valid_rows is not None:
        output.masked_fill_(~valid_rows[:, None], 0)


def mask_routes(topk_ids, topk_weights, valid_rows):
    if valid_rows is not None and topk_ids is not None:
        topk_ids = topk_ids.masked_fill(~valid_rows[:, None], -1)
        topk_weights = topk_weights.masked_fill(~valid_rows[:, None], 0)
    return topk_ids, topk_weights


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


def validate_mega_moe(device_sm: int) -> None:
    if device_sm == 80:
        return
    if device_sm < 89:
        raise ValueError("--moe-a2a-backend megamoe on PPU requires SM89 or newer.")
    # Check precision-specific APIs after resolving quantization; check common APIs here.
    require_precision_apis(None)


def should_use_mega_moe(moe, hidden_states: torch.Tensor) -> bool:
    if not moe.moe_a2a_backend.is_megamoe():
        return False
    validate_execution(moe.experts, capturing=get_is_capture_mode())
    if not is_mega_moe_experts_ready(moe.experts):
        _check_local_fallback(moe.experts)
        return False
    if get_is_capture_mode():
        return True

    global_num_tokens = get_dp_global_num_tokens()
    if global_num_tokens and not is_dsa_enable_prefill_cp():
        max_tokens_per_rank = max(global_num_tokens)
        if len(global_num_tokens) > 1:
            from sglang.srt.runtime_context import get_parallel

            parallel = get_parallel()
            if parallel.attn_dp_size > 1 and parallel.attn_cp_size == 1:
                max_tokens_per_rank = -(-max_tokens_per_rank // parallel.attn_tp_size)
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
