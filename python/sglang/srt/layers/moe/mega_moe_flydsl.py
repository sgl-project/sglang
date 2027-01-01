# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""Aiter MegaMoEV2 (gfx95) and MegaMoEGfx1250 adapters for the SGLang MegaMoE hooks."""

from __future__ import annotations

import functools
import inspect
import logging
from contextlib import nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.moe.fill_padded_rows import _fill_padded_rows
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
from sglang.srt.layers.dp_attention import (
    dp_gather_width,
    get_dp_global_num_tokens,
    get_is_extend_in_batch,
)
from sglang.srt.layers.moe.mega_moe_dsv4_router import (
    dsv4_mega_route,
    mega_prequant_inputs,
    mega_takes_prequant,
)
from sglang.srt.layers.moe.topk import megamoe_routing, megamoe_topk_masks_padded_rows
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.models.deepseek_common.amd.deepseek_v2_hip_moe import (
    batch_has_images,
    forward_gate,
)
from sglang.srt.multimodal.dsv41.vl_routing import vision_topk
from sglang.srt.runtime_context import get_flags, get_parallel
from sglang.srt.utils import is_gfx1250_supported

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

logger = logging.getLogger(__name__)

_MORI_SHMEM_READY = False
_MEGA_MOE_INSTANCE: dict = {}
# The older bind_layer API assigns a slot per module (draft layers reuse ids).
_LAYER_SLOTS: dict = {}
_LAYER_SLOT_MARGIN = 8
_is_gfx1250 = is_gfx1250_supported()
# Large-input slots past the target stack's: an MTP stack shares its instance and
# has one layer.
_MTP_LAYER_SLOTS = 1


def _import_aiter_megamoe():
    try:
        from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2
        from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4
    except ImportError as exc:
        raise ImportError(
            "Aiter MegaMoE requires a package containing MegaMoEV2 and the "
            f"A16W4 shuffle operators. Original import error: {exc}"
        ) from exc

    return SimpleNamespace(
        op=MegaMoEV2,
        shuffle_weight=shuffle_weight_a16w4,
        shuffle_scale=shuffle_scale_a16w4,
    )


def _mtpr() -> int:
    mtpr = int(envs.SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR.get())
    if mtpr <= 0 or mtpr & (mtpr - 1):
        raise ValueError(
            f"SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR={mtpr} must be a positive power of two"
        )
    return mtpr


def _decode_mtpr() -> int:
    decode_mtpr = int(envs.SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR.get())
    if decode_mtpr == 0:
        return 0
    mtpr = _mtpr()
    if decode_mtpr < 0 or decode_mtpr > mtpr or decode_mtpr & (decode_mtpr - 1):
        raise ValueError(
            f"SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR={decode_mtpr} must be 0 (off) "
            "or a power of two no larger than "
            f"SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR={mtpr}"
        )
    if decode_mtpr == mtpr:
        _warn_decode_mtpr_merged(mtpr)
        return 0
    return decode_mtpr


@functools.cache
def _warn_decode_mtpr_merged(mtpr: int) -> None:
    logger.warning(
        "SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR equals "
        "SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR=%d; running one MegaMoE capacity",
        mtpr,
    )


def _capacities() -> tuple[int, ...]:
    decode_mtpr = _decode_mtpr()
    return (decode_mtpr, _mtpr()) if decode_mtpr else (_mtpr(),)


def _is_decode_step_mode(forward_batch: ForwardBatch | None) -> bool:
    # IDLE also runs in prefill steps; _select_mtpr tells the two apart.
    if forward_batch is None:
        return False
    mode = forward_batch.forward_mode
    return (
        mode.is_decode_or_idle() or mode.is_target_verify() or mode.is_draft_extend_v2()
    )


def _select_mtpr(forward_batch: ForwardBatch | None) -> int:
    """The capacity this forward runs with; every EP rank must pick the same one.

    Local token counts, graph buckets and graph-vs-eager can differ across
    ranks, so only the step kind decides.
    """
    mtpr = _mtpr()
    decode_mtpr = _decode_mtpr()
    if not decode_mtpr or not _is_decode_step_mode(forward_batch):
        return mtpr
    if get_is_capture_mode():
        # Decode-step graphs replay only when no DP rank extends
        # (can_run_decode_cuda_graph is min-reduced over the group).
        return decode_mtpr
    # is_extend_in_batch is max-reduced over the DP group.
    return mtpr if get_is_extend_in_batch() else decode_mtpr


@functools.cache
def _forward_params(op_cls) -> frozenset[str]:
    return frozenset(inspect.signature(op_cls.forward).parameters)


def _routes_per_call(op_cls) -> bool:
    """Whether this MegaMoEv2 picks a staged, small- or large-input route per call."""
    return "max_tokens" in _forward_params(op_cls)


def _row_bound_kwargs(mega, run_tokens: int, mtpr: int) -> dict[str, int]:
    """``max_tokens`` of this call: the rows of the widest DP rank, which pick aiter's
    route. Every EP rank must pass the same value, idle ranks included, or the
    collective dispatch hangs, so it is the gathered DP max alone: aiter refuses a
    rank whose own rows exceed it. Empty (aiter's per-call default) for an aiter
    without ``max_tokens``, for prefill CP, whose DP counts are not per-rank rows,
    and for a batch without a count per DP rank (a DP-local draft, a skipped MLP
    all-gather)."""
    if not _routes_per_call(type(mega)) or is_dsa_enable_prefill_cp():
        return {}
    global_num_tokens = get_dp_global_num_tokens()
    dp_width = dp_gather_width()
    if dp_width > 1 and len(global_num_tokens or ()) < dp_width:
        return {}
    # The DP counts include graph padding; without them (attention TP) every
    # rank runs the same rows.
    tokens = max(global_num_tokens) if global_num_tokens else run_tokens
    rows = min(tokens, mtpr)
    if rows <= 0:
        return {}
    return {"max_tokens": rows}


def _layer_slot(moe) -> int:
    """This layer's large-input protocol slot: its layer_id, and past the target
    stack's slots for a layer of an MTP stack, whose layer_ids restart at 0."""
    if moe.is_nextn:
        return moe.config.num_hidden_layers + moe.layer_id
    return moe.layer_id


def _select_layer_slot(mega, slot: int) -> None:
    """Point a shared instance's large-input route at a layer's protocol slot."""
    # Only a build that routes per call was sized with a slot per layer; older aiter
    # builds hold a single slot, or have no large-input route at all.
    if _routes_per_call(type(mega)) and mega.large_m_available:
        mega.select_layer_state(slot)


def _takes_fused_route(mega, forward_kwargs: dict[str, int]) -> bool:
    """Whether aiter routes this call to a small- or large-input kernel."""
    max_tokens = forward_kwargs.get("max_tokens")
    if max_tokens is None:
        return "use_large_m" in forward_kwargs
    # route_for: a small capacity that covers max_tokens, else the large route when
    # it is built, else staged.
    return max_tokens <= mega.small_m_mtpr or mega.large_m_available


def _use_dsv4_mega_router() -> bool:
    # gfx1250 dispatch has no pad-id sentinel and its own quant
    return not _is_gfx1250 and envs.SGLANG_HIP_DSV4_MEGA_MOE_ROUTER.get()


def _ep_rank_world():
    parallel = get_parallel()
    return parallel.moe_ep_rank, parallel.moe_ep_size


def _ensure_mori_shmem() -> None:
    global _MORI_SHMEM_READY
    if _MORI_SHMEM_READY:
        return

    import mori.shmem

    group_name = "megamoe_aiter"
    cpu_group = get_parallel().moe_ep_group.cpu_group
    try:
        torch._C._distributed_c10d._register_process_group(group_name, cpu_group)
    except Exception as exc:
        if "already registered" not in str(exc):
            raise
    mori.shmem.shmem_torch_process_group_init(group_name)
    _MORI_SHMEM_READY = True


def build_mega_moe_experts_weights(layer) -> None:
    if getattr(layer, "_mega_moe_weights_built", False):
        return
    if _is_gfx1250:
        # MegaMoEGfx1250 fixes gate_mode=INTERLEAVE; other layouts run silently wrong.
        if not envs.SGLANG_USE_AITER_MOE_GU_ITLV.get():
            raise ValueError(
                "gfx1250 aiter MegaMoE needs interleaved gate/up experts; "
                "unset SGLANG_USE_AITER_MOE_GU_ITLV=0."
            )
        # Only the native-MXFP4 aiter arm in fp8.py produces the shuffled, padded layout.
        if not (
            getattr(layer.w13_weight, "is_shuffled", False)
            and hasattr(layer, "hidden_pad")
            and hasattr(layer, "intermediate_pad")
        ):
            raise ValueError(
                "gfx1250 aiter MegaMoE needs MXFP4 experts loaded through the "
                "aiter MoE path; set SGLANG_USE_AITER=1."
            )
        layer._mega_moe_weights_built = True
        return

    backend = _import_aiter_megamoe()

    def scale_param(name):
        scale = getattr(layer, name, None)
        if scale is None:
            scale = getattr(layer, name + "_inv", None)
        if scale is None:
            raise AttributeError(f"Aiter MegaMoE weight scale {name} is missing")
        return scale

    def shuffle_existing(weight, scale, *, gate_up):
        experts = weight.shape[0]
        shuffled_weight = backend.shuffle_weight(weight, 16, gate_up).contiguous()
        shuffled_scale = backend.shuffle_scale(
            scale.view(-1, scale.shape[-1]), experts, gate_up
        ).contiguous()
        return (
            shuffled_weight.view(torch.uint8).contiguous(),
            shuffled_scale.view(torch.uint8).contiguous(),
        )

    w13_scale = scale_param("w13_weight_scale")
    w2_scale = scale_param("w2_weight_scale")
    layer._mega_w1, layer._mega_w1_scale = shuffle_existing(
        layer.w13_weight.data, w13_scale.data, gate_up=True
    )
    layer._mega_w2, layer._mega_w2_scale = shuffle_existing(
        layer.w2_weight.data, w2_scale.data, gate_up=False
    )

    experts = layer.w13_weight.shape[0]
    layer.w13_weight.data = layer._mega_w1.view(experts, -1)
    w13_scale.data = layer._mega_w1_scale.view(experts, -1)
    layer.w2_weight.data = layer._mega_w2.view(experts, -1)
    w2_scale.data = layer._mega_w2_scale.view(experts, -1)
    layer._mega_moe_weights_built = True


def _get_or_build_mega_moe(
    layer,
    *,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    quant: str,
    swiglu_limit: float,
    mtpr: int,
    num_layers: int,
):
    rank, world = _ep_rank_world()
    shape_key = (rank, world, model_dim, inter_dim, experts, topk, quant, swiglu_limit)
    mega = _MEGA_MOE_INSTANCE.get((*shape_key, mtpr))
    if mega is not None:
        return mega
    _ensure_mori_shmem()
    backend = _import_aiter_megamoe()
    extra = {}
    routed = _routes_per_call(backend.op)
    if routed:
        # routed builds every fused route the layout and capacity support.
        extra["routed"] = True
        # Slots cost memory only on a capacity that builds the large-input route.
        extra["large_m_state_slots"] = num_layers + _MTP_LAYER_SLOTS
    elif _large_m_enabled():
        extra["large_m_state_slots"] = num_layers + _LAYER_SLOT_MARGIN
    elif not envs.SGLANG_OPT_USE_AITER_MEGA_SMALL_M.get():
        logger.warning(
            "Aiter MegaMoE: this aiter's MegaMoEV2.forward takes no max_tokens, so "
            "every call runs the staged route"
        )
    # Construction synchronizes the device and barriers every EP rank, so all
    # capacities are built together on the first (eager) call, in the same order
    # on every rank: a capacity first used later could be inside graph capture.
    for capacity in _capacities():
        key = (*shape_key, capacity)
        if key in _MEGA_MOE_INSTANCE:
            continue
        _MEGA_MOE_INSTANCE[key] = backend.op(
            rank=rank,
            world_size=world,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=experts,
            topk=topk,
            quant=quant,
            w1=layer._mega_w1,
            w1_scale=layer._mega_w1_scale,
            w2=layer._mega_w2,
            w2_scale=layer._mega_w2_scale,
            max_tok_per_rank=capacity,
            swiglu_limit=swiglu_limit,
            **extra,
        )
        # Load every route's kernels now, on every rank together: a first-use load
        # mid-serving stalls the peers already waiting inside a MegaMoE kernel.
        if routed or hasattr(_MEGA_MOE_INSTANCE[key], "preload_aot_bundles"):
            _MEGA_MOE_INSTANCE[key].preload_aot_bundles()
        logger.info("Aiter MegaMoE: built capacity max_tok_per_rank=%d", capacity)
    # The large-input path exists only on the full-capacity instance.
    if (
        not routed
        and _large_m_enabled()
        and not _MEGA_MOE_INSTANCE[(*shape_key, _mtpr())].large_m_available
    ):
        raise RuntimeError(
            "SGLANG_OPT_USE_AITER_MEGA_LARGE_M is set but the aiter large-input path "
            "is not available (is AITER_MEGA_LARGE_M=1 set?)"
        )
    return _MEGA_MOE_INSTANCE[(*shape_key, mtpr)]


def _large_m_enabled() -> bool:
    return envs.SGLANG_OPT_USE_AITER_MEGA_LARGE_M.get()


def _use_large_m(forward_batch: ForwardBatch | None) -> bool:
    if not (
        _large_m_enabled()
        and forward_batch is not None
        and not get_is_capture_mode()
        and forward_batch.is_extend_in_batch
    ):
        return False
    # Use the scheduler's raw all-gathered counts, which match on every rank;
    # global_num_tokens_cpu is rewritten to [1] * dp when an idle rank runs a
    # one-token extend.
    gathered = forward_batch.original_global_num_tokens_cpu
    width = dp_gather_width()
    if width > 1 and len(gathered or ()) < width:
        return False
    min_tokens = envs.SGLANG_OPT_AITER_MEGA_LARGE_M_MIN_TOKENS.get()
    return not (gathered and max(gathered) < min_tokens)


def _small_m_tokens(mega, forward_batch) -> int:
    """DP-global max rows when this call takes the small-input path, else 0."""
    if not envs.SGLANG_OPT_USE_AITER_MEGA_SMALL_M.get() or forward_batch is None:
        return 0
    if mega.small_m_mtpr <= 0:
        raise RuntimeError(
            "SGLANG_OPT_USE_AITER_MEGA_SMALL_M is set but the aiter small-input path is "
            "not available (is AITER_MEGA_SMALL_M=1 set?)"
        )
    if forward_batch.is_extend_in_batch:
        return 0
    # DP-gathered counts (or, in capture, the DP-synchronized graph bucket) are
    # the same on every rank, so every EP rank makes the same choice.
    global_num_tokens = get_dp_global_num_tokens()
    if not global_num_tokens or len(global_num_tokens) < dp_gather_width():
        return 0
    max_tokens = max(global_num_tokens)
    return max_tokens if max_tokens <= mega.small_m_mtpr else 0


def _legacy_fused_paths(op_cls) -> bool:
    return not _routes_per_call(op_cls) and (
        _large_m_enabled() or envs.SGLANG_OPT_USE_AITER_MEGA_SMALL_M.get()
    )


def _bind_fused_paths(mega, layer, *, use_large_m: bool) -> None:
    """Bind this layer's weights and protocol slot; one operator serves every path."""
    if _large_m_enabled() and mega.large_m_available:
        mega.set_large_m_enabled(use_large_m)
    mega.bind_layer(
        layer_slot=_LAYER_SLOTS.setdefault(id(layer), len(_LAYER_SLOTS)),
        w1=layer._mega_w1,
        w1_scale=layer._mega_w1_scale,
        w2=layer._mega_w2,
        w2_scale=layer._mega_w2_scale,
    )


def _get_or_build_mega_moe_gfx1250(
    layer, *, model_dim: int, experts: int, topk: int, swiglu_limit: float, mtpr: int
):
    from aiter import QuantType
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import MegaMoEGfx1250
    from aiter.ops.flydsl.moe_common import GateMode

    from sglang.srt.layers.moe.moe_runner.aiter import _aiter_activation
    from sglang.srt.layers.moe.token_dispatcher.moriep import _init_cco_communicator

    rank, world = _ep_rank_world()
    # Padded intermediate size of the stored [E, 2 * inter, model_dim // 2] w13.
    inter_dim = layer.w13_weight.shape[1] // 2
    activation = _aiter_activation(layer.moe_runner_config)
    key = (
        rank,
        world,
        model_dim,
        inter_dim,
        experts,
        topk,
        activation,
        swiglu_limit,
        layer.hidden_pad,
        layer.intermediate_pad,
        mtpr,
    )
    mega = _MEGA_MOE_INSTANCE.get(key)
    if mega is None:
        # Dispatch window plus fused-combine staging, doubled for headroom;
        # this aiter has no required_vmm_bytes().
        arena_bytes = 2 * (world + topk) * mtpr * model_dim * 2 + (1 << 28)
        comm = _init_cco_communicator(
            group=get_parallel().moe_ep_group,
            instance_id=0,
            per_rank_vmm_gb=-(-arena_bytes // (1 << 30)),
        )
        mega = MegaMoEGfx1250(
            communicator=comm,
            rank=rank,
            world_size=world,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=experts,
            topk=topk,
            max_tokens_per_rank=mtpr,
            activation=activation,
            gate_mode=GateMode.INTERLEAVE.value,
            quant_type=QuantType.per_1x32,
            hidden_pad=layer.hidden_pad,
            intermediate_pad=layer.intermediate_pad,
            swiglu_limit=swiglu_limit,
            # The flydsl dispatch does not pack received rows from slot 0, so the
            # receive bound below would cut live rows; mori packs them.
            dispatch_backend="mori",
            dispatch_wire="bf16",
        )
        comm.barrier()
        _MEGA_MOE_INSTANCE[key] = mega
    return mega


def _recv_token_bound(num_tokens: int, ep_world: int, max_recv: int) -> int | None:
    # Dispatch de-duplicates per destination rank, so a rank receives at most
    # the group's token total; a python int keeps the GEMM grid graph-static.
    # An idle rank still dispatches one dummy row with real expert ids.
    # Without an MLP all-gather the list holds only the local count.
    # Prefill graphs may replay a different bucket on each DP rank, so a bound
    # captured from one rank's bucket can drop rows its peers send.
    if get_flags().dp.capturing_prefill_graph:
        return None
    global_num_tokens = get_dp_global_num_tokens()
    if (
        not isinstance(global_num_tokens, (list, tuple))
        or len(global_num_tokens) != ep_world
        or not all(isinstance(n, int) for n in global_num_tokens)
        or is_dsa_enable_prefill_cp()
    ):
        return None
    bound = max(sum(max(n, 1) for n in global_num_tokens), num_tokens)
    return bound if bound < max_recv else None


def _swap_layer_weights(mega, layer) -> None:
    mega._s1_w1 = layer._mega_w1
    mega._s1_w1_scale = layer._mega_w1_scale
    mega.w2 = layer._mega_w2
    mega.w2_scale = layer._mega_w2_scale


def should_use_mega_moe(moe: DeepseekV2MoE, hidden_states: torch.Tensor) -> bool:
    if not get_moe_a2a_backend().is_megamoe():
        return False
    if not getattr(moe.experts, "_mega_moe_weights_built", False):
        return False
    if get_is_capture_mode():
        return True
    global_num_tokens = get_dp_global_num_tokens()
    if global_num_tokens and not is_dsa_enable_prefill_cp():
        max_tokens = max(global_num_tokens)
    else:
        max_tokens = hidden_states.shape[0]
    return max_tokens <= _mtpr()


def forward_mega_moe(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch | None = None,
    input_ids_global: torch.Tensor | None = None,
) -> torch.Tensor:
    num_tokens = hidden_states.shape[0]
    if _is_gfx1250:
        # MegaMoEGfx1250 has no fused small-/large-input route to plan.
        plan = None
        fused_route = False
    else:
        plan = _mega_call_plan(moe, num_tokens, forward_batch)
        fused_route = _takes_fused_route(plan[0], plan[2])
    shared_in = (
        _shared_expert_input(moe, plan[0], hidden_states)
        if fused_route and _routes_per_call(type(plan[0]))
        else None
    )
    if shared_in is not None:
        # aiter returns routed + shared.
        return _run_mega_routed(
            moe, hidden_states, forward_batch, input_ids_global, plan, shared_in
        )
    overlap = _should_overlap_shared_and_routed(
        moe, num_tokens, fused_route=fused_route
    )
    if overlap:
        current_stream = torch.cuda.current_stream()
        moe.alt_stream.wait_stream(current_stream)
        shared_output = moe._forward_shared_experts(hidden_states)
        stream_context = torch.cuda.stream(moe.alt_stream)
    else:
        shared_output = moe._forward_shared_experts(hidden_states)
        stream_context = nullcontext()

    with stream_context:
        output = _run_mega_routed(
            moe, hidden_states, forward_batch, input_ids_global, plan
        )
    if overlap:
        current_stream.wait_stream(moe.alt_stream)
    if shared_output is not None:
        output.add_(shared_output)
    return output


def _should_overlap_shared_and_routed(
    moe: DeepseekV2MoE,
    num_tokens: int,
    *,
    fused_route: bool,
) -> bool:
    if envs.SGLANG_AITER_MEGA_RANK_SYNC.get():
        return False
    # The fused small-/large-input kernels need their whole grid resident while they
    # wait on the peer ranks; a shared-expert kernel beside them on the other stream
    # can keep CTAs out and deadlock the call.
    if fused_route:
        return False
    return (
        moe.alt_stream is not None
        and moe.num_fused_shared_experts == 0
        and num_tokens > 0
        and get_is_capture_mode()
    )


def _shared_expert_input(moe: DeepseekV2MoE, mega, hidden_states: torch.Tensor):
    """The shared expert of these rows as aiter's ``forward(shared_in=)`` takes it,
    or None when the layer runs it beside the routed call.

    aiter computes it inside a fused-route kernel where it can and otherwise calls
    back into the dense launches; either way the call returns routed + shared.
    """
    if "shared_in" not in _forward_params(type(mega)) or not hidden_states.shape[0]:
        return None
    # The FFN norm's fp8 + ue8m0 of these rows, which the dense gate_up reads too.
    operand = getattr(hidden_states, "_hip_mxfp8_operand", None)
    if operand is None or not _shared_expert_fits_shared_in(moe):
        return None
    from aiter.ops.flydsl.kernels.mega_moe.weights import SharedExpertInput

    gate_up, down = moe.shared_experts.gate_up_proj, moe.shared_experts.down_proj
    return SharedExpertInput(
        x_fp8=operand.q,
        x_scale=operand.scale,
        gate_up=gate_up.weight,
        gate_up_scale=gate_up.weight_scale_mx_e8m0,
        down=down.weight,
        down_scale=down.weight_scale_mx_e8m0,
        dense=lambda: moe._forward_shared_experts(hidden_states),
    )


def _shared_expert_fits_shared_in(moe: DeepseekV2MoE) -> bool:
    """What aiter's shared_in cannot check of the layer: an unfused shared expert
    on (16, 16)-preshuffled MXFP8 weights without bias, and a routed scale folded
    into the top-k weights, since nothing may scale routed + shared afterwards."""
    mlp = moe.shared_experts
    return (
        mlp is not None
        and moe.num_fused_shared_experts == 0
        and moe.routed_scaling_factor_fused_in_topk
        and all(
            getattr(proj, "mxfp8_aiter_preshuffled", False) and proj.bias is None
            for proj in (mlp.gate_up_proj, mlp.down_proj)
        )
    )


def _mega_call_plan(moe: DeepseekV2MoE, num_rows: int, forward_batch):
    """This call's instance, its MTPR and the route arguments for binding or forward."""
    hidden_size = moe.config.hidden_size
    inter_dim = moe.config.moe_intermediate_size
    experts = moe.experts.num_experts
    selected_mtpr = _select_mtpr(forward_batch)
    mega = _get_or_build_mega_moe(
        moe.experts,
        model_dim=hidden_size,
        inter_dim=inter_dim,
        experts=experts,
        topk=moe.config.num_experts_per_tok + moe.num_fused_shared_experts,
        quant=envs.SGLANG_AMD_FLYDSL_MEGA_QUANT.get() or "a8w4",
        swiglu_limit=float(getattr(moe.config, "swiglu_limit", 0.0) or 0.0),
        mtpr=selected_mtpr,
        num_layers=moe.config.num_hidden_layers,
    )
    forward_kwargs = _row_bound_kwargs(mega, num_rows, selected_mtpr)
    # Plan the older API here too: shared-stream overlap and forward_prequant
    # must see the same route that the collective will run.
    if _legacy_fused_paths(type(mega)) and not is_dsa_enable_prefill_cp():
        small_m_tokens = _small_m_tokens(mega, forward_batch)
        if small_m_tokens:
            forward_kwargs = {"max_tokens": small_m_tokens}
        elif _use_large_m(forward_batch):
            forward_kwargs = {"use_large_m": True}
    return mega, selected_mtpr, forward_kwargs


def _run_mega_routed(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch | None,
    input_ids_global: torch.Tensor | None,
    plan: tuple | None = None,
    shared_in=None,
) -> torch.Tensor:
    """``plan`` is the caller's _mega_call_plan of these rows, when it made one;
    with ``shared_in`` (_shared_expert_input) the output is routed + shared."""
    num_tokens = hidden_states.shape[0]
    hidden_size = moe.config.hidden_size
    topk = moe.config.num_experts_per_tok + moe.num_fused_shared_experts
    experts = moe.experts.num_experts
    route = None
    if num_tokens and _use_dsv4_mega_router():
        if plan is None:
            plan = _mega_call_plan(moe, num_tokens, forward_batch)
        route_mega, route_mtpr, route_kwargs = plan
        # the quant feeds forward_prequant only, which takes neither the route bound
        # nor the shared expert
        route = dsv4_mega_route(
            moe,
            hidden_states,
            input_ids_global,
            quantize=(
                route_mtpr == _decode_mtpr()
                and not route_kwargs
                and shared_in is None
                and mega_takes_prequant(route_mega)
            ),
        )
    if route is not None:
        x_in = hidden_states
        topk_ids = route.topk_ids
        topk_weights = route.topk_weights
    elif num_tokens:
        use_vision_topk = (
            not moe.is_hash
            and moe.gate.e_score_correction_bias_vl is not None
            and batch_has_images(forward_batch)
        )
        router_logits, router_logits_partials = forward_gate(
            moe, hidden_states, None, fused_gate=not use_vision_topk
        )
        if use_vision_topk:
            topk_output = vision_topk(moe, router_logits, input_ids_global)
            topk_masked_padded_rows = False
        else:
            topk_kwargs = {"input_ids": input_ids_global} if moe.is_hash else {}
            if router_logits_partials is not None:
                topk_kwargs["router_logits_partials"] = router_logits_partials
            with megamoe_routing():
                topk_output = moe.topk(hidden_states, router_logits, **topk_kwargs)
                topk_masked_padded_rows = (
                    not moe.is_hash
                    and megamoe_topk_masks_padded_rows(moe.topk.topk_config)
                )
        x_in = hidden_states
        topk_ids = topk_output.topk_ids.to(torch.int32)
        topk_weights = topk_output.topk_weights.to(torch.float32)
        num_token_non_padded, _ = moe.topk.routing_inputs()
        # gfx1250 dispatch sends each id to its owner rank and has no sentinel.
        if (
            not _is_gfx1250
            and num_token_non_padded is not None
            and not topk_masked_padded_rows
        ):
            _fill_padded_rows(
                topk_ids,
                num_token_non_padded,
                experts,
            )
    elif _is_gfx1250:
        # MegaMoEGfx1250 has no zero-row entry: an idle rank still dispatches
        # one dummy row on its own experts.
        rank_sync = envs.SGLANG_AITER_MEGA_RANK_SYNC.get()
        x_in = (
            hidden_states.new_ones((1, hidden_size))
            if rank_sync
            else hidden_states.new_zeros((1, hidden_size))
        )
        ep_rank, ep_world = _ep_rank_world()
        local_experts = experts // ep_world
        # Keep the dummy ids on this rank even when topk > local_experts.
        topk_ids = (
            ep_rank * local_experts
            + torch.arange(topk, device=hidden_states.device, dtype=torch.int32)
            % local_experts
        ).unsqueeze(0)
        topk_weights = (
            hidden_states.new_full((1, topk), 1.0 / topk, dtype=torch.float32)
            if rank_sync
            else hidden_states.new_zeros((1, topk), dtype=torch.float32)
        )
    else:
        # An idle rank still enters the collective dispatch; MegaMoEv2 takes
        # zero source rows.
        x_in = hidden_states
        topk_ids = hidden_states.new_empty((0, topk), dtype=torch.int32)
        topk_weights = hidden_states.new_empty((0, topk), dtype=torch.float32)

    x_in = x_in.contiguous()
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    if _is_gfx1250:
        selected_mtpr = _select_mtpr(forward_batch)
        assert x_in.shape[0] <= selected_mtpr, (
            f"Aiter MegaMoE local tokens {x_in.shape[0]} exceed MTPR {selected_mtpr}"
        )
        mega = _get_or_build_mega_moe_gfx1250(
            moe.experts,
            model_dim=hidden_size,
            experts=experts,
            topk=topk,
            swiglu_limit=float(getattr(moe.config, "swiglu_limit", 0.0) or 0.0),
            mtpr=selected_mtpr,
        )
        _, ep_world = _ep_rank_world()
        output = mega.forward(
            x_in,
            topk_weights,
            topk_ids,
            w1=moe.experts.w13_weight,
            w2=moe.experts.w2_weight,
            w1_scale=moe.experts.w13_weight_scale_inv,
            w2_scale=moe.experts.w2_weight_scale_inv,
            recv_token_bound=_recv_token_bound(
                x_in.shape[0], ep_world, ep_world * selected_mtpr
            ),
        )[:num_tokens]
    else:
        mega, selected_mtpr, forward_kwargs = plan or _mega_call_plan(
            moe, x_in.shape[0], forward_batch
        )
        assert x_in.shape[0] <= selected_mtpr, (
            f"Aiter MegaMoE local tokens {x_in.shape[0]} exceed MTPR {selected_mtpr}"
        )
        legacy = _legacy_fused_paths(type(mega))
        if legacy:
            _bind_fused_paths(
                mega, moe.experts, use_large_m="use_large_m" in forward_kwargs
            )
        else:
            _swap_layer_weights(mega, moe.experts)
            _select_layer_slot(mega, _layer_slot(moe))
        # forward_prequant takes neither the route bound nor the shared expert
        prequant = (
            mega_prequant_inputs(mega, route, num_tokens)
            if route is not None and not forward_kwargs and shared_in is None
            else None
        )
        if prequant is not None:
            output = mega.forward_prequant(
                *prequant, topk_weights, topk_ids, slice_output=False
            )[:num_tokens]
        elif legacy and "max_tokens" in forward_kwargs:
            output = mega.forward_small_m(
                x_in, topk_weights, topk_ids, slice_output=False, **forward_kwargs
            )[:num_tokens]
        else:
            if legacy:
                forward_kwargs = {}  # use_large_m was consumed by bind_layer
            elif shared_in is not None:
                forward_kwargs = dict(forward_kwargs, shared_in=shared_in)
            output = mega.forward(
                x_in,
                topk_weights,
                topk_ids,
                # The large-input route takes shared_in only into a sliced output.
                slice_output=shared_in is not None,
                **forward_kwargs,
            )[:num_tokens]

    if not moe.routed_scaling_factor_fused_in_topk:
        output.mul_(moe.routed_scaling_factor)
    return output
