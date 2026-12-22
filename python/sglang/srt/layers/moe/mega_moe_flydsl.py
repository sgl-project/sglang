# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""Aiter MegaMoEV2 (gfx95), MegaMoEGfx1250 and MegaMoEGfx942Fp8 adapters for the SGLang MegaMoE hooks."""

from __future__ import annotations

import functools
import logging
import os
from contextlib import nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.moe.fill_padded_rows import _fill_padded_rows
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
from sglang.srt.layers.dp_attention import (
    get_dp_global_num_tokens,
    get_is_extend_in_batch,
)
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.runtime_context import get_flags, get_parallel
from sglang.srt.utils import is_gfx942_supported, is_gfx1250_supported

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

logger = logging.getLogger(__name__)

_MORI_SHMEM_READY = False
_MEGA_MOE_INSTANCE: dict = {}
_is_gfx1250 = is_gfx1250_supported()
_is_gfx942 = is_gfx942_supported()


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
    ranks (DP counts are gathered only under require_mlp_tp_gather), so only
    the step kind decides.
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
    if _is_gfx942:
        _build_gfx942_weights(layer)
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
):
    rank, world = _ep_rank_world()
    shape_key = (rank, world, model_dim, inter_dim, experts, topk, quant, swiglu_limit)
    mega = _MEGA_MOE_INSTANCE.get((*shape_key, mtpr))
    if mega is not None:
        return mega
    _ensure_mori_shmem()
    backend = _import_aiter_megamoe()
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
        )
        logger.info("Aiter MegaMoE: built capacity max_tok_per_rank=%d", capacity)
    return _MEGA_MOE_INSTANCE[(*shape_key, mtpr)]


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
    overlap = _should_overlap_shared_and_routed(moe, num_tokens)
    if overlap:
        current_stream = torch.cuda.current_stream()
        moe.alt_stream.wait_stream(current_stream)
        shared_output = moe._forward_shared_experts(hidden_states)
        stream_context = torch.cuda.stream(moe.alt_stream)
    else:
        shared_output = moe._forward_shared_experts(hidden_states)
        stream_context = nullcontext()

    with stream_context:
        output = _run_mega_routed(moe, hidden_states, forward_batch, input_ids_global)
    if overlap:
        current_stream.wait_stream(moe.alt_stream)
    if shared_output is not None:
        output.add_(shared_output)
    return output


def _should_overlap_shared_and_routed(
    moe: DeepseekV2MoE,
    num_tokens: int,
) -> bool:
    if envs.SGLANG_AITER_MEGA_RANK_SYNC.get():
        return False
    return (
        moe.alt_stream is not None
        and moe.num_fused_shared_experts == 0
        and num_tokens > 0
        and get_is_capture_mode()
    )


def _run_mega_routed(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch | None,
    input_ids_global: torch.Tensor | None,
) -> torch.Tensor:
    num_tokens = hidden_states.shape[0]
    hidden_size = moe.config.hidden_size
    topk = moe.config.num_experts_per_tok + moe.num_fused_shared_experts
    experts = moe.experts.num_experts
    if num_tokens:
        router_logits = moe.gate(hidden_states, forward_batch=forward_batch)
        topk_kwargs = {"input_ids": input_ids_global} if moe.is_hash else {}
        topk_output = moe.topk(
            hidden_states,
            router_logits,
            **topk_kwargs,
        )
        x_in = hidden_states
        topk_ids = topk_output.topk_ids.to(torch.int32)
        topk_weights = topk_output.topk_weights.to(torch.float32)
        num_token_non_padded, _ = moe.topk.routing_inputs()
        # gfx1250 dispatch sends each id to its owner rank and has no sentinel.
        if not _is_gfx1250 and num_token_non_padded is not None:
            _fill_padded_rows(
                topk_ids,
                num_token_non_padded,
                experts,
            )
    else:
        rank_sync = envs.SGLANG_AITER_MEGA_RANK_SYNC.get()
        x_in = (
            hidden_states.new_ones((1, hidden_size))
            if rank_sync
            else hidden_states.new_zeros((1, hidden_size))
        )
        if rank_sync or _is_gfx1250:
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
            topk_ids = torch.full(
                (1, topk),
                experts,
                device=hidden_states.device,
                dtype=torch.int32,
            )
            topk_weights = hidden_states.new_zeros((1, topk), dtype=torch.float32)

    selected_mtpr = _select_mtpr(forward_batch)
    x_in = x_in.contiguous()
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    assert x_in.shape[0] <= selected_mtpr, (
        f"Aiter MegaMoE local tokens {x_in.shape[0]} exceed MTPR {selected_mtpr}"
    )
    swiglu_limit = float(getattr(moe.config, "swiglu_limit", 0.0) or 0.0)
    if _is_gfx1250:
        mega = _get_or_build_mega_moe_gfx1250(
            moe.experts,
            model_dim=hidden_size,
            experts=experts,
            topk=topk,
            swiglu_limit=swiglu_limit,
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
        mega = _get_or_build_mega_moe(
            moe.experts,
            model_dim=hidden_size,
            inter_dim=moe.config.moe_intermediate_size,
            experts=experts,
            topk=topk,
            quant=envs.SGLANG_AMD_FLYDSL_MEGA_QUANT.get() or "a8w4",
            swiglu_limit=swiglu_limit,
            mtpr=selected_mtpr,
        )
        _swap_layer_weights(mega, moe.experts)
        output = mega.forward(x_in, topk_weights, topk_ids, slice_output=False)[
            :num_tokens
        ]

    if not moe.routed_scaling_factor_fused_in_topk:
        output.mul_(moe.routed_scaling_factor)
    return output


# ----------------------------------------------------------------------------- gfx942: aiter MegaMoEGfx942Fp8
# Block-FP8 (128x128) routed experts, SiLU, EP 2 / 4 / 8, up to 512 tokens per rank and call (Qwen3 / Qwen3.5 /
# Qwen3-Next). Those MoE blocks have no non-mega fallback, so a forward with more rows than the capacity runs in
# chunks (every EP rank takes the same number).
_GFX942_MAX_TOK = 512
# Per geometry: None (each capacity takes its fastest kernel) or "ag35" (every capacity runs the generic kernel, so
# they share one prepared-weight layout). Decided at weight build time from shapes only: every rank agrees.
_GFX942_KERNEL: dict = {}


def _gfx942_capacities() -> tuple[int, ...]:
    return tuple(sorted({min(c, _GFX942_MAX_TOK) for c in _capacities()}))


def _gfx942_select_capacity(forward_batch: ForwardBatch | None) -> int:
    return min(_select_mtpr(forward_batch), _GFX942_MAX_TOK)


def _model_num_layers() -> int:
    """Layers of the served model (bounds its MoE layers), from its config.json."""
    import json

    from sglang.srt.runtime_context import get_server_args

    try:
        with open(os.path.join(get_server_args().model_path, "config.json")) as f:
            cfg = json.load(f)
        return int(cfg.get("text_config", cfg)["num_hidden_layers"])
    except Exception:  # remote or unusual checkpoints: assume a large model
        return 96


def _gfx942_kernel_choice(hidden, inter, experts, topk, world):
    """The tuned EP8 decode kernels use another weight layout than the larger capacity: keep both layouts only when
    the extra copy of this rank's experts fits SGLANG_AMD_GFX942_MEGA_MOE_DUAL_LAYOUT_GB."""
    from aiter.ops.flydsl import mega_moe_gfx942_fp8 as g

    key = (hidden, inter, experts, topk, world)
    if key not in _GFX942_KERNEL:
        caps = _gfx942_capacities()
        layouts = {
            g.weight_layout(hidden, inter, experts, topk, world, c) for c in caps
        }
        choice = None
        if len(layouts) > 1:
            per_layer = (
                3 * (experts // world) * hidden * inter
            )  # fp8 bytes of one layout
            extra_gb = (len(layouts) - 1) * per_layer * _model_num_layers() / (1 << 30)
            budget = float(envs.SGLANG_AMD_GFX942_MEGA_MOE_DUAL_LAYOUT_GB.get())
            choice = "ag35" if extra_gb > budget else None
            logger.info(
                "Aiter MegaMoEGfx942Fp8: capacities %s use layouts %s (+%.1f GB per GPU, budget %.0f GB): %s",
                caps,
                sorted(layouts),
                extra_gb,
                budget,
                "one ag35 layout" if choice else "both kept",
            )
        _GFX942_KERNEL[key] = choice
    return _GFX942_KERNEL[key]


def _build_gfx942_weights(layer) -> None:
    """Pack this layer's local experts once per weight layout the capacities use; free the checkpoint layout."""
    from aiter.ops.flydsl import mega_moe_gfx942_fp8 as g

    if getattr(layer, "num_fused_shared_experts", 0):
        raise ValueError(
            "gfx942 aiter MegaMoE runs routed experts only; disable shared-expert fusion"
        )
    w13, w2 = layer.w13_weight.data, layer.w2_weight.data
    s13, s2 = layer.w13_weight_scale_inv.data, layer.w2_weight_scale_inv.data
    nl, n2, hidden = w13.shape
    experts, topk, inter = layer.num_experts, layer.top_k, n2 // 2
    kernel = _gfx942_kernel_choice(hidden, inter, experts, topk, experts // nl)
    packs = {}
    for cap in _gfx942_capacities():
        key = g.weight_layout(
            hidden, inter, experts, topk, experts // nl, cap, None, kernel
        )
        if key not in packs:
            packs[key] = g.prepare_weights(
                w13,
                s13,
                w2,
                s2,
                experts=experts,
                topk=topk,
                max_tok_per_rank=cap,
                kernel=kernel,
            )
    layer._mega_gfx942_packs = packs
    layer.w13_weight.data = w13.new_empty((0,))
    layer.w2_weight.data = w2.new_empty((0,))
    layer._mega_moe_weights_built = True


def _get_or_build_gfx942(*, hidden: int, inter: int, experts: int, topk: int, cap: int):
    from aiter.ops.flydsl.mega_moe_gfx942_fp8 import MegaMoEGfx942Fp8

    rank, world = _ep_rank_world()
    shape_key = ("gfx942", rank, world, hidden, inter, experts, topk)
    mega = _MEGA_MOE_INSTANCE.get((*shape_key, cap))
    if mega is not None:
        return mega
    _ensure_mori_shmem()
    # every capacity on the first (eager) call, in the same order on every rank: construction is collective
    for capacity in _gfx942_capacities():
        key = (*shape_key, capacity)
        if key not in _MEGA_MOE_INSTANCE:
            _MEGA_MOE_INSTANCE[key] = MegaMoEGfx942Fp8(
                rank=rank,
                world_size=world,
                model_dim=hidden,
                inter_dim=inter,
                experts=experts,
                topk=topk,
                max_tok_per_rank=capacity,
                kernel=_gfx942_kernel_choice(hidden, inter, experts, topk, world),
            )
            logger.info(
                "Aiter MegaMoEGfx942Fp8: built capacity max_tok_per_rank=%d (%s kernel)",
                capacity,
                _MEGA_MOE_INSTANCE[key].config.kernel,
            )
    return _MEGA_MOE_INSTANCE[(*shape_key, cap)]


def _gfx942_chunks(num_tokens: int, cap: int) -> int:
    """Launches this forward takes; every EP rank must take the same number."""
    if get_is_capture_mode():
        return 1  # decode graph buckets fit the decode capacity
    global_num_tokens = get_dp_global_num_tokens()
    if isinstance(global_num_tokens, (list, tuple)) and global_num_tokens:
        num_tokens = max(int(n) for n in global_num_tokens)
    return max(1, -(-num_tokens // cap))


def run_mega_routed_gfx942(
    experts,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor | None,
    topk_weights: torch.Tensor | None,
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_tokens: int,
    forward_batch: ForwardBatch | None = None,
) -> torch.Tensor:
    """Routed experts of this rank's rows, fully combined (bf16 [num_tokens, hidden_size])."""
    from sglang.srt.layers.moe.topk import resolve_routing_inputs

    cap = _gfx942_select_capacity(forward_batch)
    mega = _get_or_build_gfx942(
        hidden=hidden_size,
        inter=intermediate_size,
        experts=experts.num_experts,
        topk=top_k,
        cap=cap,
    )
    mega.bind_layer(experts.layer_id, *experts._mega_gfx942_packs[mega.config.kernel])
    if num_tokens:
        x = hidden_states.contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        wts = topk_weights.to(torch.float32).contiguous()
        # graph-padded rows carry stale routing: mask them (an id >= experts contributes nothing) so they cost no
        # expert work
        num_token_non_padded, _ = resolve_routing_inputs(
            layer_id=experts.layer_id, is_draft=False
        )
        if num_token_non_padded is not None:
            if ids.data_ptr() == topk_ids.data_ptr():
                ids = ids.clone()
            _fill_padded_rows(ids, num_token_non_padded, experts.num_experts)
    else:
        x = hidden_states.new_empty((0, hidden_size))
        ids = hidden_states.new_empty((0, top_k), dtype=torch.int32)
        wts = hidden_states.new_empty((0, top_k), dtype=torch.float32)
    chunks = _gfx942_chunks(num_tokens, cap)
    if chunks == 1:
        # a view of the operator's output buffer, consumed before the next MoE layer runs
        return mega(x, wts, ids)
    out = hidden_states.new_empty((num_tokens, hidden_size))
    for c in range(chunks):
        a, b = min(c * cap, num_tokens), min((c + 1) * cap, num_tokens)
        out[a:b] = mega(x[a:b], wts[a:b], ids[a:b])
    return out
