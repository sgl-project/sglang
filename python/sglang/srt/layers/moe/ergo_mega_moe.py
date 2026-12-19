# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.mega_moe import (
    _destroy_mega_moe_localizer,
    _mega_moe_ep_rank,
    _mega_moe_mma_type,
    _mega_moe_target_num_sms,
    check_mega_moe_num_experts,
    is_mega_moe_experts_ready,
)
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.runtime_context import (
    get_buffer,
    get_flags,
    get_parallel,
    get_resources,
)
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
from sglang.srt.utils.device import is_sm100_supported

if TYPE_CHECKING:
    from deep_gemm.mega import SymmBuffer

    from sglang.srt.models.ergo import ErgoMoEFeedForward

logger = logging.getLogger(__name__)

_DEFAULT_ERGO_MEGA_MOE_MAX_TOKENS_PER_RANK = 1920
_SYMM_BUFFERS_KEY = "ergo_mega_moe_symm_buffers"


def _symm_buffers() -> dict:
    return get_buffer(_SYMM_BUFFERS_KEY, dict)


def clear_ergo_mega_moe_buffers() -> None:
    get_resources().buffers.pop(_SYMM_BUFFERS_KEY, None)


def use_ergo_mega_moe() -> bool:
    return get_moe_a2a_backend().is_megamoe()


def check_ergo_mega_moe_parallelism() -> None:
    parallel = get_parallel()
    if not is_sm100_supported():
        raise ValueError(
            "Ergo --moe-a2a-backend megamoe requires an SM100-class GPU "
            f"(ep_rank={parallel.moe_ep_rank})."
        )
    if (
        parallel.attn_tp_size != parallel.moe_ep_size
        or parallel.attn_tp_rank != parallel.moe_ep_rank
    ):
        raise ValueError(
            "Ergo --moe-a2a-backend megamoe requires attention TP over the whole EP "
            "group (no attention DP), with matching ranks: attn TP "
            f"{parallel.attn_tp_rank}/{parallel.attn_tp_size}, "
            f"EP {parallel.moe_ep_rank}/{parallel.moe_ep_size}."
        )


def _ep_group():
    return get_parallel().moe_ep_group.device_group


def _ergo_mega_moe_capacity() -> int:
    # DeepGEMM aligns to 1920 rows/rank; larger defaults waste symmetric memory since
    # forward_ergo_mega_moe chunks oversized slices across launches.
    if envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.is_set():
        return envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    return _DEFAULT_ERGO_MEGA_MOE_MAX_TOKENS_PER_RANK


@contextmanager
def _sm_budget_context(current_num_sms: int, target_num_sms: int):
    if target_num_sms == current_num_sms:
        yield
        return
    # lazy: deep_gemm is an optional CUDA extension
    import deep_gemm

    deep_gemm.set_num_sms(target_num_sms)
    try:
        yield
    finally:
        deep_gemm.set_num_sms(current_num_sms)


def _get_ergo_mega_moe_buffer(
    module: ErgoMoEFeedForward,
) -> tuple[SymmBuffer, int]:
    # lazy: deep_gemm is an optional CUDA extension
    import deep_gemm

    experts = module.experts
    group = _ep_group()
    mma_type = _mega_moe_mma_type(experts)
    capacity = _ergo_mega_moe_capacity()
    current_num_sms = deep_gemm.get_num_sms()
    # Size the symmetric buffer without side-stream deductions so pre-pool
    # allocation does not freeze the side-stream SM registry; forward_ergo_mega_moe
    # applies the full launch-time cap when invoking the kernel.
    buffer_num_sms = _mega_moe_target_num_sms(
        current_num_sms, include_side_streams=False
    )
    key = (
        id(group),
        experts.num_experts,
        capacity,
        experts.top_k,
        experts.hidden_size,
        experts.intermediate_size_per_partition,
        mma_type,
        buffer_num_sms,
    )
    buffers = _symm_buffers()
    buf = buffers.get(key)
    if buf is not None:
        return buf, current_num_sms

    check_mega_moe_num_experts(experts.num_experts, group.size())
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "Allocate the Ergo MegaMoE buffer before CUDA graph capture "
            f"(ep_rank={group.rank()})."
        )
    # lazy: deep_gemm is an optional CUDA extension
    from deep_gemm.mega import SymmBuffer

    with _sm_budget_context(current_num_sms, buffer_num_sms):
        buf = SymmBuffer(
            group,
            experts.num_experts,
            capacity,
            experts.top_k,
            experts.hidden_size,
            experts.intermediate_size_per_partition,
            mma_type=mma_type,
            activation="relu2",
            gather_output=True,
        )
        buffers[key] = buf
        logger.info(
            "Ergo MegaMoE %s buffer: %d tokens/rank, %.2f GiB",
            mma_type,
            buf.num_max_tokens_per_rank,
            buf.buffer.nbytes / (1 << 30),
        )
        _destroy_mega_moe_localizer()
        _warm_up_kernels(module, buf)
    return buf, current_num_sms


def get_ergo_mega_moe_buffer(module: ErgoMoEFeedForward) -> SymmBuffer:
    return _get_ergo_mega_moe_buffer(module)[0]


def _launch(
    module: ErgoMoEFeedForward,
    buf: SymmBuffer,
    y: torch.Tensor,
) -> None:
    # lazy: deep_gemm is an optional CUDA extension
    import deep_gemm

    experts = module.experts
    deep_gemm.fp8_fp4_mega_moe(
        y,
        experts.mega_l1_weights,
        experts.mega_l2_weights,
        buf,
        recipe=(1, 1, 32),
        activation="relu2",
        fast_math=True,
        post_expert_norm=True,
        post_expert_norm_weight=module.expert_output_norm.scale[
            module.first_local_expert_id : module.end_local_expert_id
        ],
        post_expert_norm_eps=module.rms_norm_eps,
        broadcast_y=True,
    )


@torch.no_grad()
def _warm_up_kernels(module: ErgoMoEFeedForward, buf: SymmBuffer) -> None:
    # lazy: deep_gemm is an optional CUDA extension
    import deep_gemm

    num_ranks = buf.group.size()
    num_tokens_by_block_m = {}
    for num_tokens in range(1, buf.num_max_tokens_per_rank + 1):
        block_m = deep_gemm.get_block_m_for_mega_moe(
            num_ranks=num_ranks,
            num_experts=buf.num_experts,
            num_max_tokens_per_rank=buf.num_max_tokens_per_rank,
            num_tokens=num_tokens,
            num_topk=buf.num_topk,
            mma_type=buf.mma_type,
        )
        num_tokens_by_block_m.setdefault(block_m, num_tokens)
    start = time.perf_counter()
    buf.topk_idx.fill_(-1)
    buf.topk_weights.zero_()
    for num_tokens in num_tokens_by_block_m.values():
        _launch(module, buf, buf.gathered_y[: num_ranks * num_tokens])
    torch.cuda.synchronize()
    logger.info(
        "Ergo MegaMoE kernels for BLOCK_M %s ready in %.1f s",
        sorted(num_tokens_by_block_m),
        time.perf_counter() - start,
    )


def allocate_ergo_mega_moe_buffer(module: ErgoMoEFeedForward):
    if not (module.use_mega_moe and is_mega_moe_experts_ready(module.experts)):
        return None
    return get_ergo_mega_moe_buffer(module)


@torch.no_grad()
def forward_ergo_mega_moe(
    module: ErgoMoEFeedForward,
    hidden_states: torch.Tensor,
    forward_batch=None,
) -> torch.Tensor:
    if not module.experts._mega_moe_weights_built:
        raise RuntimeError(
            "Ergo MegaMoE weights are not built "
            f"(ep_rank={get_parallel().moe_ep_rank})."
        )
    if hidden_states.dtype != torch.bfloat16:
        raise ValueError(
            "Ergo MegaMoE requires bfloat16 activations, got "
            f"{hidden_states.dtype} (ep_rank={_mega_moe_ep_rank(module.experts)})."
        )
    num_tokens, hidden = hidden_states.shape
    if num_tokens == 0:
        return hidden_states.new_empty((0, hidden))
    group = _ep_group()
    num_ranks, rank = group.size(), group.rank()
    buf, current_num_sms = _get_ergo_mega_moe_buffer(module)
    sm_budget = (current_num_sms, _mega_moe_target_num_sms(current_num_sms))
    rows_per_rank = -(-num_tokens // num_ranks)
    capacity = buf.num_max_tokens_per_rank
    out = None
    if rows_per_rank > capacity:
        out = hidden_states.new_empty((num_ranks * rows_per_rank, hidden))
    topk_cfg = getattr(module.topk_router, "topk_config", None)
    capturer = (
        get_global_experts_capturer()
        if getattr(topk_cfg, "allow_routed_experts_capture", False)
        else None
    )
    local_ids = (
        torch.full(
            (rows_per_rank, module.experts.top_k),
            -1,
            dtype=torch.int32,
            device=hidden_states.device,
        )
        if capturer is not None and out is not None
        else None
    )
    result = None
    with _sm_budget_context(*sm_budget):
        for chunk_start in range(0, rows_per_rank, capacity):
            chunk = min(capacity, rows_per_rank - chunk_start)
            first = rank * rows_per_rank + chunk_start
            rows = hidden_states[first : min(first + chunk, num_tokens)]
            topk_ids = _route_into_buffer(
                module,
                buf,
                rows,
                first=first,
                chunk_start=chunk_start,
                rows_per_rank=rows_per_rank,
                num_tokens=num_tokens,
                num_ranks=num_ranks,
                capture_ids=(
                    local_ids[chunk_start : chunk_start + rows.shape[0]]
                    if local_ids is not None and rows.shape[0] > 0
                    else None
                ),
                suppress_capture=capturer is not None,
                forward_batch=forward_batch,
            )
            if capturer is not None and out is None:
                if rows.shape[0] == rows_per_rank:
                    local_ids = topk_ids.contiguous()
                else:
                    local_ids = torch.full(
                        (rows_per_rank, module.experts.top_k),
                        -1,
                        dtype=torch.int32,
                        device=hidden_states.device,
                    )
                    if rows.shape[0] > 0:
                        local_ids[: rows.shape[0]].copy_(topk_ids)
            y = buf.gathered_y[: num_ranks * chunk]
            _launch(module, buf, y)
            if out is None:
                # Rank-major slices of ceil(T / ranks) rows hold tokens in order.
                result = y[:num_tokens]
                break
            out.view(num_ranks, rows_per_rank, hidden)[
                :, chunk_start : chunk_start + chunk
            ].copy_(y.view(num_ranks, chunk, hidden))
    if capturer is not None:
        # RoutedExpertsCapturer gathers local_ids across attn_tp for A2A backends.
        capturer.capture(layer_id=module.topk_router.layer_id, topk_indices=local_ids)
    return out[:num_tokens] if result is None else result


def _is_cuda_graph_capturing() -> bool:
    if (
        get_is_capture_mode()
        or get_flags().dp.capturing_prefill_graph
        or torch.compiler.is_compiling()
    ):
        return True
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except RuntimeError:
        return False


def _slice_num_token_non_padded(
    *,
    first: int,
    chunk_start: int,
    num_rows: int,
    rows_per_rank: int,
    num_tokens: int,
    num_ranks: int,
    forward_batch=None,
) -> torch.Tensor | None:
    if not has_forward_context():
        return None
    get_bound = get_forward_context().moe_num_token_non_padded
    bound = get_bound() if get_bound is not None else None
    if bound is None:
        return None

    sharded = getattr(forward_batch, "attn_tp_sequence_sharded", None)
    global_bound = getattr(forward_batch, "global_num_token_non_padded", None)
    if sharded is False:
        base, offset, base_rows = bound, first, num_tokens
    elif num_tokens % num_ranks != 0 and global_bound is not None:
        # MegaMoE's ceil chunks differ from tensor_split on uneven widths.
        # Slice the global count with the MegaMoE offset.
        base, offset, base_rows = global_bound, first, num_tokens
    else:
        base, offset, base_rows = bound, chunk_start, rows_per_rank

    if offset == 0 and num_rows == base_rows and base is bound:
        return None

    # Graph capture reuses the warmup forward_batch; caching would record a warm-up tensor.
    if forward_batch is None or _is_cuda_graph_capturing():
        shifted = base if offset == 0 else base - offset
        return shifted.clamp(min=0, max=num_rows)
    cache = getattr(forward_batch, "_ergo_mega_moe_chunk_bounds", None)
    if cache is None:
        cache = {}
        forward_batch._ergo_mega_moe_chunk_bounds = cache
    cache_key = (offset, num_rows)
    entry = cache.get(cache_key)
    if entry is None or entry[0] is not base:
        shifted = base if offset == 0 else base - offset
        slice_bound = shifted.clamp(min=0, max=num_rows)
        cache[cache_key] = (base, slice_bound)
        return slice_bound
    return entry[1]


def _route_into_buffer(
    module: ErgoMoEFeedForward,
    buf: SymmBuffer,
    rows: torch.Tensor,
    *,
    first: int | None = None,
    chunk_start: int = 0,
    rows_per_rank: int | None = None,
    num_tokens: int | None = None,
    num_ranks: int = 1,
    capture_ids: torch.Tensor | None = None,
    suppress_capture: bool = False,
    forward_batch=None,
) -> torch.Tensor:
    # lazy: dsv4 JIT op pulls in CUDA kernel compilation helpers
    from sglang.kernels.ops.moe.dsv4 import mega_moe_pre_dispatch

    if rows.shape[0] == 0:
        top_k = module.experts.top_k
        topk_ids = rows.new_empty((0, top_k), dtype=torch.int32)
        topk_weights = rows.new_empty((0, top_k), dtype=torch.float32)
    else:
        num_rows = rows.shape[0]
        num_token_non_padded = _slice_num_token_non_padded(
            first=chunk_start if first is None else first,
            chunk_start=chunk_start,
            num_rows=num_rows,
            rows_per_rank=num_rows if rows_per_rank is None else rows_per_rank,
            num_tokens=num_rows if num_tokens is None else num_tokens,
            num_ranks=num_ranks,
            forward_batch=forward_batch,
        )
        router_logits = module.compute_router_logits(rows)
        topk_cfg = getattr(module.topk_router, "topk_config", None)
        if suppress_capture and topk_cfg is not None:
            prev_capture = topk_cfg.allow_routed_experts_capture
            topk_cfg.allow_routed_experts_capture = False
            try:
                topk_output = module.topk_router(
                    rows,
                    router_logits,
                    num_token_non_padded=num_token_non_padded,
                )
            finally:
                topk_cfg.allow_routed_experts_capture = prev_capture
        else:
            topk_output = module.topk_router(
                rows,
                router_logits,
                num_token_non_padded=num_token_non_padded,
            )
        topk_ids = topk_output.topk_ids.to(torch.int32)
        topk_weights = topk_output.topk_weights.to(torch.float32)
        if capture_ids is not None:
            capture_ids.copy_(topk_ids)
    mega_moe_pre_dispatch(
        rows,
        topk_ids,
        topk_weights,
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        quant_group_size=32,
    )
    return topk_ids
