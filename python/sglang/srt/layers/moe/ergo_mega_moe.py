"""DeepGEMM MegaMoE for Ergo's routed experts (``--moe-a2a-backend megamoe``).

Ergo's experts are ReLU2 and not gated, and each expert's output is RMS-normalized
with that expert's own gain before the route-weighted sum
(``ErgoMoEFeedForward._finalize_routes``). DeepGEMM's SM100 FP8xFP8 / FP8xFP4
MegaMoE runs the whole block in one persistent kernel: dispatch, the ReLU2 FC1,
FC2, the per-expert norm and gain, and the weighted combine. It requires a
DeepGEMM build supporting ``activation="relu2"`` and a
``[num_local_experts, hidden]`` ``post_expert_norm_weight``. The routed
scaling factor is already in the top-k weights, which the kernel applies after
the norm, as Ergo does.

Attention TP holds every token on every rank, so each rank routes its
``ceil(T / tp)`` slice and ``broadcast_y`` returns every rank's rows, which
replaces the attention TP all-gather. A sequence-parallel extend
(``SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL``) holds only that slice on each rank, and
its launches return only the rank's own rows. The shared expert stays outside. A
slice larger than the buffer's per-rank capacity runs as several launches, so
the capacity only sizes the symmetric buffer: there is no non-mega fallback.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.mega_moe import (
    _configure_mega_moe_deep_gemm_num_sms,
    _destroy_mega_moe_localizer,
    _mega_moe_mma_type,
    is_mega_moe_experts_ready,
)
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.utils import is_sm100_supported

if TYPE_CHECKING:
    from deep_gemm.mega import SymmBuffer

    from sglang.srt.models.ergo import ErgoMoEFeedForward

logger = logging.getLogger(__name__)

_SYMM_BUFFERS: dict = {}

_DEEPGEMM_RELU2_ERR = (
    "SGLANG_ERGO_MEGAMOE_IMPL=deepgemm requires an sgl-deep-gemm build with "
    "non-gated relu2 MegaMoE support; use the default "
    "SGLANG_ERGO_MEGAMOE_IMPL=jit on stock sgl-deep-gemm 0.2.9."
)


def ergo_megamoe_impl() -> str:
    """SGLANG_ERGO_MEGAMOE_IMPL, checked: "jit" (default) or "deepgemm"."""
    impl = envs.SGLANG_ERGO_MEGAMOE_IMPL.get()
    if impl not in ("deepgemm", "jit"):
        raise ValueError(
            f"SGLANG_ERGO_MEGAMOE_IMPL must be 'deepgemm' or 'jit'; got {impl!r}."
        )
    return impl


def use_ergo_mega_moe() -> bool:
    """DeepGEMM MegaMoE (this module's path), when it is the chosen implementation."""
    return get_moe_a2a_backend().is_megamoe() and ergo_megamoe_impl() == "deepgemm"


def use_ergo_jit_megamoe() -> bool:
    """The in-tree JIT MegaMoE kernel (models/ergo_megamoe.py)."""
    return get_moe_a2a_backend().is_megamoe() and ergo_megamoe_impl() == "jit"


def check_ergo_mega_moe_parallelism() -> None:
    """Every EP rank must hold all tokens, and attention TP rank r owns slice r."""
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if not is_sm100_supported():
        raise ValueError("Ergo --moe-a2a-backend megamoe needs an SM100-class GPU.")
    if (
        parallel.attn_tp_size != parallel.moe_ep_size
        or parallel.attn_tp_rank != parallel.moe_ep_rank
    ):
        raise ValueError(
            "Ergo --moe-a2a-backend megamoe needs attention TP over the whole EP "
            "group (no attention DP), with matching ranks: attn TP "
            f"{parallel.attn_tp_rank}/{parallel.attn_tp_size}, "
            f"EP {parallel.moe_ep_rank}/{parallel.moe_ep_size}."
        )


def _ep_group():
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().moe_ep_group.device_group


def get_ergo_mega_moe_buffer(module: ErgoMoEFeedForward) -> SymmBuffer:
    """The symmetric buffer shared by every Ergo MoE layer of these shapes. Created
    on first use; `allocate_mega_moe_buffers` creates it before KV cache sizing."""
    import deep_gemm
    from deep_gemm.mega import SymmBuffer

    experts = module.experts
    group = _ep_group()
    mma_type = _mega_moe_mma_type(experts)
    capacity = envs.SGLANG_OPT_ERGO_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        key = (
            id(group),
            experts.num_experts,
            capacity,
            experts.top_k,
            experts.hidden_size,
            experts.intermediate_size_per_partition,
            mma_type,
            deep_gemm.get_num_sms(),
        )
        buf = _SYMM_BUFFERS.get(key)
        if buf is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Allocate the Ergo MegaMoE buffer before CUDA graph capture."
                )
            try:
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
            except (AssertionError, TypeError) as exc:
                raise RuntimeError(_DEEPGEMM_RELU2_ERR) from exc
            _SYMM_BUFFERS[key] = buf
            logger.info(
                f"Ergo MegaMoE {mma_type} buffer: {buf.num_max_tokens_per_rank} "
                f"tokens/rank, {buf.buffer.nbytes / (1 << 30):.2f} GiB"
            )
            # Only the SM100 kernels read the SM locality map; stop the MLOPart helper.
            _destroy_mega_moe_localizer()
            _warm_up_kernels(module, buf)
    return buf


def _launch(
    module: ErgoMoEFeedForward,
    buf: SymmBuffer,
    y: torch.Tensor,
    *,
    broadcast_y: bool = True,
) -> None:
    """``broadcast_y``: ``y`` is a leading slice of ``buf.gathered_y`` that gets every
    rank's rows; else ``y`` gets this rank's rows only (a separate JIT kernel)."""
    import deep_gemm

    experts = module.experts
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        try:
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
                broadcast_y=broadcast_y,
            )
        except (AssertionError, TypeError) as exc:
            raise RuntimeError(_DEEPGEMM_RELU2_ERR) from exc


@torch.no_grad()
def _warm_up_kernels(module: ErgoMoEFeedForward, buf: SymmBuffer) -> None:
    """JIT-compile (or load from DeepGEMM's cache) the kernel of every BLOCK_M the
    token capacity can select, so no request pays a compile. One launch per
    BLOCK_M with no routes; every EP rank creates the buffer at the same point."""
    import time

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
    local_y = (
        buf.gathered_y.new_empty((buf.num_max_tokens_per_rank, buf.hidden))
        if envs.SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL.get()
        else None
    )
    for num_tokens in num_tokens_by_block_m.values():
        _launch(module, buf, buf.gathered_y[: num_ranks * num_tokens])
        if local_y is not None:
            # The sequence-parallel extend's rank-local kernels.
            _launch(module, buf, local_y[:num_tokens], broadcast_y=False)
    torch.cuda.synchronize()
    logger.info(
        f"Ergo MegaMoE kernels for BLOCK_M {sorted(num_tokens_by_block_m)} ready in "
        f"{time.perf_counter() - start:.1f} s"
    )


def allocate_ergo_mega_moe_buffer(module: ErgoMoEFeedForward):
    if not (module.use_mega_moe and is_mega_moe_experts_ready(module.experts)):
        return None
    return get_ergo_mega_moe_buffer(module)


@torch.no_grad()
def forward_ergo_mega_moe(
    module: ErgoMoEFeedForward, hidden_states: torch.Tensor
) -> torch.Tensor:
    """Routed experts' output for all `hidden_states` rows, [num_tokens, hidden] BF16.

    Every EP rank holds the same rows and calls this the same number of times. The
    result may be a view of the symmetric buffer, valid until the next MegaMoE call.
    """
    if not getattr(module.experts, "_mega_moe_weights_built", False):
        raise RuntimeError("Ergo MegaMoE weights are not built.")
    num_tokens, hidden = hidden_states.shape
    if num_tokens == 0:
        return hidden_states.new_empty((0, hidden))
    group = _ep_group()
    num_ranks, rank = group.size(), group.rank()
    buf = get_ergo_mega_moe_buffer(module)
    rows_per_rank = -(-num_tokens // num_ranks)
    capacity = buf.num_max_tokens_per_rank
    out = None
    if rows_per_rank > capacity:
        out = hidden_states.new_empty((num_ranks * rows_per_rank, hidden))
    for chunk_start in range(0, rows_per_rank, capacity):
        chunk = min(capacity, rows_per_rank - chunk_start)
        first = rank * rows_per_rank + chunk_start
        _route_into_buffer(
            module, buf, hidden_states[first : min(first + chunk, num_tokens)]
        )
        y = buf.gathered_y[: num_ranks * chunk]
        _launch(module, buf, y)
        if out is None:
            # Rank-major slices of ceil(T / ranks) rows are the tokens in order.
            return y[:num_tokens]
        out.view(num_ranks, rows_per_rank, hidden)[
            :, chunk_start : chunk_start + chunk
        ].copy_(y.view(num_ranks, chunk, hidden))
    return out[:num_tokens]


@torch.no_grad()
def forward_ergo_mega_moe_rows(
    module: ErgoMoEFeedForward, hidden_states: torch.Tensor, num_real_rows: int
) -> torch.Tensor:
    """Routed experts' output for this rank's rows of a sequence-parallel extend,
    ``[rows, hidden]`` BF16.

    ``hidden_states`` is this rank's ``ceil(T / tp)`` rows: the first
    ``num_real_rows`` are tokens and the rest zero padding, which gets no routes
    and a zero output row. Every EP rank passes the same number of rows, so all
    make the same launches with the same token count.
    """
    if not getattr(module.experts, "_mega_moe_weights_built", False):
        raise RuntimeError("Ergo MegaMoE weights are not built.")
    rows, hidden = hidden_states.shape
    out = hidden_states.new_empty((rows, hidden))
    if rows == 0:
        return out
    buf = get_ergo_mega_moe_buffer(module)
    capacity = buf.num_max_tokens_per_rank
    for chunk_start in range(0, rows, capacity):
        chunk = min(capacity, rows - chunk_start)
        _route_into_buffer(
            module,
            buf,
            hidden_states[chunk_start : min(chunk_start + chunk, num_real_rows)],
        )
        _launch(module, buf, out[chunk_start : chunk_start + chunk], broadcast_y=False)
    return out


def _route_into_buffer(
    module: ErgoMoEFeedForward, buf: SymmBuffer, rows: torch.Tensor
) -> None:
    """Route ``rows`` and quantize them into the buffer's input; the buffer rows
    from ``len(rows)`` up to the capacity get no routes."""
    from sglang.kernels.ops.moe.dsv4 import mega_moe_pre_dispatch

    topk_output = module.topk_router(rows, module.compute_router_logits(rows))
    mega_moe_pre_dispatch(
        rows,
        topk_output.topk_ids.to(torch.int32),
        topk_output.topk_weights.to(torch.float32),
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        quant_group_size=32,
    )
