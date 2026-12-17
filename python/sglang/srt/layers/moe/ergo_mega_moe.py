# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""DeepGEMM MegaMoE for Ergo's routed experts (``--moe-a2a-backend megamoe``).

Ergo's experts are ReLU2 and not gated, and each expert's output is RMS-normalized
with that expert's own gain before the route-weighted sum
(``ErgoMoEFeedForward._finalize_routes``). DeepGEMM's SM100 FP8 x FP4 MegaMoE runs
the whole block in one persistent kernel: dispatch, the ReLU2 FC1, FC2, the
per-expert norm and gain, and the weighted combine. It needs the patched
sgl-deep-gemm of ``docker/ergo/deepgemm`` (``activation="relu2"`` and a
``[num_local_experts, hidden]`` ``post_expert_norm_weight``). The routed scaling
factor is already in the top-k weights, which the kernel applies after the norm,
as Ergo does.

Attention TP holds every token on every rank, so each rank routes its
``ceil(T / tp)`` slice and ``broadcast_y`` returns every rank's rows, which
replaces the attention TP all-gather. A sequence-parallel extend
(``SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL``) holds only that slice on each rank, and
its launches return only the rank's own rows (``forward_ergo_mega_moe_rows``).
The shared expert stays outside. A slice larger than the buffer's per-rank
capacity runs as several launches, so the capacity only sizes the symmetric
buffer: there is no non-mega fallback.
"""

from __future__ import annotations

import contextlib
import logging
import os
import time
from typing import TYPE_CHECKING

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.mega_moe import (
    _configure_mega_moe_deep_gemm_num_sms,
    _destroy_mega_moe_localizer,
    _mega_moe_mma_type,
)
from sglang.srt.utils import is_sm100_supported

if TYPE_CHECKING:
    from deep_gemm.mega import SymmBuffer

    from sglang.srt.models.ergo import ErgoMoEFeedForward

logger = logging.getLogger(__name__)

_SYMM_BUFFERS: dict = {}
_GCMOE_FLAGS = envs.SGLANG_OPT_ERGO_GCMOE.get()
_GCMOE_PREFETCH_UNITS = envs.SGLANG_OPT_ERGO_GCMOE_PREFETCH_UNITS.get()
_GCMOE_FENCE_MODE = envs.SGLANG_OPT_ERGO_GCMOE_FENCE_MODE.get()
_SMALL_M_FLAGS = envs.SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M.get() | _GCMOE_FLAGS
# Bit 128 mode 2 (LL broadcast) needs the LL region in the symmetric buffer
_GCMOE_LL = bool(_SMALL_M_FLAGS & 128) and _GCMOE_FENCE_MODE == 2
_SMALL_M_MAX_ROWS = envs.SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M_MAX_ROWS.get()
_ROUTE_SIDE_PRIORITY = envs.SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_PRIORITY.get()
_PRE_DISPATCH_OVERLAP = envs.SGLANG_OPT_ERGO_MEGA_MOE_PRE_DISPATCH_OVERLAP.get()
_ROUTER_ROUTE_FUSED = envs.SGLANG_OPT_ERGO_ROUTER_ROUTE_FUSED.get()
_small_m_configured = False
# DeepGEMM patch 0003 (small-M bit 16, "mailbox_dispatch"): each rank pushes its
# rows into the other ranks' mailboxes and builds its expert lists locally (no
# count barrier, no remote pull), for launches of at most 16 rows per rank. It is
# a different cross-rank protocol, so every rank must launch the same row count:
# forward_ergo_mega_moe launches ceil(T / ranks) rows on every rank, and the
# sequence-parallel rows path the same padded count.
_MAILBOX_DISPATCH_BIT = 16
_MAILBOX_MAX_ROWS = 16


def _configure_small_m(deep_gemm) -> bool:
    """Hand SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M (| SGLANG_OPT_ERGO_GCMOE) to DeepGEMM,
    which reads its variables at every launch; True when the small-M kernels can be
    selected. Once per process."""
    global _small_m_configured
    if not _SMALL_M_FLAGS:
        return False
    features = getattr(getattr(deep_gemm, "mega", None), "SMALL_M_FEATURES", None)
    if features is None:
        if not _small_m_configured:
            logger.warning(
                "SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M is set but this DeepGEMM has no "
                "small-M MegaMoE (patch 0002): ignored."
            )
            _small_m_configured = True
        return False
    known = 0
    for value in features.values():
        known |= value
    if _SMALL_M_FLAGS & ~known:
        raise ValueError(
            f"SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M | SGLANG_OPT_ERGO_GCMOE = {_SMALL_M_FLAGS} "
            f"has bits outside DeepGEMM's small-M features {features}."
        )
    if not 0 <= _GCMOE_PREFETCH_UNITS <= 255:
        raise ValueError(
            f"SGLANG_OPT_ERGO_GCMOE_PREFETCH_UNITS={_GCMOE_PREFETCH_UNITS} is outside 0-255."
        )
    if _GCMOE_FENCE_MODE not in (0, 1, 2):
        raise ValueError(
            f"SGLANG_OPT_ERGO_GCMOE_FENCE_MODE={_GCMOE_FENCE_MODE} is not 0, 1 or 2."
        )
    if not _small_m_configured:
        os.environ["DG_MEGA_MOE_SMALL_M"] = str(_SMALL_M_FLAGS)
        os.environ["DG_MEGA_MOE_SMALL_M_MAX_TOKENS"] = str(_SMALL_M_MAX_ROWS)
        if _GCMOE_PREFETCH_UNITS:
            os.environ["DG_MEGA_MOE_GC_PREFETCH_UNITS"] = str(_GCMOE_PREFETCH_UNITS)
        if _SMALL_M_FLAGS & 128:
            os.environ["DG_MEGA_MOE_GC_FENCE_MODE"] = str(_GCMOE_FENCE_MODE)
        names = [k for k, v in features.items() if _SMALL_M_FLAGS & v]
        logger.info(
            f"Ergo MegaMoE small-M features {names} for launches of at most "
            f"{_SMALL_M_MAX_ROWS} rows per rank"
        )
        _small_m_configured = True
    return True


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
    on first use; `allocate_mega_moe_buffers` creates it before KV cache sizing
    (through ``ErgoMoEFeedForward.mega_moe_buffer``)."""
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
                # Only passed when set: DeepGEMM without patch 0004 has no `gc_ll`
                **({"gc_ll": True} if _GCMOE_LL else {}),
            )
            _SYMM_BUFFERS[key] = buf
            logger.info(
                f"Ergo MegaMoE {mma_type} buffer: {buf.num_max_tokens_per_rank} "
                f"tokens/rank, {buf.buffer.nbytes / (1 << 30):.2f} GiB"
            )
            # Only the SM100 kernels read the SM locality map; stop the MLOPart helper.
            _destroy_mega_moe_localizer()
            _configure_small_m(deep_gemm)
            _warm_up_kernels(module, buf)
    return buf


def _launch(
    module: ErgoMoEFeedForward,
    buf: SymmBuffer,
    y: torch.Tensor,
    *,
    broadcast_y: bool = True,
) -> None:
    """``broadcast_y``: ``y`` is a leading slice of ``buf.gathered_y`` that gets
    every rank's rows; else ``y`` gets this rank's rows only (a separate JIT
    kernel)."""
    import deep_gemm

    experts = module.experts
    lo, hi = module.first_local_expert_id, module.end_local_expert_id
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        deep_gemm.fp8_fp4_mega_moe(
            y,
            experts.mega_l1_weights,
            experts.mega_l2_weights,
            buf,
            recipe=(1, 1, 32),
            activation="relu2",
            fast_math=True,
            post_expert_norm=True,
            post_expert_norm_weight=module.expert_output_norm.scale[lo:hi],
            post_expert_norm_eps=module.rms_norm_eps,
            broadcast_y=broadcast_y,
        )


def _warm_up_key(deep_gemm, buf: SymmBuffer, num_tokens: int):
    """What selects the kernel of a launch of ``num_tokens`` rows per rank: its
    BLOCK_M and, with the small-M features, whether the launch is small (and
    with bit 16, whether it takes the mailbox dispatch, its own kernel for at most
    _MAILBOX_MAX_ROWS rows whatever _SMALL_M_MAX_ROWS is)."""
    block_m = deep_gemm.get_block_m_for_mega_moe(
        num_ranks=buf.group.size(),
        num_experts=buf.num_experts,
        num_max_tokens_per_rank=buf.num_max_tokens_per_rank,
        num_tokens=num_tokens,
        num_topk=buf.num_topk,
        mma_type=buf.mma_type,
    )
    if not _configure_small_m(deep_gemm):
        return block_m
    small = num_tokens <= _SMALL_M_MAX_ROWS
    mailbox = bool(_SMALL_M_FLAGS & _MAILBOX_DISPATCH_BIT)
    mailbox = mailbox and num_tokens <= min(_SMALL_M_MAX_ROWS, _MAILBOX_MAX_ROWS)
    return (block_m, small, mailbox)


@torch.no_grad()
def _warm_up_kernels(module: ErgoMoEFeedForward, buf: SymmBuffer) -> None:
    """JIT-compile (or load from DeepGEMM's cache) the kernel of every BLOCK_M the
    token capacity can select, so no request pays a compile. One launch per
    BLOCK_M with no routes; every EP rank creates the buffer at the same point.
    With sequence-parallel extends, the rank-local (``broadcast_y=False``)
    kernels too."""
    import deep_gemm

    from sglang.srt.layers.communication.ergo_seq_parallel import (
        seq_parallel_requested,
    )

    num_ranks = buf.group.size()
    num_tokens_by_key = {}
    for num_tokens in range(1, buf.num_max_tokens_per_rank + 1):
        key = _warm_up_key(deep_gemm, buf, num_tokens)
        num_tokens_by_key.setdefault(key, num_tokens)
    start = time.perf_counter()
    buf.topk_idx.fill_(-1)
    buf.topk_weights.zero_()
    local_y = (
        buf.gathered_y.new_empty((buf.num_max_tokens_per_rank, buf.hidden))
        if seq_parallel_requested()
        else None
    )
    for num_tokens in num_tokens_by_key.values():
        _launch(module, buf, buf.gathered_y[: num_ranks * num_tokens])
        if local_y is not None:
            # The sequence-parallel extend's rank-local kernels.
            _launch(module, buf, local_y[:num_tokens], broadcast_y=False)
    torch.cuda.synchronize()
    logger.info(
        f"Ergo MegaMoE kernels for {sorted(num_tokens_by_key)} ready in "
        f"{time.perf_counter() - start:.1f} s"
    )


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
        part = hidden_states[chunk_start : min(chunk_start + chunk, num_real_rows)]
        _route_into_buffer(module, buf, part)
        _launch(module, buf, out[chunk_start : chunk_start + chunk], broadcast_y=False)
    return out


_ROUTE_SIDE_STREAMS: dict = {}


class ErgoMegaMoeSideRoute:
    """This layer's routing front on a side stream
    (SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_STREAM).

    ``start`` forks a side stream from the current one at the MoE input and runs
    ``_route_into_buffer`` (router, top-k, pre-dispatch quant into the symmetric
    buffer) there, while the caller runs the shared expert on the current stream.
    ``launch`` joins the side stream into the current one and launches MegaMoE on
    the buffer: the same kernels on the same rows as ``forward_ergo_mega_moe``, so
    the routes and the output are bit-identical; only the stream the routing front
    runs on changes.

    Hazards: the buffer's inputs (x, x_sf, topk_idx, topk_weights) are written on
    the side stream only after the fork, which follows the previous layer's MegaMoE
    in the current stream's order, and MegaMoE reads them only after the join. The
    input rows are recorded on the side stream; the router's temporaries are
    allocated, used and freed on the side stream. Successive layers' side branches
    never overlap (each fork follows the previous join).
    """

    def __init__(self, main, side, buf, num_tokens, num_ranks, rows_per_rank):
        self._main, self._side, self._buf = main, side, buf
        self._num_tokens, self._num_ranks = num_tokens, num_ranks
        self._rows_per_rank = rows_per_rank
        self._launched = False

    @classmethod
    @torch.no_grad()
    def start(
        cls, module: ErgoMoEFeedForward, hidden_states: torch.Tensor
    ) -> ErgoMegaMoeSideRoute | None:
        """Fork and run the routing front on the side stream; None (nothing run)
        where ``forward_ergo_mega_moe`` would not make exactly one launch, or off
        CUDA."""
        if not hidden_states.is_cuda:
            return None
        if not getattr(module.experts, "_mega_moe_weights_built", False):
            return None
        from sglang.srt.distributed.device_communicators.pynccl_allocator import (
            is_symmetric_memory_enabled,
        )

        # TopK allocates its outputs from the NCCL symmetric pool when that is on;
        # keep the routing front on the current stream there (untested off it).
        if is_symmetric_memory_enabled():
            return None
        num_tokens = hidden_states.shape[0]
        if num_tokens == 0:
            return None
        group = _ep_group()
        num_ranks, rank = group.size(), group.rank()
        buf = get_ergo_mega_moe_buffer(module)
        rows_per_rank = -(-num_tokens // num_ranks)
        if rows_per_rank > buf.num_max_tokens_per_rank:
            # Several launches: the chunked path stays on the current stream.
            return None
        device = hidden_states.device
        main = torch.cuda.current_stream(device)
        side = _ROUTE_SIDE_STREAMS.get(device)
        if side is None:
            # SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_PRIORITY (0: the default priority).
            side = torch.cuda.Stream(device=device, priority=_ROUTE_SIDE_PRIORITY)
            _ROUTE_SIDE_STREAMS[device] = side
        first = rank * rows_per_rank
        side.wait_stream(main)
        with torch.cuda.stream(side):
            rows = hidden_states[first : min(first + rows_per_rank, num_tokens)]
            _route_into_buffer(module, buf, rows)
        # Only the side stream reads the rows: keep their memory until it has.
        hidden_states.record_stream(side)
        return cls(main, side, buf, num_tokens, num_ranks, rows_per_rank)

    @torch.no_grad()
    def launch(self, module: ErgoMoEFeedForward) -> torch.Tensor:
        """Join the side stream and launch MegaMoE; the routed experts' output for
        all rows, [num_tokens, hidden] BF16, as ``forward_ergo_mega_moe`` returns
        it."""
        assert not self._launched, "ErgoMegaMoeSideRoute.launch called twice"
        self._launched = True
        self._main.wait_stream(self._side)
        y = self._buf.gathered_y[: self._num_ranks * self._rows_per_rank]
        _launch(module, self._buf, y)
        return y[: self._num_tokens]


def _route_into_buffer(
    module: ErgoMoEFeedForward, buf: SymmBuffer, rows: torch.Tensor
) -> None:
    """Route ``rows`` and quantize them into the buffer's input; the buffer rows
    from ``len(rows)`` up to the capacity get no routes."""
    from sglang.kernels.ops.moe.dsv4 import mega_moe_pre_dispatch

    # The router of ErgoMoEFeedForward._run_routed_experts (bf16 x bf16 -> fp32
    # GEMM, or the JIT GEMV at decode sizes with SGLANG_OPT_ERGO_ROUTER_GEMV).
    plan = module.router_gemv_plan(rows) if _ROUTER_ROUTE_FUSED else None
    pending = None
    if plan is None:
        logits = module.compute_router_logits(rows)
    else:
        # SGLANG_OPT_ERGO_ROUTER_ROUTE_FUSED: the GEMV runs in the top-k's launch.
        from sglang.kernels.ops.moe.moe_route_warp import PendingRouterGemv

        logits = torch.empty(
            (rows.shape[0], module.gate_kernel.shape[0]),
            dtype=torch.float32,
            device=rows.device,
        )
        pending = PendingRouterGemv(rows.contiguous(), module.gate_kernel, logits, *plan)
    with contextlib.ExitStack() as stack:
        if _PRE_DISPATCH_OVERLAP:
            # SGLANG_OPT_ERGO_MEGA_MOE_PRE_DISPATCH_OVERLAP: the pre-dispatch's x
            # quantization runs beside the top-k (rows were written before the router).
            from sglang.kernels.ops.moe.moe_route_warp import (
                trigger_dependents_after_wait,
            )

            stack.enter_context(trigger_dependents_after_wait())
        if pending is not None:
            from sglang.kernels.ops.moe.moe_route_warp import router_gemv_in_route

            stack.enter_context(router_gemv_in_route(pending))
        topk_output = module.topk_router(rows, logits)
    if pending is not None and not pending.consumed:
        raise RuntimeError(
            "SGLANG_OPT_ERGO_ROUTER_ROUTE_FUSED: the top-k did not take the route_warp "
            "kernel on the router logits; unset the knob for this router config"
        )
    mega_moe_pre_dispatch(
        rows,
        topk_output.topk_ids.to(torch.int32),
        topk_output.topk_weights.to(torch.float32),
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        quant_group_size=32,
        late_wait=_PRE_DISPATCH_OVERLAP,
    )
