"""TP4 all-reduce + residual add + Gemma RMSNorm + fp8 quant in one lamport kernel on AITER's
custom all-reduce IPC pool (gfx950), at the decode boundaries: the FFN input (the attention
output's sum) and the next attention input (the FFN output's sum). Per-token fp8 up to
``max_rows`` rows (one-shot up to ``one_shot_max_rows``, two-shot above). Other batches keep the
all-reduce and the norm kernel.

Switches (typed in environ.py, read once by ``config()``): SGLANG_OPT_MINIMAX_AR_NORM_QUANT,
SGLANG_OPT_MINIMAX_AR_NORM_QUANT_ONE_SHOT_MAX_ROWS, SGLANG_OPT_MINIMAX_AR_NORM_QUANT_MAX_ROWS. Tests that
change one call ``config.cache_clear()``. The switches are checked, and the lamport inboxes built, when the model's layers are
constructed (``init_lamport_states``), not on the first forward. AITER without
``IPCBufferPool.open_peer_buffers`` (before de06bd30b) declines the fusion with a warning.
"""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass
from functools import partial
from typing import Callable, Optional

import torch
from aiter.dist.device_communicators.custom_all_reduce import (
    CustomAllreduce as AiterCustomAllreduce,
)
from aiter.dist.device_communicators.custom_all_reduce import (
    IPCBufferPool,
)

from sglang.kernels.ops.communication.all_reduce_norm_quant_lamport_hip import (
    HIDDEN_SIZE,
    MAX_ONE_SHOT_ROWS,
    MAX_TWO_SHOT_ROWS,
    WORLD_SIZE,
    pool_supports_lamport,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.layers.layer_boundary import (
    FfnInputFusion,
    ReadoutFusion,
    SumGroup,
    TokenAxis,
    UnreducedOutput,
    get_attn_tp_context,
)
from sglang.srt.layers.layer_boundary.residual import PendingUpdateRead
from sglang.srt.layers.layer_boundary.residual.add_norm import NormReadout
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.quantization.fp8_utils import MXFP8_DENSE_PTPC_DECODE_MAX_M
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.runtime_context import get_exec, get_forward, get_parallel
from sglang.srt.utils import is_gfx95_supported

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ArNormQuantConfig:
    """The row limits and options, MI355X TP4 values (see environ.py for each switch)."""

    one_shot_max_rows: int  # one-shot lamport up to here, two-shot above
    max_rows: int  # per-token fp8 two-shot up to here


def init_lamport_states() -> None:
    """Check the switches and build the lamport inboxes of the TP communicators, now: a collective (a barrier
    over the group) that every rank makes at the same point, while its layers are constructed and no graph is
    being captured. Which communicators qualify depends only on the configuration, never on local state, so
    every rank takes the same decision and nothing is decided later from "was it set up yet"."""
    from sglang.kernels.ops.communication.all_reduce_norm_quant_lamport_hip import (
        lamport_state,
    )

    config()  # cross-field validation of the row limits at startup
    parallel = get_parallel()
    seen = set()
    for group in (parallel.attn_tp_group, parallel.tp_group):
        comm = group.ca_comm
        if comm is None or id(comm) in seen:
            continue
        seen.add(id(comm))
        if (
            isinstance(comm, AiterCustomAllreduce)
            and not comm.disabled
            and comm.world_size == WORLD_SIZE
            and _registered_path_ok(comm)
        ):
            lamport_state(comm)


def _checked_int(switch, minimum: int, maximum: int) -> int:
    value = switch.get()
    if not minimum <= value <= maximum:
        raise ValueError(
            f"{switch.name}={value} is out of range: the valid range is {minimum}..{maximum}"
        )
    return value


@functools.cache
def config() -> ArNormQuantConfig:
    one_shot = _checked_int(
        envs.SGLANG_OPT_MINIMAX_AR_NORM_QUANT_ONE_SHOT_MAX_ROWS, 1, MAX_ONE_SHOT_ROWS
    )
    max_rows = _checked_int(
        envs.SGLANG_OPT_MINIMAX_AR_NORM_QUANT_MAX_ROWS,
        one_shot,
        # the rows the per-token GEMM serves, and no more than the two-shot inbox holds
        min(MXFP8_DENSE_PTPC_DECODE_MAX_M, MAX_TWO_SHOT_ROWS),
    )
    return ArNormQuantConfig(one_shot_max_rows=one_shot, max_rows=max_rows)


class AllReduceNormQuantFusion:
    """One layer's fused boundaries, given to both of its stages. Each stage's
    ``*_quant_format_for(rows)`` names the fp8 format its GEMM reads
    (fp8_input_quant_format); the kernel takes the per-token one."""

    def __init__(
        self,
        *,
        attn_quant_format_for: Callable[[int], str],
        ffn_quant_format_for: Callable[[int], str],
    ) -> None:
        init_lamport_states()
        self.attn_quant_format_for = attn_quant_format_for
        self.ffn_quant_format_for = ffn_quant_format_for

    def attn_input_fusions(self, plan) -> tuple:
        return (partial(self._attn_input, plan),)

    def ffn_input_fusions(self, plan) -> tuple:
        if TokenAxis.ATTN_TP in plan.incoming_residual_rows.sharded:
            return ()
        return (
            FfnInputFusion(
                completes=SumGroup.ATTN_TP, run=partial(self._ffn_input, plan)
            ),
        )

    def can_defer_all_reduce(self, plan, forward_batch: ForwardBatch) -> bool:
        return False

    def can_defer_finalize(self, plan, forward_batch: ForwardBatch) -> bool:
        return False

    def _attn_input(self, plan, owed, residual, forward_batch, post_residual_addition):
        if (
            not isinstance(owed, UnreducedOutput)
            or owed.group is None
            or owed.reduce_to_dp_local is not None
            or post_residual_addition is not None
        ):
            return None
        x = owed.partial
        rows = int(x.shape[0])
        return self._run(
            plan,
            x,
            residual,
            forward_batch,
            owed.group.ca_comm,
            self.attn_quant_format_for(rows),
            keep_bf16=False,
        )

    def _ffn_input(self, plan, hidden_states, residual, forward_batch):
        # NormFp8Readout: the routed experts read the bf16 norm, the shared expert the fp8
        rows = int(hidden_states.shape[0])
        return self._run(
            plan,
            hidden_states,
            residual,
            forward_batch,
            get_parallel().attn_tp_group.ca_comm,
            self.ffn_quant_format_for(rows),
            keep_bf16=True,
        )

    def _run(
        self,
        plan,
        x,
        residual,
        forward_batch,
        comm,
        quant_format,
        *,
        keep_bf16,
    ) -> Optional[tuple]:
        if quant_format != "fp8_per_token" or not _eligible(
            plan, x, residual, forward_batch, comm
        ):
            return None
        return _run_lamport(plan.norm, x, residual, comm, keep_bf16=keep_bf16)


def _final_norm(owed, residual, forward_batch, norm) -> Optional[tuple]:
    if (
        not isinstance(owed, UnreducedOutput)
        or owed.group is None
        or owed.reduce_to_dp_local is not None
        or owed.complete_sum is not None
    ):
        return None
    comm = owed.group.ca_comm
    if not _eligible_rows(norm, owed.partial, residual, forward_batch, comm):
        return None
    out = _run_lamport(norm, owed.partial, residual, comm, keep_bf16=True)
    if out is None:
        return None
    (_, _, normed), residual_out = out
    return normed, residual_out


class AllReduceNormFinalRead(NormReadout, PendingUpdateRead):
    """A dense layer stack's final Gemma norm that completes the last layer's owed TP
    sum in the same kernel at the sizes the boundaries fuse, and keeps the bf16 norm
    (the kernel's fp8 copy is unused). Otherwise it completes the sum and reads as
    NormReadout, which is what residual_batch.final_norm computes."""

    completing_fusions = tuple(
        ReadoutFusion(group, _final_norm, reads=True, carried=True)
        for group in (SumGroup.ATTN_TP, SumGroup.TP)
    )

    def accepts_pending_update(self, update) -> bool:
        return update.is_plain_add


def _run_lamport(norm, x, residual, comm, *, keep_bf16) -> Optional[tuple]:
    from sglang.kernels.ops.communication.all_reduce_norm_quant_lamport_hip import (
        all_reduce_gemma_norm_fp8_lamport,
    )

    return all_reduce_gemma_norm_fp8_lamport(
        x,
        residual,
        norm.weight.data,
        norm.variance_epsilon,
        comm,
        keep_bf16=keep_bf16,
        two_shot=x.shape[0] > config().one_shot_max_rows,
    )


def _registered_path_ok(comm) -> bool:
    # The lamport kernel reads only the local input and its own IPC pool buffer.
    if not isinstance(comm._pool, IPCBufferPool):
        return False
    if not pool_supports_lamport(comm._pool):
        _warn_old_aiter()
        return False
    return True


@functools.cache
def _warn_old_aiter() -> None:
    logger.warning(
        "SGLANG_OPT_MINIMAX_AR_NORM_QUANT needs AITER with IPCBufferPool.open_peer_buffers "
        "(de06bd30b or later): the all-reduce and the norm stay separate kernels"
    )


def _eligible(plan, x, residual, forward_batch: ForwardBatch, comm) -> bool:
    return (
        _eligible_rows(plan.norm, x, residual, forward_batch, comm)
        and TokenAxis.ATTN_TP not in plan.fused_input_rows(forward_batch).sharded
    )


def _eligible_rows(norm, x, residual, forward_batch: ForwardBatch, comm) -> bool:
    mode = forward_batch.forward_mode
    return bool(
        (mode.is_decode() or mode.is_target_verify())
        and isinstance(norm, GemmaRMSNorm)
        and norm.weight.dtype == torch.bfloat16
        and norm.weight.shape == (HIDDEN_SIZE,)
        and residual is not None
        and x.dim() == 2
        and 0 < x.shape[0] <= config().max_rows
        and x.shape[1] == HIDDEN_SIZE
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and residual.shape == x.shape
        and x.is_contiguous()
        and residual.is_contiguous()
        and not forward_batch.can_run_tbo
        and not is_in_breakable_cuda_graph()
        # Not batch-invariant: batches above the row limit (or where the fusion declines) take
        # the unfused kernels, whose fp8 output can differ by one code.
        and not is_batch_invariant_mode_enabled()
        and not get_exec().deterministic.enable_deterministic_inference
        and not get_exec().comm.enable_quant_communications
        and not get_forward().sp_active
        and not get_attn_tp_context().input_scattered
        # The communicator the unfused all-reduce takes for these rows; the kernel runs on
        # AITER's buffers, and SGLANG_USE_AITER_AR=0 / 1-stage AR dispatch sglang's own class.
        and is_gfx95_supported()
        and isinstance(comm, AiterCustomAllreduce)
        and not comm.disabled
        and _registered_path_ok(comm)
        and comm.world_size == WORLD_SIZE
        and comm.should_custom_ar(x)
    )
