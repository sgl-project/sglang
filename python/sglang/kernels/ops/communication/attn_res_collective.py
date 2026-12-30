"""Kimi-K3 attention-residual aggregation fused with an NVLS pull reduce-scatter,
a direct multicast all-gather or a Lamport all-reduce (the collective variants
of attn_res_fused_tma)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch

from sglang.kernels.ops.attention.attn_res import (
    _jit_fused_lamport_module,
    _jit_fused_tma_module,
    _tuning,
)
from sglang.kernels.ops.communication.comm_registry import CommRegistry
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from sglang.kernels.ops.communication.all_reduce import Communicator

_COMMS = CommRegistry("attn_res_collective")
# attn_res_fused_lamport dispatch cutoffs (H=7168 bf16, 2x4 MNNVL):
# 1-shot up to 16 rows else 2-shot; 4-CTA cluster per row up to 80 rows else 1 CTA.
LAMPORT_ONE_SHOT_MAX_TOKENS = 16
LAMPORT_CLUSTER4_MAX_TOKENS = 80

# attn_res_fused_pull_ar resource & SM-headroom bounds (must match fused_tma.cuh):
# up to 12 Role-A NVLS pull CTAs + up to 8 macro-wave release semaphores = 20 slots,
# and 8 SMs reserved for concurrent side-stream overlap (requiring >= 10 SMs total).
PULL_AR_MAX_AR_BLOCKS = 12
PULL_AR_MAX_MACROS = 8
PULL_AR_MAX_SEMAPHORES = PULL_AR_MAX_AR_BLOCKS + PULL_AR_MAX_MACROS
PULL_AR_RESERVED_SMS = 8
PULL_AR_MIN_SMS = PULL_AR_RESERVED_SMS + 2


def _same_storage_ptr(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a is b:
        return True
    if torch._subclasses.fake_tensor.is_fake(
        a
    ) or torch._subclasses.fake_tensor.is_fake(b):
        return False
    return a.data_ptr() == b.data_ptr()


def register_comm(provider: Callable[[], Communicator], *, world_size: int) -> None:
    """Register the provider of the communicator these ops launch over; it runs on
    first launch (see ``CommRegistry``).
    """
    _COMMS.register(provider, world_size=world_size)


@register_custom_op(mutates_args=["out", "prefix_out"])
def _attn_res_fused_pull_rs_op(
    world_size: int,
    input: torch.Tensor,
    residual: torch.Tensor | None,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    out: torch.Tensor,
    prefix_out: torch.Tensor,
    nvb: int,
    eps: float,
    input_mc_ptr: int,
    max_blocks: int,
    chunk_rows: int,
    occupancy: int,
    consumer_regs: int,
) -> None:
    _jit_fused_tma_module(chunk_rows, occupancy, consumer_regs).run_pull_rs(
        _COMMS.get(world_size),
        input,
        residual,
        bank,
        cw,
        ow,
        out,
        prefix_out,
        nvb,
        eps,
        input_mc_ptr,
        max_blocks,
    )


@register_custom_op(mutates_args=["bank", "out"])
def _attn_res_fused_direct_ag_op(
    world_size: int,
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    out: torch.Tensor,
    nvb: int,
    eps: float,
    output_mc_ptr: int,
    max_blocks: int,
    write_prefix: bool,
    chunk_rows: int,
    occupancy: int,
    consumer_regs: int,
) -> None:
    _jit_fused_tma_module(chunk_rows, occupancy, consumer_regs).run_direct_ag(
        _COMMS.get(world_size),
        prefix_sum,
        bank,
        cw,
        ow,
        out,
        nvb,
        eps,
        output_mc_ptr,
        max_blocks,
        write_prefix,
    )


def attn_res_fused_direct_ag(
    world_size: int,
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    out: torch.Tensor,
    nvb: int,
    eps: float,
    *,
    output_mc_ptr: int,
    max_blocks: int = 128,
    write_prefix: bool = False,
) -> torch.Tensor:
    """Fuse local attention-residual aggregation with direct multicast AG.

    `out` is the full symmetric [world * local_tokens, H] output. Each rank
    aggregates its local token shard and multicast-stores normalized vectors
    directly from consumer registers into that rank's slice on every peer.
    """
    _attn_res_fused_direct_ag_op(
        world_size,
        prefix_sum,
        bank,
        cw,
        ow,
        out,
        nvb,
        eps,
        output_mc_ptr,
        max_blocks,
        write_prefix,
        *_tuning(nvb, prefix_sum.shape[0]),
    )
    return out


def attn_res_fused_pull_rs(
    world_size: int,
    input: torch.Tensor,
    residual: torch.Tensor | None,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    out: torch.Tensor,
    prefix_out: torch.Tensor,
    nvb: int,
    eps: float,
    *,
    input_mc_ptr: int,
    max_blocks: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused NVLS pull RS + local residual + TMA attention aggregation.

    `input` is the full TP-partial o_proj tensor in multicast symmetric
    memory. Every rank reduces only its contiguous token shard, optionally
    adds its already-local residual, materializes that prefix in `prefix_out`,
    and feeds it directly to the fused attention-residual aggregation/norm.
    """
    _attn_res_fused_pull_rs_op(
        world_size,
        input,
        residual,
        bank,
        cw,
        ow,
        out,
        prefix_out,
        nvb,
        eps,
        input_mc_ptr,
        max_blocks,
        # prefix_out, not input: the shard this rank actually aggregates.
        *_tuning(nvb, prefix_out.shape[0]),
    )
    return out, prefix_out


_PULL_AR_SCRATCH: dict[torch.device, torch.Tensor] = {}


def _get_pull_ar_scratch(device: torch.device) -> torch.Tensor:
    buf = _PULL_AR_SCRATCH.get(device)
    if buf is None:
        # Outside inference mode so CUDA graph capture allows in-place device writes.
        with torch.inference_mode(False):
            buf = torch.zeros(128, dtype=torch.int32, device=device)
        _PULL_AR_SCRATCH[device] = buf
    return buf


@register_custom_op(mutates_args=["out", "prefix_out"])
def _attn_res_fused_pull_ar_op(
    world_size: int,
    input: torch.Tensor,
    residual: torch.Tensor | None,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    out: torch.Tensor,
    prefix_out: torch.Tensor,
    nvb: int,
    eps: float,
    input_mc_ptr: int,
    prefix_mc_ptr: int,
    num_ar_blocks: int,
    chunk_rows: int,
    occupancy: int,
    consumer_regs: int,
) -> None:
    _jit_fused_tma_module(chunk_rows, occupancy, consumer_regs).run_pull_ar(
        _COMMS.get(world_size),
        input,
        residual,
        bank,
        cw,
        ow,
        out,
        prefix_out,
        _get_pull_ar_scratch(input.device),
        nvb,
        eps,
        input_mc_ptr,
        prefix_mc_ptr,
        num_ar_blocks,
    )


def attn_res_fused_pull_ar(
    world_size: int,
    input: torch.Tensor,
    residual: torch.Tensor | None,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    out: torch.Tensor,
    prefix_out: torch.Tensor,
    nvb: int,
    eps: float,
    *,
    input_mc_ptr: int,
    prefix_mc_ptr: int | None = None,
    num_ar_blocks: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wave-pipelined, single-multicast fused NVLS pull AR + TMA AttnRes + RMSNorm.

    Partitions SMs into co-resident Role-A NVLS pull CTAs (streaming 1x ld_reduce +
    1x multimem.st into `prefix_out`, which may alias `input` in-place) and Role-B
    TMA bank-fold CTAs that immediately read `bank` while NVLink is busy, then fold
    `prefix_out` straight from local L2 and store normalized `out` locally.
    """
    if not 0 <= num_ar_blocks <= PULL_AR_MAX_AR_BLOCKS:
        raise ValueError(
            f"num_ar_blocks must be in [0, {PULL_AR_MAX_AR_BLOCKS}], got {num_ar_blocks}"
        )
    if prefix_mc_ptr is None:
        if not _same_storage_ptr(prefix_out, input):
            raise ValueError(
                "prefix_mc_ptr is required unless prefix_out aliases input in-place"
            )
        prefix_mc_ptr = input_mc_ptr
    if residual is not None and _same_storage_ptr(prefix_out, residual):
        raise ValueError("prefix_out must not alias residual")
    if (
        _same_storage_ptr(out, input)
        or _same_storage_ptr(out, prefix_out)
        or (residual is not None and _same_storage_ptr(out, residual))
    ):
        raise ValueError("out must not alias input, prefix_out, or residual")
    # Always use occupancy=1 so Role-A and Role-B CTAs are guaranteed 100% co-resident.
    chunk_rows, occupancy, consumer_regs = _tuning(nvb, input.shape[0])
    if occupancy > 1:
        chunk_rows, occupancy, consumer_regs = (4, 1, 200)
    _attn_res_fused_pull_ar_op(
        world_size,
        input,
        residual,
        bank,
        cw,
        ow,
        out,
        prefix_out,
        nvb,
        eps,
        input_mc_ptr,
        prefix_mc_ptr,
        num_ar_blocks,
        chunk_rows,
        occupancy,
        consumer_regs,
    )
    return out, prefix_out


@register_custom_op(mutates_args=["out", "prefix_out"])
def _attn_res_fused_lamport_op(
    world_size: int,
    input: torch.Tensor,
    residual: torch.Tensor | None,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    out: torch.Tensor,
    prefix_out: torch.Tensor,
    nvb: int,
    eps: float,
    two_shot: bool,
    cluster_size: int,
) -> None:
    _jit_fused_lamport_module(world_size, two_shot, cluster_size).run(
        _COMMS.get(world_size),
        input,
        residual,
        prefix_out,
        bank,
        cw,
        ow,
        out,
        nvb,
        eps,
    )


def attn_res_fused_lamport(
    world_size: int,
    input: torch.Tensor,
    residual: torch.Tensor | None,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    out: torch.Tensor,
    prefix_out: torch.Tensor,
    nvb: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Lamport all-reduce + residual + attention-residual aggregation.

    `input` is the TP-partial o_proj output on every row. Every rank writes
    `prefix_out = allreduce(input) [+ residual]` and the aggregated, normalized
    `out` for all rows. A row spans a 4-CTA cluster up to
    ``LAMPORT_CLUSTER4_MAX_TOKENS`` rows, and 1 CTA above that.
    """
    num_tokens = input.shape[0]
    _attn_res_fused_lamport_op(
        world_size,
        input,
        residual,
        bank,
        cw,
        ow,
        out,
        prefix_out,
        nvb,
        eps,
        num_tokens > LAMPORT_ONE_SHOT_MAX_TOKENS,
        4 if num_tokens <= LAMPORT_CLUSTER4_MAX_TOKENS else 1,
    )
    return out, prefix_out
