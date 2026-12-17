"""Single-token BF16 Qwen4 MoE finalize, shared gate and TP4 collective (GB300 TEP: 1-16 rows,
EP experts of any dtype, MTP included)."""

from __future__ import annotations

import logging
import sys
from functools import lru_cache
from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.communication.all_reduce_fusion import (
    moe_finalize_shared_gate_all_reduce,
)
from sglang.kernels.ops.moe.shared_expert_gate import shared_expert_gate
from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.layers.dp_attention import is_enable_moe_cp_allgather, is_sm103_tep
from sglang.srt.layers.moe.moe_runner import q38_fce, q38_fin_f, q38_mtp_moe
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.runtime_context import get_exec, get_lora, get_parallel, get_spec

logger = logging.getLogger(__name__)
_WIDE_LOGGED: set = set()  # rows above 16 seen in a graph capture

if TYPE_CHECKING:
    from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock


@lru_cache(None)
def _get_decode_comm(tp_comm: CustomAllReduceV2) -> CustomAllReduceV2 | None:
    comm = CustomAllReduceV2(
        tp_comm.group,
        tp_comm.device,
        max_pull_size=0,
        max_pull_blocks=0,
        max_push_size=4 * 1024 * 1024,
        max_push_blocks=512,
    )
    if comm.disabled:
        return None
    register_comm_cleanup(comm)
    return comm


def prepare_qwen4_decode_comm(
    mlp: Qwen2MoeSparseMoeBlock,
) -> CustomAllReduceV2 | None:
    parallel = get_parallel()
    # GB300 TEP: the EP group is the TP group; this rank's routed experts (index -1 elsewhere)
    # and its TP shard of the shared expert are summed by the one fused all-reduce.
    tep = is_sm103_tep() and parallel.moe_tp_size == 1
    if (
        parallel.tp_size != 4
        or parallel.attn_dp_size != 1
        or (parallel.moe_ep_size != 1 and not tep)
        or get_lora().enable_lora
        or (get_spec().speculative_algorithm is not None and not tep)
        or get_exec().overlap.enable_two_batch_overlap
        or is_enable_moe_cp_allgather()
        or not mlp.supports_deferred_finalize
        or mlp.num_experts != 512
        or (mlp.experts.w13_weight.dtype != torch.bfloat16 and not tep)
        or mlp.shared_expert_gate is None
        or mlp.enable_shared_expert_fusion
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability()[0] != 10
    ):
        return None
    tp_comm = parallel.tp_group.ca_comm
    if not isinstance(tp_comm, CustomAllReduceV2) or tp_comm.disabled:
        return None
    return _get_decode_comm(tp_comm)


def qwen4_decode_moe(
    hidden: torch.Tensor, mlp: Qwen2MoeSparseMoeBlock, comm: CustomAllReduceV2
) -> torch.Tensor:
    fce = q38_fce.wants(hidden, mlp)  # MOEC5: the shared expert moves into the FC engine behind the MoE front
    # MTPENG2 D2a: the D6 draft's routed FP8 experts behind the MoE front, finalized (top-k 1 finalize below)
    mtp = mlp._q38_d6 and q38_mtp_moe.on() and q38_mtp_moe.wants(hidden, mlp)
    if mlp.alt_stream is not None and get_is_capture_mode():
        current = torch.cuda.current_stream()
        mlp.alt_stream.wait_stream(current)
        # FC2 stays on the consuming stream for its PDL dependency. Both
        # branches read the input and write independently allocated outputs.
        with torch.cuda.stream(mlp.alt_stream):
            gate = shared_expert_gate(hidden, mlp.shared_expert_gate.weight)
            if not fce:
                shared = mlp._forward_shared_experts(hidden, apply_gate=False)
        if fce:
            q38_fce.arm(mlp)
        deferred = q38_mtp_moe.run(hidden, mlp) if mtp else mlp._forward_router_experts(hidden, defer_finalize=True)
        if fce and (shared := q38_fce.disarm()) is None:  # the engine was not taken: served shared expert
            shared = mlp._forward_shared_experts(hidden, apply_gate=False)
        current.wait_stream(mlp.alt_stream)
        gate.record_stream(current)
        shared.record_stream(current)
    else:
        gate = shared_expert_gate(hidden, mlp.shared_expert_gate.weight)
        if fce:
            q38_fce.arm(mlp)
        deferred = q38_mtp_moe.run(hidden, mlp) if mtp else mlp._forward_router_experts(hidden, defer_finalize=True)
        shared = q38_fce.disarm() if fce else None
        if shared is None:
            shared = mlp._forward_shared_experts(hidden, apply_gate=False)
    rows = hidden.shape[0]
    if rows > 16 and rows not in _WIDE_LOGGED and torch.cuda.is_current_stream_capturing():
        _WIDE_LOGGED.add(rows)
        logger.info("Q38_TEP_WIDE_ENGAGED site=decode_moe rows=%d", rows)
    if mlp._q38_d6 and -rows not in _WIDE_LOGGED and torch.cuda.is_current_stream_capturing():
        _WIDE_LOGGED.add(-rows)  # AR1 D6: the draft's FP8 experts on the fused finalize all-reduce
        logger.info("Q38_D6_ENGAGED rows=%d", rows)
    hcpf = sys.modules.get("sglang.srt.layers.q38_hcpf")
    if (fin := q38_fin_f.take()) is not None:  # MOEC8: the engine published into the finalize rings
        return hcpf.finalize_f(fin, deferred.expert_weights, gate)
    if hcpf is not None:  # LLHC2: the FFN write-back folded into the finalize all-reduce
        if hcpf.wants("ffn", rows):
            return hcpf.finalize(deferred.gemm2_out, deferred.expanded_idx_to_permuted_idx, deferred.expert_weights,
                                 shared, gate, comm.obj)
        if not torch.cuda.is_current_stream_capturing():  # compile the folded launch outside any capture
            hcpf.warm_finalize(comm.obj, deferred.expert_weights.shape[1], deferred.expert_weights.dtype)
    return moe_finalize_shared_gate_all_reduce(
        deferred.gemm2_out,
        deferred.expanded_idx_to_permuted_idx,
        deferred.expert_weights,
        shared,
        gate,
        comm.obj,
    )
