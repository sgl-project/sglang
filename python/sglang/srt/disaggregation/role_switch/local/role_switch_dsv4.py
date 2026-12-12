"""Role-state adapter for fixed EP4 DeepEP with local PCP4/DP4 carry.

Expert weights, the TP/EP group and the process-wide DeepEP buffer never change.
Only attention-derived state and the startup MoE-DP/CP alias are repointed.
"""

import logging

from sglang.srt.disaggregation.role_switch.local.role_switch_config import (
    dsv4_role_switch_enabled,
)
from sglang.srt.runtime_context import get_flags, get_parallel

logger = logging.getLogger(__name__)


def minimum_graph_headroom(value: float) -> float:
    if not dsv4_role_switch_enabled():
        return value
    import torch
    import torch.distributed as dist

    status = torch.tensor([value], dtype=torch.float64)
    dist.all_reduce(
        status, op=dist.ReduceOp.MIN, group=get_parallel().tp_group.cpu_group
    )
    return status.item()


def globally_idle(scheduler, new_role=None) -> bool:
    """No DP controller exists at CP startup: preflight all four workers here."""
    if dsv4_role_switch_enabled() and new_role is not None:
        from sglang.srt.disaggregation.role_switch.local.role_switch_paused_decode import (
            switch_ready,
        )

        idle = switch_ready(scheduler)
    else:
        idle = scheduler.is_fully_idle()
    if not dsv4_role_switch_enabled():
        return idle
    import torch
    import torch.distributed as dist

    from sglang.srt.disaggregation.role_switch.local.role_switch_speculative import (
        preflight_ready,
    )
    from sglang.srt.managers.scheduler_components.request_list import ListKind

    idle = idle and not scheduler.request_lists().get(ListKind.PD_HELD)
    idle = preflight_ready(scheduler) and idle
    status = torch.tensor([int(idle)], dtype=torch.int32)
    dist.all_reduce(
        status, op=dist.ReduceOp.MIN, group=get_parallel().tp_group.cpu_group
    )
    return bool(status.item())


def live_owner_rids(scheduler):
    """Collect owner liveness at the all-rank leased boundary, not from replicas."""
    import torch.distributed as dist

    from sglang.srt.disaggregation.role_switch.local.request_list import LocalListKind
    from sglang.srt.managers.scheduler_components.request_list import ListKind

    lists = scheduler.request_lists()
    active = [
        req.rid
        for kind in (ListKind.DECODING, ListKind.WAITING, LocalListKind.PAUSED_DECODE)
        for req in lists.get(kind, ())
        if not req.finished()
    ]
    group = get_parallel().tp_group
    owners = [None] * group.world_size
    dist.all_gather_object(owners, active, group=group.cpu_group)
    return {rid for rank in owners for rid in rank}


def release_drained_carry(scheduler, new_role: str) -> None:
    """Release only finished-owner replicas after collective preflight on D->P."""
    if not dsv4_role_switch_enabled() or new_role != "prefill":
        return
    from sglang.srt.managers.req_types import FINISH_ABORT

    carry = scheduler.disagg_carry_queue
    live = live_owner_rids(scheduler)
    reqs = [req for req in carry if req.rid not in live]
    for req in reqs:
        req.finish_outside_step(FINISH_ABORT())
        scheduler.request_retirer.release(req, checkpoint=False)
    if reqs:
        logger.info("DSV4 role switch: released %d drained carry copies", len(reqs))


def sync_output_state(runner, new_role: str) -> None:
    """Repoint cached LM-head/sampling behavior without changing weights.

    P owns replicated requests while D owns different requests on each rank.
    A TP-sharded LM head must gather D hidden states *before* the vocab gather
    and scatter logits back afterwards; merely changing parallel widths mixes
    vocabulary shards computed from different requests.
    """
    logits = runner.model.logits_processor
    sampler = runner.sampler
    if not hasattr(runner, "_dsv4_saved_output_state"):
        runner._dsv4_saved_output_state = (
            logits.do_tensor_parallel_all_gather_dp_attn,
            logits._sharded_verify_eligible,
            logits.input_logprob_processor.chunking_group,
            sampler.tp_sync_group,
            sampler.cp_sync_group,
        )
    if new_role == "decode":
        logits.do_tensor_parallel_all_gather_dp_attn = (
            logits.do_tensor_parallel_all_gather and not logits.use_attn_tp_group
        )
        logits._sharded_verify_eligible = False
        logits.input_logprob_processor.chunking_group = None
        sampler.tp_sync_group = get_parallel().attn_tp_group.device_group
        sampler.cp_sync_group = None
    else:
        (
            logits.do_tensor_parallel_all_gather_dp_attn,
            logits._sharded_verify_eligible,
            logits.input_logprob_processor.chunking_group,
            sampler.tp_sync_group,
            sampler.cp_sync_group,
        ) = runner._dsv4_saved_output_state


def sync_role_state(scheduler, new_role: str) -> None:
    if not dsv4_role_switch_enabled():
        return
    from sglang.srt.layers.dp_attention import require_mlp_sync

    parallel = get_parallel()
    if not hasattr(scheduler, "_dsv4_saved_moe_dp"):
        scheduler._dsv4_saved_moe_dp = (
            parallel.moe_dp_rank,
            parallel.moe_dp_group,
        )
        scheduler._dsv4_fixed_ep = (parallel.moe_ep_size, parallel.moe_ep_group)
    if (parallel.moe_ep_size, parallel.moe_ep_group) != scheduler._dsv4_fixed_ep:
        raise RuntimeError("DSV4 role switch cannot change the fixed expert topology")

    if new_role == "decode":
        # Attention TP1 is already a singleton group on every rank. Reuse it
        # for MoE-DP1 instead of retaining the startup CP4 alias.
        parallel.override_permanently(
            attn_dp_enabled=True,
            # DP work broadcasts inspect both attention groups even at width
            # one. The legacy width repointer uses None for CP1; publish a
            # real existing singleton rather than creating a new group.
            attn_cp_group=parallel.attn_tp_group,
            num_dp_ranks=parallel.attn_dp_size,
            moe_dp_rank=0,
            moe_dp_group=parallel.attn_tp_group,
        )
    else:
        rank, group = scheduler._dsv4_saved_moe_dp
        parallel.override_permanently(
            attn_dp_enabled=False,
            num_dp_ranks=1,
            moe_dp_rank=rank,
            moe_dp_group=group,
        )
    get_flags().dp.enabled = parallel.attn_dp_enabled
    scheduler.attn_dp_enabled = parallel.attn_dp_enabled
    scheduler.require_mlp_sync = require_mlp_sync()
    if hasattr(scheduler, "tp_worker"):
        sync_output_state(scheduler.tp_worker.model_runner, new_role)
    from sglang.srt.disaggregation.role_switch.local.role_switch_speculative import (
        sync_role_state as sync_speculative,
    )

    sync_speculative(scheduler, new_role)
    logger.info(
        "DSV4 fixed-DeepEP role state: role=%s CP=%d DP=%d EP=%d mlp_sync=%s",
        new_role,
        parallel.attn_cp_size,
        parallel.attn_dp_size,
        parallel.moe_ep_size,
        scheduler.require_mlp_sync,
    )
