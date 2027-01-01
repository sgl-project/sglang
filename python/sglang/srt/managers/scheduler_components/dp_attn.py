from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Optional, Sequence

import torch

from sglang.srt.batch_overlap.two_batch_overlap import TboDPAttentionPreparer
from sglang.srt.configs.hybrid_arch import uses_ssm_state
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.distributed.utils import all_gather_single
from sglang.srt.environ import envs
from sglang.srt.layers.cp.utils import get_cp_strategy
from sglang.srt.layers.dp_attention import (
    dp_gather_slot,
    dp_gather_width,
    require_mlp_tp_gather,
    world_dp_gather_enabled,
)
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    _decode_total_seq_lens,
    _prefill_attention_pairs,
)
from sglang.srt.managers.scheduler_components.recv_skipper import (
    SchedulerRecvSkipper,
)
from sglang.srt.managers.utils import is_health_check_generate_req
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
    cuda_graph_fully_disabled,
)
from sglang.srt.model_executor.encoder_swa_replay import folded_replay_rows
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import PrefillCudaGraphRunner
from sglang.srt.observability.metrics_collector import (
    DPBalanceStats,
    DPCooperationInfo,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_memory,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

if TYPE_CHECKING:
    from sglang.srt.managers.overlap_utils import FutureMap
    from sglang.srt.model_executor.model_runner import ModelRunner


_ENABLE_METRICS_DP_ATTENTION = envs.SGLANG_ENABLE_METRICS_DP_ATTENTION.get()

# The MLP-sync gather carries each attention-DP group's listener drain state
# (see DPDrainColumn).
MLP_SYNC_CARRIES_DRAIN_STATE = True
# The drain-state value of a gathered row with no listener behind it: an
# inactive slot, or a rank that hosts no listener.
DRAIN_STATE_NO_LISTENER = 8

# Packed per-rank prefill-alignment flags piggybacked on MLPSyncBatchInfo
# so attention-DP ranks can align prefill waves with zero extra collectives.
PREFILL_ALIGN_PREFILLABLE = 1 << 0
PREFILL_ALIGN_PARTIAL = 1 << 1
PREFILL_ALIGN_DECODING = 1 << 2
PREFILL_ALIGN_URGENT = 1 << 3


def exchange_sync_rows(
    global_flat: torch.Tensor,
    local_row: torch.Tensor,
    group: torch.distributed.ProcessGroup,
) -> None:
    """Fill ``global_flat`` with every rank's ``local_row`` in group-rank order,
    like ``all_gather_single``. On gloo the all-gather is a ring of world_size - 1
    serial hops; gather + broadcast is one hop plus a log-depth tree. At two
    ranks the ring is the single hop, so it stays."""
    world_size = torch.distributed.get_world_size(group)
    # An elastic group can count fewer ranks than the buffer has slots after a fault.
    narrowed = global_flat.numel() != world_size * local_row.numel()
    if local_row.device.type != "cpu" or world_size <= 2 or narrowed:
        all_gather_single(global_flat, local_row, group=group)
        return
    root = torch.distributed.get_global_rank(group, 0)
    rows = global_flat.view(world_size, local_row.numel())
    if torch.distributed.get_rank(group) == 0:
        torch.distributed.gather(
            local_row, gather_list=list(rows.unbind(0)), dst=root, group=group
        )
    else:
        torch.distributed.gather(local_row, dst=root, group=group)
    torch.distributed.broadcast(global_flat, src=root, group=group)


def _spec_input_cuda_graph_compatible(
    local_batch: Optional[ScheduleBatch],
    future_map: Optional[FutureMap] = None,
    *,
    spec_algorithm: SpeculativeAlgorithm = SpeculativeAlgorithm.NONE,
) -> bool:
    """Return the local speculative-draft graph admission bit.

    None/idle/prebuilt inputs stay permissive so an active rank with complete
    runtime state can still use graphs. Any active incompatible input is
    min-reduced by ``MLPSyncBatchInfo`` and forces every DP rank eager.
    """
    if (
        local_batch is None
        or local_batch.forward_mode.is_idle()
        or local_batch.forward_mode.is_prebuilt()
    ):
        return True
    if local_batch.forward_mode.is_decode() and not spec_algorithm.is_none():
        if future_map is not None:
            return future_map.is_cuda_graph_compatible(local_batch.req_pool_indices_cpu)
        assert local_batch.spec_info is not None, (
            "speculative decode batch without spec_info requires future_map"
        )
        return local_batch.spec_info.cuda_graph_compatible
    spec_info = local_batch.spec_info
    return spec_info is None or spec_info.cuda_graph_compatible


def _resolve_elastic_world_num_dp_ranks(
    num_dp_ranks: int,
    *,
    group: torch.distributed.ProcessGroup,
    local_num_tokens: int,
    local_forward_mode: int,
) -> int:
    if not world_dp_gather_enabled():
        return num_dp_ranks

    from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager

    live_num_dp_ranks = dp_gather_width()
    effective_ep_size = ElasticEPStateManager.get_effective_ep_size()
    # Query live membership because elastic joins can expand WORLD.
    from sglang.srt.elastic_ep.topology import attn_replica_size

    replica_size = attn_replica_size()
    world_size = torch.distributed.get_world_size(group)

    if live_num_dp_ranks * replica_size != effective_ep_size:
        raise RuntimeError(
            "[Elastic EP] WORLD MLP sync num_dp_ranks is out of sync: "
            f"rank={torch.distributed.get_rank(group)} "
            f"live_num_dp_ranks={live_num_dp_ranks} "
            f"effective_ep_size={effective_ep_size} "
            f"attn_replica_size={replica_size} "
            f"world_size={world_size} configured_num_dp_ranks={num_dp_ranks} "
            f"local_num_tokens={local_num_tokens} "
            f"local_forward_mode={local_forward_mode}"
        )
    if effective_ep_size > world_size:
        raise RuntimeError(
            "[Elastic EP] WORLD MLP sync EP size exceeds WORLD size: "
            f"rank={torch.distributed.get_rank(group)} "
            f"live_num_dp_ranks={live_num_dp_ranks} world_size={world_size} "
            f"effective_ep_size={effective_ep_size} "
            f"attn_replica_size={replica_size}"
        )

    return live_num_dp_ranks


@dataclass
class MLPSyncBatchInfo:
    num_dp_ranks: int
    tp_size: int
    cp_size: int

    num_tokens: int
    num_tokens_for_logprob: int
    can_run_decode_cuda_graph: bool
    can_run_draft_cuda_graph: bool
    can_run_prefill_cuda_graph: bool
    is_extend_in_batch: bool
    local_can_run_tbo: bool
    local_forward_mode: int
    prefill_cuda_graph_max_prefix_len: int = 0
    # Every request in the local batch is a health-check probe.
    is_health_check: bool = False
    # Causal (query, key) pairs this rank attends this step.
    attention_pairs: int = 0
    # This rank honored a ShutdownReq and leaves the event loop after this step.
    is_shutting_down: bool = False
    # This rank's listener drain state (see DPDrainColumn).
    drain_state: int = 0
    # The last step id this rank holds (see DPStepCounter).
    last_step_id: int = 0
    # This rank's interpreter is due a full collection (see DPFullGCVote).
    full_gc_vote: bool = False
    # This rank holds the start of a profiler decode window (see DPProfilerDecodeHold).
    profiler_decode_hold: bool = False
    # A scheduler extension's word for this rank (see DPExtensionWord).
    extension_word: int = 0
    # This rank's packed prefill-alignment state (see DPPrefillAlignColumn).
    prefill_align_word: int = 0
    live_scale_target: Optional[int] = None

    # some gathered elements
    tp0_info_cpu: torch.Tensor = None
    any_health_check: bool = False
    any_shutting_down: bool = False
    any_full_gc_vote: bool = False
    any_profiler_decode_hold: bool = False
    # Every rank's extension word and token count, [num_dp_ranks, tp*cp];
    # set by a gather across ranks only.
    global_extension_words: Optional[torch.Tensor] = None
    global_rank_num_tokens: Optional[torch.Tensor] = None
    sync_wait_seconds: float = 0.0
    global_num_tokens: list[int] = None
    global_num_tokens_for_logprob: list[int] = None
    global_attention_pairs: list[int] = None
    tbo_split_seq_index: torch.Tensor = None
    global_forward_mode: int = None
    dp_cooperation_info: Optional[DPCooperationInfo] = None

    def _get_local_tensor(self, device, dtype=torch.int64) -> torch.Tensor:
        from sglang.srt.elastic_ep.elastic_ep import departure_pending

        return torch.tensor(
            [
                self.num_tokens,
                self.num_tokens_for_logprob,
                int(self.can_run_decode_cuda_graph),
                int(self.is_extend_in_batch),
                int(self.local_can_run_tbo),
                self.local_forward_mode,
                int(self.can_run_prefill_cuda_graph),
                self.prefill_cuda_graph_max_prefix_len,
                int(self.can_run_draft_cuda_graph),
                int(self.is_health_check),
                self.attention_pairs,
                int(self.is_shutting_down),
                self.drain_state,
                self.last_step_id,
                int(self.full_gc_vote),
                int(self.profiler_decode_hold),
                self.extension_word,
                self.prefill_align_word,
            ]
            + ([] if self.live_scale_target is None else [self.live_scale_target])
            # Departure is always the last column.
            + [int(departure_pending())],
            device=device,
            dtype=dtype,
        )

    def _get_fallback_tensor(self, device, dtype=torch.int64) -> torch.Tensor:
        return torch.tensor(
            [
                0,  # num_tokens
                0,  # num_tokens_for_logprob
                1,  # can_run_decode_cuda_graph
                0,  # is_extend_in_batch
                1,  # local_can_run_tbo
                ForwardMode.IDLE.value,  # local_forward_mode
                0,  # can_run_prefill_cuda_graph
                0,  # prefill_cuda_graph_max_prefix_len
                1,  # can_run_draft_cuda_graph
                0,  # is_health_check
                0,  # attention_pairs
                0,  # is_shutting_down
                DRAIN_STATE_NO_LISTENER,  # drain_state
                0,  # last_step_id
                0,  # full_gc_vote
                1,  # profiler_decode_hold: an absent slot holds the start.
                0,  # extension_word
                0,  # prefill_align_word
            ]
            + ([] if self.live_scale_target is None else [0])
            + [0],  # departure_pending: an absent slot cannot post an mlp_sync.
            device=device,
            dtype=dtype,
        )

    def finalize_local(self):
        """Populate gather-derived metadata from the sole attention-DP rank."""
        from sglang.srt.elastic_ep.elastic_ep import departure_observe

        # Sole rank, so there is no cohort to fall out of step with.
        departure_observe(True)
        self.tp0_info_cpu = self._get_local_tensor(device="cpu").view(1, -1)
        self.global_num_tokens = [self.num_tokens]
        self.global_num_tokens_for_logprob = [self.num_tokens_for_logprob]
        self.global_attention_pairs = [self.attention_pairs]
        self.any_health_check = self.is_health_check
        self.any_shutting_down = self.is_shutting_down
        self.any_full_gc_vote = self.full_gc_vote
        if _ENABLE_METRICS_DP_ATTENTION:
            self.dp_cooperation_info = DPCooperationInfo.create(
                self.tp0_info_cpu[:, 5].tolist()
            )

    def all_gather(
        self,
        device,
        group: torch.distributed.ProcessGroup,
        use_all_reduce: bool = False,
    ):
        from sglang.srt.elastic_ep.elastic_ep import departure_observe

        sync_start = time.perf_counter()
        local_info_tensor = self._get_local_tensor(device=device)
        fallback_tensor = self._get_fallback_tensor(device=device)
        info_width = local_info_tensor.numel()
        # Inactive max_world_size slots must decode as IDLE. repeat() (not
        # expand().contiguous()) so the buffer never aliases fallback_tensor:
        # at world size 1 the expanded view is already contiguous, contiguous()
        # is a no-op, and the masked fallback writes below would then read and
        # write the same storage.
        global_info_tensor = fallback_tensor.repeat(
            self.num_dp_ranks, self.tp_size * self.cp_size, 1
        )

        if use_all_reduce:
            # Admission can expose different WORLD sizes; use fixed global slots.
            global_info_tensor.zero_()
            flat_info = global_info_tensor.view(-1, info_width)
            rank = torch.distributed.get_rank(group)
            if 0 <= rank < flat_info.shape[0]:
                flat_info[rank] = local_info_tensor
            torch.distributed.all_reduce(
                global_info_tensor,
                op=torch.distributed.ReduceOp.SUM,
                group=group,
            )
            # No scalar sync: tick N+1's collective must wait for Mooncake to settle N,
            # and the D2H copy below already blocks on this stream.
            missing = flat_info.abs().sum(dim=1) == 0
            flat_info[missing] = fallback_tensor
        else:
            exchange_sync_rows(
                global_info_tensor.flatten(),
                local_info_tensor,
                group=group,
            )

        tp_info = global_info_tensor.view(
            self.num_dp_ranks * self.tp_size * self.cp_size, info_width
        )
        num_ranks_in_tp_info = tp_info.shape[0]
        if device == "cpu":
            tp_active_ranks = get_parallel().tp_group.active_ranks_cpu
        else:
            tp_active_ranks = get_parallel().tp_group.active_ranks
        if tp_active_ranks.shape[0] < num_ranks_in_tp_info:
            tp_active_ranks = torch.ones(
                num_ranks_in_tp_info,
                dtype=tp_active_ranks.dtype,
                device=tp_active_ranks.device,
            )
        tp_info[tp_active_ranks[:num_ranks_in_tp_info] == 0] = fallback_tensor

        # One D2H for every field: each `.item()` / `.tolist()` on a device
        # tensor is its own stream sync. Copy the whole tensor, not the
        # `[:, 0, :]` slice -- that slice is non-contiguous once
        # attn_tp * attn_cp > 1, adding a gather kernel inside the wait.
        global_info_cpu = global_info_tensor.cpu()
        tp0_info_cpu = global_info_cpu[:, 0, :]
        self.tp0_info_cpu = tp0_info_cpu
        # Post-normalisation, so a stale retired row cannot hold the cohort in DRAIN.
        departure_observe(int(tp0_info_cpu[:, -1].sum()) == 0)
        self.global_num_tokens = tp0_info_cpu[:, 0].tolist()
        self.global_num_tokens_for_logprob = tp0_info_cpu[:, 1].tolist()
        if use_all_reduce:
            # Retiree slots can carry all-reduce garbage across a mask flip.
            self.global_num_tokens, self.global_num_tokens_for_logprob = (
                [t if 0 <= t <= 1 << 30 else 0 for t in col]
                for col in (self.global_num_tokens, self.global_num_tokens_for_logprob)
            )
        self.can_run_decode_cuda_graph = bool(tp0_info_cpu[:, 2].min())
        self.is_extend_in_batch = bool(tp0_info_cpu[:, 3].max())
        self.can_run_prefill_cuda_graph = bool(tp0_info_cpu[:, 6].min())
        self.prefill_cuda_graph_max_prefix_len = int(tp0_info_cpu[:, 7].max())
        self.can_run_draft_cuda_graph = bool(tp0_info_cpu[:, 8].min())
        self.any_health_check = bool(tp0_info_cpu[:, 9].max())
        self.global_attention_pairs = tp0_info_cpu[:, 10].tolist()
        self.any_shutting_down = bool(tp0_info_cpu[:, 11].max())
        # Every rank's vote, not only each DP group's leading rank's.
        self.any_full_gc_vote = bool(global_info_cpu[..., 14].max())
        self.any_profiler_decode_hold = bool(global_info_cpu[..., 15].max())
        self.global_extension_words = global_info_cpu[..., 16]
        self.global_rank_num_tokens = global_info_cpu[..., 0]
        self.sync_wait_seconds = time.perf_counter() - sync_start
        if _ENABLE_METRICS_DP_ATTENTION:
            self.dp_cooperation_info = DPCooperationInfo.create(
                tp0_info_cpu[:, 5].tolist()
            )


# Rank modes whose gathered num_tokens is a request count (decode) or 0.
_GANG_DECODE_MODES = frozenset(
    (ForwardMode.DECODE.value, ForwardMode.IDLE.value, ForwardMode.PREBUILT.value)
)


def _gang_decode_reqs(mlp_sync_info: MLPSyncBatchInfo) -> Optional[int]:
    """Requests the attention-DP ranks run together in an all-decode step,
    from the rows already gathered: a decode rank sends its request count
    (also under speculative decoding, whose scheduler batch stays in DECODE
    mode), an idle or prebuilt rank 0. None when any rank runs another mode,
    whose count is tokens."""
    if not all(
        mode in _GANG_DECODE_MODES for mode in mlp_sync_info.tp0_info_cpu[:, 5].tolist()
    ):
        return None
    return int(sum(mlp_sync_info.global_num_tokens))


def _update_gather_batch(
    batch: ScheduleBatch,
    mlp_sync_info: MLPSyncBatchInfo,
    require_mlp_tp_gather: bool,
    draft_require_mlp_tp_gather: Optional[bool] = None,
    skip_global_metadata=False,
):
    if not require_mlp_tp_gather:
        batch.global_num_tokens = [mlp_sync_info.num_tokens]
        batch.global_num_tokens_for_logprob = [mlp_sync_info.num_tokens_for_logprob]
    else:
        batch.global_num_tokens = mlp_sync_info.global_num_tokens
        batch.global_num_tokens_for_logprob = (
            mlp_sync_info.global_num_tokens_for_logprob
        )
    # Reuse the same all-gather result for a draft model whose A2A backend
    # requires a different local/full token-count representation.
    if draft_require_mlp_tp_gather is not None:
        if draft_require_mlp_tp_gather:
            batch.draft_global_num_tokens = mlp_sync_info.global_num_tokens
            batch.draft_global_num_tokens_for_logprob = (
                mlp_sync_info.global_num_tokens_for_logprob
            )
        else:
            batch.draft_global_num_tokens = [mlp_sync_info.num_tokens]
            batch.draft_global_num_tokens_for_logprob = [
                mlp_sync_info.num_tokens_for_logprob
            ]
    if envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get():
        # Fresh counts have not yet been adjusted by the coordination plan.
        batch.dp_spec_prefill_coordination_applied = False
        batch.dp_spec_prefill_coordination_prefills = None
        info = mlp_sync_info.tp0_info_cpu
        batch.dp_spec_prefill_coordination_metadata = (
            mlp_sync_info.global_num_tokens,
            mlp_sync_info.global_num_tokens_for_logprob,
            info[:, 3],
        )
    if not skip_global_metadata:
        batch.is_extend_in_batch = mlp_sync_info.is_extend_in_batch
        batch.tbo_split_seq_index = mlp_sync_info.tbo_split_seq_index
        batch.global_forward_mode = mlp_sync_info.global_forward_mode

    # Check forward mode for cuda graph
    batch.can_run_decode_cuda_graph = mlp_sync_info.can_run_decode_cuda_graph
    batch.can_run_dp_draft_cuda_graph = mlp_sync_info.can_run_draft_cuda_graph
    batch.can_run_dp_prefill_cuda_graph = mlp_sync_info.can_run_prefill_cuda_graph
    batch.dp_prefill_cuda_graph_max_prefix_len = (
        mlp_sync_info.prefill_cuda_graph_max_prefix_len
    )


def should_skip_scheduler_all_gather(num_dp_ranks: int) -> bool:
    """Return whether scheduler metadata is already local and rank-invariant.

    With one attention-DP rank there is no cross-DP state to reconcile.  The
    TP schedulers consume the same broadcast request stream, so gathering the
    identical batch mode, graph eligibility, and token counts only adds a
    device collective plus host synchronization.  Preserve the environment
    override for deployments that explicitly guarantee this invariant beyond
    DP1.
    """

    return num_dp_ranks == 1 or envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.get()


def _local_decode_cuda_graph_vote(
    *,
    local_batch: Optional[ScheduleBatch],
    disable_cuda_graph: bool,
) -> bool:
    """This rank's vote for the decode graph (min-reduced across dp ranks)."""
    if disable_cuda_graph:
        return False
    return (
        local_batch is None
        or local_batch.forward_mode.is_decode_or_idle()
        or local_batch.forward_mode.is_prebuilt()
    )


def _has_bidir_prefill_reqs(batch: ScheduleBatch) -> bool:
    if not batch.has_bidir_reqs:
        return False
    decoding = batch.decoding_reqs
    if not decoding:
        return True
    decoding_ids = {id(req) for req in decoding}
    return any(
        req.bidir_prefix_len >= 0 and id(req) not in decoding_ids for req in batch.reqs
    )


def _local_prefill_cuda_graph_vote(
    *,
    local_batch: Optional[ScheduleBatch],
    num_tokens: int,
    prefill_graph_runner,
    coordinated_prefill: bool,
    breakable_prefill: bool,
    spec_algorithm: SpeculativeAlgorithm,
    model_config,
) -> bool:
    """This rank's vote for the prefill graph (min-reduced across dp
    ranks). Extend and mixed batches share the runner's rank-local replay
    policy. A decode batch eligible for the decode->extend conversion votes as
    its 1-token-extend view, so the vote and post-sync conversion agree.
    num_tokens is the rows this rank gathers, encoder replay rows folded in,
    which an extend replay runs."""
    if local_batch is None or local_batch.forward_mode.is_idle():
        return True
    if not coordinated_prefill:
        return False

    mode = local_batch.forward_mode
    if mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
        input_embeds = local_batch.input_embeds
        replace_embeds = local_batch.replace_embeds
        prefix_lens = local_batch.prefix_lens
        return_logprob = local_batch.return_logprob
    elif (
        mode.is_decode()
        # Conversion replays the breakable graphs only; full's fixed
        # request-slot geometry does not cover converted decode tails.
        and breakable_prefill
        # decode->extend conversion eligibility; needs the captured-graph
        # prefill runner, not the eager fallback.
        and isinstance(prefill_graph_runner, PrefillCudaGraphRunner)
        and spec_algorithm.is_none()
        and not local_batch.return_logprob
        # Grammar FSMs advance through the decode result path only.
        and not local_batch.has_grammar
        # A converted batch takes the prefill result path, which commits beam
        # requests per-req rather than through the batch decode fold; member
        # rows also have no req of their own for the reqs-aligned extend lists.
        and all(r.beam_group is None for r in local_batch.reqs)
        # Small-bucket BCG replays amplify the a2a EP logits drift (#30898)
        # into an accuracy loss.
        and get_moe_a2a_backend().is_none()
        # The converted view lacks prepare_for_extend's mamba-track fills.
        and not uses_ssm_state(model_config)
        # HiSparse decode has its own batch lifecycle and host-offloaded KV.
        and not get_memory().enable_hisparse
        and not get_exec().overlap.enable_two_batch_overlap
        and get_cp_strategy() is None
    ):
        num_tokens = local_batch.batch_size()
        input_embeds = None
        replace_embeds = None
        # Converted rows carry their context as prefix. A runner whose captured
        # MHA companion refuses prefixes must vote eager here, not split from
        # its peers at forward time; no other check reads them on this path.
        prefix_lens = (
            local_batch.decode_to_extend_prefix_lens()
            if prefill_graph_runner.captured_mha_companion
            else None
        )
        return_logprob = False
    else:
        return False

    if prefill_graph_runner is None:
        return True
    if not isinstance(prefill_graph_runner, PrefillCudaGraphRunner):
        return False
    backend_vote = prefill_graph_runner._backend_vote_prefill_cuda_graph
    if (
        mode in (ForwardMode.EXTEND, ForwardMode.MIXED)
        and backend_vote is not None
        and not backend_vote(local_batch)
    ):
        return False
    return prefill_graph_runner.can_replay_locally(
        batch_size=local_batch.batch_size(),
        num_tokens=num_tokens,
        input_embeds=input_embeds,
        replace_embeds=replace_embeds,
        prefix_lens=prefix_lens,
        is_target_verify=mode.is_target_verify(),
        capture_hidden_mode=None,
        return_logprob=return_logprob,
        contains_mm_inputs=any(
            mm_input is not None and mm_input.contains_mm_input()
            for mm_input in local_batch.multimodal_inputs or ()
        ),
        lora_ineligible=prefill_graph_runner.enable_lora,
        is_mixed=mode == ForwardMode.MIXED,
        batch_max_context_len=(
            int(local_batch.seq_lens_cpu.max().item())
            if (
                prefill_graph_runner.max_context_size is not None
                or prefill_graph_runner.max_seq_len is not None
            )
            and local_batch.seq_lens_cpu is not None
            and local_batch.seq_lens_cpu.numel() > 0
            else None
        ),
        has_bidir_blocks=mode in (ForwardMode.EXTEND, ForwardMode.MIXED)
        and _has_bidir_prefill_reqs(local_batch),
    )


def _local_attention_pairs(local_batch: Optional[ScheduleBatch]) -> int:
    """Causal (query, key) pairs the batch attends, pricing every layer as full
    attention: one query per decode row over its committed length (spec
    batches have no CPU seq_lens at schedule time), the chunk formula for
    prefill."""
    if (
        local_batch is None
        or local_batch.forward_mode.is_prebuilt()
        or local_batch.forward_mode.is_idle()
    ):
        return 0
    if local_batch.forward_mode.is_decode():
        return _decode_total_seq_lens(local_batch)
    return _prefill_attention_pairs(local_batch)


class DPSyncWaitCarry:
    """MLP-sync wait of batch-less gathers, folded into the next recorded step.

    One scheduler iteration can gather more than once (with speculative
    decoding, get_next_batch_to_run gathers for the new prefill batch first,
    then for the running batch); the first gather absorbs the cross-rank
    arrival skew but yields no batch to record on. Only batch-less gathers carry: an iteration
    that ends with no batch drops the carry in Scheduler.on_idle, and a step
    that runs a batch without recording (prebuilt, health check) drops it too,
    so an idle engine's gathers never pile onto the first busy step.
    """

    __slots__ = ("seconds",)

    def __init__(self) -> None:
        self.seconds = 0.0


class DPShutdownVote:
    """Carries a rank's ShutdownReq through the MLP-sync gather.

    Every attention-DP rank gathers once per scheduler step, so a rank that
    honored a ShutdownReq tells all the others in the same step, and every rank
    leaves the event loop at the same step boundary. Without it, a ShutdownReq
    that reaches one DP group only (local control broadcast, as the Rust
    server's rank-0 listener sends it) stops that group, and the other groups'
    next gather fails against the departed ranks. A paused engine runs no
    gather, so a rank that honors a ShutdownReq while paused leaves without
    voting; the other DP groups stop when their node's launcher stops them.
    """

    __slots__ = ("local", "any")

    def __init__(self, local: bool) -> None:
        self.local = local
        self.any = local


class DPDrainColumn:
    """Carries each attention-DP group's listener drain state through the
    MLP-sync gather.

    With the Rust server, every DP group's leading rank hosts a listener that
    drains on its own. ``local`` is this rank's ``Server.drain_state()`` bits
    (``DRAIN_STATE_NO_LISTENER`` on a rank without a listener, 0 in Python
    mode), and ``rows`` receives one value per DP group, from the group's
    leading rank, whenever the gather produced metadata.
    """

    __slots__ = ("local", "rows")

    def __init__(self, local: int) -> None:
        self.local = local
        self.rows: Optional[list[int]] = None


class DPFullGCVote:
    """Carries a rank's due full collection through the MLP-sync gather. Every
    rank collects after a gather in which any rank voted, so the ranks pause
    together instead of each stalling the others' next gather."""

    __slots__ = ("local", "any")

    def __init__(self, local: bool) -> None:
        self.local = local
        self.any = local


class DPProfilerDecodeHold:
    """Carries whether a rank holds the start of a by-stage decode profiler
    window through the MLP-sync gather. ``any`` is set on gathers that number
    their step (see DPStepCounter), so every rank starts the window on the
    same step instead of stalling the others' captured steps."""

    __slots__ = ("local", "any")

    def __init__(self, local: bool) -> None:
        self.local = local
        self.any: Optional[bool] = None


class DPExtensionWord:
    """Carries one integer per rank that a scheduler extension defines through
    the MLP-sync gather; the gather gives it no meaning of its own.

    ``local`` is this rank's word (0 when no extension sets one). When a gather
    across attention-DP ranks produced metadata, ``words`` and ``num_tokens``
    hold every rank's word and token count, both shaped
    [num_dp_ranks, attn_tp_size * attn_cp_size], and ``own_dp_rank`` is this
    rank's row, None under the elastic WORLD all-reduce, whose rows are global
    slots; all three stay None otherwise. ``batch`` is the batch the gather's
    metadata went to (the local batch, an idle batch, or a prebuilt batch's
    inner idle batch), or None.
    """

    __slots__ = ("local", "words", "num_tokens", "own_dp_rank", "batch")

    def __init__(self, local: int) -> None:
        self.local = local
        self.words: Optional[torch.Tensor] = None
        self.num_tokens: Optional[torch.Tensor] = None
        self.own_dp_rank: Optional[int] = None
        self.batch: Optional[ScheduleBatch] = None


class DPShutdownVoteSent:
    """Whether a gather has carried a shutdown vote (the adapter is frozen)."""

    __slots__ = ("value",)

    def __init__(self) -> None:
        self.value = False


class DPPrefillAlignColumn:
    """Carries each attention-DP group's packed prefill-alignment flags through
    the existing MLP-sync gather with no extra collective."""

    __slots__ = ("local", "rows", "was_extend")

    def __init__(self, local: int) -> None:
        self.local = local
        self.rows: Optional[list[int]] = None
        self.was_extend: bool = False


class DPPrefillAligner:
    """Deterministic short-window DP prefill wave aligner.

    Driven purely by the per-DP-group packed flag words gathered on the existing
    MLP-sync collective, so every rank advances identically with zero extra
    synchronization. When at least two DP ranks are actively decoding and only
    a strict subset of them has pending prefill work, holds prefill admission
    for up to ``max_hold_ticks`` (or ``partial_hold_ticks`` once any rank has
    an in-flight chunked request) so peer ranks coalesce into one lockstep
    prefill wave instead of serializing single-rank extend stalls across all
    ranks.
    """

    __slots__ = (
        "max_hold_ticks",
        "partial_hold_ticks",
        "stall_ticks",
        "hold_ticks",
        "stall",
        "prev_num_prefillable",
        "observed_busy_decode_ranks",
        "release_prefill",
    )

    def __init__(
        self,
        *,
        max_hold_ticks: int = 16,
        partial_hold_ticks: int = 8,
        stall_ticks: int = 4,
    ) -> None:
        self.max_hold_ticks = max_hold_ticks
        self.partial_hold_ticks = partial_hold_ticks
        self.stall_ticks = stall_ticks
        self.hold_ticks = 0
        self.stall = 0
        self.prev_num_prefillable = 0
        self.observed_busy_decode_ranks = 0
        self.release_prefill = True

    def reset(self) -> None:
        self.hold_ticks = 0
        self.stall = 0
        self.prev_num_prefillable = 0
        self.observed_busy_decode_ranks = 0
        self.release_prefill = True

    def should_hold(self) -> bool:
        return not self.release_prefill and self.observed_busy_decode_ranks >= 2

    def observe(self, rows: Sequence[int], *, was_extend: bool) -> bool:
        num_prefillable = 0
        any_partial = False
        any_urgent = False
        busy_decode_ranks = 0
        idle_non_prefill = 0
        for w in rows:
            prefillable = bool(w & PREFILL_ALIGN_PREFILLABLE)
            decoding = bool(w & PREFILL_ALIGN_DECODING)
            if prefillable:
                num_prefillable += 1
            if w & PREFILL_ALIGN_PARTIAL:
                any_partial = True
            if w & PREFILL_ALIGN_URGENT:
                any_urgent = True
            if decoding:
                busy_decode_ranks += 1
            elif not prefillable:
                idle_non_prefill += 1

        self.observed_busy_decode_ranks = busy_decode_ranks

        if was_extend:
            self.hold_ticks = 0
            self.stall = 0
            self.prev_num_prefillable = num_prefillable
            self.release_prefill = (
                busy_decode_ranks < 2
                or any_urgent
                or (num_prefillable > 0 and num_prefillable >= busy_decode_ranks)
            )
            return self.release_prefill

        if busy_decode_ranks < 2 or any_urgent:
            self.hold_ticks = 0
            self.stall = 0
            self.prev_num_prefillable = num_prefillable
            self.release_prefill = True
            return True

        if num_prefillable == 0:
            self.hold_ticks = 0
            self.stall = 0
            self.prev_num_prefillable = 0
            self.release_prefill = False
            return False

        if num_prefillable >= busy_decode_ranks:
            self.hold_ticks = 0
            self.stall = 0
            self.prev_num_prefillable = num_prefillable
            self.release_prefill = True
            return True

        self.hold_ticks += 1
        if num_prefillable != self.prev_num_prefillable:
            self.stall = 0
        else:
            self.stall += 1
        self.prev_num_prefillable = num_prefillable

        if (
            self.hold_ticks >= self.max_hold_ticks
            or (any_partial and self.hold_ticks >= self.partial_hold_ticks)
            or (4 * num_prefillable >= 3 * busy_decode_ranks and self.hold_ticks >= 2)
            or (idle_non_prefill > 0 and self.stall >= self.stall_ticks)
        ):
            self.hold_ticks = 0
            self.stall = 0
            self.release_prefill = True
            return True

        self.release_prefill = False
        return False


class DPStepCounter:
    """Numbers the steps that every attention-DP rank launches together.

    Each rank sends ``last``, the id of the last such step it launched, through
    the MLP-sync gather. A gather that launches a step on every rank numbers
    it one past the largest value gathered: every rank reads the same rows, so
    all of them give the step the same id, and a rank whose count is behind
    (a replacement process that rejoined its slot after a fault) catches up
    at that step.
    """

    __slots__ = ("last",)

    def __init__(self) -> None:
        self.last = 0


def _fence_world_gather(model_runner: ModelRunner) -> None:
    """Queue the WORLD gather behind the previous forward. It runs on the device
    backend from the scheduler's stream, and must not share the GPU with that
    forward's a2a kernels, whose blocks wait on each other and on peers. A rank
    with no result to read back (an idle one) reaches this gather first."""
    forward_stream = getattr(model_runner, "forward_stream", None)
    if forward_stream is None:
        return
    current = torch.get_device_module(model_runner.device).current_stream()
    if current != forward_stream:
        current.wait_stream(forward_stream)


def prepare_mlp_sync_batch_raw(
    local_batch: ScheduleBatch,
    model_runner: ModelRunner,
    get_idle_batch: Callable[[], ScheduleBatch],
    disable_cuda_graph: bool,
    require_mlp_tp_gather: bool,
    offload_tags: set[str],
    draft_require_mlp_tp_gather: Optional[bool] = None,
    dwdp: bool = False,
    sync_wait_carry: Optional[DPSyncWaitCarry] = None,
    shutdown_vote: Optional[DPShutdownVote] = None,
    drain_column: Optional[DPDrainColumn] = None,
    step_counter: Optional[DPStepCounter] = None,
    full_gc_vote: Optional[DPFullGCVote] = None,
    profiler_decode_hold: Optional[DPProfilerDecodeHold] = None,
    extension_word: Optional[DPExtensionWord] = None,
    prefill_align_column: Optional[DPPrefillAlignColumn] = None,
    future_map: Optional[FutureMap] = None,
):
    parallel = get_parallel()
    num_dp_ranks = parallel.num_dp_ranks
    attn_tp_size = parallel.attn_tp_size
    tp_group = parallel.tp_group
    # Check if other DP workers have running batches
    if (
        local_batch is None
        or local_batch.forward_mode.is_prebuilt()
        or local_batch.forward_mode.is_idle()
    ):
        num_tokens = 0
        num_tokens_for_logprob = 0
    elif local_batch.forward_mode.is_decode():
        num_tokens = local_batch.batch_size()
        num_tokens_for_logprob = num_tokens
    else:
        num_tokens = local_batch.extend_num_tokens
        if (
            local_batch.encoder_swa_reset is not None
            and model_runner.attn_backend.folds_encoder_swa_replay
        ):
            num_tokens += folded_replay_rows(local_batch)
        num_tokens_for_logprob = sum(
            # We should have at least 1 token for sample in every case.
            max(extend_len - logprob_start_len, 1)
            for logprob_start_len, extend_len in zip(
                local_batch.extend_logprob_start_lens,
                local_batch.extend_lens,
            )
        )
        assert (
            local_batch.return_logprob
            or num_tokens_for_logprob == local_batch.batch_size()
        )

    can_run_decode_cuda_graph = _local_decode_cuda_graph_vote(
        local_batch=local_batch, disable_cuda_graph=disable_cuda_graph
    )
    can_run_draft_cuda_graph = _spec_input_cuda_graph_compatible(
        local_batch,
        future_map,
        spec_algorithm=model_runner.spec_algorithm,
    )
    breakable_prefill = check_cuda_graph_backend(Phase.PREFILL, Backend.BREAKABLE)
    full_prefill = check_cuda_graph_backend(Phase.PREFILL, Backend.FULL)
    coordinated_prefill = breakable_prefill or full_prefill
    prefill_graph_runner = (
        model_runner.prefill_cuda_graph_runner if coordinated_prefill else None
    )
    prefill_cuda_graph_max_prefix_len = (
        max(local_batch.prefix_lens, default=0)
        if full_prefill
        and local_batch is not None
        and local_batch.forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED)
        else 0
    )
    can_run_prefill_cuda_graph = _local_prefill_cuda_graph_vote(
        local_batch=local_batch,
        num_tokens=num_tokens,
        prefill_graph_runner=prefill_graph_runner,
        coordinated_prefill=coordinated_prefill,
        breakable_prefill=breakable_prefill,
        spec_algorithm=model_runner.spec_algorithm,
        model_config=model_runner.model_config,
    )

    is_extend_in_batch = local_batch.forward_mode.is_extend() if local_batch else False
    is_health_check = bool(
        local_batch is not None
        and local_batch.reqs
        and all(is_health_check_generate_req(req) for req in local_batch.reqs)
    )
    if local_batch is not None:
        local_batch.is_extend_in_batch = is_extend_in_batch

    tbo_preparer = TboDPAttentionPreparer()
    use_world_group = world_dp_gather_enabled()
    if use_world_group:
        world = parallel.world_group
        group = torch.distributed.group.WORLD
        device = world.device
    elif len(offload_tags) == 0 and (
        # Only with overlap off and no PP stage ahead: a device gather read back
        # on the host would wait for a forward in flight.
        (
            not get_schedule().runs_ahead_of_forwards
            and get_schedule().disable_overlap_schedule
        )
        or envs.SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH.get()
    ):
        group = tp_group.device_group
        device = tp_group.device
    else:
        group = tp_group.cpu_group
        device = "cpu"

    local_can_run_tbo, local_forward_mode = tbo_preparer.prepare_all_gather(local_batch)
    if use_world_group:
        num_dp_ranks = _resolve_elastic_world_num_dp_ranks(
            num_dp_ranks,
            group=group,
            local_num_tokens=num_tokens,
            local_forward_mode=local_forward_mode,
        )
    skip_all_gather = should_skip_scheduler_all_gather(num_dp_ranks)

    live_scale = model_runner.live_scale
    mlp_sync_info = MLPSyncBatchInfo(
        num_dp_ranks=num_dp_ranks,
        tp_size=attn_tp_size,
        cp_size=parallel.attn_cp_size,
        num_tokens=num_tokens,
        num_tokens_for_logprob=num_tokens_for_logprob,
        can_run_decode_cuda_graph=can_run_decode_cuda_graph,
        can_run_draft_cuda_graph=can_run_draft_cuda_graph,
        can_run_prefill_cuda_graph=can_run_prefill_cuda_graph,
        is_extend_in_batch=is_extend_in_batch,
        local_can_run_tbo=local_can_run_tbo,
        local_forward_mode=local_forward_mode,
        prefill_cuda_graph_max_prefix_len=prefill_cuda_graph_max_prefix_len,
        is_health_check=is_health_check,
        # Gathered unconditionally like the other columns, so a per-process
        # metrics flag cannot make ranks disagree on what the tensor holds.
        attention_pairs=_local_attention_pairs(local_batch),
        is_shutting_down=shutdown_vote is not None and shutdown_vote.local,
        drain_state=drain_column.local if drain_column is not None else 0,
        last_step_id=step_counter.last if step_counter is not None else 0,
        full_gc_vote=full_gc_vote is not None and full_gc_vote.local,
        profiler_decode_hold=(
            profiler_decode_hold is not None and profiler_decode_hold.local
        ),
        extension_word=extension_word.local if extension_word is not None else 0,
        prefill_align_word=(
            prefill_align_column.local if prefill_align_column is not None else 0
        ),
        live_scale_target=(live_scale.local_control_target() if live_scale else None),
    )

    if num_dp_ranks == 1:
        mlp_sync_info.finalize_local()
    elif not skip_all_gather:
        if use_world_group:
            _fence_world_gather(model_runner)
        mlp_sync_info.all_gather(
            device=device,
            group=group,
            use_all_reduce=use_world_group,
        )

    metadata_ready = mlp_sync_info.tp0_info_cpu is not None
    if shutdown_vote is not None and metadata_ready:
        shutdown_vote.any = mlp_sync_info.any_shutting_down
    if drain_column is not None and metadata_ready:
        drain_column.rows = mlp_sync_info.tp0_info_cpu[:, 12].tolist()
    if prefill_align_column is not None and metadata_ready:
        prefill_align_column.rows = mlp_sync_info.tp0_info_cpu[:, 17].tolist()
        prefill_align_column.was_extend = bool(mlp_sync_info.is_extend_in_batch)
    if full_gc_vote is not None and metadata_ready:
        full_gc_vote.any = mlp_sync_info.any_full_gc_vote
    if live_scale is not None:
        if not metadata_ready:
            raise RuntimeError("Live scale requires synchronized DP batch metadata")
        live_scale.observe_control_targets(mlp_sync_info.tp0_info_cpu[:, -2].tolist())
    if metadata_ready:
        mlp_sync_info.tbo_split_seq_index, mlp_sync_info.global_forward_mode = (
            tbo_preparer.compute_output(
                mlp_sync_info.tp0_info_cpu[:, 4:6],
            )
        )
    # Decide whether to emit idle batch
    if skip_all_gather:
        # Skip idle batch when attn-dp=1 (and always under DWDP: ranks run independently)
        need_idle_batch = not dwdp and num_dp_ranks > 1
    else:
        need_idle_batch = max(mlp_sync_info.global_num_tokens) > 0

    batch_to_gather = local_batch
    if need_idle_batch:
        if local_batch is None:
            batch_to_gather = local_batch = get_idle_batch()
        elif local_batch.forward_mode.is_prebuilt():
            # NOTE: for prebuilt batch, we add an inner idle batch to run MLP sync
            batch_to_gather = local_batch.inner_idle_batch = get_idle_batch()

    # Only a gather across attention-DP ranks numbers the step it launches.
    # PP and the elastic WORLD gather stay unnumbered: whether their ranks
    # always read the same rows is unverified.
    dp_step_id = None
    if (
        need_idle_batch
        and not skip_all_gather
        and not use_world_group
        and step_counter is not None
        and parallel.attn_dp_size > 1
        and parallel.pp_size == 1
    ):
        dp_step_id = int(mlp_sync_info.tp0_info_cpu[:, 13].max()) + 1
        step_counter.last = dp_step_id
        if profiler_decode_hold is not None:
            profiler_decode_hold.any = mlp_sync_info.any_profiler_decode_hold
    # On `local_batch`, as `recv_skipper_forward_mode` below. Rebound at every
    # gather: a running batch object outlives its step.
    if local_batch is not None:
        local_batch.dp_step_id = dp_step_id
        # Rebound at every gather too. Only the rank in gather slot 0 keeps the
        # gang's moments; one DP rank has no gang to sum. Under PP a launch's
        # result arrives several launches later, past the cadence's warm-up.
        local_batch.dp_gang_decode_reqs = (
            _gang_decode_reqs(mlp_sync_info)
            if metadata_ready
            and num_dp_ranks > 1
            and parallel.pp_size == 1
            and dp_gather_slot() == 0
            else None
        )

    if extension_word is not None:
        extension_word.batch = batch_to_gather
        if (
            num_dp_ranks > 1
            and metadata_ready
            and mlp_sync_info.global_extension_words is not None
        ):
            extension_word.words = mlp_sync_info.global_extension_words
            extension_word.num_tokens = mlp_sync_info.global_rank_num_tokens
            extension_word.own_dp_rank = (
                None if use_world_group else parallel.attn_dp_rank
            )
    if batch_to_gather is not None:
        _update_gather_batch(
            batch_to_gather,
            mlp_sync_info,
            require_mlp_tp_gather,
            draft_require_mlp_tp_gather,
            skip_global_metadata=not metadata_ready,
        )

    # Set on `local_batch`, not `batch_to_gather`: for PREBUILT batches the
    # scheduler's `last_batch` is the prebuilt batch, not its inner idle batch.
    if local_batch is not None and metadata_ready:
        local_batch.recv_skipper_forward_mode = (
            SchedulerRecvSkipper.derive_forward_mode(
                mlp_sync_info.tp0_info_cpu[:, 5].tolist()
            )
        )

    if _ENABLE_METRICS_DP_ATTENTION and local_batch is not None:
        local_batch.dp_cooperation_info = mlp_sync_info.dp_cooperation_info
        local_batch.dp_balance_stats = None
    if _ENABLE_METRICS_DP_ATTENTION and num_dp_ranks > 1 and not skip_all_gather:
        sync_wait_seconds = mlp_sync_info.sync_wait_seconds
        if sync_wait_carry is not None:
            sync_wait_seconds += sync_wait_carry.seconds
            sync_wait_carry.seconds = 0.0
        # Health-check probes run on an otherwise idle engine; recording them
        # would show maximal imbalance where there is no load.
        if need_idle_batch and not mlp_sync_info.any_health_check:
            local_batch.dp_balance_stats = DPBalanceStats.create(
                local_tokens=num_tokens,
                global_num_tokens=mlp_sync_info.global_num_tokens,
                local_attention_pairs=mlp_sync_info.attention_pairs,
                global_attention_pairs=mlp_sync_info.global_attention_pairs,
                sync_wait_seconds=sync_wait_seconds,
            )
        elif local_batch is None and sync_wait_carry is not None:
            # No batch yet: this iteration may gather again, or end in on_idle.
            sync_wait_carry.seconds = sync_wait_seconds

    return local_batch


@dataclass(kw_only=True, slots=True, frozen=True)
class SchedulerDPAttnAdapter:
    model_runner: ModelRunner
    req_to_token_pool: ReqToTokenPool
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator
    tree_cache: BasePrefixCache
    offload_tags: set[str]
    model_config: ModelConfig
    spec_algorithm: SpeculativeAlgorithm
    get_require_mlp_sync: Callable[[], bool]
    future_map: Optional[FutureMap] = None
    sync_wait_carry: DPSyncWaitCarry = field(default_factory=DPSyncWaitCarry)
    # Whether this rank honored a ShutdownReq, and what to do when a peer DP
    # rank did (see DPShutdownVote).
    get_shutting_down: Callable[[], bool] = lambda: False
    on_peer_shutdown: Optional[Callable[[], None]] = None
    # This rank's listener drain state, and what to do with every DP group's
    # after each gather that produced metadata, which can be twice an
    # iteration (see DPDrainColumn).
    get_drain_state: Callable[[], int] = lambda: 0
    on_drain_rows: Optional[Callable[[list[int]], None]] = None
    # Whether this rank is due a full collection, and the collection that runs
    # after a gather in which any rank voted (see DPFullGCVote).
    get_full_gc_vote: Callable[[], bool] = lambda: False
    on_full_gc_vote: Optional[Callable[[], object]] = None
    # Whether this rank holds a profiler decode window's start, and what to do
    # with the step id and every rank's hold on numbered steps.
    get_profiler_decode_hold: Callable[[Optional[ScheduleBatch]], bool] = lambda batch: (
        False
    )
    on_profiler_decode_hold: Optional[Callable[[int, bool], None]] = None
    # A scheduler extension's word for this rank, and what it does with every
    # rank's after each gather (see DPExtensionWord).
    get_extension_word: Callable[[Optional[ScheduleBatch]], int] = lambda batch: 0
    on_extension_word: Optional[Callable[[DPExtensionWord], None]] = None
    get_prefill_align_state: Callable[[], int] = lambda: 0
    on_prefill_align_rows: Optional[Callable[[list[int], bool], None]] = None
    # Set once a gather carried any rank's shutdown vote.
    shutdown_vote_sent: DPShutdownVoteSent = field(
        default_factory=DPShutdownVoteSent, init=False
    )
    step_counter: DPStepCounter = field(default_factory=DPStepCounter, init=False)

    def shutdown_vote_pending(self) -> bool:
        """This rank honored a ShutdownReq that no MLP-sync gather has carried yet.

        A loop that stops scheduling batches on shutdown still runs one batch
        selection while this holds, so its gather tells the other DP ranks.
        """
        num_dp_ranks = get_parallel().num_dp_ranks
        return (
            self.get_shutting_down()
            and not self.shutdown_vote_sent.value
            and self.get_require_mlp_sync()
            and num_dp_ranks > 1
            and not should_skip_scheduler_all_gather(num_dp_ranks)
        )

    def drop_sync_wait_carry(self) -> None:
        """The iteration produced no batch, so its gather waits have no step to land on."""
        self.sync_wait_carry.seconds = 0.0

    def prepare_mlp_sync_batch(self, local_batch: ScheduleBatch):
        draft_require_mlp_tp_gather = None
        if self.spec_algorithm.is_eagle() or self.spec_algorithm.is_standalone():
            draft_moe_a2a_backend = get_spec().speculative_moe_a2a_backend
            if draft_moe_a2a_backend is None:
                draft_moe_a2a_backend = get_exec().moe.moe_a2a_backend
            draft_require_mlp_tp_gather = require_mlp_tp_gather(
                moe_a2a_backend=draft_moe_a2a_backend,
            )

        shutdown_vote = DPShutdownVote(self.get_shutting_down())
        drain_column = DPDrainColumn(self.get_drain_state())
        full_gc_vote = DPFullGCVote(self.get_full_gc_vote())
        decode_hold = DPProfilerDecodeHold(self.get_profiler_decode_hold(local_batch))
        extension_word = (
            DPExtensionWord(self.get_extension_word(local_batch))
            if self.on_extension_word is not None
            else None
        )
        prefill_align_column = (
            DPPrefillAlignColumn(self.get_prefill_align_state())
            if self.on_prefill_align_rows is not None
            else None
        )
        batch = prepare_mlp_sync_batch_raw(
            local_batch,
            model_runner=self.model_runner,
            get_idle_batch=self.get_idle_batch,
            disable_cuda_graph=cuda_graph_fully_disabled(),
            require_mlp_tp_gather=require_mlp_tp_gather(),
            draft_require_mlp_tp_gather=draft_require_mlp_tp_gather,
            offload_tags=self.offload_tags,
            dwdp=get_parallel().dwdp_size > 1,
            sync_wait_carry=self.sync_wait_carry,
            shutdown_vote=shutdown_vote,
            drain_column=drain_column,
            step_counter=self.step_counter,
            full_gc_vote=full_gc_vote,
            profiler_decode_hold=decode_hold,
            extension_word=extension_word,
            prefill_align_column=prefill_align_column,
            future_map=self.future_map,
        )
        if extension_word is not None:
            self.on_extension_word(extension_word)
        if decode_hold.any is not None and self.on_profiler_decode_hold is not None:
            self.on_profiler_decode_hold(batch.dp_step_id, decode_hold.any)
        if drain_column.rows is not None and self.on_drain_rows is not None:
            self.on_drain_rows(drain_column.rows)
        if (
            prefill_align_column is not None
            and prefill_align_column.rows is not None
            and self.on_prefill_align_rows is not None
        ):
            self.on_prefill_align_rows(
                prefill_align_column.rows, prefill_align_column.was_extend
            )
        if full_gc_vote.any and self.on_full_gc_vote is not None:
            self.on_full_gc_vote()
        if shutdown_vote.any:
            self.shutdown_vote_sent.value = True
        if (
            shutdown_vote.any
            and not shutdown_vote.local
            and self.on_peer_shutdown is not None
        ):
            self.on_peer_shutdown()
        return batch

    def maybe_prepare_mlp_sync_batch(
        self,
        batch: Optional[ScheduleBatch],
        need_sync: Optional[bool] = None,
    ) -> Optional[ScheduleBatch]:
        """
        Helper to prepare MLP sync batch for DP attention.
        Should be called after get_new_batch_prefill().

        Args:
            batch: The batch to process
            need_sync: If specified, overrides self.get_require_mlp_sync() for prepare_mlp_sync_batch decision
        """
        if need_sync if need_sync is not None else self.get_require_mlp_sync():
            batch = self.prepare_mlp_sync_batch(batch)
        return batch

    def maybe_convert_decode_to_extend(
        self, batch: Optional[ScheduleBatch]
    ) -> Optional[ScheduleBatch]:
        """After the mlp-sync gather: convert an eligible decode batch to the
        extend view when a peer rank runs extend this step, so the step stays
        mode-homogeneous and every rank replays the extend graphs instead of
        all falling to eager."""
        if envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get():
            # Keep verification rows in their native mode on heterogeneous steps.
            return batch
        if batch is None or not batch.forward_mode.is_decode():
            return batch
        # Global triggers from the gather. This rank's own eligibility (spec/
        # TBO/CP/logprob/replayability) is folded into the min-reduced vote:
        # if it failed, can_run_dp_prefill_cuda_graph is already False.
        if not batch.is_extend_in_batch:
            return batch
        if not batch.can_run_dp_prefill_cuda_graph:
            # The step is eager everywhere; eager decode beats eager mixed.
            return batch
        global_tokens = batch.global_num_tokens
        if (
            global_tokens is not None
            and len(global_tokens) > 1
            and min(global_tokens) == 0
        ):
            # An idle rank makes the prefill runner reject replay for every
            # rank (_has_inactive_dp_rank); converting would only trade eager
            # decode for eager mixed.
            return batch
        batch.convert_decode_to_extend()
        return batch

    def get_idle_batch(self) -> ScheduleBatch:
        idle_batch = ScheduleBatch.init_new(
            [],
            self.req_to_token_pool,
            self.token_to_kv_pool_allocator,
            self.tree_cache,
            self.model_config,
            self.spec_algorithm,
            device=self.model_runner.device,
        )
        idle_batch.prepare_for_idle()
        return idle_batch
