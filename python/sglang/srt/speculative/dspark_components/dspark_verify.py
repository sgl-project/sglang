from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable
from typing import Optional

import msgspec
import torch

from sglang.kernels.ops.communication.dspark_sharded_accept import (
    accept_sampling_sharded,
)
from sglang.kernels.ops.embeddings.engram_hash import engram_commit_history
from sglang.kernels.ops.speculative.dspark.blockwise_rejection import (
    BlockwiseRejection,
    RejectionNoise,
    make_rejection_noise,
)
from sglang.kernels.ops.speculative.dspark.dspark_accept import (
    AcceptGreedy,
    AcceptSampling,
    FinalizeAcceptLens,
    SelectMixedAccept,
    SoftmaxTemp,
)
from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
    BuildCommitInjectLayout,
    BuildOutTokens,
    BuildRaggedVerifyWindow,
    RaggedVerifyWindow,
    ScatterCompactToStrided,
    build_ring_commit_inject_layout,
    scatter_compact_to_strided_into,
)
from sglang.kernels.ops.speculative.dspark.simulated_bonus import (
    simulated_bonus_sample_graph,
)
from sglang.srt.configs.model_execution import draft_model_scope
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import ExpertDistributionMetrics
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.vocab_parallel_embedding import lm_head_vp_group
from sglang.srt.managers.overlap_utils import (
    FutureRelayBuffers,
    offer_future_relay_buffers,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner_backend_utils.skippable_graph_nodes import (
    SKIPPABLE,
)
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.verify_accept import BlockAccept
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_utils import build_speculative_verify_target_probs
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    TargetHiddenKvInjector,
)
from sglang.srt.speculative.dspark_components.dspark_planner import VerifyWindow
from sglang.srt.speculative.dspark_components.dspark_vp_shard import (
    DsparkVpShard,
    accept_vp_shards,
    resolve_verify_shards,
)
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.speculative.spec_utils import (
    SIMULATE_ACC_METHOD,
    SimulatedAccLenDraw,
    sample_simulated_acc_len,
    simulated_acc_len_generator,
)
from sglang.srt.utils import is_cuda, is_npu
from sglang.srt.utils.invariants import Bucket, Invariant, NotNaN, expect
from sglang.srt.utils.log_utils import print_info_once, print_warning_once

logger = logging.getLogger(__name__)

_is_cuda = is_cuda()
_is_npu = is_npu()

# Draft proposal probs feeding rejection sampling; the data layer is the
# in-kernel NaN-q guard in reject_sampling.py, so this is signal-only.
_VERIFY_DRAFT_PROBS = Invariant("dspark.verify.draft_probs", Bucket.GUARD, NotNaN())

_PADDING_LOGIT = -1.0e4


def target_model_type(target_worker) -> Optional[str]:
    return getattr(
        target_worker.model_runner.model_config.hf_text_config, "model_type", None
    )


def draft_folds_static_commit(
    *, draft_model, kv_injector: Optional[TargetHiddenKvInjector]
) -> bool:
    """The draft opts in and its FULL slots are the target's, unremapped, so it
    can store the verify commit at the target's cache locations."""
    if kv_injector is None or not getattr(
        draft_model, "folds_static_verify_commit", False
    ):
        return False
    target = kv_injector.model_runner.runner_ids.space(IdSpaceKind.FULL)
    draft = kv_injector.draft_model_runner.runner_ids.space(IdSpaceKind.FULL)
    return (
        target is not None
        and draft is not None
        and draft.key == target.key
        and target.write is None
    )


class TargetVerifyResult(msgspec.Struct, frozen=True):
    logits_output: object
    can_run_cuda_graph: bool
    expert_distribution_metrics: Optional[ExpertDistributionMetrics]


def candidate_request_length_bound(
    reqs, pending_verify_tokens: int = 0
) -> Optional[int]:
    """Bound committed positions without reading asynchronous acceptance results.
    The overlap loop can hold one unprocessed result, so reserve its full width;
    the runner adds the current verify width. Aborted/embedding/multimodal requests
    return None: their visible token IDs may not track cache positions."""
    if not reqs:
        return None
    longest = 0
    for req in reqs:
        budget = req.sampling_params.max_new_tokens
        if (
            not isinstance(budget, int)
            or budget < 0
            or getattr(req, "to_finish", None) is not None
            or getattr(req, "input_embeds", None) is not None
            or getattr(req, "multimodal_inputs", None) is not None
        ):
            return None
        longest = max(longest, len(req.origin_input_ids) + budget)
    return longest + pending_verify_tokens


class ShardVerify(msgspec.Struct, frozen=True):
    """SGLANG_INKLING2_DSPARK_SHARDED_VERIFY: the target's LogitsProcessor, which leaves a target verify's logits on
    this rank's vocab shard (defer_verify_gather, set before graph capture), and the row alignment hint for the
    sharded accept on that shard (dspark_sharded_accept._target_row)."""

    processor: object
    row_align: int


class TargetVerifyExecutor:
    _rejection_noise = None
    _split_accept_group = None

    def __init__(
        self,
        *,
        target_worker,
        gamma: int,
        verify_num_draft_tokens: int,
        model_runner,
        kv_injector: Optional[TargetHiddenKvInjector] = None,
        tp_sync: SpecTpSync,
        verify_epilogue=None,
        simulate_acc_len: float = 0.0,
        simulated_num_correct_drafts: Optional[torch.Tensor] = None,
        block_verification: bool = False,
        rejection_noise: Optional[RejectionNoise] = None,
        sim_step_raw: Optional[torch.Tensor] = None,
        split_accept_group=None,
        shard_verify: Optional[ShardVerify] = None,
    ) -> None:
        self.target_worker = target_worker
        # candidate_max_seq_len_upper_bound only feeds the V4.1 candidate graphs.
        self._target_is_dsv41 = target_model_type(target_worker) == "deepseek_v41"
        self.gamma = int(gamma)
        self.verify_num_draft_tokens = verify_num_draft_tokens
        self.model_runner = model_runner
        self.kv_injector = kv_injector
        self._tp_sync = tp_sync
        self.verify_epilogue = verify_epilogue
        self._verify_backend_self_adds_seq_lens_cache: Optional[bool] = None
        self._simulate_acc_len = float(simulate_acc_len)
        self._block_verification = block_verification
        # Block-wise rejection draws (blockwise_rejection.py); None keeps the classic kernel.
        self._rejection_noise = rejection_noise
        # DP-TP group the dense top-p accept splits its rows over; None never splits.
        self._split_accept_group = split_accept_group
        # None keeps the gathered verify logits.
        self.shard_verify = shard_verify
        self._simulated_num_correct_drafts = simulated_num_correct_drafts
        # SGLANG_SIMULATE_ACC_LEN: every TP rank draws the same correct length and
        # bonus seed from the server seed, whatever else reads the process RNG.
        self._simulated_acc_len_rng = (
            simulated_acc_len_generator(target_worker.random_seed)
            if simulated_num_correct_drafts is not None
            else None
        )
        self._simulated_bonus_seed: Optional[int] = None
        self._sim_seed_cpu_buf = torch.empty((1,), dtype=torch.int64)
        self._sim_seed_cpu_np = self._sim_seed_cpu_buf.numpy()
        self._sim_step_raw = sim_step_raw
        self._sim_step_host_ring: Optional[torch.Tensor] = None
        self._sim_step_host_slots = None
        self._sim_step_np_correct = None
        self._sim_step_np_seed = None
        self._sim_step_ring_idx = 0
        if (
            sim_step_raw is not None
            and verify_epilogue is not None
            and simulated_num_correct_drafts is not None
            and simulated_num_correct_drafts.data_ptr() == sim_step_raw[:2].data_ptr()
            and verify_epilogue.sim_seed_buf.data_ptr() == sim_step_raw[2:3].data_ptr()
            and torch.device(sim_step_raw.device).type == "cuda"
        ):
            from sglang.srt.utils.device import is_pin_memory_available

            if is_pin_memory_available(sim_step_raw.device):
                ring = torch.zeros((8, 4), dtype=torch.int32, pin_memory=True)
                self._sim_step_host_ring = ring
                self._sim_step_host_slots = tuple(ring[i] for i in range(8))
                self._sim_step_np_correct = tuple(
                    ring[i, :2].view(torch.int64).numpy() for i in range(8)
                )
                self._sim_step_np_seed = tuple(ring[i, 2:3].numpy() for i in range(8))
        self._simulated_acc_len_draw: Optional[SimulatedAccLenDraw] = (
            SimulatedAccLenDraw(
                self._simulate_acc_len, SIMULATE_ACC_METHOD, self.gamma + 1
            )
            if simulated_num_correct_drafts is not None
            and envs.SGLANG_OPT_DSV41_DSPARK_SIM_DRAW_LEAN.get()
            else None
        )
        self._commit_proj_stream: Optional[torch.cuda.Stream] = None
        self._commit_proj_done: Optional[torch.cuda.Event] = None
        self._pending_commit_kv: Optional[tuple] = None
        self._num_commit_proj_overlapped = 0

    def begin_commit_projection(
        self,
        *,
        logits_output,
        verify_window: VerifyWindow,
        bs: int,
        run_compact: bool,
    ) -> None:
        self._pending_commit_kv = None
        if (
            run_compact
            or self.kv_injector is None
            or self.verify_epilogue is not None
            or torch.version.hip
        ):
            return
        injector = self.kv_injector
        model = injector.draft_model
        hidden = logits_output.hidden_states
        pool = injector.draft_model_runner.token_to_kv_pool
        if (
            not hasattr(model, "precompute_ctx_kv")
            or hidden is None
            or not hidden.is_cuda
            or torch.cuda.is_current_stream_capturing()
            or hasattr(pool, "set_swa_key_buffer_radix_fused_norm_rope")
            or getattr(model, "fc_tp_columns", None) is not None
            or getattr(model, "quantizable", False)
            or not getattr(
                type(model).write_target_hidden_kv, "__qualname__", ""
            ).startswith("DSparkDraftMixin.")
        ):
            return
        if model._fused_kv_write_bundle(pool) is not None:
            return
        stacked = model._stacked_ctx_kv_params()
        if stacked is None:
            return
        stride = self.verify_num_draft_tokens
        hidden = hidden.view(bs, stride, -1).reshape(-1, hidden.shape[-1])
        positions = verify_window.positions_2d.reshape(-1).to(torch.int64)
        if hidden.shape[0] > positions.shape[0]:
            hidden = hidden[: positions.shape[0]]
        main = torch.cuda.current_stream()
        if self._commit_proj_stream is None:
            self._commit_proj_stream = torch.cuda.Stream(device=hidden.device)
            self._commit_proj_done = torch.cuda.Event()
        side = self._commit_proj_stream
        side.wait_stream(main)
        with torch.cuda.stream(side), torch.inference_mode():
            kv = model.precompute_ctx_kv(
                target_hidden=hidden, positions=positions, stacked=stacked
            )
            self._commit_proj_done.record(side)
        if kv is None:
            return
        hidden.record_stream(side)
        positions.record_stream(side)
        self._pending_commit_kv = kv
        self._num_commit_proj_overlapped += 1
        if self._num_commit_proj_overlapped == 1:
            logger.info(
                "DSpark commit projection runs on a side stream, overlapping the "
                "accept (first step)."
            )

    def accept_and_finalize(
        self,
        *,
        folded_accept: bool,
        bs: int,
        verify_ids_2d: torch.Tensor,
        target_logits: Optional[torch.Tensor],
        draft_block: DraftBlockResult,
        sampling_info,
        draft_input: DFlashDraftInputV2,
        layout: Optional[RaggedVerifyLayout],
        prefix_lens: torch.Tensor,
        draft_tokens: torch.Tensor,
        simulate_bonus_sampling_info=None,
        target_sharded: bool = False,
        vp_stacked_target: bool = False,
        target_on_shard: bool = False,
    ) -> BlockAccept:
        """Produce the per-request accept outcome after target verify.

        Folded path: the accept/finalize/out-token kernels already ran inside
        the target-verify cuda graph (DsparkVerifyEpilogue); read its buffers.
        Eager path: run them here. Both apply the SGLANG_SIMULATE_ACC_LEN
        override drawn by begin_simulated_step.

        target_on_shard: target_logits are this rank's vocab shard (the worker
        checked that the sharded sampling accept is the only reader).
        """
        if folded_accept:
            return self.verify_epilogue.read_accept(bs)

        target_sharded = target_sharded or target_on_shard
        correct_len, bonus, cap_trim_lens = accept_draft_tokens(
            candidates=verify_ids_2d,
            target_logits=target_logits,
            draft_block=draft_block,
            sampling_info=sampling_info,
            draft_input=draft_input,
            gamma=self.gamma,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            prefix_lens=prefix_lens,
            cutoff_layout=layout,
            block_verification=self._block_verification,
            rejection_noise=self._rejection_noise,
            target_sharded=target_sharded,
            vp_stacked_target=vp_stacked_target,
            simulated_num_correct_drafts=(
                self._simulated_num_correct_drafts if target_sharded else None
            ),
            split_group=self._split_accept_group,
            target_shard_align=(
                self.shard_verify.row_align if target_on_shard else None
            ),
        )
        # When target_sharded=True, accept_sampling_sharded already drew the
        # simulated bonus across all vocab shards.
        sim_bonus_info = None if target_sharded else simulate_bonus_sampling_info
        greedy_bonus = sim_bonus_info is None and sampling_info.facts.all_greedy
        sync_site = (
            SpecTpSyncSite.DSPARK_ACCEPT_GREEDY
            if greedy_bonus
            else SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE
        )
        return build_block_accept(
            correct_len=correct_len,
            bonus=bonus,
            cap_trim_lens=cap_trim_lens,
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
            gamma=self.gamma,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            tp_sync=self._tp_sync,
            sync_site=sync_site,
            simulated_num_correct_drafts=(
                None if target_sharded else self._simulated_num_correct_drafts
            ),
            target_logits=None if target_sharded else target_logits,
            simulate_bonus_sampling_info=sim_bonus_info,
            simulated_bonus_seed=self._simulated_bonus_seed,
            candidates=verify_ids_2d,
            draft_block=draft_block,
        )

    def begin_simulated_step(self) -> None:
        """Draw this step's SGLANG_SIMULATE_ACC_LEN correct length and bonus seed,
        before the target verify, so the folded accept in the graph applies them too."""
        if self._simulated_num_correct_drafts is None:
            return
        rng = self._simulated_acc_len_rng
        if self._simulated_acc_len_draw is not None:
            simulated_acc_len = self._simulated_acc_len_draw.acc_len(rng)
        else:
            simulated_acc_len = sample_simulated_acc_len(
                self._simulate_acc_len,
                SIMULATE_ACC_METHOD,
                self.gamma + 1,
                generator=rng,
            )
        seed_buf = self._sim_seed_cpu_buf
        if seed_buf is not None:
            torch.randint(0, 2**31, (1,), generator=rng, out=seed_buf)
            self._simulated_bonus_seed = int(self._sim_seed_cpu_np[0])
        else:
            self._simulated_bonus_seed = int(
                torch.randint(0, 2**31, (1,), generator=rng)
            )
        correct_len = simulated_acc_len - 1
        host_slots = self._sim_step_host_slots
        if host_slots is not None:
            idx = self._sim_step_ring_idx
            self._sim_step_ring_idx = (idx + 1) & 7
            self._sim_step_np_correct[idx][0] = correct_len
            self._sim_step_np_seed[idx][0] = self._simulated_bonus_seed
            self._sim_step_raw.copy_(host_slots[idx], non_blocking=True)
            return
        self._simulated_num_correct_drafts.fill_(correct_len)
        if self.verify_epilogue is not None:
            self.verify_epilogue.sim_seed_buf.fill_(self._simulated_bonus_seed)

    def run_idle_participation(
        self,
        *,
        batch: ScheduleBatch,
        idle_layout: Optional[RaggedVerifyLayout],
        draft_sampler=None,
        markov_head=None,
        noise=None,
        draft_bsg: int = 0,
        greedy_draft: bool = False,
        sharded_accept: bool = False,
        vp_shard: DsparkVpShard | None = None,
        sampled_fold: bool = False,
    ) -> Optional[ExpertDistributionMetrics]:
        """Run a dummy target-verify forward so an idle DP rank joins the
        token-keyed collective ops of the busy ranks' verify step."""
        device = self.model_runner.device
        if self.verify_epilogue is not None:
            if idle_layout is None:
                self.verify_epilogue.begin_static_step(
                    0, armed=False, sampled=sampled_fold
                )
            else:
                self.verify_epilogue.begin_step(None, armed=False)
        num_dummy_tokens = (
            idle_layout.graph_num_tokens if idle_layout is not None else 0
        )
        verify_input = DFlashVerifyInput(
            draft_token=torch.zeros(
                (num_dummy_tokens,), dtype=torch.int64, device=device
            ),
            positions=torch.zeros(
                (num_dummy_tokens,), dtype=torch.int64, device=device
            ),
            draft_token_num=self.verify_num_draft_tokens,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            ragged_verify_layout=idle_layout,
        )
        batch.out_cache_loc = torch.zeros(
            (num_dummy_tokens,), dtype=torch.int64, device=device
        )
        if idle_layout is not None:
            num_dummy_slots = int(idle_layout.verify_lens.numel())
            batch.seq_lens = torch.ones(
                (num_dummy_slots,), dtype=torch.int64, device=device
            )
            batch.req_pool_indices = torch.zeros(
                (num_dummy_slots,), dtype=torch.int64, device=device
            )
            batch.seq_lens_cpu = torch.ones((num_dummy_slots,), dtype=torch.int64)
            batch.seq_lens_sum = num_dummy_slots
            batch.forward_mode = ForwardMode.TARGET_VERIFY
        verify_input.live_seq_lens_cpu = batch.seq_lens_cpu
        verify_forward_batch, _ = verify_input.prepare_for_verify(
            batch, self.target_worker
        )
        if not _is_npu:
            verify_forward_batch.mark_forward_metadata_ready()
        target_out = self.target_worker.forward_batch_generation(
            batch=None,
            forward_batch=verify_forward_batch,
            is_verify=True,
        )
        metrics = target_out.expert_distribution_metrics
        if sampled_fold and target_out is not None and target_out.can_run_cuda_graph:
            return metrics
        if vp_shard is None or not vp_shard.spans_replicas:
            return metrics
        vp_group = vp_shard.group
        vp_size = vp_group.world_size
        logits_output = target_out.logits_output
        shard_meta = logits_output.vocab_slice if logits_output is not None else None
        has_draft_vp = draft_bsg > 0 and draft_sampler is not None and not greedy_draft
        slots = self.verify_num_draft_tokens
        bsg = (
            logits_output.next_token_logits.shape[0] // (vp_size * slots)
            if shard_meta is not None
            else 0
        )
        local_can_vp_sharded = (
            shard_meta is not None
            and sharded_accept
            and draft_sampler is not None
            and markov_head is not None
            and noise is not None
            and not self._block_verification
            and draft_bsg == bsg
        )
        use_vp_sharded, _ = resolve_verify_shards(
            vp_group,
            logits_output,
            draft_sampler.step_logits[: vp_size * draft_bsg] if has_draft_vp else None,
            bs=0,
            slots=slots,
            draft_vocab_size=(
                draft_sampler.model.lm_head.org_vocab_size if has_draft_vp else 0
            ),
            can_accept=local_can_vp_sharded,
            need_full_draft=False,
            spans_replicas=vp_shard.spans_replicas,
        )
        if use_vp_sharded:
            accept_vp_shards(
                vp_group,
                markov_head.vocab_shard,
                noise,
                target_logits=logits_output.next_token_logits,
                draft_logits=draft_sampler.step_logits,
                slots=slots,
                simulated_num_correct_drafts=self._simulated_num_correct_drafts,
            )
        return metrics

    def run_non_compact(
        self,
        *,
        batch: ScheduleBatch,
        draft_input: DFlashDraftInputV2,
        verify_ids_2d: torch.Tensor,
        verify_window: VerifyWindow,
    ) -> TargetVerifyResult:
        verify_w = self.verify_num_draft_tokens
        positions_2d = verify_window.positions_2d
        verify_cache_loc = verify_window.verify_cache_loc

        verify_input = DFlashVerifyInput(
            draft_token=verify_ids_2d.reshape(-1),
            positions=positions_2d.reshape(-1),
            draft_token_num=verify_w,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            live_seq_lens_cpu=batch.seq_lens_cpu,
            iteration_ids=verify_window.iteration_ids,
        )
        batch.out_cache_loc = verify_cache_loc
        if batch.hisparse_coordinator is not None and not batch.forward_mode.is_idle():
            batch.hisparse_coordinator.prepare_spec_verify(batch)
        seq_lens_cpu_backup = batch.seq_lens_cpu
        seq_lens_sum_backup = batch.seq_lens_sum
        if (
            getattr(
                self.target_worker.model_runner.attn_backend, "needs_cpu_seq_lens", True
            )
            and not self._verify_backend_self_adds_seq_lens()
        ):
            if seq_lens_cpu_backup is not None:
                batch.seq_lens_cpu = seq_lens_cpu_backup + verify_w
                batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
            elif draft_input.nxt_kv_lens_cpu is not None:
                batch.seq_lens_cpu = draft_input.nxt_kv_lens_cpu
                batch.seq_lens_sum = int(draft_input.nxt_kv_lens_sum)

        return self._forward_prepared_verify(
            batch=batch,
            verify_input=verify_input,
            seq_lens_cpu_backup=seq_lens_cpu_backup,
            seq_lens_sum_backup=seq_lens_sum_backup,
        )

    def _forward_prepared_verify(
        self,
        *,
        batch: ScheduleBatch,
        verify_input: DFlashVerifyInput,
        seq_lens_cpu_backup,
        seq_lens_sum_backup,
    ) -> TargetVerifyResult:
        if verify_input.live_seq_lens_cpu is None and self._target_is_dsv41:
            verify_input.candidate_max_seq_len_upper_bound = (
                candidate_request_length_bound(batch.reqs, self.verify_num_draft_tokens)
            )
        verify_forward_batch, _ = verify_input.prepare_for_verify(
            batch, self.target_worker, defer_metadata_init=not _is_npu
        )
        batch.seq_lens_cpu = seq_lens_cpu_backup
        batch.seq_lens_sum = seq_lens_sum_backup

        target_out = self.target_worker.forward_batch_generation(
            batch=None,
            forward_batch=verify_forward_batch,
            is_verify=True,
        )
        return TargetVerifyResult(
            logits_output=target_out.logits_output,
            can_run_cuda_graph=target_out.can_run_cuda_graph,
            expert_distribution_metrics=target_out.expert_distribution_metrics,
        )

    def commit_hidden(
        self,
        *,
        batch: ScheduleBatch,
        layout: Optional[RaggedVerifyLayout],
        hidden_strided: Optional[torch.Tensor],
        verify_window: VerifyWindow,
        logits_output,
        commit_lens: torch.Tensor,
        bs: int,
        run_compact: bool,
    ) -> None:
        assert self.kv_injector is not None, "commit_hidden needs a kv_injector"
        if run_compact:
            self.kv_injector.inject_ragged(
                batch=batch,
                layout=layout,
                hidden_strided=hidden_strided,
                commit_lens=commit_lens,
                bs=bs,
                iteration_ids=verify_window.iteration_ids,
                draft_ring_locs=getattr(verify_window, "draft_ring_locs", None),
            )
            return
        hidden = logits_output.hidden_states
        if hidden is None:
            raise RuntimeError("DSpark verify requires target hidden states, got None.")
        hidden = hidden.view(bs, self.verify_num_draft_tokens, -1)
        state_slot = None
        if self.kv_injector.swa_ring_size is not None:
            # A SWA ring needs the per-token draft req slot to address it
            # (state_slot * ring + pos % ring). Verify tokens are the latest in each
            # req so they always fall in the window; the commit gate (via commit_lens
            # + cache_loc_2d) drops rejected tokens, so no final_pos skip is needed.
            vlen = verify_window.verify_cache_loc_2d.shape[1]
            state_slot = (
                batch.req_pool_indices[:bs].view(-1, 1).expand(bs, vlen).reshape(-1)
            )
        cache_loc = getattr(verify_window, "draft_ring_locs", None)
        # Ring rows are addressed by position; the plan's window ids are pool slots.
        inject_iteration_ids = None
        if cache_loc is None:
            cache_loc = self.kv_injector.ids_for(verify_window.iteration_ids)
            inject_iteration_ids = verify_window.iteration_ids
        extra = {}
        pending, self._pending_commit_kv = self._pending_commit_kv, None
        if pending is not None:
            main = torch.cuda.current_stream()
            main.wait_event(self._commit_proj_done)
            for t in pending:
                t.record_stream(main)
            extra["precomputed_ctx_kv"] = pending
        self.kv_injector.inject_target_hidden(
            target_hidden=hidden.reshape(-1, hidden.shape[-1]),
            cache_loc=cache_loc,
            cache_loc_2d=cache_loc.view(verify_window.verify_cache_loc_2d.shape),
            positions=verify_window.positions_2d.reshape(-1),
            commit_lens=commit_lens,
            state_slot=state_slot,
            iteration_ids=inject_iteration_ids,
            batch=batch,
            **extra,
        )

    def _run_ragged(
        self,
        *,
        batch: ScheduleBatch,
        layout: RaggedVerifyLayout,
        ragged_window: RaggedVerifyWindow,
        iteration_ids,
    ) -> TargetVerifyResult:
        verify_input = DFlashVerifyInput(
            draft_token=ragged_window.verify_ids,
            positions=ragged_window.positions,
            draft_token_num=self.verify_num_draft_tokens,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            ragged_verify_layout=layout,
            live_seq_lens_cpu=batch.seq_lens_cpu,
            # The packed rows are a selection of the planned verify window.
            iteration_ids=iteration_ids,
            iteration_cols=ragged_window.window_index,
        )
        batch.out_cache_loc = ragged_window.verify_cache_loc
        seq_lens_cpu_backup = batch.seq_lens_cpu
        seq_lens_sum_backup = batch.seq_lens_sum
        # DeepSeek-V4 adds the verify rows when building attention metadata.
        # Its candidate graph selector also expects committed lengths.
        if (
            seq_lens_cpu_backup is not None
            and not self._verify_backend_self_adds_seq_lens()
        ):
            verify_lens_cpu = (
                layout.verify_lens_cpu
                if layout.verify_lens_cpu is not None
                else layout.verify_lens.cpu().tolist()
            )
            batch.seq_lens_cpu = seq_lens_cpu_backup + torch.tensor(
                verify_lens_cpu, dtype=seq_lens_cpu_backup.dtype
            )
            batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())

        return self._forward_prepared_verify(
            batch=batch,
            verify_input=verify_input,
            seq_lens_cpu_backup=seq_lens_cpu_backup,
            seq_lens_sum_backup=seq_lens_sum_backup,
        )

    def run_compact(
        self,
        *,
        batch: ScheduleBatch,
        layout: RaggedVerifyLayout,
        draft_block_ids: torch.Tensor,
        draft_tokens: torch.Tensor,
        bs: int,
        device: str,
        verify_window: VerifyWindow,
        inject_gate: bool = False,
    ) -> tuple[TargetVerifyResult, torch.Tensor]:
        stride = self.verify_num_draft_tokens
        full_block = layout.is_full_block(stride)
        if full_block:
            # Nothing to pack: the verify rows are the verify window.
            verify_ids_2d = torch.cat((draft_block_ids[:, :1], draft_tokens), dim=1)
            ragged_window = RaggedVerifyWindow(
                positions=verify_window.positions_2d.reshape(-1),
                verify_cache_loc=verify_window.verify_cache_loc,
                verify_ids=verify_ids_2d.reshape(-1).to(torch.int64),
                window_index=None,
            )
        else:
            ragged_window = BuildRaggedVerifyWindow.execute(
                batch=batch,
                layout=layout,
                draft_block_ids=draft_block_ids,
                draft_tokens=draft_tokens,
                bs=bs,
                device=device,
                verify_num_draft_tokens=stride,
                model_runner=self.model_runner,
            )
        if self.verify_epilogue is not None:
            self.verify_epilogue.begin_step(layout.verify_lens, armed=inject_gate)
        target_verify = self._run_ragged(
            batch=batch,
            layout=layout,
            ragged_window=ragged_window,
            iteration_ids=verify_window.iteration_ids,
        )
        logits_output = target_verify.logits_output

        if self.verify_epilogue is not None and target_verify.can_run_cuda_graph:
            strided_logits = self.verify_epilogue.strided_logits
            hidden_strided = self.verify_epilogue.strided_hidden
            assert strided_logits is not None and hidden_strided is not None, (
                "verify epilogue buffers unwritten after a graph replay -- the "
                "replayed graph was captured without the epilogue"
            )
            strided_logits = strided_logits[: bs * stride]
            hidden_strided = hidden_strided[: bs * stride]
        else:
            # The scatter fills padding rows in whole-vocab columns.
            self.gather_deferred_shard(logits_output)
            compact_logits = logits_output.next_token_logits
            compact_hidden = logits_output.hidden_states
            if compact_hidden is None:
                raise RuntimeError(
                    "DSpark verify requires target hidden states, got None."
                )
            if full_block:
                strided_logits, hidden_strided = compact_logits, compact_hidden
            else:
                strided_logits = ScatterCompactToStrided.execute(
                    compact=compact_logits,
                    layout=layout,
                    fill_value=_PADDING_LOGIT,
                    point_mass_fill=True,
                    verify_num_draft_tokens=stride,
                )
                hidden_strided = ScatterCompactToStrided.execute(
                    compact=compact_hidden,
                    layout=layout,
                    fill_value=0.0,
                    verify_num_draft_tokens=stride,
                )
        logits_output.next_token_logits = strided_logits
        logits_output.hidden_states = hidden_strided
        return target_verify, hidden_strided

    def target_logits_on_shard(self, *, batch, draft_block, logits_output) -> bool:
        """SGLANG_INKLING2_DSPARK_SHARDED_VERIFY: whether this verify's target logits stay on the vocab shard.
        True when the forward deferred the gather and nothing in this step reads the whole vocab: no greedy row
        (AcceptGreedy), no logits-editing stage (verify.adjust), no logprobs (verify.commit), no sampling mask, no
        simulated acceptance (its bonus reads the logits), and the sharded sampling accept. Otherwise the gather runs
        here. Every input is the same on every TP rank, so the ranks agree on the gather (a collective)."""
        if self.shard_verify is None:
            return False
        logits = logits_output.next_token_logits
        layout = logits_output.next_token_logits_layout
        if logits is None or layout is None or layout.kind != "vocab":
            return False
        info = batch.sampling_info
        facts = info.facts
        shard = draft_block.vocab_shard
        on_shard = (
            not facts.any_greedy
            and not facts.edits_logits
            and not batch.return_logprob
            and info.sampling_mask_batch_indices is None
            and self._simulated_num_correct_drafts is None
            and _accepts_on_shards(draft_block, facts, self._block_verification)
            and layout.vocab.start == shard.start
            and logits.shape[-1] == shard.width
            and logits.dtype == torch.float32
        )
        if not on_shard:
            self.gather_deferred_shard(logits_output)
            return False
        if layout.vocab.valid < logits.shape[-1]:
            # The columns past the vocab (only the last rank has any): masked as in the gathered logits.
            logits[:, layout.vocab.valid :] = float("-inf")
        return True

    def gather_deferred_shard(self, logits_output) -> None:
        """Finish the all-gather the target forward deferred (no-op without one). Every TP rank calls this
        for the same verify: the deferral depends only on the forward mode and the logits' shape."""
        if self.shard_verify is None:
            return
        layout = logits_output.next_token_logits_layout
        if (
            layout is not None
            and layout.kind == "vocab"
            and logits_output.next_token_logits is not None
        ):
            processor = self.shard_verify.processor
            processor.materialize_deferred_logits(
                logits_output,
                out=self._graph_logits_rows(
                    processor, logits_output.next_token_logits.shape[0]
                ),
            )

    def _graph_logits_rows(self, processor, rows: int) -> Optional[torch.Tensor]:
        """The graph's shared logits buffer for the fallback gather's whole-vocab logits. A deferred verify leaves it
        unwritten, it exists with or without the knob, and every other reader of it has finished by the next forward,
        as for the stock verify graph's output. None (a fresh tensor) where the runner has no such buffer or it is
        shorter than the verify's rows (an eager step past the largest captured batch)."""
        shared = getattr(self.target_worker.model_runner, "graph_shared_output", None)
        if shared is None:
            return None
        return shared.logits_buffer_if_present(processor.vocab_size, rows=rows)

    def _verify_backend_self_adds_seq_lens(self) -> bool:
        if self._verify_backend_self_adds_seq_lens_cache is None:
            backend = self.target_worker.model_runner.attn_backend
            self._verify_backend_self_adds_seq_lens_cache = hasattr(
                backend, "make_forward_metadata_from_raw_verify"
            )
        return self._verify_backend_self_adds_seq_lens_cache


class CommitInjectCtx(msgspec.Struct):
    draft_model: object
    block_pos_offsets: torch.Tensor
    resolve_pool: object
    resolve_req_to_token: object
    kv_injector: Optional[TargetHiddenKvInjector] = None
    # SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH: returns the target's engram hasher
    # (or None), whose history commit the static epilogue then records in-graph.
    resolve_engram_hasher: Optional[object] = None


_SAMPLED_FOLD = "sampled_accept"


class DsparkVerifyEpilogue:
    _sim_greedy_bs: Optional[int] = None
    _sim_temp_ref: Optional[torch.Tensor] = None
    _sim_temp_sig: Optional[tuple] = None

    def __init__(
        self,
        *,
        max_bs: int,
        verify_num_draft_tokens: int,
        device,
        tp_sync: SpecTpSync,
        commit_ctx: Optional[CommitInjectCtx] = None,
        simulated_num_correct_drafts: Optional[torch.Tensor] = None,
        simulate_fold: bool = False,
        post_fold: bool = False,
        sim_seed_buf: Optional[torch.Tensor] = None,
        gate_relay: bool = False,
        vocab_parallel=None,
    ) -> None:
        self.max_bs = int(max_bs)
        # SGLANG_OPT_DSV41_DSPARK_POST_FOLD: static graphs also scatter new seq lens
        # and the bonus into the FutureMap's slots; built at the first warmup.
        self._post_fold = bool(post_fold)
        self._gate_relay = bool(gate_relay)
        self.vocab_parallel = vocab_parallel
        self.future_relay: Optional[FutureRelayBuffers] = None
        # SGLANG_SIMULATE_ACC_LEN with a sampled bonus inside the graph too: the bonus
        # is drawn at the simulated num_correct_drafts from these buffers, which
        # begin_sim_bonus writes before replay (<= 0 temperature: argmax).
        self.simulate_fold = (
            bool(simulate_fold) and simulated_num_correct_drafts is not None
        )
        self.sim_temperatures_buf = torch.zeros(
            (self.max_bs,), dtype=torch.float32, device=device
        )
        self.sim_seed_buf = (
            sim_seed_buf
            if sim_seed_buf is not None
            else torch.zeros((1,), dtype=torch.int32, device=device)
        )
        self._sim_greedy_bs: Optional[int] = None
        self._sim_temp_ref: Optional[torch.Tensor] = None
        self._sim_temp_sig: Optional[tuple] = None
        self.stride = int(verify_num_draft_tokens)
        self.gamma = self.stride - 1
        self.commit_ctx = commit_ctx
        self._draft_folds_static_commit_cache: Optional[bool] = None
        self._folds_static_commit_cache: Optional[bool] = None
        self._tp_sync = tp_sync
        self.inject_gate_buf = torch.zeros((1,), dtype=torch.int32, device=device)
        self.verify_lens_buf = torch.zeros(
            (self.max_bs,), dtype=torch.int64, device=device
        )
        self.draft_tokens_buf = torch.zeros(
            (self.max_bs * self.gamma,), dtype=torch.int64, device=device
        )
        self.num_correct_drafts_buf = torch.zeros(
            (self.max_bs,), dtype=torch.int64, device=device
        )
        self.bonus_buf = torch.zeros((self.max_bs,), dtype=torch.int64, device=device)
        self.cap_trim_lens_buf = torch.zeros(
            (self.max_bs,), dtype=torch.int32, device=device
        )
        self.accept_lens_buf = torch.zeros(
            (self.max_bs,), dtype=torch.int32, device=device
        )
        self.gated_commit_lens_buf = torch.zeros(
            (self.max_bs,), dtype=torch.int32, device=device
        )
        self.new_seq_lens_buf = torch.zeros(
            (self.max_bs,), dtype=torch.int64, device=device
        )
        self.out_tokens_buf = torch.zeros(
            (self.max_bs, self.stride), dtype=torch.int64, device=device
        )
        self.block_accept_lens_buf = (
            torch.zeros((self.max_bs,), dtype=torch.int32, device=device)
            if envs.SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH.get()
            else None
        )
        self._relay_taken = False
        self._commit_tail_taken = False
        # SGLANG_SIMULATE_ACC_LEN: the step's correct length, filled per step.
        self.simulated_num_correct_drafts = simulated_num_correct_drafts
        self.strided_logits: Optional[torch.Tensor] = None
        self.strided_hidden: Optional[torch.Tensor] = None
        self._static_step_state: Optional[tuple[int, bool, bool]] = None
        # Set when a captured static epilogue recorded the engram history commit.
        self.folds_engram_commit = False
        self._skips_disarmed_epilogue = SKIPPABLE.supported
        if self._skips_disarmed_epilogue:
            SKIPPABLE.keep_graph = True
        self._sampled_fold_accept: Optional[Callable] = None
        self._sampled_fold_gate: Optional[torch.Tensor] = None
        self._sampled_fold_gate_val: Optional[int] = None
        self.sampled_fold_io: set[tuple[int, int]] = set()
        self.sampled_fold_engram = False
        self.static_io: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def attach_sampled_fold(self, accept: Callable) -> None:
        assert self._skips_disarmed_epilogue
        dev = self.inject_gate_buf.device
        self._sampled_fold_accept = accept
        self._sampled_fold_gate = torch.ones((1,), dtype=torch.int32, device=dev)
        self._sampled_fold_gate_val = 1
        SKIPPABLE.enabled[_SAMPLED_FOLD] = False

    def materialize_verify_logits(
        self,
        logits: torch.Tensor,
        *,
        graph_replayed: bool,
        keep_shard: bool = False,
        local_rows: Optional[int] = None,
    ) -> torch.Tensor:
        vp = self.vocab_parallel
        if vp is None or not vp.is_shard(logits):
            return logits
        if graph_replayed and keep_shard:
            return logits
        if vp.spans_replicas:
            return vp.gather(logits, local_rows=local_rows)
        return vp.gather(logits)

    def capture_hook(self, runner, out, forward_batch, num_tokens) -> None:
        if (
            runner.model_runner.is_draft_worker
            or not forward_batch.forward_mode.is_target_verify()
        ):
            return
        if (
            not isinstance(out, LogitsProcessorOutput)
            or out.next_token_logits is None
            or out.vocab_slice is not None
            or out.hidden_states is None
        ):
            return
        if out.vocab_slice is not None and not (
            self.vocab_parallel is not None
            and self.vocab_parallel.spans_replicas
            and out.next_token_logits_layout is not None
            and out.next_token_logits_layout.group == "lm_head_vp"
        ):
            return
        if not runner.ragged_verify_mode:
            self._static_epilogue(out, forward_batch)
            return
        self(
            compact_logits=out.next_token_logits,
            compact_hidden=out.hidden_states,
            input_ids=forward_batch.input_ids,
            seq_lens=forward_batch.seq_lens,
            req_pool_indices=forward_batch.req_pool_indices,
            bs=forward_batch.batch_size,
        )

    def begin_step(self, verify_lens, armed: bool) -> None:
        self._static_step_state = None
        if self._skips_disarmed_epilogue:
            SKIPPABLE.enabled[SKIPPABLE.DEFAULT] = armed
            SKIPPABLE.enabled[_SAMPLED_FOLD] = False
        if verify_lens is None:
            self.verify_lens_buf.zero_()
        else:
            bs = verify_lens.shape[0]
            self.verify_lens_buf[:bs].copy_(verify_lens)
            if bs < self.max_bs:
                self.verify_lens_buf[bs:].zero_()
        self.inject_gate_buf.fill_(1 if armed else 0)

    def begin_static_step(self, bs: int, armed: bool, sampled: bool = False) -> None:
        assert not (armed and sampled)
        if self._skips_disarmed_epilogue:
            SKIPPABLE.enabled[SKIPPABLE.DEFAULT] = armed
            SKIPPABLE.enabled[_SAMPLED_FOLD] = sampled
        if self._sampled_fold_gate is not None:
            want_gate = 1 if (sampled and bs > 0) else 0
            if self._sampled_fold_gate_val != want_gate:
                self._sampled_fold_gate.fill_(want_gate)
                self._sampled_fold_gate_val = want_gate
        state = (bs, armed, sampled)
        if self._static_step_state == state:
            return
        if bs > 0:
            self.verify_lens_buf[:bs].fill_(self.stride)
        if bs < self.max_bs:
            self.verify_lens_buf[bs:].zero_()
        self.inject_gate_buf.fill_(int(armed))
        self._static_step_state = state

    def begin_sim_bonus(self, bs: int, temperatures: Optional[torch.Tensor]) -> bool:
        """The step's bonus temperatures (None: greedy), before replay; the seed is
        TargetVerifyExecutor.begin_simulated_step's. Returns True if device work ran."""
        if temperatures is None:
            self._sim_temp_ref = None
            self._sim_temp_sig = None
            if self._sim_greedy_bs != bs:
                self.sim_temperatures_buf.zero_()
                self._sim_greedy_bs = bs
                return True
            return False
        self._sim_greedy_bs = None
        if not temperatures.is_inference():
            sig = (
                temperatures.data_ptr(),
                temperatures._version,
                bs,
                temperatures.shape,
                temperatures.stride(),
                temperatures.dtype,
            )
            if self._sim_temp_ref is not None and self._sim_temp_sig == sig:
                return False
            self._sim_temp_ref = temperatures
            self._sim_temp_sig = sig
        else:
            self._sim_temp_ref = None
            self._sim_temp_sig = None
        self.sim_temperatures_buf[:bs].copy_(temperatures.view(-1))
        return True

    def _run_static_branch(
        self,
        *,
        out,
        forward_batch,
        accept_fn: Callable,
        gate: torch.Tensor,
    ) -> bool:
        bs = forward_batch.batch_size
        candidates = forward_batch.input_ids.view(bs, self.stride)
        verify_lens = self.verify_lens_buf[:bs]
        self._relay_taken = False
        self._commit_tail_taken = False
        accept_lens = accept_fn(
            candidates=candidates,
            logits=out.next_token_logits,
            draft_tokens=candidates[:, 1:].contiguous(),
            seq_lens=forward_batch.seq_lens,
            req_pool_indices=forward_batch.req_pool_indices,
            verify_lens=verify_lens,
            gate=gate,
        )
        if self._commit_tail_taken:
            committed_engram = self.engram_history() is not None
        else:
            committed_engram = self._commit_engram_history(
                candidates,
                forward_batch.req_pool_indices,
                accept_lens,
                verify_lens,
                gate,
            )
        if self._post_fold and not self._relay_taken:
            self._scatter_future_relay(
                forward_batch.req_pool_indices,
                bs,
                verify_lens=verify_lens,
                gate=gate,
            )
        if not self.folds_static_commit:
            return committed_engram
        if self._commit_tail_taken:
            gated_commit_lens = self.gated_commit_lens_buf[:bs]
        else:
            gated_commit_lens = torch.empty_like(accept_lens)
            torch.minimum(accept_lens, verify_lens, out=gated_commit_lens)
            gated_commit_lens.mul_(gate)
        if self._draft_folds_static_commit:
            with draft_model_scope():
                self.commit_ctx.draft_model.store_verify_commit(
                    req_pool_indices=forward_batch.req_pool_indices,
                    verify_hidden=out.hidden_states,
                    commit_lens=self.accept_lens_buf[:bs],
                    stride=self.stride,
                    valid=gated_commit_lens > 0,
                )
        draft_kv_ring = getattr(self.commit_ctx.kv_injector, "draft_kv_ring", None)
        if draft_kv_ring is not None:
            cache_loc = draft_kv_ring.block_locs(
                forward_batch.req_pool_indices, forward_batch.positions, self.stride
            )
        else:
            cache_loc = forward_batch.out_cache_loc
        state_slot = None
        if getattr(self.commit_ctx.kv_injector, "swa_ring_size", None) is not None:
            state_slot = (
                forward_batch.req_pool_indices.view(-1, 1)
                .expand(bs, self.stride)
                .reshape(-1)
                .contiguous()
            )
        self.commit_ctx.kv_injector.inject_target_hidden(
            target_hidden=out.hidden_states,
            cache_loc=cache_loc,
            cache_loc_2d=cache_loc.view(bs, self.stride),
            positions=forward_batch.positions,
            commit_lens=gated_commit_lens,
            state_slot=state_slot,
        )
        return committed_engram

    def _static_epilogue(self, out, forward_batch) -> None:
        bs = forward_batch.batch_size
        capturing = (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        if capturing:
            self.static_io[(bs, out.hidden_states.data_ptr())] = (
                out.next_token_logits,
                out.hidden_states,
            )
        vp = self.vocab_parallel
        fold = self._sampled_fold_accept is not None
        if vp is not None and vp.spans_replicas and vp.is_shard(out.next_token_logits):
            if fold:
                with SKIPPABLE.region(_SAMPLED_FOLD) as skippable:
                    if skippable or not capturing:
                        committed_engram = self._run_static_branch(
                            out=out,
                            forward_batch=forward_batch,
                            accept_fn=self._sampled_fold_accept,
                            gate=self._sampled_fold_gate,
                        )
                if capturing and skippable:
                    self.sampled_fold_io.add((bs, out.hidden_states.data_ptr()))
                    self.sampled_fold_engram = committed_engram
                    if self.commit_ctx is not None:
                        vp_group = lm_head_vp_group()
                        if vp_group is None or vp_group.rank_in_group == 0:
                            logger.info(
                                "DSpark VP static sampled-accept fold captured: "
                                "bs=%d engram=%s fused_tail=%s",
                                bs,
                                committed_engram,
                                self._commit_tail_taken,
                            )
            return
        region = (
            SKIPPABLE.region()
            if self._skips_disarmed_epilogue
            else contextlib.nullcontext()
        )
        with region as skippable:
            fold = fold and (not capturing or skippable)
            committed_engram = self._run_static_branch(
                out=out,
                forward_batch=forward_batch,
                accept_fn=lambda *, candidates, logits, draft_tokens, seq_lens, req_pool_indices, verify_lens, gate: (
                    self._accept(
                        candidates=candidates,
                        logits=logits,
                        draft_tokens=draft_tokens,
                        seq_lens=seq_lens,
                    )
                ),
                gate=self.inject_gate_buf,
            )
        if committed_engram and (
            capturing or (_is_npu and torch.npu.is_current_stream_capturing())
        ):
            self.folds_engram_commit = True
        if fold:
            with SKIPPABLE.region(_SAMPLED_FOLD) as sampled_skippable:
                if sampled_skippable or not capturing:
                    sampled_engram = self._run_static_branch(
                        out=out,
                        forward_batch=forward_batch,
                        accept_fn=self._sampled_fold_accept,
                        gate=self._sampled_fold_gate,
                    )
            if capturing and sampled_skippable:
                self.sampled_fold_io.add((bs, out.hidden_states.data_ptr()))
                self.sampled_fold_engram = sampled_engram

    def engram_history(self) -> Optional[torch.Tensor]:
        """The engram history the static epilogue commits into, or None."""
        if self.commit_ctx is None or self.commit_ctx.resolve_engram_hasher is None:
            return None
        hasher = self.commit_ctx.resolve_engram_hasher()
        return None if hasher is None else hasher.history

    def take_engram_history(self) -> Optional[torch.Tensor]:
        """Claim the engram history and gated commit tail for a fused accept kernel."""
        self._commit_tail_taken = True
        return self.engram_history()

    def take_future_relay(
        self, req_pool_indices: torch.Tensor, bs: int
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Claim the FutureMap relay buffers for a fused accept kernel."""
        if not self._post_fold or self.commit_ctx is None:
            return None
        if self.future_relay is None:
            assert not (
                torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
            ), "the future relay is built at a warmup, before capture"
            self.future_relay = FutureRelayBuffers(
                req_pool_size=self.commit_ctx.resolve_req_to_token().shape[0],
                device=req_pool_indices.device,
            )
            offer_future_relay_buffers(self.future_relay)
        self._relay_taken = True
        return (
            req_pool_indices[:bs],
            self.future_relay.new_seq_lens,
            self.future_relay.output_tokens,
        )

    def _sim_bonus_args(self, logits, bs: int) -> dict:
        return dict(
            target_logits=logits,
            # One length for every request: a stride-0 view, no copy node in the graph.
            correct_len=self.simulated_num_correct_drafts.expand(bs),
            temperatures=self.sim_temperatures_buf[:bs],
            seed=self.sim_seed_buf,
            bs=bs,
            rows_per_request=self.stride,
        )

    def sim_bonus(self, logits, bs: int) -> torch.Tensor:
        """The simulated row's bonus from the buffers begin_sim_bonus staged; graph-safe."""
        return simulated_bonus_sample_graph(**self._sim_bonus_args(logits, bs))

    def _commit_engram_history(
        self, candidates, req_pool_indices, accept_lens, verify_lens, gate
    ) -> bool:
        """The post-verify engram history commit, gated per row: padded rows
        (verify_lens 0) and steps the graph does not commit (gate 0) are skipped."""
        history = self.engram_history()
        if history is None:
            return False
        engram_commit_history(
            history,
            candidates,
            req_pool_indices,
            accept_lens,
            live_rows=verify_lens,
            gate=gate,
        )
        return True

    def _scatter_future_relay(
        self,
        req_pool_indices: torch.Tensor,
        bs: int,
        *,
        verify_lens: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
    ) -> None:
        """Scatter new seq lens and bonus tokens into FutureMap slots.
        When ``_gate_relay`` is enabled (attention DP), padded and idle rows
        preserve their existing relay slots."""
        if self.commit_ctx is None:
            return
        if self.future_relay is None:
            assert not (
                (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
                or (_is_npu and torch.npu.is_current_stream_capturing())
            ), "the future relay is built at a warmup, before capture"
            self.future_relay = FutureRelayBuffers(
                req_pool_size=self.commit_ctx.resolve_req_to_token().shape[0],
                device=req_pool_indices.device,
            )
            offer_future_relay_buffers(self.future_relay)
        rows = req_pool_indices[:bs].to(torch.int64)
        if self._gate_relay and verify_lens is not None and gate is not None:
            live = (verify_lens[:bs] != 0) & (gate != 0)
            self.future_relay.new_seq_lens[rows] = torch.where(
                live,
                self.new_seq_lens_buf[:bs],
                self.future_relay.new_seq_lens[rows],
            )
            self.future_relay.output_tokens[rows] = torch.where(
                live,
                self.bonus_buf[:bs],
                self.future_relay.output_tokens[rows],
            )
            return
        self.future_relay.new_seq_lens[rows] = self.new_seq_lens_buf[:bs]
        self.future_relay.output_tokens[rows] = self.bonus_buf[:bs]

    def read_accept(self, bs: int) -> BlockAccept:
        return BlockAccept(
            num_correct_drafts=self.num_correct_drafts_buf[:bs],
            bonus_tokens=self.bonus_buf[:bs],
            cap_trim_lens=self.cap_trim_lens_buf[:bs],
            accept_lens=self.accept_lens_buf[:bs],
            new_seq_lens=self.new_seq_lens_buf[:bs],
            tokens=self.out_tokens_buf[:bs],
        )

    def read_block_accept_lens(self, bs: int) -> Optional[torch.Tensor]:
        """accept_lens + cap_trim_lens from the in-graph accept, or None."""
        if self.block_accept_lens_buf is None:
            return None
        return self.block_accept_lens_buf[:bs]

    @property
    def folds_commit(self) -> bool:
        if self.commit_ctx is None:
            return False
        pool = self.commit_ctx.resolve_pool()
        return hasattr(pool, "set_swa_key_buffer_radix_fused_norm_rope")

    @property
    def _draft_folds_static_commit(self) -> bool:
        if self._draft_folds_static_commit_cache is None:
            self._draft_folds_static_commit_cache = (
                self._resolve_draft_folds_static_commit()
            )
        return self._draft_folds_static_commit_cache

    def _resolve_draft_folds_static_commit(self) -> bool:
        return self.commit_ctx is not None and draft_folds_static_commit(
            draft_model=self.commit_ctx.draft_model,
            kv_injector=self.commit_ctx.kv_injector,
        )

    @property
    def folds_static_commit(self) -> bool:
        if self._folds_static_commit_cache is None:
            self._folds_static_commit_cache = (
                self.folds_commit
                or self._draft_folds_static_commit
                or (
                    self.commit_ctx is not None
                    and getattr(self.commit_ctx.kv_injector, "draft_kv_ring", None)
                    is not None
                )
            )
        return self._folds_static_commit_cache

    def _ensure_out(
        self, buf: Optional[torch.Tensor], compact: torch.Tensor
    ) -> torch.Tensor:
        if (
            buf is not None
            and buf.dtype == compact.dtype
            and buf.shape[1] == compact.shape[1]
        ):
            return buf
        assert not torch.get_device_module().is_current_stream_capturing(), (
            "DsparkVerifyEpilogue output buffers must be allocated during "
            "warmup, not inside graph capture (pool memory is unreadable "
            "post-replay)."
        )
        return torch.empty(
            (self.max_bs * self.stride, compact.shape[1]),
            dtype=compact.dtype,
            device=compact.device,
        )

    def __call__(
        self,
        *,
        compact_logits: torch.Tensor,
        compact_hidden: torch.Tensor,
        input_ids: torch.Tensor,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        bs: int,
    ) -> None:
        self.strided_logits = self._ensure_out(self.strided_logits, compact_logits)
        self.strided_hidden = self._ensure_out(self.strided_hidden, compact_hidden)
        verify_lens = self.verify_lens_buf[:bs]
        self._scatter(compact_logits, compact_hidden, verify_lens, bs)
        candidates = torch.zeros(
            (bs * self.stride, 1), dtype=input_ids.dtype, device=input_ids.device
        )
        scatter_compact_to_strided_into(
            compact=input_ids.view(-1, 1),
            verify_lens=verify_lens,
            out=candidates,
            stride=self.stride,
            fill_value=0,
        )
        accept_lens = self._accept(
            candidates=candidates.view(bs, self.stride),
            logits=self.strided_logits[: bs * self.stride],
            draft_tokens=self.draft_tokens_buf[: bs * self.gamma].view(bs, self.gamma),
            seq_lens=seq_lens,
            cutoff_verify_lens=verify_lens,
        )
        if self.folds_commit:
            self._commit_inject(
                accept_lens, verify_lens, seq_lens, req_pool_indices, bs
            )

    def _scatter(self, compact_logits, compact_hidden, verify_lens, bs: int) -> None:
        scatter_compact_to_strided_into(
            compact=compact_logits,
            verify_lens=verify_lens,
            out=self.strided_logits[: bs * self.stride],
            stride=self.stride,
            fill_value=_PADDING_LOGIT,
            point_mass_fill=True,
        )
        scatter_compact_to_strided_into(
            compact=compact_hidden,
            verify_lens=verify_lens,
            out=self.strided_hidden[: bs * self.stride],
            stride=self.stride,
            fill_value=0.0,
        )

    def _accept(
        self, *, candidates, logits, draft_tokens, seq_lens, cutoff_verify_lens=None
    ) -> torch.Tensor:
        bs = candidates.shape[0]
        correct_len, bonus, cap_trim_lens = AcceptGreedy.execute(
            candidates=candidates,
            target_logits=logits,
            verify_num_draft_tokens=self.stride,
            cutoff_verify_lens=cutoff_verify_lens,
        )
        if self.simulate_fold:
            # Before the TP broadcast in build_block_accept: every rank commits rank 0's draw.
            bonus = self.sim_bonus(logits, bs).to(bonus.dtype).view_as(bonus)
        accept = build_block_accept(
            correct_len=correct_len,
            bonus=bonus,
            cap_trim_lens=cap_trim_lens,
            prefix_lens=seq_lens[:bs],
            draft_tokens=draft_tokens,
            gamma=self.gamma,
            verify_num_draft_tokens=self.stride,
            tp_sync=self._tp_sync,
            sync_site=SpecTpSyncSite.DSPARK_ACCEPT_GRAPH,
            simulated_num_correct_drafts=self.simulated_num_correct_drafts,
            target_logits=None if self.simulate_fold else logits,
            out=self.read_accept(bs),
            block_accept_lens_out=self.read_block_accept_lens(bs),
        )
        return accept.accept_lens

    def _commit_inject(
        self, accept_lens, verify_lens, seq_lens, req_pool_indices, bs: int
    ) -> None:
        ctx = self.commit_ctx
        pool = ctx.resolve_pool()
        gated_commit_lens = (
            torch.minimum(accept_lens, verify_lens.to(torch.int32))
            * self.inject_gate_buf
        )
        if pool.swa_req_ring_size is not None:
            inject_layout = build_ring_commit_inject_layout(
                req_pool_indices=req_pool_indices,
                prefix_lens=seq_lens[:bs],
                block_pos_offsets=ctx.block_pos_offsets[: self.stride],
                commit_lens=gated_commit_lens,
                stride=self.stride,
                ring_stride=pool.swa_req_ring_size,
            )
        else:
            inject_layout = BuildCommitInjectLayout.execute(
                req_pool_indices=req_pool_indices,
                req_to_token=ctx.resolve_req_to_token(),
                prefix_lens=seq_lens[:bs],
                block_pos_offsets=ctx.block_pos_offsets[: self.stride],
                full_to_swa_mapping=pool.full_to_swa_index_mapping,
                commit_lens=gated_commit_lens,
                stride=self.stride,
            )
        with torch.inference_mode():
            with draft_model_scope():
                ctx.draft_model.write_target_hidden_kv(
                    main_hidden=self.strided_hidden[: bs * self.stride],
                    swa_loc=inject_layout.swa_loc,
                    positions=inject_layout.positions,
                    pool=pool,
                )


def build_block_accept(
    *,
    correct_len: torch.Tensor,
    bonus: torch.Tensor,
    cap_trim_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    draft_tokens: torch.Tensor,
    gamma: int,
    verify_num_draft_tokens: int,
    tp_sync: SpecTpSync,
    sync_site: SpecTpSyncSite,
    simulated_num_correct_drafts: Optional[torch.Tensor] = None,
    target_logits: Optional[torch.Tensor] = None,
    simulate_bonus_sampling_info=None,
    simulated_bonus_seed: Optional[int] = None,
    out: Optional[BlockAccept] = None,
    block_accept_lens_out: Optional[torch.Tensor] = None,
    candidates: Optional[torch.Tensor] = None,
    draft_block: Optional[DraftBlockResult] = None,
) -> BlockAccept:
    """``out``: static buffers (the in-graph accept's) to copy the results into;
    ``block_accept_lens_out`` (with ``out``) gets accept_lens + cap_trim_lens.
    ``simulated_bonus_seed`` (with ``simulate_bonus_sampling_info``) seeds the bonus."""
    bs = correct_len.shape[0]
    if simulated_num_correct_drafts is not None:
        # The accept runs as served; only its length is replaced.
        correct_len = simulated_num_correct_drafts.repeat(bs).to(correct_len.dtype)
        if simulate_bonus_sampling_info is not None:
            assert target_logits is not None and simulated_bonus_seed is not None
            bonus = sample_simulated_bonus(
                target_logits=target_logits,
                correct_len=correct_len,
                greedy_bonus=bonus,
                sampling_info=simulate_bonus_sampling_info,
                bs=bs,
                verify_num_draft_tokens=verify_num_draft_tokens,
                seed=simulated_bonus_seed,
                candidates=candidates,
                draft_block=draft_block,
            )
        elif target_logits is not None:
            # The accept's bonus is the real-length row's; take the simulated row's argmax.
            bonus = (
                target_logits.index_select(
                    0, _simulated_rows(correct_len, verify_num_draft_tokens)
                )
                .argmax(dim=-1)
                .to(bonus.dtype)
                .view_as(bonus)
            )
    tp_sync.sync(sync_site, correct_len)
    tp_sync.sync(sync_site, bonus)
    tp_sync.sync(sync_site, cap_trim_lens)

    finalized = FinalizeAcceptLens.execute(
        correct_len=correct_len,
        cap_trim_lens=cap_trim_lens,
        prefix_lens=prefix_lens,
    )
    out_tokens = BuildOutTokens.execute(
        draft_tokens=draft_tokens,
        correct_len=correct_len,
        bonus=bonus,
        verify_num_draft_tokens=verify_num_draft_tokens,
        gamma=gamma,
    )
    accept = BlockAccept(
        num_correct_drafts=correct_len,
        bonus_tokens=bonus,
        cap_trim_lens=finalized.cap_trim_lens,
        accept_lens=finalized.commit_lens,
        new_seq_lens=finalized.new_seq_lens,
        tokens=out_tokens,
    )
    if out is not None:
        out.num_correct_drafts.copy_(accept.num_correct_drafts)
        out.bonus_tokens.copy_(accept.bonus_tokens)
        out.cap_trim_lens.copy_(accept.cap_trim_lens)
        out.accept_lens.copy_(accept.accept_lens)
        out.new_seq_lens.copy_(accept.new_seq_lens)
        out.tokens.copy_(accept.tokens)
        if block_accept_lens_out is not None:
            torch.add(
                accept.accept_lens, accept.cap_trim_lens, out=block_accept_lens_out
            )
        return out
    return accept


def sample_simulated_bonus(
    *,
    target_logits: torch.Tensor,
    correct_len: torch.Tensor,
    greedy_bonus: torch.Tensor,
    sampling_info,
    bs: int,
    verify_num_draft_tokens: int,
    seed: int,
    candidates: Optional[torch.Tensor] = None,
    draft_block: Optional[DraftBlockResult] = None,
) -> torch.Tensor:
    """The bonus token at the (simulated) correct_len row, drawn from the target
    distribution the sampling accept uses: temperature, then top-k / top-p / min-p.
    Unfiltered with sampled draft logits, the stop row after c forced drafts draws
    from max(p - c/(c+1) q, 0) instead (blockwise_rejection.py)."""
    if sampling_info.facts.truncates:
        print_warning_once(
            "Simulated acceptance: a greedy / top-k / top-p / min-p request in the batch "
            "makes the whole batch draw the simulated bonus from the target distribution"
        )
        probs = build_speculative_verify_target_probs(
            next_token_logits=target_logits.index_select(
                0, _simulated_rows(correct_len, verify_num_draft_tokens)
            ),
            sampling_info=sampling_info,
            draft_token_num=1,
            bs=bs,
        ).view(bs, -1)
        bonus = torch.multinomial(probs, num_samples=1)
    elif (
        candidates is not None
        and draft_block is not None
        and not draft_block.greedy_draft
        and draft_block.corrected_logits is not None
        and draft_block.vocab_shard is None
    ):
        print_info_once("Simulated acceptance: residual stop token on")
        _, bonus, _ = BlockwiseRejection.execute(
            candidates=candidates,
            target_logits=target_logits,
            draft_logits=draft_block.corrected_logits,
            target_temperatures=sampling_info.temperatures,
            draft_temperatures=draft_block.temperatures,
            noise=make_rejection_noise(seed, target_logits.device),
            forced_len=correct_len,
        )
    else:
        print_warning_once(
            "Simulated acceptance: no draft step logits here; "
            "the simulated bonus stays a plain target draw"
        )
        bonus = simulated_bonus_sample_graph(
            target_logits=target_logits,
            correct_len=correct_len.contiguous(),
            temperatures=sampling_info.temperatures.reshape(-1).contiguous(),
            seed=torch.full((1,), seed, dtype=torch.int32, device=target_logits.device),
            bs=bs,
            rows_per_request=verify_num_draft_tokens,
        )
    return bonus.to(greedy_bonus.dtype).view_as(greedy_bonus)


def _simulated_rows(correct_len: torch.Tensor, rows_per_request: int) -> torch.Tensor:
    bs = correct_len.shape[0]
    return (
        torch.arange(bs, device=correct_len.device) * rows_per_request
        + correct_len.long()
    )


def _accepts_on_shards(
    draft_block: DraftBlockResult, facts: SamplingFacts, block_verification: bool
) -> bool:
    # The sharded accept is a Triton chain rule on temperature-only target
    # probabilities; block verification and truncated sampling need the whole vocab.
    return (
        draft_block.vocab_shard is not None
        and not draft_block.greedy_draft
        and not facts.seeded
        and not block_verification
        and not facts.truncates
    )


def _whole_vocab_logits(draft_block: DraftBlockResult, vocab_size: int) -> torch.Tensor:
    logits = draft_block.corrected_logits
    shard = draft_block.vocab_shard
    if shard is None:
        return logits
    # Kept on the shards, but this batch needs the whole vocab.
    bs, gamma_rows, width = logits.shape
    whole = shard.gather(logits.reshape(bs * gamma_rows, width))[:, :vocab_size]
    return whole.contiguous().view(bs, gamma_rows, vocab_size)


_blockwise_rejection_noted = False


def _note_blockwise_rejection() -> None:
    global _blockwise_rejection_noted
    if not _blockwise_rejection_noted:
        _blockwise_rejection_noted = True
        logger.info("DSpark: sampled verify accepts use block-wise rejection")


def _blockwise_rejection_applies(
    *,
    facts: SamplingFacts,
    rejection_noise: Optional[RejectionNoise],
    block_verification: bool,
) -> bool:
    return (
        rejection_noise is not None and not block_verification and not facts.truncates
    )


def _draft_probs(draft_block: DraftBlockResult, vocab: int, device) -> torch.Tensor:
    if draft_block.greedy_draft:
        # An argmax draft is one-hot: rejection accepts at the target probability.
        draft_tokens = draft_block.draft_tokens
        draft_probs = torch.zeros(
            (*draft_tokens.shape, vocab), dtype=torch.float32, device=device
        )
        draft_probs.scatter_(-1, draft_tokens.unsqueeze(-1), 1.0)
        return draft_probs
    corrected_logits = _whole_vocab_logits(draft_block, vocab)
    bs, gamma_rows, vocab = corrected_logits.shape
    draft_probs = SoftmaxTemp.execute(
        logits=corrected_logits.reshape(bs * gamma_rows, vocab),
        temperatures=draft_block.temperatures,
        rows_per_request=gamma_rows,
    ).view(bs, gamma_rows, vocab)
    expect(_VERIFY_DRAFT_PROBS, draft_probs)
    return draft_probs


def _seeded_target_predictions(
    target_logits: torch.Tensor,
    sampling_info,
    prefix_lens: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """Draw from the ordinary target at each absolute decode position."""
    from sglang.srt.layers.sampler import (
        multinomial_with_seed,
        sampling_from_probs_torch,
        top_k_top_p_min_p_filter_sorted_probs_torch,
        top_k_top_p_min_p_sampling_from_probs_torch,
    )

    vocab = target_logits.shape[-1]
    target_logits = target_logits.view(-1, vocab)
    # Bound scratch at 4M entries per group (32 MiB per fp64 buffer).
    group = max(1, (4 * 1024 * 1024) // vocab)
    slots = torch.arange(width, dtype=prefix_lens.dtype, device=prefix_lens.device)
    positions = (prefix_lens[:, None] + slots).flatten()
    seeds = sampling_info.sampling_seeds.repeat_interleave(width)
    temperatures = sampling_info.temperatures.repeat_interleave(width, dim=0)
    facts = sampling_info.facts
    if facts.truncates:
        top_ks = sampling_info.top_ks.repeat_interleave(width)
        top_ps = sampling_info.top_ps.repeat_interleave(width)
        min_ps = sampling_info.min_ps.repeat_interleave(width)

    draws = []
    for start in range(0, positions.numel(), group):
        span = slice(start, start + group)
        probs = torch.softmax(target_logits[span] / temperatures[span], dim=-1)
        if not facts.truncates:
            tokens = sampling_from_probs_torch(probs, seeds[span], positions[span])
        elif facts.max_top_k is None:
            tokens = top_k_top_p_min_p_sampling_from_probs_torch(
                probs,
                top_ks[span],
                top_ps[span],
                min_ps[span],
                facts.need_min_p,
                seeds[span],
                positions[span],
            )
        else:
            # Preserve full-vocabulary tie order and cumulative ranks. Only
            # the seeded noise after masking can ignore the zero-weight tail.
            weights, indices = probs.sort(dim=-1, descending=True)
            top_k_top_p_min_p_filter_sorted_probs_torch(
                weights, top_ks[span], top_ps[span], min_ps[span], facts.need_min_p
            )
            # A tiny first draw can leave the shared compiled sampler with
            # a small reduction tile for later full-vocabulary draws.
            support = weights[:, : max(facts.max_top_k, 4096)].to(torch.float64)
            selected = multinomial_with_seed(
                support.log_(), seeds[span], positions[span]
            )
            tokens = indices.gather(1, selected).view(-1).to(torch.int32)
        draws.append(tokens)
    return torch.cat(draws).view(-1, width)


def accept_draft_tokens(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_block: DraftBlockResult,
    sampling_info,
    draft_input: DFlashDraftInputV2,
    gamma: int,
    verify_num_draft_tokens: int,
    prefix_lens: Optional[torch.Tensor] = None,
    cutoff_layout: Optional[RaggedVerifyLayout] = None,
    block_verification: bool = False,
    rejection_noise: Optional[RejectionNoise] = None,
    target_sharded: bool = False,
    vp_stacked_target: bool = False,
    simulated_num_correct_drafts: Optional[torch.Tensor] = None,
    split_group=None,
    target_shard_align: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """target_shard_align: None, target_logits hold the whole vocab; else they are this rank's vocab shard
    (column 0 = draft_block.vocab_shard.start), which only the sharded sampling accept reads, with this row
    alignment hint (dspark_sharded_accept._target_row)."""
    if target_shard_align is not None:
        assert not sampling_info.facts.any_greedy and _accepts_on_shards(
            draft_block, sampling_info.facts, block_verification
        ), "a vocab-shard verify needs the sharded sampling accept"
    greedy_mask = draft_block.greedy_mask
    cutoff_verify_lens = None if cutoff_layout is None else cutoff_layout.verify_lens
    if sampling_info.facts.all_greedy:
        return AcceptGreedy.execute(
            candidates=candidates,
            target_logits=target_logits,
            verify_num_draft_tokens=verify_num_draft_tokens,
            cutoff_verify_lens=cutoff_verify_lens,
        )
    if _is_cuda and sampling_info.facts.seeded:
        # Seeding acceptance coins alone still ties output to the random draft.
        # Keep the matching prefix and emit the first differing target draw.
        assert prefix_lens is not None
        sampled = AcceptGreedy.execute(
            candidates=candidates,
            target_logits=target_logits,
            verify_num_draft_tokens=verify_num_draft_tokens,
            cutoff_verify_lens=cutoff_verify_lens,
            target_predict=_seeded_target_predictions(
                target_logits, sampling_info, prefix_lens, verify_num_draft_tokens
            ),
        )
    elif _accepts_on_shards(draft_block, sampling_info.facts, block_verification):
        # Block-wise rejection scans the whole draft vocab. This kernel is the
        # same chain rule and reads the draft logits on the local shard.
        shard = draft_block.vocab_shard
        vp_group = (
            lm_head_vp_group() if (target_sharded and vp_stacked_target) else None
        )
        if vp_group is not None:
            sampled = accept_vp_shards(
                vp_group,
                shard,
                draft_block.noise,
                target_logits=target_logits,
                draft_logits=draft_block.corrected_logits,
                slots=candidates.shape[1],
                candidates=candidates,
                temperatures=draft_block.temperatures,
                cutoff_verify_lens=cutoff_verify_lens,
                simulated_num_correct_drafts=simulated_num_correct_drafts,
            )
        else:
            sampled = accept_sampling_sharded(
                candidates=candidates,
                target_logits=target_logits,
                draft_logits=draft_block.corrected_logits,
                temperatures=draft_block.temperatures,
                vocab_start=shard.start,
                width=shard.width,
                gather_stacked=shard.gather.gather_stacked,
                key=draft_block.noise.key,
                offset=draft_block.noise.offset,
                verify_lens=cutoff_verify_lens,
                target_sharded=target_sharded,
                target_col_offset=None if target_shard_align is None else 0,
                target_row_align=1
                if target_shard_align is None
                else target_shard_align,
                simulated_num_correct_drafts=simulated_num_correct_drafts,
            )
    elif _blockwise_rejection_applies(
        facts=sampling_info.facts,
        rejection_noise=rejection_noise,
        block_verification=block_verification,
    ):
        _note_blockwise_rejection()
        sampled = BlockwiseRejection.execute(
            candidates=candidates,
            target_logits=target_logits,
            draft_logits=(
                None
                if draft_block.greedy_draft
                else _whole_vocab_logits(draft_block, target_logits.shape[-1])
            ),
            target_temperatures=sampling_info.temperatures,
            draft_temperatures=draft_block.temperatures,
            noise=rejection_noise,
            cutoff_verify_lens=cutoff_verify_lens,
        )
    else:
        sampled = AcceptSampling.execute(
            candidates=candidates,
            target_logits=target_logits,
            draft_probs=_draft_probs(
                draft_block, target_logits.shape[-1], target_logits.device
            ),
            sampling_info=sampling_info,
            draft_input=draft_input,
            gamma=gamma,
            verify_num_draft_tokens=verify_num_draft_tokens,
            cutoff_verify_lens=cutoff_verify_lens,
            block_verification=block_verification,
            split_group=split_group,
        )
    if not sampling_info.facts.any_greedy:
        return sampled
    greedy_len, greedy_bonus, greedy_trim = AcceptGreedy.execute(
        candidates=candidates,
        target_logits=target_logits,
        verify_num_draft_tokens=verify_num_draft_tokens,
        cutoff_verify_lens=cutoff_verify_lens,
    )
    sampling_len, sampling_bonus, sampling_trim = sampled
    selected = SelectMixedAccept.execute(
        greedy_mask=greedy_mask,
        greedy_len=greedy_len,
        greedy_bonus=greedy_bonus,
        greedy_trim=greedy_trim,
        sampling_len=sampling_len,
        sampling_bonus=sampling_bonus,
        sampling_trim=sampling_trim,
    )
    return selected.correct_len, selected.bonus, selected.cap_trim_lens


def _shard_row_align(*, start: int, width: int, vocab: int) -> Optional[int]:
    """The sharded accept's row alignment hint for a vocab shard at column ``start`` (row stride ``width``) that
    gives its target loads the alignment the gathered logits (row stride ``vocab``, column ``start``) get from
    Triton's integer specialization (multiples of 16): the same vectorization, so the same reduction order and
    bitwise the same accept. None when no hint matches."""
    gathered_aligned = start % 16 == 0 and vocab % 16 == 0
    if width % 16 == 0:
        # The shard's stride specializes as aligned with no hint.
        return 1 if gathered_aligned else None
    if not gathered_aligned:
        return 1
    # 16-byte alignment is all the gathered rows get (128-bit vectors of fp32).
    return 8 if width % 8 == 0 else 4 if width % 4 == 0 else None
