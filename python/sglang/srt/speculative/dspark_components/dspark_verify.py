from __future__ import annotations

import logging
import os
from types import SimpleNamespace
from typing import Callable, Optional

import msgspec
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.embeddings.engram_hash import engram_commit_history
from sglang.kernels.ops.speculative.dspark.blockwise_rejection import (
    MAX_SPARSE_TOPK,
    BlockwiseRejection,
    RejectionNoise,
    SparseTopKRejection,
)
from sglang.kernels.ops.speculative.dspark.dispatch import inputs_on_cuda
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
from sglang.kernels.ops.speculative.dspark.sharded_accept_hip import (
    accept_sampling_sharded,
)
from sglang.kernels.ops.speculative.dspark.simulated_bonus import (
    simulated_bonus_sample_graph,
)
from sglang.srt.configs.model_execution import draft_model_scope
from sglang.srt.environ import envs
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.managers.overlap_utils import (
    FutureRelayBuffers,
    offer_future_relay_buffers,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import get_disagg
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.sampling_params import _SAMPLING_EPS, TOP_K_ALL
from sglang.srt.sampling.verify_accept import BlockAccept
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_utils import build_speculative_verify_target_probs
from sglang.srt.speculative.dspark_components.dspark_deferred_draft_kv import (
    DeferredDraftKVStore,
)
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    TargetHiddenKvInjector,
)
from sglang.srt.speculative.dspark_components.dspark_planner import VerifyWindow
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.speculative.spec_utils import (
    SIMULATE_ACC_METHOD,
    record_stream_each,
    record_stream_for_v2_verify,
    sample_simulated_acc_len,
    simulated_acc_len_generator,
)
from sglang.srt.utils import is_npu
from sglang.srt.utils.device import async_h2d, is_pin_memory_available
from sglang.srt.utils.invariants import Bucket, Invariant, NotNaN, expect

logger = logging.getLogger(__name__)

_is_npu = is_npu()

_FAST_MIXED_VERIFY_ENV = "SGLANG_OPT_DSV41_FAST_MIXED_VERIFY"
_fast_mixed_verify_cache: Optional[tuple[str, bool]] = None
_VERIFY_ROW_OFFSETS: dict[tuple[str, Optional[int], int], torch.Tensor] = {}


def _fast_mixed_verify_on() -> bool:
    global _fast_mixed_verify_cache
    raw = os.environ.get(_FAST_MIXED_VERIFY_ENV, "0")
    if _fast_mixed_verify_cache is not None and _fast_mixed_verify_cache[0] == raw:
        return _fast_mixed_verify_cache[1]
    enabled = raw.strip().lower() in ("1", "true", "yes", "on")
    _fast_mixed_verify_cache = (raw, enabled)
    return enabled


def _reset_fast_mixed_verify_cache() -> None:
    global _fast_mixed_verify_cache
    _fast_mixed_verify_cache = None


def no_sync_verify_lens_enabled() -> bool:
    """Whether `SGLANG_OPT_DSV41_NO_SYNC_VERIFY_LENS` avoids `.cpu().tolist()` syncs."""
    raw = os.environ.get("SGLANG_OPT_DSV41_NO_SYNC_VERIFY_LENS")
    if raw is None or raw.strip() == "":
        return dsv41_sm90_on("decode")
    return raw.strip().lower() not in ("0", "false", "no", "off")


def pinned_verify_host_out_enabled() -> bool:
    """Whether `SGLANG_OPT_DSV41_PINNED_VERIFY_HOST_OUT` coalesces verify results into
    a persistent GPU pack buffer + 4-slot pinned host ring buffer."""
    raw = os.environ.get("SGLANG_OPT_DSV41_PINNED_VERIFY_HOST_OUT")
    if raw is None or raw.strip() == "":
        return dsv41_sm90_on("decode")
    return raw.strip().lower() not in ("0", "false", "no", "off")


_NUM_HOST_OUT_SLOTS = 4


@triton.jit
def _pack_verify_host_out_kernel(
    out_tokens_ptr,
    out_tokens_stride,
    commit_lens_ptr,
    cap_trim_lens_ptr,
    verify_lens_ptr,
    gate_ptr,
    packed_toks_ptr,
    packed_lens_i32_ptr,
    bs,
    STRIDE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_CAP_TRIM: tl.constexpr,
    HAS_VERIFY_LENS: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    if HAS_GATE:
        if tl.load(gate_ptr) == 0:
            return
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_T)
    in_t = offs < STRIDE
    tok = tl.load(
        out_tokens_ptr + row * out_tokens_stride + offs, mask=in_t, other=0
    ).to(tl.int64)
    tl.store(packed_toks_ptr + row * STRIDE + offs, tok, mask=in_t)
    commit = tl.load(commit_lens_ptr + row).to(tl.int32)
    cap_trim = tl.load(cap_trim_lens_ptr + row).to(tl.int32) if HAS_CAP_TRIM else 0
    vlen = (
        tl.load(verify_lens_ptr + row).to(tl.int32) if HAS_VERIFY_LENS else STRIDE
    )
    tl.store(packed_lens_i32_ptr + row, commit)
    tl.store(packed_lens_i32_ptr + bs + row, commit + cap_trim)
    tl.store(packed_lens_i32_ptr + 2 * bs + row, vlen)


def pack_verify_host_out(
    *,
    out_tokens: torch.Tensor,
    commit_lens: torch.Tensor,
    cap_trim_lens: Optional[torch.Tensor],
    verify_lens: Optional[torch.Tensor],
    packed_out_gpu: torch.Tensor,
    bs: int,
    stride: int,
    gate: Optional[torch.Tensor] = None,
) -> None:
    """Pack ``out_tokens[:bs, :stride]`` (int64) followed by contiguous int32
    ``commit_lens[:bs]``, ``block_accept_lens[:bs]``, and ``verify_lens[:bs]``.
    A zero gate leaves the entire packed buffer untouched."""
    bs = int(bs)
    stride = int(stride)
    if bs <= 0:
        return
    packed_lens_i32 = packed_out_gpu[bs * stride :].view(torch.int32)
    if inputs_on_cuda(out_tokens):
        dummy = commit_lens
        _pack_verify_host_out_kernel[(bs,)](
            out_tokens,
            out_tokens.stride(0),
            commit_lens,
            cap_trim_lens if cap_trim_lens is not None else dummy,
            verify_lens if verify_lens is not None else dummy,
            gate if gate is not None else dummy,
            packed_out_gpu,
            packed_lens_i32,
            bs,
            STRIDE=stride,
            BLOCK_T=triton.next_power_of_2(stride),
            HAS_CAP_TRIM=cap_trim_lens is not None,
            HAS_VERIFY_LENS=verify_lens is not None,
            HAS_GATE=gate is not None,
            num_warps=1,
        )
        return
    armed = gate.bool() if gate is not None else None

    def store(dst, src):
        if armed is None:
            dst.copy_(src)
        else:
            torch.where(armed, src, dst, out=dst)

    store(packed_out_gpu[: bs * stride], out_tokens[:bs, :stride].reshape(-1))
    commit_i32 = commit_lens[:bs].to(torch.int32)
    store(packed_lens_i32[:bs], commit_i32)
    block_i32 = (
        commit_i32
        if cap_trim_lens is None
        else commit_i32 + cap_trim_lens[:bs].to(torch.int32)
    )
    store(packed_lens_i32[bs : 2 * bs], block_i32)
    if verify_lens is not None:
        store(packed_lens_i32[2 * bs : 3 * bs], verify_lens[:bs].to(torch.int32))
    else:
        store(packed_lens_i32[2 * bs : 3 * bs], torch.full_like(commit_i32, stride))


def _get_verify_row_offsets(width: int, device: torch.device) -> torch.Tensor:
    key = (device.type, device.index, int(width))
    cached = _VERIFY_ROW_OFFSETS.get(key)
    if cached is None:
        cached = torch.arange(width, dtype=torch.int64, device=device)
        _VERIFY_ROW_OFFSETS[key] = cached
    return cached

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
    verify_forward_batch: object = None
    # True only when an armed static verify step replayed a graph variant that
    # recorded DsparkVerifyEpilogue.capture_hook (defaults True for bare test
    # structs built without an epilogue).
    replayed_static_epilogue: bool = True
    replayed_graph_key: object = None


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


class TargetVerifyExecutor:
    _rejection_noise = None
    # Bound only when DSpark core execution records are enabled.
    execution_observer = None
    # Set when the target defers its verify gather (defer_plain_verify_gather).
    _target_logits_processor: Optional[LogitsProcessor] = None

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
        target_logits_processor: Optional[LogitsProcessor] = None,
    ) -> None:
        self.target_worker = target_worker
        self._target_logits_processor = target_logits_processor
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
        self._simulated_num_correct_drafts = simulated_num_correct_drafts
        # SGLANG_SIMULATE_ACC_LEN: every TP rank draws the same correct length and
        # bonus seed from the server seed, whatever else reads the process RNG.
        self._simulated_acc_len_rng = (
            simulated_acc_len_generator(target_worker.random_seed)
            if simulated_num_correct_drafts is not None
            else None
        )
        self._simulated_bonus_seed: Optional[int] = None
        self._step_reqs = None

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
        reqs=None,
    ) -> BlockAccept:
        """Produce the per-request accept outcome after target verify.

        Folded path: the accept/finalize/out-token kernels already ran inside
        the target-verify cuda graph (DsparkVerifyEpilogue); read its buffers.
        Eager path: run them here. Both apply the SGLANG_SIMULATE_ACC_LEN
        override drawn by begin_simulated_step.
        """
        step_reqs = self._step_reqs
        self._step_reqs = None
        if folded_accept:
            if self.execution_observer is not None:
                self.execution_observer.note_folded_accept()
            return self.verify_epilogue.read_accept(bs)
        if reqs is None:
            reqs = step_reqs

        correct_len, bonus, cap_trim_lens = accept_draft_tokens(
            candidates=verify_ids_2d,
            target_logits=target_logits,
            draft_block=draft_block,
            sampling_info=sampling_info,
            draft_input=draft_input,
            gamma=self.gamma,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            cutoff_layout=layout,
            block_verification=self._block_verification,
            rejection_noise=self._rejection_noise,
            reqs=reqs,
        )
        greedy_bonus = (
            simulate_bonus_sampling_info is None and sampling_info.facts.all_greedy
        )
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
            simulated_num_correct_drafts=self._simulated_num_correct_drafts,
            target_logits=target_logits,
            simulate_bonus_sampling_info=simulate_bonus_sampling_info,
            simulated_bonus_seed=self._simulated_bonus_seed,
        )

    def begin_simulated_step(self) -> None:
        """Draw this step's SGLANG_SIMULATE_ACC_LEN correct length and bonus seed,
        before the target verify, so the folded accept in the graph applies them too."""
        if self._simulated_num_correct_drafts is None:
            return
        rng = self._simulated_acc_len_rng
        simulated_acc_len = sample_simulated_acc_len(
            self._simulate_acc_len, SIMULATE_ACC_METHOD, self.gamma + 1, generator=rng
        )
        self._simulated_num_correct_drafts.fill_(simulated_acc_len - 1)
        self._simulated_bonus_seed = int(torch.randint(0, 2**31, (1,), generator=rng))
        if self.verify_epilogue is not None:
            self.verify_epilogue.sim_seed_buf.fill_(self._simulated_bonus_seed)

    def run_idle_participation(
        self,
        *,
        batch: ScheduleBatch,
        idle_layout: Optional[RaggedVerifyLayout],
    ) -> None:
        """Run a dummy target-verify forward so an idle DP rank joins the
        token-keyed collective ops of the busy ranks' verify step."""
        self._step_reqs = None
        if (
            idle_layout is not None
            and not batch.can_run_decode_cuda_graph
            and self._target_is_dsv41
            and get_disagg().disaggregation_mode == "decode"
        ):
            # Eager SUM_LEN padding allocates zero rows on this rank.
            idle_layout = None
        device = self.model_runner.device
        if self.verify_epilogue is not None:
            if idle_layout is None:
                self.verify_epilogue.begin_static_step(0, armed=False)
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
        forward_stream = torch.get_device_module(device).current_stream()
        record_stream_for_v2_verify(batch, verify_input, forward_stream)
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
        record_stream_each((batch.input_ids, batch.out_cache_loc), forward_stream)
        self._execute_target_verify(batch, verify_forward_batch, idle=True)

    def run_non_compact(
        self,
        *,
        batch: ScheduleBatch,
        draft_input: DFlashDraftInputV2,
        verify_ids_2d: torch.Tensor,
        verify_window: VerifyWindow,
        keep_vocab_shard: bool = False,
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
        forward_stream = torch.get_device_module(
            self.model_runner.device
        ).current_stream()
        record_stream_for_v2_verify(batch, verify_input, forward_stream)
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

        result = self._forward_prepared_verify(
            batch=batch,
            verify_input=verify_input,
            seq_lens_cpu_backup=seq_lens_cpu_backup,
            seq_lens_sum_backup=seq_lens_sum_backup,
        )
        self._drop_or_gather_vocab_shard(result, keep=keep_vocab_shard)
        return result

    def _drop_or_gather_vocab_shard(
        self, result: TargetVerifyResult, *, keep: bool
    ) -> bool:
        """Gathers deferred vocab-shard logits into the full ones; returns True,
        dropping them instead, when a replay's folded accept was their only reader."""
        processor = self._target_logits_processor
        logits_output = result.logits_output
        if processor is None or not processor.is_deferred_shard(
            logits_output.next_token_logits
        ):
            return False
        if keep and result.can_run_cuda_graph and result.replayed_static_epilogue:
            logits_output.next_token_logits = None
            return True
        shard = logits_output.next_token_logits
        if result.replayed_graph_key is not None and self.verify_epilogue is not None:
            io = self.verify_epilogue.static_io_by_key.get(result.replayed_graph_key)
            rows = shard.shape[0]
            if (
                io is not None
                and io.logits.shape[0] >= rows
                and io.logits.shape[1] == processor.vocab_size
            ):
                # The sampling graph reads the target runner's full-width buffer.
                # Gather only the live rows of a padded target replay.
                logits_output.next_token_logits = processor.finish_deferred_gather(
                    shard, out=io.logits[:rows]
                )
                return False
        logits_output.next_token_logits = processor.finish_deferred_gather(shard)
        return False

    def _forward_prepared_verify(
        self,
        *,
        batch: ScheduleBatch,
        verify_input: DFlashVerifyInput,
        seq_lens_cpu_backup,
        seq_lens_sum_backup,
    ) -> TargetVerifyResult:
        self._step_reqs = batch.reqs
        if verify_input.live_seq_lens_cpu is None and self._target_is_dsv41:
            verify_input.candidate_max_seq_len_upper_bound = (
                candidate_request_length_bound(batch.reqs, self.verify_num_draft_tokens)
            )
        forward_stream = torch.get_device_module(
            self.model_runner.device
        ).current_stream()
        verify_forward_batch, _ = verify_input.prepare_for_verify(
            batch, self.target_worker
        )
        record_stream_each((batch.input_ids, batch.out_cache_loc), forward_stream)
        batch.seq_lens_cpu = seq_lens_cpu_backup
        batch.seq_lens_sum = seq_lens_sum_backup

        return self._execute_target_verify(batch, verify_forward_batch)

    def _execute_target_verify(self, batch, verify_forward_batch, *, idle=False):
        if not _is_npu:
            verify_forward_batch.mark_forward_metadata_ready()
        if self.verify_epilogue is not None:
            self.verify_epilogue.wait_for_result_copy_done()
        decode_runner = getattr(
            self.target_worker.model_runner, "decode_cuda_graph_runner", None
        )
        # prepare_for_verify's pre-planned load_batch may have already populated
        # _replay_graph_key before forward_batch_generation runs; snapshot and
        # clear it so we only observe a key when execute() actually replays on
        # decode_cuda_graph_runner (and not when PrefillCudaGraphRunner or eager
        # runs instead). Note: under pre-planned replay, load_batch's second call
        # inside execute() refreshes _replay_graph_key again.
        track_replay = not idle or self.execution_observer is not None
        if track_replay and hasattr(decode_runner, "_replay_graph_key"):
            decode_runner._replay_graph_key = None
        target_out = self.target_worker.forward_batch_generation(
            batch=None,
            forward_batch=verify_forward_batch,
            is_verify=True,
        )
        if not track_replay:
            return
        replayed_graph_key = (
            getattr(decode_runner, "_replay_graph_key", None)
            if decode_runner is not None and target_out.can_run_cuda_graph
            else None
        )
        replayed_static_epilogue = (
            self.verify_epilogue.did_replay_static_epilogue(
                raw_bs=int(verify_forward_batch.batch_size),
                can_run_cuda_graph=bool(target_out.can_run_cuda_graph),
                replayed_graph_key=replayed_graph_key,
            )
            if not idle and self.verify_epilogue is not None
            else False
        )
        result = TargetVerifyResult(
            logits_output=target_out.logits_output,
            can_run_cuda_graph=target_out.can_run_cuda_graph,
            verify_forward_batch=verify_forward_batch,
            replayed_static_epilogue=replayed_static_epilogue,
            replayed_graph_key=replayed_graph_key,
        )
        if self.execution_observer is not None:
            self.execution_observer.note_target_verify(
                batch=batch, result=result, decode_runner=decode_runner, idle=idle
            )
        return result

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
        target_verify: Optional[TargetVerifyResult] = None,
    ) -> None:
        assert self.kv_injector is not None, "commit_hidden needs a kv_injector"
        projected_kvs = None
        if (
            target_verify is not None
            and target_verify.can_run_cuda_graph
            and self.verify_epilogue is not None
            and hasattr(self.verify_epilogue, "projected_kvs_for_eager_commit")
        ):
            projected_kvs = self.verify_epilogue.projected_kvs_for_eager_commit(
                bs=bs,
                run_compact=run_compact,
                replayed_graph_key=target_verify.replayed_graph_key,
                hidden=(
                    hidden_strided if run_compact else logits_output.hidden_states
                ),
            )
        if run_compact:
            if projected_kvs is not None:
                self.kv_injector.inject_ragged(
                    batch=batch,
                    layout=layout,
                    hidden_strided=projected_kvs,
                    commit_lens=commit_lens,
                    bs=bs,
                    iteration_ids=verify_window.iteration_ids,
                    target_hidden_is_projected=True,
                )
                return
            self.kv_injector.inject_ragged(
                batch=batch,
                layout=layout,
                hidden_strided=hidden_strided,
                commit_lens=commit_lens,
                bs=bs,
                iteration_ids=verify_window.iteration_ids,
            )
            return
        hidden = logits_output.hidden_states
        if hidden is None and projected_kvs is None:
            raise RuntimeError("DSpark verify requires target hidden states, got None.")
        state_slot = None
        if self.kv_injector.swa_ring_size is not None:
            # A SWA ring needs the per-token draft req slot to address it
            # (state_slot * ring + pos % ring). Verify tokens are the latest in each
            # req so they always fall in the window; the commit gate (via commit_lens
            # + cache_loc_2d) drops rejected tokens, so no final_pos skip is needed.
            vlen = verify_window.verify_cache_loc_2d.shape[1]
            state_slot = (
                batch.req_pool_indices[:bs]
                .view(-1, 1)
                .expand(bs, vlen)
                .reshape(-1)
                .contiguous()
            )
        cache_loc = self.kv_injector.ids_for(verify_window.iteration_ids)
        if projected_kvs is not None:
            self.kv_injector.inject_target_hidden(
                target_hidden=projected_kvs,
                cache_loc=cache_loc,
                cache_loc_2d=cache_loc.view(verify_window.verify_cache_loc_2d.shape),
                positions=verify_window.positions_2d.reshape(-1),
                commit_lens=commit_lens,
                state_slot=state_slot,
                target_hidden_is_projected=True,
                iteration_ids=verify_window.iteration_ids,
            )
            return
        hidden = hidden.view(bs, self.verify_num_draft_tokens, -1)
        self.kv_injector.inject_target_hidden(
            target_hidden=hidden.reshape(-1, hidden.shape[-1]),
            cache_loc=cache_loc,
            cache_loc_2d=cache_loc.view(verify_window.verify_cache_loc_2d.shape),
            positions=verify_window.positions_2d.reshape(-1),
            commit_lens=commit_lens,
            state_slot=state_slot,
            iteration_ids=verify_window.iteration_ids,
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
        forward_stream = torch.get_device_module(
            self.model_runner.device
        ).current_stream()
        record_stream_for_v2_verify(batch, verify_input, forward_stream)
        batch.out_cache_loc = ragged_window.verify_cache_loc
        seq_lens_cpu_backup = batch.seq_lens_cpu
        seq_lens_sum_backup = batch.seq_lens_sum
        if seq_lens_cpu_backup is not None:
            no_sync = no_sync_verify_lens_enabled()
            needs_cpu_seq_lens = (
                getattr(
                    self.target_worker.model_runner.attn_backend,
                    "needs_cpu_seq_lens",
                    True,
                )
                and not self._verify_backend_self_adds_seq_lens()
            )
            if no_sync and not needs_cpu_seq_lens and not _is_npu:
                batch.seq_lens_cpu = None
                batch.seq_lens_sum = None
            elif no_sync and layout.is_full_block(self.verify_num_draft_tokens):
                stride = self.verify_num_draft_tokens
                batch.seq_lens_cpu = seq_lens_cpu_backup + stride
                batch.seq_lens_sum = (
                    int(seq_lens_sum_backup) + int(seq_lens_cpu_backup.numel()) * stride
                    if seq_lens_sum_backup is not None
                    else int(batch.seq_lens_cpu.sum())
                )
            elif layout.verify_lens_cpu is not None:
                v_cpu = layout.verify_lens_cpu
                if (
                    no_sync
                    and v_cpu
                    and len(v_cpu) == int(seq_lens_cpu_backup.numel())
                    and v_cpu.count(v_cpu[0]) == len(v_cpu)
                ):
                    uniform_v = int(v_cpu[0])
                    batch.seq_lens_cpu = seq_lens_cpu_backup + uniform_v
                    batch.seq_lens_sum = (
                        int(seq_lens_sum_backup) + len(v_cpu) * uniform_v
                        if seq_lens_sum_backup is not None
                        else int(batch.seq_lens_cpu.sum())
                    )
                else:
                    batch.seq_lens_cpu = seq_lens_cpu_backup + torch.tensor(
                        v_cpu, dtype=seq_lens_cpu_backup.dtype
                    )
                    batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
            elif no_sync and layout.verify_lens.device.type == "cpu":
                batch.seq_lens_cpu = seq_lens_cpu_backup + layout.verify_lens.to(
                    dtype=seq_lens_cpu_backup.dtype
                )
                batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
            else:
                verify_lens_cpu = layout.verify_lens.cpu().tolist()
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


class StaticVerifyIO(msgspec.Struct, frozen=True):
    """A static verify graph's input and output tensors for one captured batch size."""

    candidates: torch.Tensor
    logits: torch.Tensor
    hidden: torch.Tensor
    seq_lens: torch.Tensor
    req_pool_indices: torch.Tensor
    out_cache_loc: torch.Tensor
    positions: torch.Tensor

    def slice_rows(self, bs: int) -> StaticVerifyIO:
        """View the first ``bs`` request rows of a DP-padded static verify buffer."""
        if bs == self.candidates.shape[0]:
            return self
        stride = self.candidates.shape[1]
        n = bs * stride
        return StaticVerifyIO(
            candidates=self.candidates[:bs],
            logits=self.logits[:n],
            hidden=self.hidden[:n],
            seq_lens=self.seq_lens[:bs],
            req_pool_indices=self.req_pool_indices[:bs],
            out_cache_loc=self.out_cache_loc[:n],
            positions=self.positions[:n],
        )

class DsparkVerifyEpilogue:
    # Set before capture when the target defers its verify gather: the logits
    # here are vocab shards, argmaxed by the target's deferred_argmax.
    vocab_shard_argmax: Optional[Callable] = None
    capture_gathered_sampling_logits = False

    def __init__(
        self,
        *,
        max_bs: int,
        verify_num_draft_tokens: int,
        device,
        tp_sync: SpecTpSync,
        commit_ctx: Optional[CommitInjectCtx] = None,
        vocab_size: Optional[int] = None,
        simulated_num_correct_drafts: Optional[torch.Tensor] = None,
        simulate_fold: bool = False,
        fused_accept_tail: bool = False,
        accept_tail_min_bs: int = 1,
        accept_tail_max_bs: int = 0,
        deferred_draft_kv: Optional[DeferredDraftKVStore] = None,
        post_fold: bool = False,
    ) -> None:
        self.max_bs = int(max_bs)
        self.vocab_size: Optional[int] = (
            None if vocab_size is None else int(vocab_size)
        )
        # SGLANG_OPT_DSV41_DSPARK_POST_FOLD: static graphs also scatter new seq lens
        # and the bonus into the FutureMap's slots; built at the first warmup.
        self._post_fold = bool(post_fold)
        self.future_relay: Optional[FutureRelayBuffers] = None
        # SGLANG_DSPARK_DEFER_CONTEXT_KV: static graphs join its forked projection and
        # stage its stores; the next draft forward runs them.
        self.deferred_draft_kv = deferred_draft_kv
        # SGLANG_SIMULATE_ACC_LEN with a sampled bonus inside the graph too: the bonus
        # is drawn at the simulated num_correct_drafts from these buffers, which
        # begin_sim_bonus writes before replay (<= 0 temperature: argmax).
        self.simulate_fold = (
            bool(simulate_fold) and simulated_num_correct_drafts is not None
        )
        self.sim_temperatures_buf = torch.zeros(
            (self.max_bs,), dtype=torch.float32, device=device
        )
        self.sim_seed_buf = torch.zeros((1,), dtype=torch.int32, device=device)
        self._sim_greedy_bs: Optional[int] = None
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
        self.new_seq_lens_buf = torch.zeros(
            (self.max_bs,), dtype=torch.int64, device=device
        )
        self.out_tokens_buf = torch.zeros(
            (self.max_bs, self.stride), dtype=torch.int64, device=device
        )
        # The step result's D2H reads these accept buffers on the copy stream,
        # which the next target verify replay overwrites; this event fences it.
        self._result_copy_done_event = None
        self._result_copy_pending = False
        self.block_accept_lens_buf = (
            torch.zeros((self.max_bs,), dtype=torch.int32, device=device)
            if envs.SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH.get()
            else None
        )
        # SGLANG_SIMULATE_ACC_LEN: the step's correct length, filled per step.
        self.simulated_num_correct_drafts = simulated_num_correct_drafts
        self.strided_logits: Optional[torch.Tensor] = None
        self.strided_hidden: Optional[torch.Tensor] = None
        self._static_step_state: Optional[tuple[int, bool]] = None
        self._armed_static_bs: Optional[int] = None
        # Set when a captured static epilogue recorded the engram history commit.
        self.folds_engram_commit = False
        # Exact graph keys (or captured batch sizes) whose stream capture recorded
        # _static_epilogue via capture_hook; folded results are consumed only when
        # the replayed graph variant is in this set.
        self.captured_static_keys: set = set()
        # Per captured static batch size; the sampling-accept region's replays read them.
        self.static_io: dict[int, StaticVerifyIO] = {}
        self.static_io_by_key: dict = {}
        # Compact-mode static views for sampling-accept graph replays.
        self.compact_seq_lens_buf: Optional[torch.Tensor] = None
        self.compact_req_pool_indices_buf: Optional[torch.Tensor] = None
        self.compact_candidates_buf: Optional[torch.Tensor] = None
        self.compact_bs_by_key: dict = {}
        # SGLANG_OPT_DSV41_DEDUP_COMMIT_KV_PROJ: persistent warmup-allocated
        # per-stage CommitKvProj buffers written by the target verify graph and
        # reused by sampling accept / eager commit in the same step.
        self._projected_commit_kvs: Optional[list[torch.Tensor]] = None
        self.captured_projected_kv_keys: set = set()
        self.captured_projected_kv_bs: set[int] = set()
        self._did_project_commit_kv: bool = False
        # Persistent GPU pack buffer + 4-slot ring pinned host output buffer.
        self.packed_out_gpu: Optional[torch.Tensor] = None
        self._host_out_slots: Optional[torch.Tensor] = None
        self._host_out_slot = 0
        self._slot_copy_done: list = [None] * _NUM_HOST_OUT_SLOTS
        self._slot_copy_recorded: list[bool] = [False] * _NUM_HOST_OUT_SLOTS
        self._last_packed_bs: Optional[int] = None
        if pinned_verify_host_out_enabled():
            packed_len = self.max_bs * self.stride + (3 * self.max_bs + 1) // 2
            self.packed_out_gpu = torch.zeros(
                (packed_len,), dtype=torch.int64, device=device
            )
            dev_obj = torch.device(device)
            pin = dev_obj.type != "cpu" and is_pin_memory_available(dev_obj)
            self._host_out_slots = torch.zeros(
                (_NUM_HOST_OUT_SLOTS, packed_len),
                dtype=torch.int64,
                device="cpu",
                pin_memory=pin,
            )

    @staticmethod
    def _resolve_capture_graph_key(runner, *, bs: int, num_tokens: int):
        make_key = getattr(runner, "_make_graph_key", None)
        if make_key is None:
            return None
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_capture_attention_variant,
            get_capture_logits_variant,
            get_capture_lora_variant,
        )

        capture_size_fn = getattr(runner, "_capture_graph_size", None)
        size = (
            capture_size_fn(bs=bs, num_tokens=num_tokens)
            if capture_size_fn is not None
            else bs
        )
        key = make_key(
            size,
            get_capture_lora_variant(),
            get_capture_attention_variant(),
        )
        with_logits = getattr(runner, "_with_logits_variant", None)
        if with_logits is not None:
            key = with_logits(key, get_capture_logits_variant())
        return key

    def capture_hook(self, runner, out, forward_batch, num_tokens) -> None:
        if (
            runner.model_runner.is_draft_worker
            or not forward_batch.forward_mode.is_target_verify()
        ):
            return
        if (
            not isinstance(out, LogitsProcessorOutput)
            or out.next_token_logits is None
            or out.hidden_states is None
        ):
            return
        if not runner.ragged_verify_mode:
            capturing = (
                torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
            )
            resolved_key = None
            if capturing:
                graph_key = self._resolve_capture_graph_key(
                    runner, bs=forward_batch.batch_size, num_tokens=num_tokens
                )
                resolved_key = (
                    graph_key if graph_key is not None else forward_batch.batch_size
                )
            self._did_project_commit_kv = False
            self._static_epilogue(out, forward_batch, graph_key=resolved_key)
            if capturing:
                self.captured_static_keys.add(resolved_key)
                if self._did_project_commit_kv:
                    self.captured_projected_kv_keys.add(resolved_key)
                    self.captured_projected_kv_bs.add(int(forward_batch.batch_size))
            return
        capturing = (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        resolved_key = None
        if capturing:
            graph_key = self._resolve_capture_graph_key(
                runner, bs=forward_batch.batch_size, num_tokens=num_tokens
            )
            resolved_key = (
                graph_key if graph_key is not None else int(num_tokens)
            )
            self.compact_bs_by_key[resolved_key] = int(forward_batch.batch_size)
            runner_bufs = getattr(runner, "buffers", None)
            src_seq = (
                runner_bufs.seq_lens
                if runner_bufs is not None
                and getattr(runner_bufs, "seq_lens", None) is not None
                else forward_batch.seq_lens
            )
            src_req = (
                runner_bufs.req_pool_indices
                if runner_bufs is not None
                and getattr(runner_bufs, "req_pool_indices", None) is not None
                else forward_batch.req_pool_indices
            )
            if (
                self.compact_seq_lens_buf is None
                or src_seq.shape[0] > self.compact_seq_lens_buf.shape[0]
            ):
                self.compact_seq_lens_buf = src_seq
            if (
                self.compact_req_pool_indices_buf is None
                or src_req.shape[0] > self.compact_req_pool_indices_buf.shape[0]
            ):
                self.compact_req_pool_indices_buf = src_req
        self._did_project_commit_kv = False
        self(
            compact_logits=out.next_token_logits,
            compact_hidden=out.hidden_states,
            input_ids=forward_batch.input_ids,
            seq_lens=forward_batch.seq_lens,
            req_pool_indices=forward_batch.req_pool_indices,
            bs=forward_batch.batch_size,
        )
        if capturing and self._did_project_commit_kv and resolved_key is not None:
            self.captured_projected_kv_keys.add(resolved_key)

    def begin_step(self, verify_lens, armed: bool) -> None:
        self._static_step_state = None
        self._armed_static_bs = None
        if verify_lens is None:
            self.verify_lens_buf.zero_()
            armed = False
        else:
            bs = int(verify_lens.shape[0])
            if bs > self.max_bs:
                self.verify_lens_buf.zero_()
                self.inject_gate_buf.zero_()
                return
            if bs > 0:
                self.verify_lens_buf[:bs].copy_(verify_lens)
            else:
                armed = False
            if bs < self.max_bs:
                self.verify_lens_buf[bs:].zero_()
        self.inject_gate_buf.fill_(1 if armed else 0)

    def begin_static_step(self, bs: int, armed: bool) -> None:
        bs = int(bs)
        if bs <= 0 or bs > self.max_bs:
            # Idle DP ranks (raw_bs == 0) and over-bucket eager fallbacks (raw_bs >
            # max_bs) must zero all verify_lens and disarm inject_gate_buf so any
            # replayed collective-bearing verify graph performs zero persistent writes.
            self._armed_static_bs = None
            state = (0, False)
            if self._static_step_state == state:
                return
            self.verify_lens_buf.zero_()
            self.inject_gate_buf.zero_()
            self._static_step_state = state
            return
        effective_armed = bool(armed)
        self._armed_static_bs = bs if effective_armed else None
        state = (bs, effective_armed)
        if self._static_step_state == state:
            return
        self.verify_lens_buf[:bs].fill_(self.stride)
        if bs < self.max_bs:
            self.verify_lens_buf[bs:].zero_()
        self.inject_gate_buf.fill_(int(effective_armed))
        self._static_step_state = state

    def did_replay_static_epilogue(
        self,
        *,
        raw_bs: int,
        can_run_cuda_graph: bool,
        replayed_graph_key,
    ) -> bool:
        """Whether the target-verify forward just executed a captured static
        epilogue armed for ``raw_bs`` local requests."""
        if (
            not can_run_cuda_graph
            or raw_bs <= 0
            or getattr(self, "_armed_static_bs", None) != raw_bs
            or replayed_graph_key is None
        ):
            return False
        captured = getattr(self, "captured_static_keys", None)
        return bool(captured) and replayed_graph_key in captured

    def begin_sim_bonus(self, bs: int, temperatures: Optional[torch.Tensor]) -> None:
        """The step's bonus temperatures (None: greedy), before replay; the seed is
        TargetVerifyExecutor.begin_simulated_step's."""
        bs = int(bs)
        if bs <= 0 or bs > self.max_bs:
            if self._sim_greedy_bs != 0:
                self.sim_temperatures_buf.zero_()
                self._sim_greedy_bs = 0
            return
        if temperatures is None:
            if self._sim_greedy_bs != bs:
                self.sim_temperatures_buf.zero_()
                self._sim_greedy_bs = bs
            return
        self._sim_greedy_bs = None
        self.sim_temperatures_buf[:bs].copy_(temperatures.view(-1)[:bs])

    def _static_epilogue(self, out, forward_batch, *, graph_key=None) -> None:
        bs = forward_batch.batch_size
        io = StaticVerifyIO(
            candidates=forward_batch.input_ids.view(bs, self.stride),
            logits=out.next_token_logits,
            hidden=out.hidden_states,
            seq_lens=forward_batch.seq_lens,
            req_pool_indices=forward_batch.req_pool_indices,
            out_cache_loc=forward_batch.out_cache_loc,
            positions=forward_batch.positions,
        )
        capturing = (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        if capturing:
            # Greedy accept below consumes this TP rank's shard. Record the
            # full-vocabulary output for a following sampled or adjusted step.
            accept_io = io
            if self.capture_gathered_sampling_logits:
                full = getattr(forward_batch, "next_token_logits_buffer", None)
                if (
                    full is not None
                    and full.shape == (bs * self.stride, self.vocab_size)
                    and full.dtype == torch.float32
                ):
                    accept_io = msgspec.structs.replace(io, logits=full)
            self.static_io[bs] = accept_io
            if graph_key is not None:
                self.static_io_by_key[graph_key] = accept_io
        committed_engram = self.run_static(
            io, accept=self._accept_static_greedy, gate=self.inject_gate_buf
        )
        if committed_engram and capturing:
            self.folds_engram_commit = True

    def record_result_copy_done(self) -> None:
        """Called on the copy stream once the step result has read the accept buffers.
        A later record also covers an earlier pending copy: both are on that stream."""
        if self.num_correct_drafts_buf.device.type == "cpu":
            return
        if self._result_copy_done_event is None:
            device_module = torch.get_device_module(self.num_correct_drafts_buf.device)
            self._result_copy_done_event = device_module.Event()
        self._result_copy_done_event.record()
        self._result_copy_pending = True

    def wait_for_result_copy_done(self) -> None:
        """Gate the next target verify replay, leaving the draft before it overlapped."""
        if not self._result_copy_pending:
            return
        if self.num_correct_drafts_buf.device.type == "cpu":
            self._result_copy_pending = False
            return
        torch.get_device_module(
            self.num_correct_drafts_buf.device
        ).current_stream().wait_event(self._result_copy_done_event)
        self._result_copy_pending = False

    def note_packed_result(self, *, packed_bs: int) -> None:
        if getattr(self, "packed_out_gpu", None) is not None and packed_bs > 0:
            self._last_packed_bs = int(packed_bs)

    def clear_packed_result(self) -> None:
        self._last_packed_bs = None

    def can_copy_packed_results(self, batch_result) -> bool:
        packed_gpu = getattr(self, "packed_out_gpu", None)
        host_slots = getattr(self, "_host_out_slots", None)
        packed_bs = getattr(self, "_last_packed_bs", None)
        if (
            packed_gpu is None
            or host_slots is None
            or packed_bs is None
            or packed_bs <= 0
            or not isinstance(batch_result.next_token_ids, torch.Tensor)
            or batch_result.next_token_ids.data_ptr() != self.out_tokens_buf.data_ptr()
        ):
            return False
        total_toks = int(batch_result.next_token_ids.numel())
        if total_toks <= 0 or total_toks % self.stride != 0:
            return False
        raw_bs = total_toks // self.stride
        return 0 < raw_bs <= packed_bs <= self.max_bs

    def copy_packed_results_to_cpu(self, batch_result, copy_stream=None) -> None:
        """Coalesce ``next_token_ids``, ``accept_lens``, ``block_accept_lens``, and
        ``cap_lens`` into one async D2H copy into a 4-slot ring pinned host buffer."""
        g = int(self._last_packed_bs)
        self._last_packed_bs = None
        raw_bs = int(batch_result.next_token_ids.numel()) // self.stride
        n_i64 = g * self.stride + (3 * g + 1) // 2

        slot = self._host_out_slot
        self._host_out_slot = (slot + 1) % _NUM_HOST_OUT_SLOTS
        pinned_slot = self._host_out_slots[slot]

        dev = self.packed_out_gpu.device
        if dev.type != "cpu":
            if copy_stream is None:
                pinned_slot[:n_i64].copy_(self.packed_out_gpu[:n_i64], non_blocking=True)
                self.record_result_copy_done()
            else:
                dev_mod = torch.get_device_module(dev)
                prev_ev = self._slot_copy_done[slot]
                if prev_ev is not None and self._slot_copy_recorded[slot]:
                    copy_stream.wait_event(prev_ev)
                with dev_mod.stream(copy_stream):
                    pinned_slot[:n_i64].copy_(
                        self.packed_out_gpu[:n_i64], non_blocking=True
                    )
                    if prev_ev is None:
                        prev_ev = dev_mod.Event()
                        self._slot_copy_done[slot] = prev_ev
                    prev_ev.record(copy_stream)
                    self._slot_copy_recorded[slot] = True
                    self.record_result_copy_done()
        else:
            pinned_slot[:n_i64].copy_(self.packed_out_gpu[:n_i64])
            self.record_result_copy_done()

        batch_result.next_token_ids = pinned_slot[: raw_bs * self.stride]
        lens_i32 = pinned_slot[g * self.stride :].view(torch.int32)
        if batch_result.accept_lens is not None:
            batch_result.accept_lens = lens_i32[:raw_bs]
        if batch_result.block_accept_lens is not None:
            batch_result.block_accept_lens = lens_i32[g : g + raw_bs]
        if batch_result.cap_lens is not None:
            batch_result.cap_lens = lens_i32[2 * g : 2 * g + raw_bs]

    def stage_compact_candidates(self, verify_ids_2d: torch.Tensor) -> torch.Tensor:
        bs = int(verify_ids_2d.shape[0])
        if bs > self.max_bs:
            return verify_ids_2d
        if (
            self.compact_candidates_buf is None
            or self.compact_candidates_buf.shape[0] < self.max_bs
            or self.compact_candidates_buf.device != verify_ids_2d.device
        ):
            self.compact_candidates_buf = torch.zeros(
                (self.max_bs, self.stride),
                dtype=torch.int64,
                device=verify_ids_2d.device,
            )
        if bs > 0:
            self.compact_candidates_buf[:bs].copy_(verify_ids_2d[:bs])
        return self.compact_candidates_buf

    def resolve_compact_io(
        self, *, target_bs: int, candidates_buf: torch.Tensor
    ) -> Optional[StaticVerifyIO]:
        if (
            self.strided_logits is None
            or self.strided_hidden is None
            or self.compact_seq_lens_buf is None
            or self.compact_req_pool_indices_buf is None
            or candidates_buf.shape[0] < target_bs
            or self.strided_logits.shape[0] < target_bs * self.stride
            or self.strided_hidden.shape[0] < target_bs * self.stride
            or self.compact_seq_lens_buf.shape[0] < target_bs
            or self.compact_req_pool_indices_buf.shape[0] < target_bs
        ):
            return None
        empty = self.verify_lens_buf[:0]
        return StaticVerifyIO(
            candidates=candidates_buf[:target_bs],
            logits=self.strided_logits[: target_bs * self.stride],
            hidden=self.strided_hidden[: target_bs * self.stride],
            seq_lens=self.compact_seq_lens_buf[:target_bs],
            req_pool_indices=self.compact_req_pool_indices_buf[:target_bs],
            out_cache_loc=empty,
            positions=empty,
        )

    def _dedup_commit_kv_proj_active(self) -> bool:
        return (
            envs.SGLANG_OPT_DSV41_DEDUP_COMMIT_KV_PROJ.get()
            and self.commit_ctx is not None
            and self.folds_commit
            and hasattr(self.commit_ctx.draft_model, "project_commit_kv")
            and hasattr(self.commit_ctx.draft_model, "store_commit_kv")
        )

    def _project_and_cache_commit_kv(
        self, *, main_hidden: torch.Tensor, pool
    ) -> tuple[list[torch.Tensor], bool]:
        """Project CommitKvProj once and mirror into warmup-allocated static buffers.

        Returns ``(fresh_kvs, cached)``. Returning ``fresh_kvs`` for the caller's
        first ``store_commit_kv`` keeps ``_projected_commit_kvs`` pristine even on
        pools (such as unified_kv) that mutate their ``kv`` input in-place.
        """
        with torch.inference_mode():
            with draft_model_scope():
                kvs = self.commit_ctx.draft_model.project_commit_kv(
                    main_hidden=main_hidden, pool=pool
                )
        if not kvs:
            return kvs, False
        n = int(kvs[0].shape[0])
        max_rows = self.max_bs * self.stride
        if n <= 0 or n > max_rows:
            return kvs, False
        bufs = self._projected_commit_kvs
        needs_alloc = (
            bufs is None
            or len(bufs) != len(kvs)
            or any(
                b.shape != (max_rows, kv.shape[1])
                or b.dtype != kv.dtype
                or b.device != kv.device
                for b, kv in zip(bufs, kvs)
            )
        )
        if needs_alloc:
            capturing = (
                torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
            )
            if capturing:
                return kvs, False
            bufs = [kv.new_zeros((max_rows, kv.shape[1])) for kv in kvs]
            self._projected_commit_kvs = bufs
        for buf, kv in zip(bufs, kvs):
            buf[:n].copy_(kv)
        return kvs, True

    def _slice_projected_commit_kvs(self, *, n: int, pool) -> list[torch.Tensor]:
        assert self._projected_commit_kvs is not None
        if getattr(pool, "_unified_kv", False):
            # set_unified_key_buffer_radix_fused_norm_rope applies norm+RoPE in-place.
            return [buf[:n].clone() for buf in self._projected_commit_kvs]
        return [buf[:n] for buf in self._projected_commit_kvs]

    def projected_commit_kv_ptrs(self) -> tuple[int, ...]:
        if self._projected_commit_kvs is None:
            return ()
        return tuple(buf.data_ptr() for buf in self._projected_commit_kvs)

    def can_reuse_projected_commit_kv(
        self,
        *,
        graph_bs: int,
        replayed_bs: int,
        replayed_graph_key=None,
        matched_bs: Optional[int] = None,
    ) -> bool:
        if (
            not self._dedup_commit_kv_proj_active()
            or self._projected_commit_kvs is None
            or not (0 < int(graph_bs) <= int(replayed_bs) <= self.max_bs)
        ):
            return False
        if replayed_graph_key is not None:
            return replayed_graph_key in self.captured_projected_kv_keys
        return matched_bs is not None and int(matched_bs) in self.captured_projected_kv_bs

    def projected_kvs_for_eager_commit(
        self,
        *,
        bs: int,
        run_compact: bool,
        replayed_graph_key,
        hidden: Optional[torch.Tensor],
    ) -> Optional[list[torch.Tensor]]:
        if (
            replayed_graph_key is None
            or hidden is None
            or not self._dedup_commit_kv_proj_active()
            or self._projected_commit_kvs is None
            or replayed_graph_key not in self.captured_projected_kv_keys
        ):
            return None
        if run_compact:
            replayed_bs = self.compact_bs_by_key.get(replayed_graph_key)
            if (
                replayed_bs is None
                or not (0 < int(bs) <= int(replayed_bs) <= self.max_bs)
                or self.strided_hidden is None
                or hidden.data_ptr() != self.strided_hidden.data_ptr()
            ):
                return None
        else:
            replayed_io = self.static_io_by_key.get(replayed_graph_key)
            if (
                replayed_io is None
                or not (
                    0 < int(bs) <= int(replayed_io.candidates.shape[0]) <= self.max_bs
                )
                or hidden.data_ptr() != replayed_io.hidden.data_ptr()
            ):
                return None
        return self._slice_projected_commit_kvs(
            n=int(bs) * self.stride, pool=self.commit_ctx.resolve_pool()
        )

    def run_compact_region(
        self,
        io: StaticVerifyIO,
        *,
        accept,
        gate: torch.Tensor,
        reuse_projected_kv: bool = False,
    ) -> bool:
        """Run ``accept`` on compact-scattered strided IO, then commit engram + KV."""
        bs = io.candidates.shape[0]
        verify_lens = self.verify_lens_buf[:bs]
        accept(io, verify_lens=verify_lens, gate=gate, gated=False)
        committed_engram = self._commit_engram_history(
            io.candidates,
            io.req_pool_indices,
            self.accept_lens_buf[:bs],
            verify_lens,
            gate,
        )
        if self.folds_commit:
            self._commit_inject(
                self.accept_lens_buf[:bs],
                verify_lens,
                io.seq_lens,
                io.req_pool_indices,
                bs,
                gate=gate,
                reuse_projected_kv=reuse_projected_kv,
            )
        return committed_engram

    def run_static(
        self,
        io: StaticVerifyIO,
        *,
        accept,
        gate: torch.Tensor,
        reuse_projected_kv: bool = False,
    ) -> bool:
        """Run ``accept`` into the accept buffers, then the commits gated by ``gate``;
        returns whether the engram history was committed."""
        bs = io.candidates.shape[0]
        verify_lens = self.verify_lens_buf[:bs]
        folds = self.folds_static_commit
        gated_commit_lens = accept(io, verify_lens=verify_lens, gate=gate, gated=folds)
        # Both accept branches leave the ungated accept lengths in accept_lens_buf.
        committed_engram = self._commit_engram_history(
            io.candidates,
            io.req_pool_indices,
            self.accept_lens_buf[:bs],
            verify_lens,
            gate,
        )
        if self._post_fold:
            # ``gate``, not inject_gate_buf: the sampling-accept region runs this with
            # its own always-armed gate.
            self._scatter_future_relay(io.req_pool_indices, bs, gate)
        if not folds:
            return committed_engram
        if self._draft_folds_static_commit:
            with draft_model_scope():
                self.commit_ctx.draft_model.store_verify_commit(
                    req_pool_indices=io.req_pool_indices,
                    verify_hidden=io.hidden,
                    commit_lens=self.accept_lens_buf[:bs],
                    stride=self.stride,
                    valid=gated_commit_lens > 0,
                )
        cache_loc = io.out_cache_loc
        state_slot = None
        if self.commit_ctx.kv_injector.swa_ring_size is not None:
            state_slot = (
                io.req_pool_indices.view(-1, 1)
                .expand(bs, self.stride)
                .reshape(-1)
                .contiguous()
            )
        if self._dedup_commit_kv_proj_active():
            pool = self.commit_ctx.resolve_pool()
            if reuse_projected_kv and self._projected_commit_kvs is not None:
                kvs_to_store = self._slice_projected_commit_kvs(
                    n=bs * self.stride, pool=pool
                )
            else:
                kvs_to_store, cached = self._project_and_cache_commit_kv(
                    main_hidden=io.hidden, pool=pool
                )
                self._did_project_commit_kv = cached
            self.commit_ctx.kv_injector.inject_target_hidden(
                target_hidden=kvs_to_store,
                cache_loc=cache_loc,
                cache_loc_2d=cache_loc.view(bs, self.stride),
                positions=io.positions,
                commit_lens=gated_commit_lens,
                state_slot=state_slot,
                target_hidden_is_projected=True,
            )
            return committed_engram
        self.commit_ctx.kv_injector.inject_target_hidden(
            target_hidden=io.hidden,
            cache_loc=cache_loc,
            cache_loc_2d=cache_loc.view(bs, self.stride),
            positions=io.positions,
            commit_lens=gated_commit_lens,
            state_slot=state_slot,
        )
        return committed_engram

    def _accept_static_greedy(
        self, io: StaticVerifyIO, *, verify_lens, gate, gated: bool
    ) -> Optional[torch.Tensor]:
        bs = io.candidates.shape[0]
        accept_lens = self._accept(
            candidates=io.candidates,
            logits=io.logits,
            draft_tokens=io.candidates[:, 1:].contiguous(),
            seq_lens=io.seq_lens,
            pack_result=False,
        )
        gated_commit_lens = (
            torch.minimum(accept_lens, verify_lens.to(torch.int32)) * gate
            if gated
            else None
        )
        # The same target graph replays on greedy and sampling steps. Only the
        # armed greedy tail owns the pack; sampling produces its own result later.
        if getattr(self, "packed_out_gpu", None) is not None:
            pack_verify_host_out(
                out_tokens=self.out_tokens_buf[:bs],
                commit_lens=self.accept_lens_buf[:bs],
                cap_trim_lens=self.cap_trim_lens_buf[:bs],
                verify_lens=verify_lens,
                packed_out_gpu=self.packed_out_gpu,
                bs=bs,
                stride=self.stride,
                gate=gate,
            )
            if not (
                torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
            ):
                self._last_packed_bs = bs if self._armed_static_bs is not None else None
        return gated_commit_lens

    def engram_history(self) -> Optional[torch.Tensor]:
        """The engram history the static epilogue commits into, or None."""
        if self.commit_ctx is None or self.commit_ctx.resolve_engram_hasher is None:
            return None
        hasher = self.commit_ctx.resolve_engram_hasher()
        return None if hasher is None else hasher.history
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

    def _log_accept_tail(self, bs: int) -> None:
        """Once per captured batch size, from the branch that launches the kernel."""
        if (
            bs in self._accept_tail_logged
            or not torch.cuda.is_available()
            or not torch.cuda.is_current_stream_capturing()
        ):
            return
        self._accept_tail_logged.add(bs)
        logger.info(
            "DSpark verify graph bs=%d: fused accept tail (bonus=%s)",
            bs,
            "sim-fold" if self.simulate_fold else "argmax",
        )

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
        gate: Optional[torch.Tensor] = None,
    ) -> None:
        """Publish this step's seq lens and bonus into the FutureMap's slots, for the
        rows this replay commits only. Everything else -- a padded row, an idle
        rank's whole batch, every row of an unarmed replay whose accept the host
        runs and publishes itself -- is redirected to req pool row 0, the dummy row
        every pool reserves (free_slots starts at 1)."""
        if self.commit_ctx is None:
            return
        if gate is None:
            gate = self.inject_gate_buf
        if self.future_relay is None:
            assert not (
                torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
            ), "the future relay is built at a warmup, before capture"
            self.future_relay = FutureRelayBuffers(
                req_pool_size=self.commit_ctx.resolve_req_to_token().shape[0],
                device=req_pool_indices.device,
            )
            offer_future_relay_buffers(self.future_relay)
        # Device-side masking, no host sync: a graph replay decides this per step from
        # the buffers begin_static_step / begin_step wrote.
        commits = (self.verify_lens_buf[:bs] > 0) & (gate.view(-1)[:1] > 0)
        rows = torch.where(commits, req_pool_indices[:bs].to(torch.int64), 0)
        self.future_relay.new_seq_lens[rows] = self.new_seq_lens_buf[:bs]
        vocab_size = getattr(self, "vocab_size", None)
        if vocab_size is None:
            injector = getattr(self.commit_ctx, "kv_injector", None)
            runner = getattr(injector, "model_runner", None)
            cfg_vocab = getattr(
                getattr(runner, "model_config", None), "vocab_size", None
            )
            if isinstance(cfg_vocab, int) and cfg_vocab > 0:
                vocab_size = cfg_vocab
        # Match make_next_draft_input's clamp on the relayed anchor while leaving
        # bonus_buf raw so the host still detects NaN target rows.
        bonus = self.bonus_buf[:bs]
        if vocab_size is not None and vocab_size > 0:
            bonus = bonus.clamp(0, vocab_size - 1)
        self.future_relay.output_tokens[rows] = bonus

    def read_accept(self, bs: int) -> BlockAccept:
        assert 0 <= bs <= self.max_bs, (
            f"DsparkVerifyEpilogue.read_accept got bs={bs} outside [0, {self.max_bs}]"
        )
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
                self.folds_commit or self._draft_folds_static_commit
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
        self,
        *,
        candidates,
        logits,
        draft_tokens,
        seq_lens,
        cutoff_verify_lens=None,
        pack_result: bool = True,
    ) -> torch.Tensor:
        bs = candidates.shape[0]
        correct_len, bonus, cap_trim_lens = AcceptGreedy.execute(
            candidates=candidates,
            target_logits=logits,
            verify_num_draft_tokens=self.stride,
            cutoff_verify_lens=cutoff_verify_lens,
            row_argmax=self.vocab_shard_argmax,
        )
        if self.simulate_fold:
            # Before the TP broadcast in build_block_accept: every rank commits rank 0's draw.
            bonus = self.sim_bonus(logits, bs).to(bonus.dtype).view_as(bonus)
        packed_gpu = getattr(self, "packed_out_gpu", None) if pack_result else None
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
            verify_lens=(
                cutoff_verify_lens
                if cutoff_verify_lens is not None
                else self.verify_lens_buf[:bs]
            ),
            packed_out_gpu=packed_gpu,
        )
        if packed_gpu is not None and not (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        ):
            self._last_packed_bs = bs
        return accept.accept_lens

    def _commit_inject(
        self,
        accept_lens,
        verify_lens,
        seq_lens,
        req_pool_indices,
        bs: int,
        gate: Optional[torch.Tensor] = None,
        reuse_projected_kv: bool = False,
    ) -> None:
        if gate is None:
            gate = self.inject_gate_buf
        ctx = self.commit_ctx
        pool = ctx.resolve_pool()
        gated_commit_lens = (
            torch.minimum(accept_lens, verify_lens.to(torch.int32)) * gate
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
        if self._dedup_commit_kv_proj_active():
            n = bs * self.stride
            if reuse_projected_kv and self._projected_commit_kvs is not None:
                kvs_to_store = self._slice_projected_commit_kvs(n=n, pool=pool)
            else:
                kvs_to_store, cached = self._project_and_cache_commit_kv(
                    main_hidden=self.strided_hidden[:n], pool=pool
                )
                self._did_project_commit_kv = cached
            with torch.inference_mode():
                with draft_model_scope():
                    ctx.draft_model.store_commit_kv(
                        kvs=kvs_to_store,
                        swa_loc=inject_layout.swa_loc,
                        positions=inject_layout.positions,
                        pool=pool,
                    )
            return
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
    verify_lens: Optional[torch.Tensor] = None,
    packed_out_gpu: Optional[torch.Tensor] = None,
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
        if packed_out_gpu is not None:
            pack_verify_host_out(
                out_tokens=out.tokens,
                commit_lens=out.accept_lens,
                cap_trim_lens=out.cap_trim_lens,
                verify_lens=verify_lens,
                packed_out_gpu=packed_out_gpu,
                bs=bs,
                stride=verify_num_draft_tokens,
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
) -> torch.Tensor:
    """The bonus token at the (simulated) correct_len row, drawn from the target
    distribution the sampling accept uses: temperature, then top-k / top-p / min-p."""
    if sampling_info.facts.truncates:
        probs = build_speculative_verify_target_probs(
            next_token_logits=target_logits.index_select(
                0, _simulated_rows(correct_len, verify_num_draft_tokens)
            ),
            sampling_info=sampling_info,
            draft_token_num=1,
            bs=bs,
        ).view(bs, -1)
        bonus = torch.multinomial(probs, num_samples=1)
    else:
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
    # A SimpleNamespace stand-in (unit tests) has no vocab_shard.
    shard = getattr(draft_block, "vocab_shard", None)
    return (
        shard is not None
        and not getattr(draft_block, "greedy_draft", False)
        and not block_verification
        and not facts.truncates
    )


def _whole_vocab_logits(draft_block: DraftBlockResult, vocab_size: int) -> torch.Tensor:
    logits = draft_block.corrected_logits
    shard = getattr(draft_block, "vocab_shard", None)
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


def _classify_mixed_verify_reqs(
    reqs,
    *,
    vocab_size: int,
) -> Optional[
    tuple[
        bool,
        list[int],
        list[int],
        list[int],
        list[int],
        list[int],
        list[int],
    ]
]:
    """Classify each request purely on CPU from ``req.sampling_params`` (zero syncs).

    Returns ``(has_greedy, temp_only_idx, trunc_idx, trunc_top_ks,
    trunc_active_top_p_sub, trunc_active_top_k_sub, trunc_active_min_p_sub)``
    or ``None`` if any request has no ``sampling_params``.
    """
    has_greedy = False
    temp_only_idx: list[int] = []
    trunc_idx: list[int] = []
    trunc_top_ks: list[int] = []
    trunc_active_top_p_sub: list[int] = []
    trunc_active_top_k_sub: list[int] = []
    trunc_active_min_p_sub: list[int] = []
    top_k_cap = min(TOP_K_ALL, vocab_size)

    for i, req in enumerate(reqs):
        sp = getattr(req, "sampling_params", None)
        if sp is None:
            return None
        temp = float(sp.temperature)
        raw_top_k = int(sp.top_k)
        if (
            temp <= 0.0
            or temp < _SAMPLING_EPS
            or raw_top_k in (0, 1)
            or getattr(sp, "is_greedy", False)
            or getattr(req, "is_greedy", False)
        ):
            has_greedy = True
            continue
        top_p = float(sp.top_p)
        min_p = float(getattr(sp, "min_p", 0.0) or 0.0)
        req_top_p = 0.0 < top_p < 1.0
        req_top_k = 1 < raw_top_k < top_k_cap
        req_min_p = min_p > 0.0
        if req_top_p or req_top_k or req_min_p:
            sub_pos = len(trunc_idx)
            trunc_idx.append(i)
            trunc_top_ks.append(
                raw_top_k if 1 <= raw_top_k < vocab_size else vocab_size
            )
            if req_top_p:
                trunc_active_top_p_sub.append(sub_pos)
            if req_top_k:
                trunc_active_top_k_sub.append(sub_pos)
            if req_min_p:
                trunc_active_min_p_sub.append(sub_pos)
        else:
            temp_only_idx.append(i)

    return (
        has_greedy,
        temp_only_idx,
        trunc_idx,
        trunc_top_ks,
        trunc_active_top_p_sub,
        trunc_active_top_k_sub,
        trunc_active_min_p_sub,
    )


def _accept_sampling_cpu(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_probs: torch.Tensor,
    sampling_info,
    draft_input,
    gamma: int,
    verify_num_draft_tokens: int,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch chain rejection fallback for non-CUDA unit tests (zero host syncs)."""
    bs = int(candidates.shape[0])
    device = candidates.device
    if not sampling_info.facts.truncates:
        target_probs = SoftmaxTemp.torch(
            logits=target_logits,
            temperatures=sampling_info.temperatures,
            rows_per_request=verify_num_draft_tokens,
        ).view(bs, verify_num_draft_tokens, -1)
    else:
        max_k = None if draft_input is None else getattr(draft_input, "max_top_k", None)
        uni_k = (
            None
            if draft_input is None
            else getattr(draft_input, "uniform_top_k_value", None)
        )
        target_probs = build_speculative_verify_target_probs(
            next_token_logits=target_logits,
            sampling_info=sampling_info,
            draft_token_num=verify_num_draft_tokens,
            bs=bs,
            max_top_k=max_k,
            uniform_top_k_value=uni_k,
        )
    coins = torch.rand((bs, gamma), dtype=torch.float32, device=device)
    coins_final = torch.rand((bs,), dtype=torch.float32, device=device)
    draft_toks = candidates[:, 1:].to(torch.int64)
    p_cand = target_probs[:, :gamma].gather(-1, draft_toks.unsqueeze(-1)).squeeze(-1)
    q_cand = draft_probs[:, :gamma].gather(-1, draft_toks.unsqueeze(-1)).squeeze(-1)
    q_valid = (q_cand > 0.0) & (q_cand <= 1.0)
    step_ok = (q_valid & (coins * q_cand < p_cand)).to(torch.int32)
    raw_len = step_ok.cumprod(dim=1).sum(dim=1).to(torch.int32)
    rows = torch.arange(bs, dtype=torch.int64, device=device)
    p_rej = target_probs[rows, raw_len.to(torch.int64)]
    q_pad = torch.cat(
        [draft_probs[:, :gamma], torch.zeros_like(draft_probs[:, :1])], dim=1
    )
    q_rej = q_pad[rows, raw_len.to(torch.int64)]
    q_rej_clean = torch.where((q_rej >= 0.0) & (q_rej <= 1.0), q_rej, 0.0)
    residual = torch.where(
        (raw_len == gamma).unsqueeze(-1),
        p_rej,
        (p_rej - q_rej_clean).clamp_min(0.0),
    )
    norm_sum = residual.sum(dim=-1, keepdim=True)
    dist = torch.where(norm_sum > 0.0, residual, p_rej)
    dist_sum = dist.sum(dim=-1, keepdim=True)
    target_u = coins_final.unsqueeze(-1) * dist_sum
    cdf = torch.cumsum(dist, dim=-1)
    vocab = int(target_probs.shape[-1])
    cols = torch.arange(vocab, dtype=torch.int64, device=device).unsqueeze(0)
    hit = (cdf > target_u) & (dist > 0.0)
    first_hit = torch.where(hit, cols, vocab).amin(dim=-1)
    last_pos = torch.where(dist > 0.0, cols, -1).amax(dim=-1)
    sampled_bonus = torch.where(
        first_hit < vocab,
        first_hit,
        torch.where(last_pos >= 0, last_pos, vocab - 1),
    )
    if cutoff_verify_lens is not None:
        capped = torch.clamp(
            torch.minimum(
                raw_len,
                cutoff_verify_lens.to(device=device, dtype=torch.int32) - 1,
            ),
            min=0,
        )
        cap_trim = raw_len - capped
        capped_tok = (
            candidates.gather(
                1, (capped.to(torch.int64) + 1).clamp_max(gamma).unsqueeze(-1)
            )
            .squeeze(-1)
            .to(torch.int64)
        )
        bonus = torch.where(capped < raw_len, capped_tok, sampled_bonus)
        return capped, bonus, cap_trim
    return raw_len, sampled_bonus, torch.zeros_like(raw_len)


def _execute_accept_sampling(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_probs: torch.Tensor,
    sampling_info,
    draft_input,
    gamma: int,
    verify_num_draft_tokens: int,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    block_verification: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        candidates.device.type != "cpu"
        or block_verification
        or AcceptSampling.__dict__.get("execute") is not _ORIG_ACCEPT_SAMPLING_DESC
    ):
        return AcceptSampling.execute(
            candidates=candidates,
            target_logits=target_logits,
            draft_probs=draft_probs,
            sampling_info=sampling_info,
            draft_input=draft_input,
            gamma=gamma,
            verify_num_draft_tokens=verify_num_draft_tokens,
            cutoff_verify_lens=cutoff_verify_lens,
            block_verification=block_verification,
        )
    return _accept_sampling_cpu(
        candidates=candidates,
        target_logits=target_logits,
        draft_probs=draft_probs,
        sampling_info=sampling_info,
        draft_input=draft_input,
        gamma=gamma,
        verify_num_draft_tokens=verify_num_draft_tokens,
        cutoff_verify_lens=cutoff_verify_lens,
    )


_ORIG_ACCEPT_SAMPLING_DESC = AcceptSampling.__dict__.get("execute")
_SPARSE_TOPK_VERIFY_ENV = "SGLANG_OPT_DSV41_SPARSE_TOPK_VERIFY"


def _mixed_sparse_accept_graph_enabled() -> bool:
    return envs.SGLANG_OPT_DSV41_MIXED_SPARSE_ACCEPT_GRAPH.get()


def _renorm_nondeterministic() -> bool:
    """Whether the renorm policy is the fast one, so a sparse top-k path may drop
    the tokens tied at a row's kth pivot. A deterministic renorm keeps them."""
    from sglang.srt.layers.sampling_renorm import renorm_deterministic

    try:
        return not renorm_deterministic()
    except Exception:
        return False


def _independent_small_k_partition_enabled() -> bool:
    if not envs.SGLANG_OPT_DSV41_INDEPENDENT_SMALL_K_PARTITION.get():
        return False
    return _renorm_nondeterministic()


def _sparse_topk_verify_enabled(
    *,
    target_logits: torch.Tensor,
    vocab_size: int,
    draft_block: DraftBlockResult,
) -> bool:
    if (
        not target_logits.is_cuda
        or vocab_size <= MAX_SPARSE_TOPK
        or getattr(draft_block, "vocab_shard", None) is not None
        or AcceptSampling.__dict__.get("execute") is not _ORIG_ACCEPT_SAMPLING_DESC
    ):
        return False
    raw = os.environ.get(_SPARSE_TOPK_VERIFY_ENV, "0")
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def _stage_sub_indices_h2d(
    temp_only_idx: list[int],
    trunc_idx: list[int],
    active_top_p_sub: list[int],
    active_top_k_sub: list[int],
    active_min_p_sub: list[int],
    *,
    sub_bs: int,
    verify_num_draft_tokens: int,
    device: torch.device,
    include_temp_idx: bool = False,
    include_trunc_idx: bool,
    sparse_topk_idx: Optional[list[int]] = None,
) -> tuple[
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    """Stage ``temp_only_idx``, ``sparse_topk_idx``, ``trunc_idx``, and proper-subset active indices in one ``async_h2d``."""
    need_partial_top_p = 0 < len(active_top_p_sub) < sub_bs
    need_partial_top_k = 0 < len(active_top_k_sub) < sub_bs
    need_partial_min_p = 0 < len(active_min_p_sub) < sub_bs

    packed: list[int] = []
    t_count = len(temp_only_idx) if include_temp_idx else 0
    if t_count:
        packed.extend(temp_only_idx)
    s_start = len(packed)
    s_count = len(sparse_topk_idx) if sparse_topk_idx else 0
    if s_count and sparse_topk_idx is not None:
        packed.extend(sparse_topk_idx)
    r_start = len(packed)
    r_count = len(trunc_idx) if include_trunc_idx else 0
    if r_count:
        packed.extend(trunc_idx)
    p_start = len(packed)
    if need_partial_top_p:
        packed.extend(active_top_p_sub)
    k_start = len(packed)
    if need_partial_top_k:
        packed.extend(active_top_k_sub)
    m_start = len(packed)
    if need_partial_min_p:
        packed.extend(active_min_p_sub)

    if not packed:
        return None, None, None, None, None, None, None, None, None

    staged = async_h2d(packed, dtype=torch.int64, device=device)
    temp_idx_gpu = staged[:t_count] if t_count else None
    sparse_idx_gpu = staged[s_start : s_start + s_count] if s_count else None
    trunc_idx_gpu = staged[r_start : r_start + r_count] if r_count else None
    arange_w = _get_verify_row_offsets(verify_num_draft_tokens, device)

    def _expand_sub(start: int, count: int):
        if count == 0:
            return None, None
        req_gpu = staged[start : start + count]
        row_gpu = (req_gpu[:, None] * verify_num_draft_tokens + arange_w).reshape(-1)
        return req_gpu, row_gpu

    top_p_req_gpu, top_p_row_gpu = (
        _expand_sub(p_start, len(active_top_p_sub))
        if need_partial_top_p
        else (None, None)
    )
    top_k_req_gpu, top_k_row_gpu = (
        _expand_sub(k_start, len(active_top_k_sub))
        if need_partial_top_k
        else (None, None)
    )
    min_p_req_gpu, min_p_row_gpu = (
        _expand_sub(m_start, len(active_min_p_sub))
        if need_partial_min_p
        else (None, None)
    )
    return (
        temp_idx_gpu,
        sparse_idx_gpu,
        trunc_idx_gpu,
        top_p_req_gpu,
        top_p_row_gpu,
        top_k_req_gpu,
        top_k_row_gpu,
        min_p_req_gpu,
        min_p_row_gpu,
    )


def _run_blockwise_on_subset(
    *,
    sub_idx_gpu: torch.Tensor,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    whole_draft_logits: Optional[torch.Tensor],
    sampling_info,
    draft_block: DraftBlockResult,
    cutoff_verify_lens: Optional[torch.Tensor],
    rejection_noise: RejectionNoise,
    verify_num_draft_tokens: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del verify_num_draft_tokens, device
    raw_d_temps = (
        sampling_info.temperatures
        if draft_block.temperatures is None
        else draft_block.temperatures
    )
    return BlockwiseRejection.execute(
        candidates=candidates,
        target_logits=target_logits,
        draft_logits=whole_draft_logits,
        target_temperatures=sampling_info.temperatures,
        draft_temperatures=raw_d_temps,
        noise=rejection_noise,
        cutoff_verify_lens=cutoff_verify_lens,
        req_indices=sub_idx_gpu,
    )


def _accept_fast_mixed_partitioned(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_block: DraftBlockResult,
    sampling_info,
    gamma: int,
    verify_num_draft_tokens: int,
    cutoff_verify_lens: Optional[torch.Tensor],
    rejection_noise: RejectionNoise,
    reqs,
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Zero-sync mixed-batch partitioned rejection where each row runs at most once."""
    if (
        sampling_info is None
        or getattr(sampling_info, "sampling_seeds", None) is not None
    ):
        return None
    bs = int(candidates.shape[0])
    if bs <= 0 or len(reqs) != bs:
        return None
    vocab_size = int(target_logits.shape[-1])
    classified = _classify_mixed_verify_reqs(reqs, vocab_size=vocab_size)
    if classified is None:
        return None
    (
        has_greedy,
        temp_only_idx,
        trunc_idx,
        trunc_top_ks,
        trunc_active_top_p_sub,
        trunc_active_top_k_sub,
        trunc_active_min_p_sub,
    ) = classified
    num_temp_only = len(temp_only_idx)

    if has_greedy and (
        not sampling_info.facts.any_greedy or draft_block.greedy_mask is None
    ):
        return None

    sub_need_top_p = len(trunc_active_top_p_sub) > 0
    sub_need_top_k = len(trunc_active_top_k_sub) > 0
    sub_need_min_p = len(trunc_active_min_p_sub) > 0
    if (
        (sub_need_top_p and getattr(sampling_info, "top_ps", None) is None)
        or (sub_need_top_k and getattr(sampling_info, "top_ks", None) is None)
        or (sub_need_min_p and getattr(sampling_info, "min_ps", None) is None)
    ):
        return None

    # Mixed full-vocab / small-k rows can alternate between a dense graph and
    # eager verification. Both must keep every token tied at the kth pivot unless
    # independent small-k partitioning is enabled with non-deterministic renorm.
    min_p_set = set(trunc_active_min_p_sub)
    small_k_positions = [
        pos
        for pos, tk in enumerate(trunc_top_ks)
        if 1 < tk <= MAX_SPARSE_TOPK and tk < vocab_size and pos not in min_p_set
    ]
    small_k_rows = len(small_k_positions)
    mixed_small_k = 0 < small_k_rows < num_temp_only + len(trunc_idx)
    allow_mixed_sparse = (
        small_k_rows == len(trunc_idx)
        and _mixed_sparse_accept_graph_enabled()
        and _renorm_nondeterministic()
    )
    independent_small_k = (
        small_k_rows > 0 and _independent_small_k_partition_enabled()
    )
    sparse_idx: list[int] = []
    sparse_max_k = 0
    sparse_need_top_p = False
    keep_top_k_ties = mixed_small_k
    if (
        small_k_rows
        and _renorm_nondeterministic()
        and (not mixed_small_k or allow_mixed_sparse or independent_small_k)
        and _sparse_topk_verify_enabled(
            target_logits=target_logits, vocab_size=vocab_size, draft_block=draft_block
        )
    ):
        if small_k_rows == len(trunc_idx):
            sparse_idx, trunc_idx = trunc_idx, []
            sparse_max_k = max(trunc_top_ks)
            sparse_need_top_p = sub_need_top_p
            trunc_top_ks = []
            trunc_active_top_p_sub = []
            trunc_active_top_k_sub = []
            trunc_active_min_p_sub = []
            sub_need_top_p = False
            sub_need_top_k = False
            sub_need_min_p = False
            keep_top_k_ties = False
        else:
            small_k_pos_set = set(small_k_positions)
            top_p_pos_set = set(trunc_active_top_p_sub)
            top_k_pos_set = set(trunc_active_top_k_sub)
            new_trunc_idx: list[int] = []
            new_trunc_top_ks: list[int] = []
            new_active_top_p_sub: list[int] = []
            new_active_top_k_sub: list[int] = []
            new_active_min_p_sub: list[int] = []
            sparse_top_ks: list[int] = []
            for pos, (req_i, tk) in enumerate(zip(trunc_idx, trunc_top_ks)):
                if pos in small_k_pos_set:
                    sparse_idx.append(req_i)
                    sparse_top_ks.append(tk)
                    if pos in top_p_pos_set:
                        sparse_need_top_p = True
                else:
                    new_pos = len(new_trunc_idx)
                    new_trunc_idx.append(req_i)
                    new_trunc_top_ks.append(tk)
                    if pos in top_p_pos_set:
                        new_active_top_p_sub.append(new_pos)
                    if pos in top_k_pos_set:
                        new_active_top_k_sub.append(new_pos)
                    if pos in min_p_set:
                        new_active_min_p_sub.append(new_pos)
            sparse_max_k = max(sparse_top_ks)
            trunc_idx = new_trunc_idx
            trunc_top_ks = new_trunc_top_ks
            trunc_active_top_p_sub = new_active_top_p_sub
            trunc_active_top_k_sub = new_active_top_k_sub
            trunc_active_min_p_sub = new_active_min_p_sub
            sub_need_top_p = len(trunc_active_top_p_sub) > 0
            sub_need_top_k = len(trunc_active_top_k_sub) > 0
            sub_need_min_p = len(trunc_active_min_p_sub) > 0
            keep_top_k_ties = False

    num_sparse = len(sparse_idx)
    k = len(trunc_idx)
    device = target_logits.device

    # Case 1: zero dense-truncated AND zero sparse-topk requests.
    if k == 0 and num_sparse == 0:
        if num_temp_only == 0:
            # 100% greedy batch: SelectMixedAccept + AcceptGreedy fills all rows.
            return (
                torch.zeros(bs, dtype=torch.int32, device=device),
                torch.zeros(bs, dtype=torch.int64, device=device),
                torch.zeros(bs, dtype=torch.int32, device=device),
            )
        _note_blockwise_rejection()
        whole_draft_logits = (
            None
            if draft_block.greedy_draft
            else _whole_vocab_logits(draft_block, vocab_size)
        )
        if not has_greedy:
            raw_d_temps = (
                sampling_info.temperatures
                if draft_block.temperatures is None
                else draft_block.temperatures
            )
            return BlockwiseRejection.execute(
                candidates=candidates,
                target_logits=target_logits,
                draft_logits=whole_draft_logits,
                target_temperatures=sampling_info.temperatures,
                draft_temperatures=raw_d_temps,
                noise=rejection_noise,
                cutoff_verify_lens=cutoff_verify_lens,
            )
        temp_idx_gpu = async_h2d(temp_only_idx, dtype=torch.int64, device=device)
        t_len, t_bonus, t_trim = _run_blockwise_on_subset(
            sub_idx_gpu=temp_idx_gpu,
            candidates=candidates,
            target_logits=target_logits,
            whole_draft_logits=whole_draft_logits,
            sampling_info=sampling_info,
            draft_block=draft_block,
            cutoff_verify_lens=cutoff_verify_lens,
            rejection_noise=rejection_noise,
            verify_num_draft_tokens=verify_num_draft_tokens,
            device=device,
        )
        out_len = torch.zeros(bs, dtype=t_len.dtype, device=device)
        out_bonus = torch.zeros(bs, dtype=t_bonus.dtype, device=device)
        out_trim = torch.zeros(bs, dtype=t_trim.dtype, device=device)
        out_len.index_copy_(0, temp_idx_gpu, t_len)
        out_bonus.index_copy_(0, temp_idx_gpu, t_bonus)
        out_trim.index_copy_(0, temp_idx_gpu, t_trim)
        return out_len, out_bonus, out_trim

    # Case 2: all requests in the batch are dense-truncated (k == bs, num_sparse == 0).
    if k == bs:
        sub_max_top_k = max(max(trunc_top_ks), 1)
        sub_uniform_top_k = (
            trunc_top_ks[0] if trunc_top_ks.count(trunc_top_ks[0]) == k else None
        )
        draft_input_sub = SimpleNamespace(
            max_top_k=sub_max_top_k,
            uniform_top_k_value=sub_uniform_top_k,
        )
        (
            _,
            _,
            _,
            top_p_req_gpu,
            top_p_row_gpu,
            top_k_req_gpu,
            top_k_row_gpu,
            min_p_req_gpu,
            min_p_row_gpu,
        ) = _stage_sub_indices_h2d(
            temp_only_idx,
            trunc_idx,
            trunc_active_top_p_sub,
            trunc_active_top_k_sub,
            trunc_active_min_p_sub,
            sub_bs=bs,
            verify_num_draft_tokens=verify_num_draft_tokens,
            device=device,
            include_temp_idx=False,
            include_trunc_idx=False,
        )
        sampling_info_all = SimpleNamespace(
            keep_top_k_ties=keep_top_k_ties,
            temperatures=sampling_info.temperatures,
            top_ps=getattr(sampling_info, "top_ps", None),
            top_ks=getattr(sampling_info, "top_ks", None),
            min_ps=getattr(sampling_info, "min_ps", None),
            facts=SamplingFacts(
                all_greedy=False,
                any_greedy=False,
                need_top_p=sub_need_top_p,
                need_top_k=sub_need_top_k,
                need_min_p=sub_need_min_p,
                max_top_k=sub_max_top_k if sub_need_top_k else None,
            ),
            sampling_seeds=None,
            _active_row_stride=verify_num_draft_tokens,
            _active_top_p_req_indices=top_p_req_gpu,
            _active_top_p_row_indices=top_p_row_gpu,
            _active_top_k_req_indices=top_k_req_gpu,
            _active_top_k_row_indices=top_k_row_gpu,
            _active_min_p_req_indices=min_p_req_gpu,
            _active_min_p_row_indices=min_p_row_gpu,
        )
        return _execute_accept_sampling(
            candidates=candidates,
            target_logits=target_logits,
            draft_probs=_draft_probs(draft_block, vocab_size, device),
            sampling_info=sampling_info_all,
            draft_input=draft_input_sub,
            gamma=gamma,
            verify_num_draft_tokens=verify_num_draft_tokens,
            cutoff_verify_lens=cutoff_verify_lens,
            block_verification=False,
        )

    # Case 3: general disjoint 4-way partition (greedy | temp_only | sparse_topk | dense_trunc).
    (
        temp_idx_gpu,
        sparse_idx_gpu,
        trunc_idx_gpu,
        top_p_req_gpu,
        top_p_row_gpu,
        top_k_req_gpu,
        top_k_row_gpu,
        min_p_req_gpu,
        min_p_row_gpu,
    ) = _stage_sub_indices_h2d(
        temp_only_idx,
        trunc_idx,
        trunc_active_top_p_sub,
        trunc_active_top_k_sub,
        trunc_active_min_p_sub,
        sub_bs=k,
        verify_num_draft_tokens=verify_num_draft_tokens,
        device=device,
        include_temp_idx=(num_temp_only > 0),
        include_trunc_idx=(k > 0),
        sparse_topk_idx=sparse_idx if num_sparse > 0 else None,
    )
    arange_w = _get_verify_row_offsets(verify_num_draft_tokens, device)

    whole_draft_logits = None
    if (num_temp_only > 0 or num_sparse > 0) and not draft_block.greedy_draft:
        whole_draft_logits = _whole_vocab_logits(draft_block, vocab_size)

    temp_result = None
    if num_temp_only > 0:
        assert temp_idx_gpu is not None
        _note_blockwise_rejection()
        temp_result = _run_blockwise_on_subset(
            sub_idx_gpu=temp_idx_gpu,
            candidates=candidates,
            target_logits=target_logits,
            whole_draft_logits=whole_draft_logits,
            sampling_info=sampling_info,
            draft_block=draft_block,
            cutoff_verify_lens=cutoff_verify_lens,
            rejection_noise=rejection_noise,
            verify_num_draft_tokens=verify_num_draft_tokens,
            device=device,
        )

    sparse_result = None
    if num_sparse > 0:
        assert sparse_idx_gpu is not None
        _note_blockwise_rejection()
        sparse_row_idx = (
            sparse_idx_gpu[:, None] * verify_num_draft_tokens + arange_w
        ).reshape(-1)
        raw_d_temps = (
            sampling_info.temperatures
            if draft_block.temperatures is None
            else draft_block.temperatures
        )
        sparse_result = SparseTopKRejection.execute(
            candidates=candidates,
            target_logits=target_logits,
            draft_logits=whole_draft_logits,
            target_temperatures=sampling_info.temperatures,
            draft_temperatures=raw_d_temps,
            top_ks=sampling_info.top_ks,
            top_ps=getattr(sampling_info, "top_ps", None),
            req_indices=sparse_idx_gpu,
            target_row_indices=sparse_row_idx,
            max_top_k=sparse_max_k,
            need_top_p=sparse_need_top_p,
            noise=rejection_noise,
            cutoff_verify_lens=cutoff_verify_lens,
        )

    trunc_result = None
    if k > 0:
        assert trunc_idx_gpu is not None
        sub_max_top_k = max(max(trunc_top_ks), 1)
        sub_uniform_top_k = (
            trunc_top_ks[0] if trunc_top_ks.count(trunc_top_ks[0]) == k else None
        )
        draft_input_sub = SimpleNamespace(
            max_top_k=sub_max_top_k,
            uniform_top_k_value=sub_uniform_top_k,
        )
        target_row_idx = (
            trunc_idx_gpu[:, None] * verify_num_draft_tokens + arange_w
        ).reshape(-1)
        candidates_sub = candidates.index_select(0, trunc_idx_gpu)
        target_logits_sub = target_logits.index_select(0, target_row_idx)

        draft_tokens_all = getattr(draft_block, "draft_tokens", None)
        draft_tokens_sub = (
            candidates_sub[:, 1:]
            if draft_tokens_all is None
            else draft_tokens_all.index_select(0, trunc_idx_gpu)
        )
        if draft_block.greedy_draft:
            corrected_logits_sub = None
            vocab_shard_sub = None
            draft_temps_sub = None
        else:
            if whole_draft_logits is not None:
                corrected_logits_sub = whole_draft_logits.index_select(0, trunc_idx_gpu)
                vocab_shard_sub = None
            else:
                corrected_logits_sub = draft_block.corrected_logits.index_select(
                    0, trunc_idx_gpu
                )
                vocab_shard_sub = getattr(draft_block, "vocab_shard", None)
            draft_temps_sub = draft_block.temperatures.index_select(0, trunc_idx_gpu)

        draft_block_sub = SimpleNamespace(
            draft_tokens=draft_tokens_sub,
            corrected_logits=corrected_logits_sub,
            greedy_mask=(
                None
                if draft_block.greedy_mask is None
                else draft_block.greedy_mask.index_select(0, trunc_idx_gpu)
            ),
            temperatures=draft_temps_sub,
            greedy_draft=draft_block.greedy_draft,
            vocab_shard=vocab_shard_sub,
        )
        cutoff_verify_lens_sub = (
            None
            if cutoff_verify_lens is None
            else cutoff_verify_lens.to(device=device).index_select(0, trunc_idx_gpu)
        )
        sampling_info_sub = SimpleNamespace(
            keep_top_k_ties=keep_top_k_ties,
            temperatures=sampling_info.temperatures.index_select(0, trunc_idx_gpu),
            top_ps=(
                None
                if getattr(sampling_info, "top_ps", None) is None
                else sampling_info.top_ps.index_select(0, trunc_idx_gpu)
            ),
            top_ks=(
                None
                if getattr(sampling_info, "top_ks", None) is None
                else sampling_info.top_ks.index_select(0, trunc_idx_gpu)
            ),
            min_ps=(
                None
                if getattr(sampling_info, "min_ps", None) is None
                else sampling_info.min_ps.index_select(0, trunc_idx_gpu)
            ),
            facts=SamplingFacts(
                all_greedy=False,
                any_greedy=False,
                need_top_p=sub_need_top_p,
                need_top_k=sub_need_top_k,
                need_min_p=sub_need_min_p,
                max_top_k=sub_max_top_k if sub_need_top_k else None,
            ),
            sampling_seeds=None,
            _active_row_stride=verify_num_draft_tokens,
            _active_top_p_req_indices=top_p_req_gpu,
            _active_top_p_row_indices=top_p_row_gpu,
            _active_top_k_req_indices=top_k_req_gpu,
            _active_top_k_row_indices=top_k_row_gpu,
            _active_min_p_req_indices=min_p_req_gpu,
            _active_min_p_row_indices=min_p_row_gpu,
        )
        trunc_result = _execute_accept_sampling(
            candidates=candidates_sub,
            target_logits=target_logits_sub,
            draft_probs=_draft_probs(draft_block_sub, vocab_size, device),
            sampling_info=sampling_info_sub,
            draft_input=draft_input_sub,
            gamma=gamma,
            verify_num_draft_tokens=verify_num_draft_tokens,
            cutoff_verify_lens=cutoff_verify_lens_sub,
            block_verification=False,
        )

    correct_len = torch.zeros(bs, dtype=torch.int32, device=device)
    bonus = torch.zeros(bs, dtype=torch.int64, device=device)
    cap_trim_lens = torch.zeros(bs, dtype=torch.int32, device=device)

    if temp_result is not None and temp_idx_gpu is not None:
        t_len, t_bonus, t_trim = temp_result
        correct_len.index_copy_(0, temp_idx_gpu, t_len.to(correct_len.dtype))
        bonus.index_copy_(0, temp_idx_gpu, t_bonus.to(bonus.dtype))
        cap_trim_lens.index_copy_(0, temp_idx_gpu, t_trim.to(cap_trim_lens.dtype))

    if sparse_result is not None and sparse_idx_gpu is not None:
        s_len, s_bonus, s_trim = sparse_result
        correct_len.index_copy_(0, sparse_idx_gpu, s_len.to(correct_len.dtype))
        bonus.index_copy_(0, sparse_idx_gpu, s_bonus.to(bonus.dtype))
        cap_trim_lens.index_copy_(0, sparse_idx_gpu, s_trim.to(cap_trim_lens.dtype))

    if trunc_result is not None and trunc_idx_gpu is not None:
        r_len, r_bonus, r_trim = trunc_result
        correct_len.index_copy_(0, trunc_idx_gpu, r_len.to(correct_len.dtype))
        bonus.index_copy_(0, trunc_idx_gpu, r_bonus.to(bonus.dtype))
        cap_trim_lens.index_copy_(0, trunc_idx_gpu, r_trim.to(cap_trim_lens.dtype))

    return correct_len, bonus, cap_trim_lens


def accept_draft_tokens(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_block: DraftBlockResult,
    sampling_info,
    draft_input: DFlashDraftInputV2,
    gamma: int,
    verify_num_draft_tokens: int,
    cutoff_layout: Optional[RaggedVerifyLayout] = None,
    block_verification: bool = False,
    rejection_noise: Optional[RejectionNoise] = None,
    reqs=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    greedy_mask = draft_block.greedy_mask
    cutoff_verify_lens = None if cutoff_layout is None else cutoff_layout.verify_lens
    if sampling_info.facts.all_greedy:
        return AcceptGreedy.execute(
            candidates=candidates,
            target_logits=target_logits,
            verify_num_draft_tokens=verify_num_draft_tokens,
            cutoff_verify_lens=cutoff_verify_lens,
        )
    if _accepts_on_shards(draft_block, sampling_info.facts, block_verification):
        # Block-wise rejection scans the whole draft vocab. This kernel is the
        # same chain rule and reads the draft logits on the local shard.
        shard = draft_block.vocab_shard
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
                None if draft_block.greedy_draft else draft_block.corrected_logits
            ),
            target_temperatures=sampling_info.temperatures,
            draft_temperatures=draft_block.temperatures,
            noise=rejection_noise,
            cutoff_verify_lens=cutoff_verify_lens,
        )
    else:
        sampled = None
        if (
            _fast_mixed_verify_on()
            and reqs is not None
            and rejection_noise is not None
            and not block_verification
            and sampling_info.facts.truncates
        ):
            sampled = _accept_fast_mixed_partitioned(
                candidates=candidates,
                target_logits=target_logits,
                draft_block=draft_block,
                sampling_info=sampling_info,
                gamma=gamma,
                verify_num_draft_tokens=verify_num_draft_tokens,
                cutoff_verify_lens=cutoff_verify_lens,
                rejection_noise=rejection_noise,
                reqs=reqs,
            )
        if sampled is None:
            sampled = _execute_accept_sampling(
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
