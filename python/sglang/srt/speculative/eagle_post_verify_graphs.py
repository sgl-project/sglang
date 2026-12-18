# SPDX-License-Identifier: Apache-2.0
"""SGLang's post-verify CUDA graphs for the EAGLE verify
(SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH): sampling and acceptance, the commit
outputs and, on a side stream, the mamba state commit, for every batch a graph can
reproduce; any other batch runs SGLang's eager path."""

from __future__ import annotations

import logging
import os
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Optional

import torch

from sglang.kernels.ops.memory.small_field_copy import SmallFieldCopyPlan
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_sm107_tep
from sglang.srt.speculative import perfll_step2, post_verify_late_join
from sglang.srt.utils import host_trace

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch

logger = logging.getLogger(__name__)

# Eager rounds per post-verify key before its graphs are captured.
_NUM_WARMUP = 2
_FUSED_BS1_ACCEPT = envs.SGLANG_GREEDY_DRAFT_FASTPATH.get()
# XORed into the server seed so these draws differ from other samplers'.
_SIM_ACC_LEN_DOMAIN = 0x0F3D6B8C2A915E47
# Arbitrary bound on post-verify graph sets (key x verify logits buffer); a batch
# past it runs SGLang's eager path (SGLANG_POST_VERIFY_MAX_GRAPH_KEYS, default 64).
_MAX_POST_VERIFY_STATES = post_verify_late_join.max_graph_keys()
# SGLANG_Q35MF_MKH_N3C: a round's inputs and its forced length staged in one launch.
_ONE_LAUNCH_LOAD = envs.SGLANG_Q35MF_MKH_N3C.get()
_SHARDED_VERIFY = envs.SGLANG_Q35MF_SHARDED_VERIFY.get()
_SIM_PREDRAW = envs.SGLANG_PERFLL_HOST_SIM_PREDRAW.get()
# SGLANG_PERFLL_STEP5A_BONUS_I64: the bonus tokens in the dtype the relay and the next draft read
_BONUS_DTYPE = torch.int64 if envs.SGLANG_PERFLL_STEP5A_BONUS_I64.get() else torch.int32
# SGLANG_PERFLL_STEP5A_SEQ_LENS: a batch's lengths may be a slot's new_seq_lens output
_STAGED_SEQ_LENS = envs.SGLANG_PERFLL_STEP5A_SEQ_LENS.get()
# TSEL2 S0 (SGLANG_TSEL2_PRESTAGE, Rubin TEP default): a replayable round's staging copy is enqueued before the
# verify forward on a staging stream, so it runs during the verify instead of between the verify and post-verify graphs
_PRESTAGE = envs.SGLANG_TSEL2_PRESTAGE.get()
_H2_WHY: set = set()


def simulated_acc_len_generator(seed: int) -> torch.Generator:
    """The forced acceptance lengths' generator (SGLANG_SIMULATE_ACC_LEN), seeded
    alike on every rank from the server seed."""
    return torch.Generator().manual_seed(
        (int(seed) ^ _SIM_ACC_LEN_DOMAIN) & 0x7FFFFFFFFFFFFFFF
    )


class EaglePostVerifyGraphs:
    """The verify's post-section in SGLang's own CUDA graphs, one set per key: batch
    size, sampling mode, forced acceptance, tracking and the verify logits buffer."""

    def __init__(self, *, target_worker: Any, simulated_acc_len_rng: torch.Generator):
        self._target_worker = target_worker
        # SGLANG_PST_SPEC_EXTEND_LAYOUT: the draft extend's layout in the commit-outputs launch
        self._extend_layout = envs.SGLANG_PST_SPEC_EXTEND_LAYOUT.get()
        self._extend_mrope = (
            self._extend_layout and target_worker.model_runner.model_config.model_is_mrope
        )
        self._graphs = _PostVerifyGraphs(
            body=self._body,
            commit=self._commit,
            sim_rng=simulated_acc_len_rng,
        )
        # SGLANG_PERFLL_STEP2 >= 2: the post-verify graph also stages the next round's draft
        # inputs (enable_step2); next_draft is the staging of the last round run here
        self._step2: Optional[SimpleNamespace] = None
        self.next_draft = None
        # Greedy draft fast path (enable_rs_d1): the graph also writes the draft extend runner's
        # inputs, which then ride at the end of the draft-extend outputs
        self._rs_d1: Optional[SimpleNamespace] = None
        # TSEL2 S0: partial key (no verify output pointers) -> the full key of the last run() with it
        self._full_keys: dict = {}
        # GLUE5 (worker-set): (batch, slot, main_done) -> composed launch for this round, or None
        self.g5_hook: Optional[Callable] = None
        # Q10H2 (worker-set): the draft graphs' static draft-probs buffer, which an RS batch's graphs read in place
        self.h2_probs: Optional[torch.Tensor] = None
        self._h2_counts: dict = {}  # q38_ab arm -> [graph rounds with draft probs, other graph rounds, eager]
        if _BONUS_DTYPE is torch.int64:
            logger.info(
                "PERF-LL step5a: the post-verify graph writes the bonus tokens as int64"
            )

    def enable_step2(
        self,
        *,
        num_steps: int,
        window: int,
        seq_len_fill_value: int,
        mrope: bool,
        req_to_token: torch.Tensor,
        runner_buffers: Any = None,
    ) -> None:
        """``runner_buffers``: the draft graph runner's static inputs, which the staging
        then writes in place (mode 3)."""
        self._step2 = SimpleNamespace(
            num_steps=num_steps,
            window=window,
            seq_len_fill_value=seq_len_fill_value,
            mrope=mrope,
            req_to_token=req_to_token,
            runner_buffers=runner_buffers,
        )

    def enable_rs_d1(
        self,
        *,
        runner: Any,
        req_to_token: torch.Tensor,
        published_seq_lens: torch.Tensor,
    ) -> None:
        """Greedy draft fast path: for a batch size the draft extend graph ``runner`` captured as
        it is (up to SGLANG_PERFLL_RS_D1_MAX_BS), the graph also writes that runner's static
        inputs (the hidden rows on a branch beside the accept chain) and publishes the new lengths
        to ``published_seq_lens``."""
        max_bs = envs.SGLANG_PERFLL_RS_D1_MAX_BS.get()
        self._rs_d1 = SimpleNamespace(
            buffers=runner.buffers,
            batch_sizes=frozenset(
                bs for bs in runner.capture_bs if max_bs <= 0 or bs <= max_bs
            ),
            width=runner.captured_req_width,
            req_to_token=req_to_token,
            published_seq_lens=published_seq_lens,
            hidden_stream=None,
        )

    def prestage(
        self,
        *,
        batch: ScheduleBatch,
        verify_input: Any,
        can_run_cuda_graph: bool,
        max_top_k: Optional[int] = None,
    ) -> None:
        """TSEL2 S0: called just before the verify forward is enqueued. For a key whose next slot already replays,
        stage this round's inputs now (see _PostVerifyGraphs.prestage); run() then only waits for the copy. The key
        reads logits_output for a logprob batch on vocab shards (old path) and for the verify output pointers: those
        come from the last run() with the same partial key; run() drops a prestage whose key turns out different."""
        if not _PRESTAGE or (_SHARDED_VERIFY and batch.return_logprob):
            return
        part = self._key(batch, verify_input, None, can_run_cuda_graph, max_top_k)
        key = None if part is None else self._full_keys.get(part)
        if key is not None:
            self._graphs.prestage(
                key=key,
                inputs=_post_verify_inputs(batch, verify_input),
                sim_max_len=verify_input.max_tree_depth,
            )

    def run(
        self,
        *,
        batch: ScheduleBatch,
        verify_input: Any,
        logits_output: Any,
        can_run_cuda_graph: bool,
        max_top_k: Optional[int] = None,
    ) -> Optional[tuple]:
        """(predict, accept_lens, accept_index, new_seq_lens, bonus_tokens,
        draft-extend inputs) from the post-verify graphs, or None when SGLang's
        sampling and commit run eagerly. max_top_k: the compact top-k branch's
        support (compact_verify_max_top_k), None for the dense branch."""
        self.join()
        self.next_draft = None
        key = self._key(
            batch, verify_input, logits_output, can_run_cuda_graph, max_top_k
        )
        if self.h2_probs is not None and not batch.forward_mode.is_idle():
            self._h2_count(key is not None, verify_input, batch)
        if key is None:
            return None
        if _PRESTAGE:
            self._full_keys[_partial_key(key)] = key
        outputs = self._graphs.run(
            key=key,
            inputs=_post_verify_inputs(batch, verify_input),
            make_slot=lambda staged: self._make_slot(
                staged, batch, verify_input, logits_output, max_top_k
            ),
            sim_max_len=verify_input.max_tree_depth,
            g5=None if self.g5_hook is None else (lambda slot, done: self.g5_hook(batch, slot, done)),
        )
        if outputs is not None:
            self.next_draft = self._graphs.last_slot.next_draft
        return outputs

    def join(self) -> None:
        """Order the current stream after the last side-stream mamba state commit; the
        worker calls it once the draft extend is enqueued."""
        self._graphs.join()

    def enable_pool_presize(self) -> None:
        """With the late join active: presize the graph pool at its first capture."""
        self._graphs.presize = self._pool_presize_bytes

    def _pool_presize_bytes(self, slot: SimpleNamespace) -> int:
        """The scratch of the largest batch a verify graph replays; runs once, before the pool's first capture."""
        post_verify_late_join.release_cached_blocks()
        graph_sizes = self._target_worker.model_runner.decode_cuda_graph_capture_bs
        return post_verify_late_join.presize_bytes(
            max_requests=max([slot.num_requests, *graph_sizes]),
            tokens_per_request=slot.tokens_per_request,
            vocab=slot.logits.shape[-1],
            free_bytes=torch.cuda.mem_get_info()[0],
        )

    def _key(
        self,
        batch: ScheduleBatch,
        verify_input: Any,
        logits_output: Any,
        can_run_cuda_graph: bool,
        max_top_k: Optional[int] = None,
    ) -> Optional[tuple]:
        from sglang.srt.speculative.spec_utils import SIMULATE_ACC_LEN

        info = batch.sampling_info
        watermark = self._target_worker.model_runner.watermark_state
        if (
            not can_run_cuda_graph
            or batch.forward_mode.is_idle()
            or verify_input.topk != 1
            or batch.has_grammar
            or batch.hisparse_coordinator is not None
            or (
                verify_input.draft_probs is not None
                and not self._h2_takes(verify_input.draft_probs)
            )
            or info.acc_additive_penalties is not None
            or info.acc_scaling_penalties is not None
            or info.logit_bias is not None
            or info.sampling_seed is not None
            or info.need_min_p_sampling
            or (watermark is not None and info.has_watermark_candidates)
            # compute_spec_logprobs reads the gathered logits off logits_output
            or (
                _SHARDED_VERIFY
                and batch.return_logprob
                and logits_output.next_token_logits_vocab_shard is not None
            )
        ):
            return None
        return (
            len(batch.seq_lens),
            bool(info.is_all_greedy),
            bool(info.need_top_k_sampling),
            bool(info.need_top_p_sampling),
            max_top_k,
            SIMULATE_ACC_LEN > 0,
            batch.mamba_track_indices is not None,
            verify_input.draft_token_num,
            verify_input.max_tree_depth,
            # A slot that stages the immutable write window cannot be reused by a
            # path without that input (or vice versa).
            verify_input.prepared_out_cache_loc is not None,
            # the graphs read the verify logits in place; a runner may own several
            # (TSEL2 S0: None x3 before the verify forward = the partial key, see _partial_key)
            *(
                (None, None, None)
                if logits_output is None
                else (
                    logits_output.next_token_logits.data_ptr(),
                    (
                        0
                        if logits_output.next_token_topk_ids is None
                        else logits_output.next_token_topk_ids.data_ptr()
                    ),
                    # and with the staged draft extend inputs its hidden rows
                    (
                        logits_output.hidden_states.data_ptr()
                        if self._rs_d1 is not None and logits_output.hidden_states is not None
                        else 0
                    ),
                )
            ),
        ) + (
            # Q10H2: an RS batch's draft probs, read in place from the draft graphs' static buffer
            ()
            if verify_input.draft_probs is None
            else (verify_input.draft_probs.data_ptr(), tuple(verify_input.draft_probs.shape))
        )

    def _h2_takes(self, draft_probs: torch.Tensor) -> bool:
        """Q10H2: draft probs the graphs may read in place: a view at the start of the draft graphs' static buffer
        (stable across rounds), with SGLANG_Q10_SDS on."""
        base = self.h2_probs
        return (
            base is not None
            and envs.SGLANG_Q10_SDS.get()
            and draft_probs.data_ptr() == base.data_ptr()
            and draft_probs.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
            and draft_probs.is_contiguous()
            and draft_probs.dtype == base.dtype
            and draft_probs.shape[1:] == base.shape[1:]
        )

    def _h2_count(self, hit: bool, verify_input: Any, batch: ScheduleBatch) -> None:
        """Q10H2 (RS servers): post-verify graph rounds with / without draft probs and eager rounds per q38_ab arm,
        with the first reason for each eager kind."""
        ab = sys.modules.get("sglang.srt.model_executor.runner_backend.q38_ab")
        arm = ab._cur if ab is not None else 0
        c = self._h2_counts.setdefault(arm, [0, 0, 0])
        dp = verify_input.draft_probs
        c[2 if not hit else 0 if dp is not None else 1] += 1
        if not hit:
            why = (
                "draft probs not in the static buffer (or SGLANG_Q10_SDS off for this arm)"
                if dp is not None and not self._h2_takes(dp)
                else "another key condition (graph size, sampling options, seed, grammar, ...)"
            )
            if why not in _H2_WHY:
                _H2_WHY.add(why)
                logger.info("Q10H2 post-verify eager round: %s (all greedy %s)", why, batch.sampling_info.is_all_greedy)
        n = sum(c)
        if n in (1, 100) or n % 1000 == 0:
            print(f"Q10H2_PV arm={arm} hit_rs {c[0]} hit {c[1]} eager {c[2]}", flush=True)

    def _make_slot(
        self,
        staged: dict[str, torch.Tensor],
        batch: ScheduleBatch,
        verify_input: Any,
        logits_output: Any,
        max_top_k: Optional[int] = None,
    ) -> SimpleNamespace:
        from sglang.srt.runtime_context import mamba_track_grid

        if verify_input.draft_probs is not None:
            from sglang.srt.speculative import q10_sds

            # Q10H2: this slot's graphs read the RS draft probs in place (one line per rank and batch size)
            q10_sds.h2_engaged("pv", bs=len(batch.seq_lens))
        info = batch.sampling_info
        step2 = self._step2
        return SimpleNamespace(
            next_draft=(
                None
                if step2 is None
                else perfll_step2.make_next_draft(
                    num_requests=len(batch.seq_lens),
                    num_steps=step2.num_steps,
                    window=step2.window,
                    mrope=step2.mrope,
                    device=batch.device,
                    runner_buffers=step2.runner_buffers,
                )
            ),
            num_requests=len(batch.seq_lens),
            tokens_per_request=verify_input.draft_token_num,
            max_tree_depth=verify_input.max_tree_depth,
            is_all_greedy=bool(info.is_all_greedy),
            need_top_k=bool(info.need_top_k_sampling),
            need_top_p=bool(info.need_top_p_sampling),
            max_top_k=max_top_k,
            logits=logits_output.next_token_logits,
            topk_ids=logits_output.next_token_topk_ids,
            vocab_shard=(
                logits_output.next_token_logits_vocab_shard if _SHARDED_VERIFY else None
            ),
            staged=staged,
            device=batch.device,
            forward_mode=batch.forward_mode,
            tree_cache=batch.tree_cache,
            track_interval=(
                mamba_track_grid(batch.tree_cache.page_size)
                if batch.mamba_track_indices is not None
                else 0
            ),
            extend_inputs=(
                None
                if self._rs_d1 is None
                or "write_window" not in staged
                else self._extend_inputs_for(
                    num_requests=len(batch.seq_lens),
                    width=verify_input.draft_token_num,
                    hidden=logits_output.hidden_states,
                    tracked=batch.mamba_track_indices is not None,
                )
            ),
            hidden=None if self._rs_d1 is None else logits_output.hidden_states,
            draft_probs=verify_input.draft_probs,
        )

    def _extend_inputs_for(
        self, *, num_requests: int, width: int, hidden: Any, tracked: bool
    ) -> Optional[perfll_step2.DraftExtendInputs]:
        """The draft extend runner's input views this key's graph writes (greedy draft fast path),
        or None: only for a size the runner replays unpadded, with every input it copies."""
        rs = self._rs_d1
        if (
            num_requests not in rs.batch_sizes
            or width != rs.width
            or hidden is None
            or rs.buffers.hidden_states is None
            or hidden.shape != (num_requests * width, rs.buffers.hidden_states.shape[1])
            or hidden.dtype != rs.buffers.hidden_states.dtype
            or tracked != (rs.buffers.mamba_track_indices is not None)
        ):
            logger.info(
                "PERF-LL rs-d1: the post-verify graph for %d requests leaves the draft "
                "extend's inputs to its runner",
                num_requests,
            )
            return None
        return perfll_step2.make_draft_extend_inputs(
            runner_buffers=rs.buffers,
            num_requests=num_requests,
            width=width,
            mrope=self._extend_mrope,
            published_seq_lens=rs.published_seq_lens,
        )

    def _body(self, slot: SimpleNamespace) -> tuple:
        """Sampling and acceptance, then the commit outputs; recorded in SGLang's
        post-verify graph."""
        from sglang.kernels.ops.speculative.eagle import prepare_verify_commit_outputs

        extend = slot.extend_inputs
        if extend is not None:
            # the hidden rows do not wait for the acceptance: a branch beside the accept chain
            if self._rs_d1.hidden_stream is None:
                self._rs_d1.hidden_stream = torch.cuda.Stream()
            main, hidden_stream = torch.cuda.current_stream(), self._rs_d1.hidden_stream
            hidden_stream.wait_stream(main)
            with torch.cuda.stream(hidden_stream):
                extend.hidden_states.copy_(slot.hidden)
        # Rubin TEP: one request whose K1 ran defers chain_accept(finish) to K2, which also writes the commit
        # outputs (with the staged draft extend inputs, the extend runner's inputs too) and the next draft's window
        pending = (
            {}
            if slot.num_requests == 1
            and slot.tokens_per_request
            and self._extend_layout
            and is_sm107_tep()
            else None
        )
        predict, accept_lens, accept_index = _sample(slot, pending)
        s1 = bool(pending)
        if s1:
            from sglang.srt.speculative import sharded_topk_race as race

            accept_lens, accept_index = race.s1_k2_outputs(pending)
            commit_launch, window_launch = [], []
        commit = lambda p, ai, al, la: prepare_verify_commit_outputs(  # noqa: E731
            p,
            ai,
            al,
            slot.staged["seq_lens"],
            num_draft_tokens=slot.tokens_per_request,
            mamba_track_interval=slot.track_interval,
            extend_layout=self._extend_layout,
            extend_mrope=self._extend_mrope,
            bonus_dtype=_BONUS_DTYPE,
            launch_args=la,
            **(
                {}
                if extend is None
                else dict(
                    runner_inputs=extend,
                    req_pool_indices=slot.staged["req_pool_indices"],
                    track_indices=slot.staged.get("track_indices"),
                    runner_write_window=slot.staged["write_window"],
                )
            ),
        )
        stage = lambda nsl, la: perfll_step2.stage_next_draft(  # noqa: E731
            slot.next_draft,
            req_pool_indices=slot.staged["req_pool_indices"],
            new_seq_lens=nsl,
            req_to_token=self._step2.req_to_token,
            num_steps=self._step2.num_steps,
            window=self._step2.window,
            seq_len_fill_value=self._step2.seq_len_fill_value,
            launch_args=la,
        )
        new_seq_lens, bonus_tokens, commit_steps, draft_extend_inputs = commit(
            predict, accept_index, accept_lens, commit_launch if s1 else None
        )
        if slot.next_draft is not None:
            stage(new_seq_lens, window_launch if s1 else None)
        if s1:
            race.s1_k2(
                pending,
                accept_lens,
                accept_index,
                commit_launch[0],
                window_launch[0] if window_launch else None,
            )
        if extend is not None:
            main.wait_stream(hidden_stream)
            draft_extend_inputs = (*draft_extend_inputs, extend)
        return (
            predict,
            accept_lens,
            accept_index,
            new_seq_lens,
            bonus_tokens,
            draft_extend_inputs,
            commit_steps,
        )

    def _commit(self, slot: SimpleNamespace, outputs: tuple) -> None:
        from sglang.srt.speculative.spec_utils import commit_mamba_states_after_verify

        # the batch fields the commit reads, on the slot's staged copies
        batch_view = SimpleNamespace(
            forward_mode=slot.forward_mode,
            seq_lens=slot.staged["seq_lens"],
            req_pool_indices=slot.staged["req_pool_indices"],
            mamba_track_indices=slot.staged.get("track_indices"),
            tree_cache=slot.tree_cache,
        )
        commit_mamba_states_after_verify(
            self._target_worker,
            batch_view,
            outputs[1],
            outputs[2],
            slot.tokens_per_request,
            prepared_step_indices=outputs[6],
        )


def _flatten(o):
    if isinstance(o, (tuple, list)):
        for x in o:
            yield from _flatten(x)
    elif o is not None:
        yield o


def _sample(slot: SimpleNamespace, samp1_pending: Optional[dict] = None) -> tuple:
    """SGLang's eagle_sample over the slot's staged copies, with the injected
    acceptance length read on the device."""
    from sglang.srt.speculative.eagle_utils import eagle_sample

    staged = slot.staged
    sampling_info = SimpleNamespace(
        acc_additive_penalties=None,
        acc_scaling_penalties=None,
        logit_bias=None,
        sampling_seed=None,
        has_watermark_candidates=False,
        is_all_greedy=slot.is_all_greedy,
        need_top_k_sampling=slot.need_top_k,
        need_top_p_sampling=slot.need_top_p,
        need_min_p_sampling=False,
        temperatures=staged.get("temperatures"),
        top_ks=staged.get("top_ks"),
        top_ps=staged.get("top_ps"),
    )
    batch_view = SimpleNamespace(
        device=slot.device,
        forward_mode=slot.forward_mode,
        seq_lens=staged["seq_lens"],
        req_pool_indices=staged["req_pool_indices"],
        sampling_info=sampling_info,
        return_logprob=False,
    )
    verify_view = SimpleNamespace(
        draft_token=staged["draft_tokens"],
        draft_token_num=slot.tokens_per_request,
        max_tree_depth=slot.max_tree_depth,
        retrieve_index=staged["retrieve_index"],
        retrieve_next_token=staged["retrieve_next_token"],
        retrieve_next_sibling=staged["retrieve_next_sibling"],
        tree_topk=1,
        # Scoped opt-in to the existing native chain_accept implementation.
        # Other sampling modes/batch sizes keep the original native path.
        _q38_postverify_fused_accept=(
            _FUSED_BS1_ACCEPT and slot.num_requests == 1 and slot.is_all_greedy
        ),
        # None unless an RS batch's static draft probs (Q10H2)
        draft_probs=slot.draft_probs,
    )
    return eagle_sample(
        verify_view,
        batch_view,
        SimpleNamespace(
            next_token_logits=slot.logits,
            next_token_logits_vocab_shard=slot.vocab_shard,
            next_token_topk_ids=slot.topk_ids,
        ),
        uno_target_max_top_k=slot.max_top_k,
        simulated_acc_len=staged.get("sim_accept_len"),
        sparse_bonus_argmax=slot.max_top_k is not None,
        samp1_pending=samp1_pending,
    )


class _PostVerifyGraphs:
    """SGLang-owned post-verify graphs: per key, two slots of fixed staging buffers
    and outputs alternate, so one round's outputs stay valid while the host consumes
    them; the mamba state commit replays on a side stream until join()."""

    def __init__(self, *, body: Callable, commit: Callable, sim_rng: torch.Generator):
        self._body, self._commit = body, commit
        # forced acceptance lengths: the worker's one stream, from which SGLang's eager
        # verify draws too; once per round, whatever else uses the global RNG
        self._sim_rng = sim_rng
        self._states: dict[tuple, SimpleNamespace] = {}
        self._pool = None
        # slot -> bytes the pool's first capture takes and frees (with the late join)
        self.presize: Optional[Callable] = None
        self._side_stream = self._main_done = self._commit_done = None
        self._commit_pending = False
        # The host runs up to ~2 rounds ahead; a pinned slot is rewritten only after
        # the event behind its last copy has completed.
        self._sim_host: list[torch.Tensor] = []
        self._sim_np = None
        self._sim_done: list[Optional[torch.cuda.Event]] = []
        self._sim_turn = 0
        # the slot of the last run that returned outputs
        self.last_slot: Optional[SimpleNamespace] = None
        # TSEL2 S0: (key, state, slot, staged event, inputs) of this round's prestage; inputs keep the sources alive
        # until run() has ordered the current stream after the copy
        self._pre: Optional[tuple] = None
        self._stage_stream = None
        self._stage_events: list = []
        self._pre_logged: set = set()

    def prestage(self, *, key: tuple, inputs: dict, sim_max_len: int) -> None:
        """TSEL2 S0: run()'s turn flip, forced-length draw and _load for a key whose next slot is captured, on a
        staging stream ordered after everything enqueued so far (the producers of the inputs, the slot's last replay
        two rounds ago and its joined commit). The copy then overlaps the verify forward."""
        key = _ab_key(key)
        self._drop_pre("stale")
        state = self._states.get(key)
        if state is None:
            return
        turn = state.turn
        slot = state.slots[turn]
        if slot is None or slot.graph is None:
            return
        if _STAGED_SEQ_LENS:
            _check_lengths_outlive(slot, inputs["seq_lens"])
        if self._stage_stream is None:
            self._stage_stream = torch.cuda.Stream()
            self._stage_events = [torch.cuda.Event(), torch.cuda.Event()]
        undo = (state, turn, self._sim_turn, None if self._sim_rng is None else self._sim_rng.get_state())
        state.turn = turn ^ 1
        sim_len, sim_turn = self._draw_sim_len(sim_max_len)
        stage = self._stage_stream
        stage.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stage):
            self._load(slot, inputs, sim_len)
            if sim_len is not None:
                self._record_sim_done(sim_turn)
            done = self._stage_events[turn]
            done.record(stage)
        self._pre = (key, undo, slot, done, inputs)
        if ("pre", key) not in self._pre_logged:
            self._pre_logged.add(("pre", key))
            print(f"TSEL2_PRESTAGE ENGAGED key={key} turn={turn} sim={int(sim_len is not None)}", flush=True)

    def _drop_pre(self, why: str) -> Optional[tuple]:
        """Order the current stream after a pending prestage's copy and clear it; returns it."""
        pre, self._pre = self._pre, None
        if pre is not None:
            torch.cuda.current_stream().wait_event(pre[3])
            if why != "take":
                # back to the state run() expects: the slot turn, the pinned-draw turn and the forced-length stream
                state, turn, sim_turn, rng = pre[1]
                state.turn, self._sim_turn = turn, sim_turn
                if rng is not None:
                    self._sim_rng.set_state(rng)
                if why not in self._pre_logged:
                    self._pre_logged.add(why)
                    logger.warning("TSEL2_PRESTAGE %s: prestage for key %s undone", why, pre[0])
        return pre

    def run(
        self, *, key: tuple, inputs: dict, make_slot: Callable, sim_max_len: int, g5=None
    ) -> Optional[tuple]:
        key = _ab_key(key)
        pre = self._pre
        if pre is not None:
            pre = self._drop_pre("take" if pre[0] == key else "mismatch")
            if pre[0] == key:
                return self._replay_prestaged(pre[2], pre[4], g5)
        state = self._states.get(key)
        if state is None:
            if len(self._states) >= _MAX_POST_VERIFY_STATES:
                return None
            state = self._states[key] = SimpleNamespace(
                warmups=0, turn=0, slots=[None, None]
            )
        turn, state.turn = state.turn, state.turn ^ 1
        if host_trace.ENABLED:
            host_trace.mark(host_trace.PVA)
        sim_len, sim_turn = self._draw_sim_len(sim_max_len)
        if host_trace.ENABLED:
            host_trace.mark(host_trace.PVB)
        slot = state.slots[turn]
        if _STAGED_SEQ_LENS and slot is not None and slot.graph is not None:
            _check_lengths_outlive(slot, inputs["seq_lens"])
        if slot is None:
            staged = {name: src.clone() for name, src in inputs.items()}
            if sim_len is not None:
                staged["sim_accept_len"] = sim_len.to(
                    inputs["seq_lens"].device, copy=True
                )
            slot = state.slots[turn] = make_slot(staged)
            slot.staged, slot.graph, slot.commit_graph = staged, None, None
            slot.ab = key[-1] if _ab_active() else None
            slot.load_plan = (
                SmallFieldCopyPlan(allow_pinned_src=True) if _ONE_LAUNCH_LOAD else None
            )
        self._load(slot, inputs, sim_len)
        if sim_len is not None:
            self._record_sim_done(sim_turn)
        if host_trace.ENABLED:
            host_trace.mark(host_trace.PVC)
        self.last_slot = slot
        if slot.graph is None:
            if state.warmups < _NUM_WARMUP * 2:
                state.warmups += 1
                outputs = self._body(slot)
                # The side tiling compiles here, never inside a capture.
                with post_verify_late_join.side_commit_tiling():
                    self._commit(slot, outputs)
                return outputs[:6]
            self._capture(slot)
        return self._replay(slot, g5)

    def _replay_prestaged(self, slot: SimpleNamespace, inputs: dict, g5) -> tuple:
        """run() for a prestaged round: the current stream already waits on the staging copy."""
        if host_trace.ENABLED:
            host_trace.mark(host_trace.PVA)
            host_trace.mark(host_trace.PVB)
            host_trace.mark(host_trace.PVC)
        self.last_slot = slot
        return self._replay(slot, g5)

    def _replay(self, slot: SimpleNamespace, g5) -> tuple:
        if not getattr(slot, "replay_attested", False):
            logger.info(
                "Q38_MTP_GRAPH_REPLAY bs=%d width=%d track=%s one_launch_load=%s ab=%s",
                slot.num_requests, slot.tokens_per_request,
                "track_indices" in slot.staged, slot.load_plan is not None, getattr(slot, "ab", None),
            )
            slot.replay_attested = True
        # GLUE5: this graph, the commit event, the draft extend and the next draft as one launch
        composed = None if g5 is None else g5(slot, self._main_done)
        if host_trace.ENABLED:
            host_trace.gpu_mark(host_trace.PB)
        if composed is None:
            slot.graph.replay()
        else:
            composed.launch()
        if host_trace.ENABLED:
            host_trace.gpu_mark(host_trace.PE)
        if composed is None:
            self._main_done.record()
        elif composed.has_commit:
            # GLUE5 mode 3: the commit graph ran as a branch of the composed graph
            return slot.outputs[:6]
        self._side_stream.wait_event(self._main_done)
        with torch.cuda.stream(self._side_stream):
            slot.commit_graph.replay()
        self._commit_done.record(self._side_stream)
        self._commit_pending = True
        return slot.outputs[:6]

    def join(self) -> None:
        if self._commit_pending:
            torch.cuda.current_stream().wait_event(self._commit_done)
            self._commit_pending = False

    @staticmethod
    def _load(slot: SimpleNamespace, inputs: dict, sim_len) -> None:
        staged = slot.staged
        if slot.load_plan is not None:
            dsts, srcs = [staged[name] for name in inputs], list(inputs.values())
            if sim_len is not None:
                dsts.append(staged["sim_accept_len"])
                srcs.append(sim_len)
            # one launch for the round's inputs and the pinned host draw
            if slot.load_plan(dsts, srcs):
                return
        # One multi-tensor copy per dtype; one copy per input costs ~4 us of GPU time.
        groups: dict = {}
        for name, src in inputs.items():
            dsts, srcs = groups.setdefault(src.dtype, ([], []))
            dsts.append(staged[name])
            srcs.append(src)
        for dsts, srcs in groups.values():
            torch._foreach_copy_(dsts, srcs, non_blocking=True)
        if sim_len is not None:
            staged["sim_accept_len"].copy_(sim_len, non_blocking=True)

    def _draw_sim_len(
        self, max_len: int
    ) -> tuple[Optional[torch.Tensor], Optional[int]]:
        from sglang.srt.speculative.spec_utils import (
            SIMULATE_ACC_LEN,
            SIMULATE_ACC_METHOD,
            sample_simulated_acc_len,
        )

        if SIMULATE_ACC_LEN <= 0:
            return None, None
        if not self._sim_host:
            self._sim_host = [
                torch.zeros((1,), dtype=torch.int64, pin_memory=True) for _ in range(4)
            ]
            self._sim_done = [None] * len(self._sim_host)
            # numpy views of the pinned slots: a store without a torch dispatch
            self._sim_np = [h.numpy() for h in self._sim_host] if _SIM_PREDRAW else None
        turn = self._sim_turn
        self._sim_turn = (turn + 1) % len(self._sim_host)
        done = self._sim_done[turn]
        if done is not None and not done.query():
            done.synchronize()
        host = self._sim_host[turn]
        value = sample_simulated_acc_len(
            SIMULATE_ACC_LEN, SIMULATE_ACC_METHOD, max_len, generator=self._sim_rng
        )
        if self._sim_np is not None:
            self._sim_np[turn][0] = value
        else:
            host[0] = value
        return host, turn

    def _record_sim_done(self, turn: int) -> None:
        if self._sim_done[turn] is None:
            self._sim_done[turn] = torch.cuda.Event()
        self._sim_done[turn].record()

    def _capture(self, slot: SimpleNamespace) -> None:
        from sglang.srt.distributed.parallel_state import graph_capture

        presize = 0
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
            self._side_stream = torch.cuda.Stream()
            self._main_done, self._commit_done = torch.cuda.Event(), torch.cuda.Event()
            if self.presize is not None:
                presize = self.presize(slot)
        from sglang.srt.speculative.g5_compose import KEEP as _G5_KEEP

        graph = torch.cuda.CUDAGraph(keep_graph=_G5_KEEP)
        with graph_capture(stream=torch.cuda.current_stream()) as ctx:
            with torch.cuda.graph(
                graph,
                pool=self._pool,
                stream=ctx.stream,
                capture_error_mode="thread_local",
            ):
                if presize:
                    # A private pool never frees a segment: size its first one for the largest key.
                    post_verify_late_join.presize_pool(presize, device=slot.device)
                outputs = self._body(slot)
        # Captured after the main graph in the same pool and replayed after it.
        commit_graph = torch.cuda.CUDAGraph(keep_graph=_G5_KEEP)
        self._side_stream.wait_stream(torch.cuda.current_stream())
        with (
            torch.cuda.graph(
                commit_graph,
                pool=self._pool,
                stream=self._side_stream,
                capture_error_mode="thread_local",
            ),
            post_verify_late_join.side_commit_tiling(),
        ):
            self._commit(slot, outputs)
        torch.cuda.current_stream().wait_stream(self._side_stream)
        slot.graph, slot.commit_graph, slot.outputs = graph, commit_graph, outputs
        logger.info(
            "Captured the EAGLE post-verify graphs for batch size %d",
            slot.num_requests,
        )


def _ab_active() -> bool:
    mod = sys.modules.get("sglang.srt.model_executor.runner_backend.q38_ab")
    return mod is not None and mod.ACTIVE


def _ab_key(key: tuple) -> tuple:
    """q38_ab (lab): the key plus the round's arm, so each arm warms, captures and replays its own post-verify and
    commit graphs with its env applied (the arm is picked at the target-verify tick, before prestage and run)."""
    if not _ab_active():
        return key
    return key + (sys.modules["sglang.srt.model_executor.runner_backend.q38_ab"]._cur,)


def _partial_key(key: tuple) -> tuple:
    """TSEL2 S0: the key without its 3 verify output pointers (fields 10-12 of _key), as _key gives it with no
    logits_output."""
    return key[:10] + (None, None, None) + key[13:]


def _check_lengths_outlive(slot: SimpleNamespace, seq_lens: torch.Tensor) -> None:
    """A batch's lengths taken from a slot's new_seq_lens (SGLANG_PERFLL_STEP5A_SEQ_LENS) are
    read through the whole next round, so that slot's replay must not be the one about to run:
    the slots alternate, and the lengths are retaken from the other slot every round."""
    if seq_lens.data_ptr() == slot.outputs[3].data_ptr():
        raise RuntimeError(
            "PERF-LL step5a: the post-verify slot about to replay holds this batch's "
            "lengths; its readers in this round would see the overwrite"
        )


def _post_verify_inputs(
    batch: ScheduleBatch, verify_input: Any
) -> dict[str, torch.Tensor]:
    """The round's inputs the post-verify graphs read, staged into fixed buffers."""
    info = batch.sampling_info
    inputs = {
        "draft_tokens": verify_input.draft_token,
        "retrieve_index": verify_input.retrieve_index,
        "retrieve_next_token": verify_input.retrieve_next_token,
        "retrieve_next_sibling": verify_input.retrieve_next_sibling,
        "seq_lens": batch.seq_lens,
        "req_pool_indices": batch.req_pool_indices,
    }
    if not info.is_all_greedy:
        inputs.update(
            temperatures=info.temperatures, top_ks=info.top_ks, top_ps=info.top_ps
        )
    if batch.mamba_track_indices is not None:
        inputs["track_indices"] = batch.mamba_track_indices
    if verify_input.prepared_out_cache_loc is not None:
        inputs["write_window"] = verify_input.prepared_out_cache_loc
    return inputs
