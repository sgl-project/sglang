# SPDX-License-Identifier: Apache-2.0
"""DMTP post-verify CUDA graphs (`SGLANG_OPT_DMTP_POST_VERIFY_GRAPH`).

Replays accept, target Mamba commit, DFlash draft-KV append, and inlined native
MTP draft-extend + T1 proposal as captured CUDA graph(s) over alternating
staging slots. `SGLANG_OPT_DMTP_POST_VERIFY_OVERLAP` selects single-stream
serial (`0`), 2-stream `DF_KV+Mamba || MTP+T1` (`1`), or 3-stream
`DF_KV || MTP+T1` with Mamba deferred onto its own stream (`2`).
"""

from __future__ import annotations

import contextlib
import copy
import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.kernels.ops.memory.small_field_copy import SmallFieldCopyPlan
from sglang.srt.environ import envs
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.runner import get_global_graph_memory_pool
from sglang.srt.runtime_context import get_memory, get_schedule
from sglang.srt.sampling.sampling_batch_info import adjusts_logits

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.speculative.dmtp_worker import DMTPWorkerV2

logger = logging.getLogger(__name__)

# Eager rounds per key before its graphs are captured (compiles and autotunes).
_NUM_WARMUP = 2
# Arbitrary bound on graph sets (key x slot); a batch past it runs eagerly.
_MAX_STATES = 128


class DMTPPostVerifyGraphs:
    """One graph set per key: batch size, sampling mode, forced acceptance length,
    tracking and the addresses of the buffers read in place. Each key alternates
    two slots of staging buffers and outputs, so one round's outputs stay valid
    while the scheduler consumes them and the next round runs."""

    def __init__(self, *, worker: DMTPWorkerV2):
        self._worker = worker
        self._overlap_mode = int(envs.SGLANG_OPT_DMTP_POST_VERIFY_OVERLAP.get())
        if self._overlap_mode not in (0, 1, 2):
            raise ValueError(
                f"Invalid SGLANG_OPT_DMTP_POST_VERIFY_OVERLAP={self._overlap_mode}; "
                "expected 0, 1, or 2."
            )
        if self._overlap_mode > 0 and (
            get_schedule().disable_overlap_schedule
            or get_memory().enable_unified_memory
            or get_memory().enable_hierarchical_cache
        ):
            logger.warning(
                "DMTP post-verify side-stream overlap=%d requires overlap "
                "scheduling without unified memory or HiCache; falling back to overlap=0.",
                self._overlap_mode,
            )
            self._overlap_mode = 0
        self._states: dict[tuple, SimpleNamespace] = {}
        self._failed: set[tuple] = set()
        # Separate pools keep concurrent streams' scratch activations disjoint.
        self._pool = None
        self._mtp_pool = None
        self._mamba_pool = None
        self._mtp_stream: Optional[torch.cuda.Stream] = None
        self._mamba_stream: Optional[torch.cuda.Stream] = None
        self._accept_done: Optional[torch.cuda.Event] = None
        self._mtp_done: Optional[torch.cuda.Event] = None
        self._mamba_done: Optional[torch.cuda.Event] = None
        self._mtp_pending = False
        self._mamba_pending = False
        # Hold presized worker scratch so later regrowth cannot free captured addresses.
        self._keepalive: list[torch.Tensor] = []
        # Dedicated decode-sized FusedKVMaterializeHelper workspace bound during
        # df_kv capture so later prefill regrowth cannot free or alias its buffers.
        self._df_kv_workspace: Optional[tuple] = None
        self._presized = False

    @property
    def overlap_mode(self) -> int:
        return self._overlap_mode

    # -- stream synchronization hooks -----------------------------------------

    def _ensure_streams(self, device: torch.device) -> None:
        if self._overlap_mode <= 0 or self._mtp_stream is not None:
            return
        self._mtp_stream = torch.cuda.Stream(device=device)
        self._accept_done = torch.cuda.Event()
        self._mtp_done = torch.cuda.Event()
        # Prime per-stream cuBLAS/cuBLASLt handles once outside CUDA graph capture.
        with torch.cuda.stream(self._mtp_stream):
            dummy = torch.zeros((16, 64), dtype=torch.bfloat16, device=device)
            _ = torch.mm(dummy, dummy.t())
        if self._overlap_mode >= 2:
            self._mamba_stream = torch.cuda.Stream(device=device)
            self._mamba_done = torch.cuda.Event()
            with torch.cuda.stream(self._mamba_stream):
                dummy = torch.zeros((16, 64), dtype=torch.bfloat16, device=device)
                _ = torch.mm(dummy, dummy.t())
        torch.cuda.current_stream(device).wait_stream(self._mtp_stream)
        if self._mamba_stream is not None:
            torch.cuda.current_stream(device).wait_stream(self._mamba_stream)

    def join_mtp(self) -> None:
        """Order current stream after the side-stream MTP + T1 proposal."""
        if self._mtp_pending:
            torch.cuda.current_stream().wait_event(self._mtp_done)
            self._mtp_pending = False

    def join_mamba(self) -> None:
        """Order current stream after the side-stream target Mamba commit."""
        if self._mamba_pending:
            torch.cuda.current_stream().wait_event(self._mamba_done)
            self._mamba_pending = False

    def join_all(self) -> None:
        self.join_mtp()
        self.join_mamba()

    def side_stream_done(self) -> Optional[torch.cuda.Event]:
        """Event gating copy_stream so request slots are not reclaimed while
        side-stream post-verify graphs still read req_to_token / KV / Mamba."""
        # In overlap=2, _mamba_stream waits on _mtp_done before replaying, so
        # _mamba_done transitively orders both _mtp_stream and _mamba_stream.
        if self._mamba_pending:
            return self._mamba_done
        if self._mtp_pending:
            return self._mtp_done
        return None

    # -- main entry -----------------------------------------------------------

    def run(
        self,
        *,
        batch: ScheduleBatch,
        logits_output: Any,
        draft_tokens: torch.Tensor,
        draft_input: Any,
        positions: torch.Tensor,
        verify_cache_loc: torch.Tensor,
    ) -> Optional[tuple]:
        """Return `(accept_len, commit_lens, bonus, out_tokens, new_seq_lens)`,
        or `None` to fall back to the eager post-verify path."""
        self.join_all()
        base_key = self._key(batch, logits_output, draft_tokens, draft_input)
        if base_key is None or base_key in self._failed:
            return None
        forced = self._draw_forced_len()
        key = (*base_key, forced)
        state = self._states.get(key)
        if state is None:
            if len(self._states) >= _MAX_STATES:
                return None
            state = self._states[key] = SimpleNamespace(
                warmups=0, turn=0, slots=[None, None]
            )
        self._presize(logits_output)
        inputs = self._inputs(batch, positions, verify_cache_loc)
        turn, state.turn = state.turn, state.turn ^ 1
        slot = state.slots[turn]
        if slot is None:
            slot = state.slots[turn] = self._make_slot(
                batch, logits_output, draft_tokens, draft_input, inputs, forced
            )
        self._ensure_streams(batch.seq_lens.device)
        _load(slot, inputs)
        if not slot.captured:
            if state.warmups >= _NUM_WARMUP * 2 and self._capture(slot, batch):
                return self._replay(slot)
            if not slot.captured and state.warmups >= _NUM_WARMUP * 2:
                self._failed.add(base_key)
            state.warmups += 1
            return self._run_warmup(slot, self._batch_view(batch, slot))
        return self._replay(slot)

    # -- eligibility and staging ----------------------------------------------

    def _key(self, batch, logits_output, draft_tokens, draft_input) -> Optional[tuple]:
        worker = self._worker
        info = batch.sampling_info
        runner = worker._mtp.cuda_graph_runner_for_draft_extend
        bs = len(batch.seq_lens)
        if (
            runner is None
            or bs > runner.max_bs
            or bs > worker._t1_proposer.max_bs
            or batch.forward_mode.is_idle()
            or info is None
            or adjusts_logits(info, has_grammar=batch.has_grammar)
            or info.sampling_seed is not None
            or info.need_min_p_sampling
            or any(x is not None for x in (batch.multimodal_inputs or ()))
            or logits_output.next_token_logits is None
            or logits_output.hidden_states is None
        ):
            return None
        selector = worker._selector_sample
        return (
            bs,
            bool(info.is_all_greedy),
            bool(info.need_top_k_sampling),
            bool(info.need_top_p_sampling),
            draft_input.max_top_k,
            draft_input.uniform_top_k_value,
            batch.mamba_track_indices is not None,
            # read in place: the verify graph's outputs and the draft buffers
            logits_output.next_token_logits.data_ptr(),
            logits_output.hidden_states.data_ptr(),
            draft_tokens.data_ptr(),
            None if selector is None else selector[0].data_ptr(),
            None if selector is None else selector[1].data_ptr(),
        )

    def _draw_forced_len(self) -> Optional[int]:
        from sglang.srt.speculative.spec_utils import (
            SIMULATE_ACC_LEN,
            SIMULATE_ACC_METHOD,
            sample_simulated_acc_len,
        )

        if SIMULATE_ACC_LEN <= 0:
            return None
        # The eager accept draws from the same stream once per round.
        return sample_simulated_acc_len(
            SIMULATE_ACC_LEN,
            SIMULATE_ACC_METHOD,
            int(self._worker.block_size),
            generator=self._worker._simulated_acc_len_rng,
        )

    def _inputs(self, batch, positions, verify_cache_loc) -> dict[str, torch.Tensor]:
        worker = self._worker
        info = batch.sampling_info
        inputs = {
            "seq_lens": batch.seq_lens,
            "req_pool_indices": batch.req_pool_indices,
            "verify_cache_loc": verify_cache_loc,
            "positions": positions,
        }
        if not info.is_all_greedy:
            inputs.update(
                temperatures=info.temperatures, top_ks=info.top_ks, top_ps=info.top_ps
            )
        if batch.mamba_track_indices is not None:
            inputs["track_indices"] = batch.mamba_track_indices
        if worker._need_mamba_verify_commit:
            slots = worker.target_worker.model_runner.attn_backend.forward_state_slots(
                len(batch.seq_lens), batch.mamba_track_indices
            )
            inputs["state_slots"] = slots.working
            if slots.track is not None:
                inputs["track_state_slots"] = slots.track
            if slots.ring is not None:
                inputs["ring_rows"] = slots.ring
        return inputs

    def _presize(self, logits_output) -> None:
        """Grow the worker's shared accept scratch to the largest graph batch once
        and allocate an isolated fused-KV workspace before any capture, so later
        rounds or larger prefills cannot reallocate captured addresses."""
        if self._presized:
            return
        from sglang.srt.speculative.dflash_utils import (
            _get_or_create_chain_verify_buffers,
        )

        worker = self._worker
        max_bs = worker._mtp.cuda_graph_runner_for_draft_extend.max_bs
        # block_size is the target verify width, not draft_block_size: an
        # 8-slot DMTP draft still needs nine target/Native-MTP commit slots.
        block = int(worker.block_size)
        vocab = int(logits_output.next_token_logits.shape[-1])
        device = logits_output.next_token_logits.device
        buffer = worker._draft_probs_buf
        if (
            buffer is None
            or buffer.shape[0] < max_bs
            or buffer.shape[1:]
            != (
                block - 1,
                vocab,
            )
        ):
            worker._draft_probs_buf = torch.zeros(
                (max_bs, block - 1, vocab), dtype=torch.float32, device=device
            )
        self._keepalive.append(worker._draft_probs_buf)
        self._keepalive.extend(
            _get_or_create_chain_verify_buffers(
                bs=max_bs, draft_token_num=block, device=device
            )
        )
        helper = getattr(worker, "_fused_kv_helper", None)
        if helper is not None and hasattr(helper, "_ensure_workspace"):
            self._df_kv_workspace = _allocate_fused_kv_workspace(helper, max_bs * block)
            cos_sin_cache = getattr(
                getattr(helper, "rotary_emb", None), "cos_sin_cache", None
            )
            if cos_sin_cache is not None:
                self._keepalive.append(cos_sin_cache)
        self._presized = True

    def _make_slot(
        self, batch, logits_output, draft_tokens, draft_input, inputs, forced
    ) -> SimpleNamespace:
        worker = self._worker
        bs = len(batch.seq_lens)
        block = int(worker.block_size)
        device = batch.seq_lens.device
        staged = {name: src.clone() for name, src in inputs.items()}
        sampling_view = copy.copy(batch.sampling_info)
        if "temperatures" in staged:
            sampling_view.temperatures = staged["temperatures"]
            sampling_view.top_ks = staged["top_ks"]
            sampling_view.top_ps = staged["top_ps"]
        return SimpleNamespace(
            bs=bs,
            forced=forced,
            staged=staged,
            load_plan=SmallFieldCopyPlan(),
            sampling_view=sampling_view,
            draft_input=draft_input,
            logits=logits_output.next_token_logits,
            hidden=logits_output.hidden_states,
            draft_tokens=draft_tokens,
            # (accept_len, commit_lens, bonus, out_tokens, new_seq_lens)
            # Dedicated per-slot buffers outside the graph memory pool so
            # alternating slots never alias while the scheduler reads outputs.
            accept_buffers=(
                torch.empty((bs,), dtype=torch.int32, device=device),
                torch.empty((bs,), dtype=torch.int32, device=device),
                torch.empty((bs,), dtype=torch.int64, device=device),
                torch.empty((bs, block), dtype=torch.int64, device=device),
                torch.empty((bs,), dtype=torch.int64, device=device),
            ),
            commit_buffers=tuple(
                torch.empty((bs,), dtype=torch.int64, device=device) for _ in range(2)
            ),
            captured=False,
            graph=None,
            accept_graph=None,
            tail_graph=None,
            mtp_graph=None,
            mamba_graph=None,
            outputs=None,
            mtp_shape_key=None,
        )

    def _batch_view(self, batch: ScheduleBatch, slot: SimpleNamespace):
        """The live batch with its per-round tensors swapped for the slot's staged
        copies; a shallow copy, so the scheduler's batch is never written."""
        staged = slot.staged
        view = copy.copy(batch)
        view.seq_lens = staged["seq_lens"]
        view.req_pool_indices = staged["req_pool_indices"]
        view.out_cache_loc = staged["verify_cache_loc"]
        # The decode draft extend lays itself out on the device (no host lengths).
        view.seq_lens_cpu = None
        view.mamba_track_indices = staged.get("track_indices")
        view.sampling_info = slot.sampling_view
        return view

    # -- modular recorded sections --------------------------------------------

    def _make_plan(self, slot: SimpleNamespace):
        worker = self._worker
        staged = slot.staged
        # Keep seq_lens_cpu=None so no capture-round host bound freezes into the graph.
        return worker.target_worker.model_runner.runner_ids.plan(
            req_pool_indices=staged["req_pool_indices"],
            seq_lens=staged["seq_lens"],
            seq_lens_cpu=None,
            write_virtual=staged["verify_cache_loc"],
            read_extent=int(worker.block_size),
        )

    def _body_accept(self, slot: SimpleNamespace) -> tuple:
        worker = self._worker
        staged = slot.staged
        accept_len, commit_lens, bonus, out_tokens, new_seq_lens, _ = (
            worker._accept_block(
                candidates=slot.draft_tokens,
                next_token_logits=slot.logits,
                sampling_info=slot.sampling_view,
                draft_input=slot.draft_input,
                prefix_lens=staged["seq_lens"],
                bs=slot.bs,
                out_buffers=slot.accept_buffers,
                forced_num_accept_tokens=slot.forced,
            )
        )
        # Ensure all 5 outputs reside in this slot's dedicated buffers (outside
        # the shared graph memory pool) so alternating slots never alias.
        out_accept, out_commit, out_bonus, out_toks, out_seq_lens = slot.accept_buffers
        if accept_len is not out_accept:
            out_accept.copy_(accept_len)
        if commit_lens is not out_commit:
            out_commit.copy_(commit_lens)
        if bonus is not out_bonus:
            out_bonus.copy_(bonus)
        if out_tokens is not out_toks:
            out_toks.copy_(out_tokens)
        if new_seq_lens is None:
            torch.add(staged["seq_lens"], out_commit, out=out_seq_lens)
        elif new_seq_lens is not out_seq_lens:
            out_seq_lens.copy_(new_seq_lens)
        return out_accept, out_commit, out_bonus, out_toks, out_seq_lens

    def _body_mamba(self, slot: SimpleNamespace, batch_view, outputs: tuple) -> None:
        worker = self._worker
        if not worker._need_mamba_verify_commit:
            return
        from sglang.srt.layers.attention.mamba.mamba2_metadata import (
            ForwardStateSlots,
        )

        staged = slot.staged
        _, out_commit, _, _, out_seq_lens = outputs
        worker._update_target_mamba_state_after_verify(
            batch=batch_view,
            seq_lens_pre_verify=staged["seq_lens"],
            seq_lens_post_verify=out_seq_lens,
            commit_lens=out_commit,
            state_slots=ForwardStateSlots(
                staged["state_slots"],
                staged.get("track_state_slots"),
                staged.get("ring_rows"),
            ),
            commit_buffers=slot.commit_buffers,
        )

    def _body_df_kv(self, slot: SimpleNamespace, outputs: tuple) -> None:
        worker = self._worker
        staged = slot.staged
        block = int(worker.block_size)
        _, out_commit, _, _, _ = outputs
        plan = self._make_plan(slot)
        hidden = slot.hidden[:, : worker._aux_width].contiguous()
        cache_loc = worker._draft_write_ids(plan)
        worker._append_target_hidden_to_draft_kv_by_loc(
            target_hidden=hidden,
            cache_loc=cache_loc,
            positions=staged["positions"],
            cache_loc_2d=cache_loc.view(slot.bs, block),
            commit_lens=out_commit,
            swa_cache_loc=worker._draft_write_ids(plan, IdSpaceKind.SLIDING_WINDOW),
        )

    def _body_mtp(self, slot: SimpleNamespace, batch_view, outputs: tuple) -> None:
        worker = self._worker
        _, out_commit, _, out_toks, out_seq_lens = outputs
        plan = self._make_plan(slot)
        extra_hidden = slot.hidden[:, worker._aux_width :].contiguous()
        worker._after_target_verify(
            batch_view, extra_hidden, out_toks, out_commit, out_seq_lens, plan
        )

    def _body_serial(self, slot: SimpleNamespace, batch_view) -> tuple:
        outputs = self._body_accept(slot)
        self._body_mamba(slot, batch_view, outputs)
        self._body_df_kv(slot, outputs)
        self._body_mtp(slot, batch_view, outputs)
        return outputs

    @contextlib.contextmanager
    def _df_kv_capture_workspace(self):
        """Bind the dedicated decode-sized workspace onto `_fused_kv_helper` while
        recording `df_kv`, isolating captured graphs from later prefill regrowth."""
        helper = getattr(self._worker, "_fused_kv_helper", None)
        if helper is None or self._df_kv_workspace is None:
            yield
            return
        saved = _get_fused_kv_workspace(helper)
        _set_fused_kv_workspace(helper, self._df_kv_workspace)
        try:
            yield
        finally:
            _set_fused_kv_workspace(helper, saved)

    @contextlib.contextmanager
    def _mtp_capture_hooks(self, slot: SimpleNamespace):
        """Patch the MTP runner to inline its forward into the enclosing capture."""
        worker = self._worker
        mtp = worker._mtp
        runner = mtp.cuda_graph_runner_for_draft_extend
        replay_graph = runner._replay_graph
        publish_read_done = runner._publish_read_done
        plan_stream = mtp.plan_stream
        plan_stream_ctx = mtp.plan_stream_ctx

        def intercept_mtp(shape_key, forward_batch):
            del forward_batch
            slot.mtp_shape_key = shape_key
            return runner.run_in_capture(shape_key)

        runner._replay_graph = intercept_mtp
        runner._publish_read_done = lambda in_graph: None
        mtp.plan_stream = None
        mtp.plan_stream_ctx = contextlib.nullcontext()
        try:
            yield
        finally:
            runner._replay_graph = replay_graph
            runner._publish_read_done = publish_read_done
            mtp.plan_stream = plan_stream
            mtp.plan_stream_ctx = plan_stream_ctx

    def _run_warmup(self, slot: SimpleNamespace, batch_view) -> tuple:
        # Run serial warmup so uncaptured rounds stay aligned with the pre-captured MTP graph.
        return self._body_serial(slot, batch_view)

    # -- capture and replay ---------------------------------------------------

    def _capture(self, slot: SimpleNamespace, batch) -> bool:
        """Record the slot's graph(s), returning `False` to stay eager on failure."""
        from sglang.srt.distributed.parallel_state import graph_capture

        worker = self._worker
        mtp = worker._mtp
        if self._pool is None:
            self._pool = (
                get_global_graph_memory_pool() or torch.cuda.graph_pool_handle()
            )
        if self._overlap_mode > 0 and self._mtp_pool is None:
            self._mtp_pool = torch.cuda.graph_pool_handle()
        if self._overlap_mode >= 2 and self._mamba_pool is None:
            self._mamba_pool = torch.cuda.graph_pool_handle()

        batch_view = self._batch_view(batch, slot)
        main_stream = torch.cuda.current_stream()

        def record(graph, pool, stream, fn):
            with (
                graph_capture(stream=stream) as ctx,
                torch.cuda.graph(
                    graph,
                    pool=pool,
                    stream=ctx.stream,
                    capture_error_mode="thread_local",
                ),
            ):
                return fn()

        if self._overlap_mode == 0:
            graph = torch.cuda.CUDAGraph()
            try:
                with self._mtp_capture_hooks(slot), self._df_kv_capture_workspace():
                    outputs = record(
                        graph,
                        self._pool,
                        main_stream,
                        lambda: self._body_serial(slot, batch_view),
                    )
            except Exception:
                logger.exception(
                    "DMTP post-verify graph capture failed for batch size %d "
                    "(overlap=0); this key runs eagerly",
                    slot.bs,
                )
                return False
            if slot.mtp_shape_key is None or not mtp.draft_runtime.in_graph:
                logger.warning(
                    "DMTP post-verify graph for batch size %d did not stage the MTP "
                    "draft-extend graph; this key runs eagerly",
                    slot.bs,
                )
                return False
            slot.graph, slot.outputs, slot.captured = graph, outputs, True
            logger.info(
                "Captured the DMTP post-verify graph for batch size %d "
                "(forced=%s, overlap=0)",
                slot.bs,
                slot.forced,
            )
            return True

        accept_graph = torch.cuda.CUDAGraph()
        tail_graph = torch.cuda.CUDAGraph()
        mtp_graph = torch.cuda.CUDAGraph()
        mamba_graph = (
            torch.cuda.CUDAGraph()
            if (self._overlap_mode >= 2 and worker._need_mamba_verify_commit)
            else None
        )

        def tail_body():
            # DF_KV precedes Mamba so it overlaps MTP before Mamba's full-SM scatter grid.
            self._body_df_kv(slot, outputs)
            if self._overlap_mode == 1:
                self._body_mamba(slot, batch_view, outputs)

        try:
            outputs = record(
                accept_graph,
                self._pool,
                main_stream,
                lambda: self._body_accept(slot),
            )
            with self._df_kv_capture_workspace():
                record(tail_graph, self._pool, main_stream, tail_body)

            self._mtp_stream.wait_stream(main_stream)
            with self._mtp_capture_hooks(slot):
                record(
                    mtp_graph,
                    self._mtp_pool,
                    self._mtp_stream,
                    lambda: self._body_mtp(slot, batch_view, outputs),
                )
            main_stream.wait_stream(self._mtp_stream)

            if mamba_graph is not None:
                self._mamba_stream.wait_stream(main_stream)
                record(
                    mamba_graph,
                    self._mamba_pool,
                    self._mamba_stream,
                    lambda: self._body_mamba(slot, batch_view, outputs),
                )
                main_stream.wait_stream(self._mamba_stream)
        except Exception:
            logger.exception(
                "DMTP overlapped post-verify graph capture failed for batch size %d "
                "(overlap=%d); this key runs eagerly",
                slot.bs,
                self._overlap_mode,
            )
            return False

        if slot.mtp_shape_key is None or not mtp.draft_runtime.in_graph:
            logger.warning(
                "DMTP overlapped post-verify graph for batch size %d did not stage "
                "the MTP draft-extend graph; this key runs eagerly",
                slot.bs,
            )
            return False

        slot.accept_graph = accept_graph
        slot.tail_graph = tail_graph
        slot.mtp_graph = mtp_graph
        slot.mamba_graph = mamba_graph
        slot.outputs = outputs
        slot.captured = True
        logger.info(
            "Captured the DMTP overlapped post-verify graphs for batch size %d "
            "(forced=%s, overlap=%d, mamba_side=%s)",
            slot.bs,
            slot.forced,
            self._overlap_mode,
            mamba_graph is not None,
        )
        return True

    def _replay(self, slot: SimpleNamespace) -> tuple:
        runner = self._worker._mtp.cuda_graph_runner_for_draft_extend
        if self._overlap_mode == 0:
            slot.graph.replay()
            runner.model_runner.shared_read_done_event = None
            return slot.outputs

        slot.accept_graph.replay()
        self._accept_done.record()

        self._mtp_stream.wait_event(self._accept_done)
        with torch.cuda.stream(self._mtp_stream):
            slot.mtp_graph.replay()
        self._mtp_done.record(self._mtp_stream)
        self._mtp_pending = True

        if slot.mamba_graph is not None:
            # Wait on _mtp_done so DF_KV || MTP finish uncontended before Mamba's
            # full-SM scatter kernel runs ahead of the next target verify.
            self._mamba_stream.wait_event(self._mtp_done)
            with torch.cuda.stream(self._mamba_stream):
                slot.mamba_graph.replay()
            self._mamba_done.record(self._mamba_stream)
            self._mamba_pending = True

        slot.tail_graph.replay()
        runner.model_runner.shared_read_done_event = None
        return slot.outputs


def _load(slot: SimpleNamespace, inputs: dict[str, torch.Tensor]) -> None:
    staged = slot.staged
    if slot.load_plan is not None:
        dsts = [staged[name] for name in inputs]
        srcs = list(inputs.values())
        if slot.load_plan(dsts, srcs):
            return
    # Fallback: one multi-tensor copy per dtype.
    groups: dict = {}
    for name, src in inputs.items():
        dsts, srcs = groups.setdefault(src.dtype, ([], []))
        dsts.append(staged[name])
        srcs.append(src)
    for dsts, srcs in groups.values():
        torch._foreach_copy_(dsts, srcs, non_blocking=True)


def _get_fused_kv_workspace(helper) -> tuple:
    return (
        helper._workspace_capacity,
        helper._workspace_dtype,
        helper._proj_workspace,
        helper._k_workspace,
        helper._v_workspace,
    )


def _set_fused_kv_workspace(helper, workspace: tuple) -> None:
    (
        helper._workspace_capacity,
        helper._workspace_dtype,
        helper._proj_workspace,
        helper._k_workspace,
        helper._v_workspace,
    ) = workspace


def _allocate_fused_kv_workspace(helper, capacity: int) -> tuple:
    """Allocate an isolated workspace via `helper._ensure_workspace` without
    perturbing the helper's live prefill/eager workspace."""
    saved = _get_fused_kv_workspace(helper)
    try:
        _set_fused_kv_workspace(helper, (0, None, None, None, None))
        helper._ensure_workspace(capacity, helper.flat_kv_weight.dtype)
        return _get_fused_kv_workspace(helper)
    finally:
        _set_fused_kv_workspace(helper, saved)
