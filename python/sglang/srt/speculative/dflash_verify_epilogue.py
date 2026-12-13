from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.kernels.ops.memory.small_copy import try_small_copy
from sglang.kernels.ops.speculative.dflash import (
    _compute_dflash_accept_bonus_triton_unchecked,
    _prepare_dflash_mamba_commit,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.sampling.verify_accept import BlockAccept

logger = logging.getLogger(__name__)


class DFlashVerifyEpilogue:
    def __init__(
        self,
        *,
        max_bs: int,
        block_size: int,
        device,
        logits_processor,
        commit_backend: Optional[object],
        model,
        track_interval: int,
    ) -> None:
        self.max_bs = max_bs
        self.block_size = block_size
        self._logits_processor = logits_processor
        self._commit_backend = commit_backend
        self._model = model
        self._track_interval = track_interval

        def ints(*shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device)

        self.gate = ints(1)
        self.track_gate = ints(1, dtype=torch.int64)
        self.num_correct_drafts = ints(max_bs)
        self.accept_lens = ints(max_bs)
        self.bonus_tokens = ints(max_bs, dtype=torch.int64)
        self.accept_tokens = ints(max_bs, block_size, dtype=torch.int64)
        self.new_seq_lens = ints(max_bs, dtype=torch.int64)
        self.last_steps = ints(max_bs, dtype=torch.int64)
        self.track_steps = ints(max_bs, dtype=torch.int64)
        self.captured_bs: set[int] = set()
        self.folds_commit = False
        self._step_state: Optional[tuple] = None
        self._logged_first_serve = False

    def capture_hook(self, runner, out, forward_batch, num_tokens) -> None:
        if (
            runner.model_runner.is_draft_worker
            or runner.ragged_verify_mode
            or not forward_batch.forward_mode.is_target_verify()
            or not isinstance(out, LogitsProcessorOutput)
            or out.next_token_logits is None
            or forward_batch.batch_size > self.max_bs
        ):
            return
        capturing = (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        if not capturing:
            # A warm-up forward (also of a recapture while serving) folds nothing.
            self.gate.zero_()
            self._step_state = None
        self._record(out, forward_batch)
        if capturing:
            self.captured_bs.add(forward_batch.batch_size)
            self.folds_commit = self._commit_backend is not None

    def _record(self, out: LogitsProcessorOutput, forward_batch) -> None:
        bs = forward_batch.batch_size
        logits = out.next_token_logits
        layout = out.next_token_logits_layout
        if layout is not None and layout.kind == "vocab":
            target_predict = self._logits_processor.deferred_argmax(logits)
        else:
            target_predict = torch.argmax(logits, dim=-1)
        prefix_lens = forward_batch.seq_lens[:bs]
        _compute_dflash_accept_bonus_triton_unchecked(
            candidates=forward_batch.input_ids.view(bs, self.block_size),
            target_top1=target_predict.view(bs, self.block_size),
            num_correct_drafts_out=self.num_correct_drafts[:bs],
            num_accept_tokens_out=self.accept_lens[:bs],
            bonus_tokens_out=self.bonus_tokens[:bs],
            out_tokens=self.accept_tokens[:bs],
            prefix_lens=prefix_lens,
            new_seq_lens_out=self.new_seq_lens[:bs],
        )
        if self._commit_backend is not None:
            self._commit(forward_batch, prefix_lens)

    def _commit(self, forward_batch, prefix_lens) -> None:
        bs = forward_batch.batch_size
        track_ids = forward_batch.mamba_track_indices
        last_steps = self.last_steps[:bs]
        track_steps = self.track_steps[:bs]
        _prepare_dflash_mamba_commit(
            prefix_lens,
            self.accept_lens[:bs],
            last_steps,
            track_steps,
            self._track_interval,
            track_ids is not None,
        )
        backend = self._commit_backend
        slots = backend.forward_state_slots(bs, track_ids)
        # A row commits only when armed: every commit kernel skips the -1 padding
        # slot, and fused accept writes skipped rows to the padding sink, row 0.
        live = self.gate.bool() & (slots.working >= 0)
        backend.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=last_steps,
            mamba_track_indices=track_ids,
            mamba_steps_to_track=track_steps if track_ids is not None else None,
            model=self._model,
            req_pool_indices=torch.where(live, forward_batch.req_pool_indices[:bs], 0),
            state_slots=self._gated_slots(slots, live),
        )

    def _gated_slots(
        self, slots: ForwardStateSlots, live: torch.Tensor
    ) -> ForwardStateSlots:
        units = slots.request_units
        track = slots.track
        if track is not None:
            # The checkpoint slots of a round that tracks nothing are stale.
            track = torch.where(live & self.track_gate.bool(), track, -1)
        return ForwardStateSlots(
            torch.where(live, slots.working, -1),
            track,
            None if units is None else torch.where(live, units, 0),
        )

    def begin_step(self, *, armed: bool, tracks: bool) -> None:
        """Before the verify launch: arm the epilogue's commit and checkpoints."""
        state = (armed, tracks)
        if self._step_state == state:
            return
        self.gate.fill_(int(armed))
        self.track_gate.fill_(int(tracks))
        self._step_state = state

    def serves(self, *, bs: int, armed: bool, ran_graph: bool) -> bool:
        served = armed and ran_graph and any(b >= bs for b in self.captured_bs)
        if served and not self._logged_first_serve:
            logger.info(
                "DFLASH verify epilogue serves its first round: bs=%d, state commit %s",
                bs,
                "folded" if self.folds_commit else "none",
            )
            self._logged_first_serve = True
        return served

    def read_accept(self, bs: int, dsts: tuple) -> BlockAccept:
        """Copy this round's accept out of the graph's buffers into ``dsts`` (the
        worker's double-buffered accept outputs), which the next replay keeps."""
        srcs = (
            self.num_correct_drafts[:bs],
            self.accept_lens[:bs],
            self.bonus_tokens[:bs],
            self.accept_tokens[:bs],
            self.new_seq_lens[:bs],
        )
        if not try_small_copy(list(dsts), list(srcs)):
            for dst, src in zip(dsts, srcs):
                dst.copy_(src)
        num_correct_drafts, accept_lens, bonus_tokens, accept_tokens, new_seq_lens = (
            dsts
        )
        return BlockAccept(
            num_correct_drafts=num_correct_drafts,
            bonus_tokens=bonus_tokens,
            accept_lens=accept_lens,
            tokens=accept_tokens,
            cap_trim_lens=None,
            new_seq_lens=new_seq_lens,
        )
