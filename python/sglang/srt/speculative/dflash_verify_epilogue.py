"""The greedy accept and the KDA verify commit of a DFLASH decode round, recorded
at the tail of the target verify CUDA graph (SGLANG_OPT_DFLASH_VERIFY_EPILOGUE).

The target decode graph runner calls ``capture_hook`` after the verify forward of
each captured batch size, so the round's argmax, chain accept and KDA / ReplaySSM
fold replay with the verify instead of launching eagerly after it. The aux append
graph is untouched: it still reads ``accept_lens`` and replays on its side stream.

Every replay runs the epilogue. Before the verify, ``begin_step`` arms it for a
round whose accept is the plain target argmax; otherwise the gated commit lengths
are zero, the fold commits nothing, and the round runs its eager accept and commit.
Padded rows of a replayed bucket are gated off the same way.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

import torch

from sglang.kernels.ops.memory.small_copy import try_small_copy
from sglang.kernels.ops.speculative.dflash import (
    _compute_dflash_accept_bonus_triton_unchecked,
    _prepare_dflash_mamba_commit,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.sampling.verify_accept import BlockAccept

logger = logging.getLogger(__name__)


def kda_commit_backend(backend):
    """The target backend whose verify commit the epilogue folds, else None.

    The KDA ReplaySSM fold only: a zero commit length folds nothing there, which
    the other commits' index writes do not guarantee."""
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend,
    )

    if (
        isinstance(backend, HybridLinearAttnBackend)
        and backend.linear_attn_backend.state_pool.replayssm_is_kda
    ):
        return backend
    return None


class DFlashVerifyEpilogue:
    def __init__(
        self,
        *,
        max_bs: int,
        block_size: int,
        device,
        logits_processor,
        resolve_kda_backend: Callable[[], Optional[object]],
        model,
        track_interval: int,
    ) -> None:
        self.max_bs = max_bs
        self.block_size = block_size
        self._logits_processor = logits_processor
        self._resolve_kda_backend = resolve_kda_backend
        self._model = model
        self._track_interval = track_interval

        def ints(*shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device)

        self.gate = ints(1)
        self.track_gate = ints(1, dtype=torch.int64)
        # 1 for this round's rows, 0 for the bucket's padded rows.
        self.row_valid = ints(max_bs)
        self.num_correct_drafts = ints(max_bs)
        self.accept_lens = ints(max_bs)
        self.bonus_tokens = ints(max_bs, dtype=torch.int64)
        self.accept_tokens = ints(max_bs, block_size, dtype=torch.int64)
        self.new_seq_lens = ints(max_bs, dtype=torch.int64)
        self.commit_lens = ints(max_bs)
        self.last_steps = ints(max_bs, dtype=torch.int64)
        self.track_steps = ints(max_bs, dtype=torch.int64)
        self.captured_bs: set[int] = set()
        self.folds_kda_commit = False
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
        folds_kda = self._record(out, forward_batch)
        if capturing:
            self.captured_bs.add(forward_batch.batch_size)
            self.folds_kda_commit = folds_kda

    def _record(self, out: LogitsProcessorOutput, forward_batch) -> bool:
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
        backend = self._resolve_kda_backend()
        if backend is None:
            return False
        self._commit_kda(backend, forward_batch, prefix_lens)
        return True

    def _commit_kda(self, backend, forward_batch, prefix_lens) -> None:
        bs = forward_batch.batch_size
        track_ids = forward_batch.mamba_track_indices
        commit_lens = self.commit_lens[:bs]
        torch.mul(self.accept_lens[:bs], self.row_valid[:bs], out=commit_lens)
        commit_lens.mul_(self.gate)
        last_steps = self.last_steps[:bs]
        track_steps = self.track_steps[:bs]
        _prepare_dflash_mamba_commit(
            prefix_lens,
            commit_lens,
            last_steps,
            track_steps,
            self._track_interval,
            track_ids is not None,
        )
        if track_ids is not None:
            # A round without checkpoint ids tracks nothing: its steps become -1.
            track_steps.mul_(self.track_gate).add_(self.track_gate - 1)
        backend.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=last_steps,
            mamba_track_indices=track_ids,
            mamba_steps_to_track=track_steps if track_ids is not None else None,
            model=self._model,
            req_pool_indices=forward_batch.req_pool_indices[:bs],
            state_slots=backend.forward_state_slots(bs, track_ids),
        )

    def begin_step(self, *, bs: int, armed: bool, tracks: bool) -> None:
        """Before the verify launch: arm the epilogue and gate off padded rows."""
        state = (bs, armed, tracks)
        if self._step_state == state:
            return
        self.gate.fill_(int(armed))
        self.track_gate.fill_(int(tracks))
        self.row_valid[:bs].fill_(1)
        self.row_valid[bs:].zero_()
        self._step_state = state

    def serves(self, *, bs: int, armed: bool, ran_graph: bool) -> bool:
        served = armed and ran_graph and any(b >= bs for b in self.captured_bs)
        if served and not self._logged_first_serve:
            logger.info(
                "DFLASH verify epilogue serves its first round: bs=%d, KDA commit %s",
                bs,
                "folded" if self.folds_kda_commit else "eager",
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
