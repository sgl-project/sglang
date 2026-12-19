from __future__ import annotations

import logging

import torch

from sglang.kernels.ops.memory.small_copy import try_small_copy
from sglang.kernels.ops.speculative.dflash import (
    _compute_dflash_accept_bonus_triton_unchecked,
    _prepare_dflash_mamba_commit,
)
from sglang.srt.layers.logits_processor import (
    VERIFY_DFLASH_GREEDY,
    LogitsProcessorOutput,
)
from sglang.srt.model_executor.runner_backend_utils.replay_hooks import has_replay_hooks
from sglang.srt.model_executor.runner_utils.capture_mode import (
    get_capture_logits_variant,
)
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
        fold_kda: bool = False,
        track_interval: int | None = None,
    ) -> None:
        self.max_bs = max_bs
        self.block_size = block_size
        self._logits_processor = logits_processor

        def ints(*shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device)

        self.num_correct_drafts = ints(max_bs)
        self.accept_lens = ints(max_bs)
        self.bonus_tokens = ints(max_bs, dtype=torch.int64)
        self.accept_tokens = ints(max_bs, block_size, dtype=torch.int64)
        self.new_seq_lens = ints(max_bs, dtype=torch.int64)
        self.fold_kda = fold_kda
        self.track_interval = track_interval
        if fold_kda:
            self.last_steps = ints(max_bs, dtype=torch.int64)
            self.track_steps = ints(max_bs, dtype=torch.int64)
        self.captured_bs: set[int] = set()
        self._logged_first_serve = False

    def supports_runner(self, runner) -> bool:
        # An elastic EP rank fault can rerun the entire forward, outside
        # the graph backend's retry hooks. Neither pass may advance state.
        if runner.model_runner.enable_elastic_ep:
            return False
        if not self.fold_kda:
            return True
        # Only the stock, single-batch mapping of requests to state slots.
        return (
            not runner.require_mlp_tp_gather
            and not runner.enable_two_batch_overlap
            and runner.attn_backend is runner.model_runner.attn_backend
        )

    def can_replay(self, forward_batch, *, padded: bool) -> bool:
        bs = forward_batch.batch_size
        if not (
            forward_batch.forward_mode.is_target_verify()
            and getattr(forward_batch.spec_info, "fold_greedy_accept", False)
            and bs > 0
        ):
            return False
        if not self.fold_kda:
            return True
        # State writes cannot be discarded. Only an exact, locally captured
        # bucket may commit, and a retry would fold the same prefix twice.
        if (
            padded
            or not self.captured(bs)
            or forward_batch.spec_info.draft_token.numel() != bs * self.block_size
            or has_replay_hooks()
        ):
            return False
        # Never consume stale translated checkpoint slots from a previous step.
        ids = forward_batch.mamba_track_indices
        if self.track_interval is None:
            return ids is None
        return ids is not None and ids.shape == (bs,)

    def capture_hook(self, runner, out, forward_batch, num_tokens) -> None:
        if get_capture_logits_variant() != VERIFY_DFLASH_GREEDY:
            return
        if (
            runner.model_runner.is_draft_worker
            or runner.ragged_verify_mode
            or not forward_batch.forward_mode.is_target_verify()
            or not isinstance(out, LogitsProcessorOutput)
            or out.next_token_logits is None
            or forward_batch.batch_size > self.max_bs
            or num_tokens != forward_batch.batch_size * self.block_size
        ):
            raise RuntimeError("Invalid DFLASH greedy graph capture")
        self._record(out, forward_batch)
        capturing = torch.cuda.is_current_stream_capturing()
        if self.fold_kda:
            self._record_kda_commit(runner, forward_batch, capturing=capturing)
        if capturing:
            self.captured_bs.add(forward_batch.batch_size)

    def _record_kda_commit(self, runner, forward_batch, *, capturing: bool) -> None:
        bs = forward_batch.batch_size
        backend = runner.attn_backend
        tracking = self.track_interval is not None
        # The backend refreshes these physical slots and request units in
        # place during replay prep. Never capture a live batch's logical ids.
        checkpoint_ids = runner._verify_checkpoint_ids
        assert (checkpoint_ids is not None) == tracking
        slots = backend.forward_state_slots(
            bs, checkpoint_ids[:bs] if tracking else None
        )
        last, track = self.last_steps[:bs], self.track_steps[:bs]
        _prepare_dflash_mamba_commit(
            forward_batch.seq_lens[:bs],
            self.accept_lens[:bs],
            last,
            track,
            self.track_interval or 1,
            tracking,
        )
        if not capturing:
            # Warm the real kernels without touching the dummy batch's state.
            # Step -1 means zero ring entries and no conv or checkpoint scatter.
            last.fill_(-1)
            track.fill_(-1)
        if tracking:
            # The checkpoint conv scatter has a separate destination and
            # cannot infer a null working slot from that destination alone.
            track.masked_fill_(slots.working < 0, -1)
        backend.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=last,
            mamba_track_indices=slots.track,
            mamba_steps_to_track=track if tracking else None,
            model=runner.model_runner.model,
            req_pool_indices=forward_batch.req_pool_indices[:bs],
            state_slots=slots,
        )

    def _record(self, out: LogitsProcessorOutput, forward_batch) -> None:
        bs = forward_batch.batch_size
        logits = out.next_token_logits
        layout = out.next_token_logits_layout
        if layout is not None and layout.kind == "vocab":
            target_predict = self._logits_processor.deferred_argmax(logits)
        else:
            target_predict = torch.argmax(logits, dim=-1)
        _compute_dflash_accept_bonus_triton_unchecked(
            candidates=forward_batch.input_ids.view(bs, self.block_size),
            target_top1=target_predict.view(bs, self.block_size),
            num_correct_drafts_out=self.num_correct_drafts[:bs],
            num_accept_tokens_out=self.accept_lens[:bs],
            bonus_tokens_out=self.bonus_tokens[:bs],
            out_tokens=self.accept_tokens[:bs],
            prefix_lens=forward_batch.seq_lens[:bs],
            new_seq_lens_out=self.new_seq_lens[:bs],
        )

    def captured(self, padded_bs: int) -> bool:
        # Restored graphs did not run our hook. Only trust the actual replay bucket.
        return padded_bs in self.captured_bs

    def read_accept(self, bs: int, dsts: tuple) -> BlockAccept:
        if not self._logged_first_serve:
            logger.info(
                "DFLASH verify epilogue serves its first round: bs=%d fold_kda=%s",
                bs,
                self.fold_kda,
            )
            self._logged_first_serve = True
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
