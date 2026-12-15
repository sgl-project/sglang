from __future__ import annotations

import logging

import torch

from sglang.kernels.ops.memory.small_copy import try_small_copy
from sglang.kernels.ops.speculative.dflash import (
    _compute_dflash_accept_bonus_triton_unchecked,
)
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
        self.captured_bs: set[int] = set()
        self._armed = False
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
        self._record(out, forward_batch)
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            self.captured_bs.add(forward_batch.batch_size)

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

    def begin_step(self, *, armed: bool) -> None:
        # A graph restored from an archive ran no capture hook, so it fills no accept here.
        self._armed = armed and bool(self.captured_bs)

    def serves(self, *, bs: int, ran_graph: bool) -> bool:
        served = self._armed and ran_graph and any(b >= bs for b in self.captured_bs)
        if served and not self._logged_first_serve:
            logger.info("DFLASH verify epilogue serves its first round: bs=%d", bs)
            self._logged_first_serve = True
        return served

    def read_accept(self, bs: int, dsts: tuple) -> BlockAccept:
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
