from __future__ import annotations

from typing import Literal, Optional

import msgspec
import torch

from sglang.kernels.plugin_kernels.megakernel.spec import VocabShardView
from sglang.srt.distributed.device_communicators.vocab_exchange import (
    gather_full_logits,
    row_all_to_all,
)
from sglang.srt.runtime_context import get_parallel

LayoutKind = Literal["full", "vocab"]

VocabSlice = VocabShardView


class LogitsLayout(msgspec.Struct, frozen=True):
    kind: LayoutKind
    group: str = "tp"
    vocab: Optional[VocabSlice] = None
    softcap: Optional[float] = None
    valid_vocab_size: Optional[int] = None

    # Set for rank-major VP logits containing a padded row block for each peer.
    local_rows: Optional[int] = None

    def for_replay(self, rows: int) -> LogitsLayout:
        if self.local_rows is None:
            return self
        return msgspec.structs.replace(self, local_rows=rows)

    def process_group(self):
        parallel = get_parallel()
        if self.group == "tp":
            return parallel.tp_group
        if self.group == "attn_tp":
            return parallel.attn_tp_group
        if self.group == "lm_head_vp":
            return parallel.lm_head_vp_group
        raise ValueError(f"Unknown LogitsLayout group: {self.group!r}")

    def _mask_invalid_columns(
        self, logits: torch.Tensor, *, clone_on_write: bool = False
    ) -> torch.Tensor:
        if (
            self.valid_vocab_size is not None
            and self.valid_vocab_size < logits.shape[-1]
        ):
            if clone_on_write:
                logits = logits.clone()
            logits[..., self.valid_vocab_size :] = float("-inf")
        return logits

    def to_full(
        self,
        logits: torch.Tensor,
        raw_num_tokens: Optional[int] = None,
        *,
        group=None,
    ) -> torch.Tensor:
        """FP32 ``[rows, vocab_size]`` logits."""
        if self.kind == "full":
            out = logits if raw_num_tokens is None else logits[:raw_num_tokens]
            aliased = out.dtype == torch.float32
            out = out if aliased else out.float()
            return self._mask_invalid_columns(out, clone_on_write=aliased)
        if self.kind == "vocab":
            assert self.vocab is not None
            pg = self.process_group() if group is None else group
            if self.local_rows is not None:
                rows = (
                    self.local_rows
                    if raw_num_tokens is None
                    else min(self.local_rows, raw_num_tokens)
                )
                full = row_all_to_all(
                    pg,
                    logits,
                    local_rows=rows,
                    vocab_size=self.vocab.vocab_size,
                    softcap=self.softcap,
                )
                return self._mask_invalid_columns(full)
            full = gather_full_logits(logits, self.vocab, pg, softcap=self.softcap)
            if raw_num_tokens is not None:
                full = full[:raw_num_tokens]
            return self._mask_invalid_columns(full)
        raise ValueError(f"Unsupported LogitsLayout kind: {self.kind!r}")
