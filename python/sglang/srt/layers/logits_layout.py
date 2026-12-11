"""Unified layout contract for sharded LM-head logits.

Replaces ad-hoc per-worker shard fields (``next_token_logits_vocab_shard`` and
DFlash ``is_deferred_shard`` width checks) with a single explicit layout
descriptor on ``LogitsProcessorOutput``.

Layout kinds currently carried on ``LogitsProcessorOutput``:
- ``"full"``: each rank holds full-vocabulary logits for its own rows.
- ``"vocab"``: each rank holds a contiguous vocabulary slice ``[start, start + valid)``.
"""

from __future__ import annotations

from typing import Literal, Optional

import msgspec
import torch

from sglang.kernels.plugin_kernels.nvidia.spec import VocabShardView
from sglang.srt.distributed.device_communicators.vocab_exchange import (
    gather_full_logits,
)
from sglang.srt.runtime_context import get_parallel

LayoutKind = Literal["full", "vocab"]

# Reuse the kernel-ABI VocabShardView directly as VocabSlice so existing
# speculative verify kernels accept it without conversion.
VocabSlice = VocabShardView


class LogitsLayout(msgspec.Struct, frozen=True):
    """Describes how ``LogitsProcessorOutput.next_token_logits`` is partitioned."""

    kind: LayoutKind
    group: str = "tp"  # "tp" | "attn_tp" | "lm_head_vp"
    distinct_batches: bool = False
    vocab: Optional[VocabSlice] = None
    softcap: Optional[float] = None
    valid_vocab_size: Optional[int] = None

    def process_group(self):
        """Resolve ``self.group`` to the live ``GroupCoordinator``."""
        parallel = get_parallel()
        if self.group == "tp":
            return parallel.tp_group
        if self.group == "attn_tp":
            return parallel.attn_tp_group
        if self.group == "lm_head_vp":
            return parallel.lm_head_vp_group
        raise ValueError(f"Unknown LogitsLayout group: {self.group!r}")

    def trim_to_batch(self, logits: torch.Tensor, raw_num_tokens: int) -> torch.Tensor:
        """Trim graph or MLP-sync padding rows for ``raw_num_tokens`` live tokens."""
        return logits[:raw_num_tokens]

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
        """Materialize full-vocabulary FP32 logits ``[rows, vocab_size]``."""
        if self.kind == "full":
            out = logits if raw_num_tokens is None else logits[:raw_num_tokens]
            aliased = out.dtype == torch.float32
            out = out if aliased else out.float()
            return self._mask_invalid_columns(out, clone_on_write=aliased)
        if self.kind == "vocab":
            assert self.vocab is not None
            if self.distinct_batches:
                raise NotImplementedError(
                    "LogitsLayout.to_full does not support distinct_batches=True; "
                    "use vocab_exchange.row_all_to_all."
                )
            # Guard against out-of-tree callers that already materialized full
            # logits (e.g. via finish_deferred_gather) without clearing the layout.
            if logits.shape[-1] >= self.vocab.vocab_size:
                out = logits if raw_num_tokens is None else logits[:raw_num_tokens]
                out = out[..., : self.vocab.vocab_size]
                aliased = out.dtype == torch.float32
                out = out if aliased else out.float()
                return self._mask_invalid_columns(out, clone_on_write=aliased)
            pg = self.process_group() if group is None else group
            full = gather_full_logits(logits, self.vocab, pg, softcap=self.softcap)
            if raw_num_tokens is not None:
                full = full[:raw_num_tokens]
            return self._mask_invalid_columns(full)
        raise ValueError(f"Unsupported LogitsLayout kind: {self.kind!r}")
