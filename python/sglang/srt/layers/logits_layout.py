# SPDX-License-Identifier: Apache-2.0
"""Unified layout contract for sharded LM-head logits.

Replaces ad-hoc per-worker shard flags (``next_token_logits_vocab_shard``,
``defer_verify_gather`` width checks, ``next_token_logits_row_shard``) with a
single immutable :class:`LogitsLayout` carried on ``LogitsProcessorOutput`` and
a single :class:`VerifyLogitsExchange` strategy hook on ``LogitsProcessor``.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Optional,
    Protocol,
    Sequence,
    runtime_checkable,
)

import msgspec
import torch

from sglang.kernels.plugin_kernels.nvidia.spec import VocabShardView
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# Reuse the megakernel plugin API v4 struct (start, valid, vocab_size) so
# sharded logits views stay 100% compatible with existing plugins.
VocabSlice = VocabShardView

LayoutKind = Literal["full", "vocab", "rows"]


class RowSlice(msgspec.Struct, frozen=True):
    """Contiguous request slice owned by one rank under the ``rows`` layout."""

    first_request: int
    requests: int  # per-rank request capacity (may include graph padding)
    rows_per_request: int  # verify block size, or 1 for plain decode

    def local_requests(self, raw_bs: int) -> int:
        """Number of unpadded requests owned by this rank for a batch of ``raw_bs``."""
        return max(0, min(self.requests, raw_bs - self.first_request))

    def local_rows(self, raw_num_tokens: int) -> int:
        """Number of unpadded token rows owned by this rank."""
        if self.rows_per_request <= 0:
            raise ValueError(
                f"rows_per_request must be positive, got {self.rows_per_request}"
            )
        if raw_num_tokens % self.rows_per_request != 0:
            raise ValueError(
                f"raw_num_tokens={raw_num_tokens} is not divisible by "
                f"rows_per_request={self.rows_per_request}"
            )
        return (
            self.local_requests(raw_num_tokens // self.rows_per_request)
            * self.rows_per_request
        )

    def request_slice(self, raw_bs: int) -> slice:
        """Global request slice ``[start, end)`` owned by this rank."""
        start = min(self.first_request, raw_bs)
        end = start + self.local_requests(raw_bs)
        return slice(start, end)


class LogitsLayout(msgspec.Struct, frozen=True):
    """Describes how ``LogitsProcessorOutput.next_token_logits`` is partitioned."""

    kind: LayoutKind
    group: str = "tp"  # "tp" | "attn_tp" | "lm_head_vp"
    distinct_batches: bool = False
    vocab: Optional[VocabSlice] = None
    rows: Optional[RowSlice] = None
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
        if self.kind == "rows":
            assert self.rows is not None
            return logits[: self.rows.local_rows(raw_num_tokens)]
        return logits[:raw_num_tokens]

    def _mask_invalid_columns(self, logits: torch.Tensor) -> torch.Tensor:
        if (
            self.valid_vocab_size is not None
            and self.valid_vocab_size < logits.shape[-1]
        ):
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
            out = out if out.dtype == torch.float32 else out.float()
            return self._mask_invalid_columns(out)
        pg = self.process_group() if group is None else group
        if self.kind == "vocab":
            assert self.vocab is not None
            from sglang.srt.speculative.sharded_verify import gather_full_logits

            full = gather_full_logits(logits, self.vocab, pg, softcap=self.softcap)
            if raw_num_tokens is not None:
                full = full[:raw_num_tokens]
            return self._mask_invalid_columns(full)
        if self.kind == "rows":
            assert self.rows is not None
            cap_rows = self.rows.requests * self.rows.rows_per_request
            local = logits
            if local.shape[0] < cap_rows:
                pad = local.new_zeros((cap_rows - local.shape[0], local.shape[1]))
                local = torch.cat([local, pad], dim=0)
            elif local.shape[0] > cap_rows:
                local = local[:cap_rows]
            gathered = pg.all_gather(local.contiguous(), dim=0)
            if raw_num_tokens is not None:
                gathered = gathered[:raw_num_tokens]
            if self.vocab is not None and gathered.shape[-1] > self.vocab.vocab_size:
                gathered = gathered[:, : self.vocab.vocab_size]
            out = gathered if gathered.dtype == torch.float32 else gathered.float()
            return self._mask_invalid_columns(out)
        raise ValueError(f"Unknown LogitsLayout kind: {self.kind!r}")

    def gather_results(
        self,
        local: torch.Tensor,
        bs: int,
        *,
        group=None,
    ) -> torch.Tensor:
        """All-gather per-request results ``[local_bs, ...]`` across the group -> ``[bs, ...]``."""
        assert self.kind == "rows" and self.rows is not None
        pg = self.process_group() if group is None else group
        cap = self.rows.requests
        if local.shape[0] < cap:
            pad = local.new_zeros((cap - local.shape[0],) + tuple(local.shape[1:]))
            local = torch.cat([local, pad], dim=0)
        elif local.shape[0] > cap:
            local = local[:cap]
        return pg.all_gather(local.contiguous(), dim=0)[:bs]


@runtime_checkable
class VerifyLogitsExchange(Protocol):
    """Strategy hook installed on ``LogitsProcessor`` for custom target-verify or
    draft DECODE / DRAFT_EXTEND logits exchanges (e.g. row-sharded all-to-all or
    VP-subgroup vocab shards); ``None`` keeps the stock path."""

    def maybe_exchange(
        self,
        local_logits: torch.Tensor,
        lm_head: Any,
        logits_metadata: Any,
        *,
        softcap: Optional[float],
        out: Optional[torch.Tensor],
    ) -> Optional[tuple[torch.Tensor, LogitsLayout]]: ...


class DraftVocabExchange(msgspec.Struct, frozen=True):
    """Keeps a greedy draft's captured DECODE / DRAFT_EXTEND logits in ``layout``
    for distributed_argmax; eager forwards take the stock gather."""

    layout: LogitsLayout

    def maybe_exchange(
        self,
        local_logits: torch.Tensor,
        lm_head: Any,
        logits_metadata: Any,
        *,
        softcap: Optional[float],
        out: Optional[torch.Tensor],
    ) -> Optional[tuple[torch.Tensor, LogitsLayout]]:
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

        mode = logits_metadata.forward_mode
        if get_is_capture_mode() and (mode.is_decode() or mode.is_draft_extend_v2()):
            return local_logits, self.layout
        return None


@runtime_checkable
class LogitsConsumer(Protocol):
    """Implemented by samplers that can consume non-``full`` logits layouts."""

    def layouts(self, batch: ForwardBatch) -> Sequence[LayoutKind]: ...
