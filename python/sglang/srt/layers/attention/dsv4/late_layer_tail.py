"""Decoder tail layout shared by attention backends."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import msgspec
import torch

from sglang.srt.model_executor.forward_mode import CaptureHiddenMode

if TYPE_CHECKING:
    from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class LateLayerTail(msgspec.Struct, frozen=True):
    """Rows the layers from late_layer_start on run over under decoder SWA bounded
    replay: the last tail tokens of each request in the extend."""

    token_indices: torch.Tensor
    positions: torch.Tensor
    extend_seq_lens: torch.Tensor
    extend_seq_lens_cpu: List[int]
    swa_out_cache_loc: torch.Tensor
    # Set when the tail is the extend's last rows (one request): a view, not a gather.
    contiguous_start: Optional[int] = None
    # prefill CP: this rank's tail rows padded to the largest share; cp_metadata is that layout
    pad_rows: int = 0
    cp_metadata: Optional[InterleaveContextParallelMetadata] = None
    local_lens_cpu: Optional[List[int]] = None
    # Original extend rows in global request order; token_indices is rank-local under CP.
    global_token_indices: Optional[torch.Tensor] = None
    req_global: Optional[torch.Tensor] = None
    pos_global: Optional[torch.Tensor] = None
    # Prefill CUDA graph: token_indices/positions are persistent buffers of a fixed
    # capacity (real rows first, padding after); scatter_indices maps every row back
    # into the extend, padding rows to a dummy row past the end.
    scatter_indices: Optional[torch.Tensor] = None
    real_rows_count: Optional[int] = None

    def rows(self, t: torch.Tensor) -> torch.Tensor:
        rows = self.real_rows(t)
        if self.pad_rows:
            rows = torch.cat([rows, rows.new_zeros((self.pad_rows, *rows.shape[1:]))])
        return rows

    def real_rows(self, t: torch.Tensor) -> torch.Tensor:
        return _tail_rows(
            t, token_indices=self.token_indices, contiguous_start=self.contiguous_start
        )


def _tail_rows(
    t: torch.Tensor, *, token_indices: torch.Tensor, contiguous_start: Optional[int]
) -> torch.Tensor:
    if contiguous_start is not None:
        # Same rows as t[token_indices]; t may carry MLP-sync padding past the extend.
        return t[contiguous_start : contiguous_start + token_indices.shape[0]]
    return t[token_indices]


def _late_layer_whole_extend(
    *,
    extend_lens: List[int],
    logprob_start_lens: Optional[List[int]],
    full_hidden_states: bool,
) -> Optional[List[bool]]:
    """Requests that run their whole extend with plain windows under decoder SWA
    bounded replay: those that read prompt rows (prompt logprobs, or every hidden
    state outside DSpark, whose draft reads tail rows only). None when no request
    in the batch does."""
    if full_hidden_states:
        return [True] * len(extend_lens)
    if logprob_start_lens is None:
        return None
    whole = [start < n for start, n in zip(logprob_start_lens, extend_lens)]
    return whole if any(whole) else None


def late_layer_whole_extend(
    forward_batch: ForwardBatch, *, dspark: bool
) -> Optional[List[bool]]:
    """`_late_layer_whole_extend` of a forward batch. dspark comes from the server:
    a capture batch carries DSpark's FULL capture mode without its spec_algorithm."""
    return _late_layer_whole_extend(
        extend_lens=forward_batch.extend_seq_lens_cpu,
        logprob_start_lens=(
            forward_batch.extend_logprob_start_lens_cpu
            if forward_batch.return_logprob
            else None
        ),
        full_hidden_states=forward_batch.capture_hidden_mode == CaptureHiddenMode.FULL
        and not dspark,
    )
