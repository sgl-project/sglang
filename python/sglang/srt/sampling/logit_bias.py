"""The logit_bias stage: each request's entries are written once at admission into
a per-slot store, gathered by slot at each launch, and added to the logits at
their token ids."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Dict, List, NamedTuple, Optional

import numpy as np
import torch

from sglang.srt.utils.device import async_h2d_tensor, is_cuda, is_hip

if TYPE_CHECKING:
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

# The torch ops serve other backends and CPU tensors, and are the kernels' reference.
_use_triton = is_cuda() or is_hip()
if _use_triton:
    from sglang.kernels.ops.sampling.logit_bias import (
        add_logit_bias,
        gather_logit_bias,
    )


class LogitBiasEntries(NamedTuple):
    """A request's logit_bias, parsed once. Raw bytes, so an admission joins every
    request's entries in one call."""

    token_ids: bytes  # int32
    values: bytes  # fp32

    @classmethod
    def parse(cls, logit_bias: Dict[str, float]) -> LogitBiasEntries:
        # Dedup on int(key) ("1" and "01" are one token): LogitBiasRows.apply writes
        # each entry's logit without accumulating, so duplicates would race.
        row_bias = {int(key): value for key, value in logit_bias.items()}
        return cls(
            token_ids=array("i", row_bias.keys()).tobytes(),
            values=array("f", row_bias.values()).tobytes(),
        )


class LogitBiasRows(NamedTuple):
    """The logit_bias entries of a batch's requests, gathered by slot: entry i
    adds values[i] to batch row rows[i] at token_ids[i]. Only read, so decode
    launches of an unchanged batch share them."""

    rows: torch.Tensor  # [n] int64
    token_ids: torch.Tensor  # [n] int64
    values: torch.Tensor  # [n] fp32

    def apply(self, logits: torch.Tensor, rows_per_request: int) -> None:
        """Add each request's entries to its `rows_per_request` consecutive logits
        rows, in place."""
        if _use_triton and logits.is_cuda:
            add_logit_bias(
                logits, self.rows, self.token_ids, self.values, rows_per_request
            )
            return
        logits = logits.unflatten(0, (-1, rows_per_request))
        index = (self.rows, slice(None), self.token_ids)
        # In the bias's own dtype, so the sum rounds once to the logits dtype.
        logits[index] = (logits[index] + self.values[:, None]).to(logits.dtype)


class LogitBiasStore:
    """Each request slot's logit_bias entries on the device: one contiguous run per
    slot in a flat buffer, located by the slot's offset and count in
    `SamplingParamsTable`, so a launch reads them with the other fields. A run
    lives until its slot is rewritten; `write` compacts the live runs when the new
    ones do not fit."""

    def __init__(self, num_rows: int, device):
        # Row 0 token ids, row 1 fp32 value bits.
        self.buffer = torch.empty((2, 0), dtype=torch.int32, device=device)
        self.offsets_host = np.zeros(num_rows, dtype=np.int64)
        self.counts_host = np.zeros(num_rows, dtype=np.int64)
        # A request with an empty logit_bias counts: the stage runs for it.
        self.has_logit_bias_host = np.zeros(num_rows, dtype=bool)
        self.end = 0

    def write(
        self, slots: List[int], entries: List[Optional[LogitBiasEntries]]
    ) -> np.ndarray:
        """Store each slot's entries (None for none) and set its offset and count.
        Returns the other slots whose runs a compaction moved (empty without one)."""
        self.counts_host[slots] = 0
        self.has_logit_bias_host[slots] = [e is not None for e in entries]
        counts = np.array(
            [0 if e is None else len(e.values) // 4 for e in entries], dtype=np.int64
        )
        num_new = int(counts.sum())
        moved = np.empty(0, dtype=np.int64)
        if self.end + num_new > self.buffer.shape[1]:
            moved = self._compact(num_new)
        self.offsets_host[slots] = self.end + np.cumsum(counts) - counts
        self.counts_host[slots] = counts
        if num_new:
            biased = [e for e in entries if e is not None]
            # One copy of 32-bit words: every token id, then every value.
            block = bytearray().join(
                [e.token_ids for e in biased] + [e.values for e in biased]
            )
            staged = async_h2d_tensor(
                torch.frombuffer(block, dtype=torch.int32), self.buffer.device
            )
            self.buffer[:, self.end : self.end + num_new] = staged.view(2, num_new)
            self.end += num_new
        return moved

    def _compact(self, num_new: int) -> np.ndarray:
        """Move the live runs to the front of a buffer with room for `num_new` more."""
        live = np.flatnonzero(self.counts_host)
        counts = self.counts_host[live]
        num_live = int(counts.sum())
        # Half the buffer stays free, so steady admissions compact rarely.
        capacity = max(self.buffer.shape[1], 2 * (num_live + num_new))
        buffer = torch.empty(
            (2, capacity), dtype=torch.int32, device=self.buffer.device
        )
        if num_live:
            starts = self.offsets_host[live]
            first = int(starts.min())
            # Runs are disjoint. A span as long as their total has no gaps,
            # even if the slots are in a different order on the device.
            if (starts + counts).max() - first == num_live:
                new_starts = starts - first
                buffer[:, :num_live] = self.buffer[:, first : first + num_live]
            else:
                new_starts = np.cumsum(counts) - counts
                positions = np.arange(num_live) + np.repeat(starts - new_starts, counts)
                positions = async_h2d_tensor(torch.from_numpy(positions), buffer.device)
                buffer[:, :num_live] = self.buffer[:, positions]
            self.offsets_host[live] = new_starts
            moved = live[starts != new_starts]
        else:
            moved = live
        self.buffer = buffer
        self.end = num_live
        return moved

    def gather(
        self, slots: np.ndarray, offsets: torch.Tensor, counts: torch.Tensor
    ) -> Optional[LogitBiasRows]:
        """The entries of the batch rows in `slots`, from their `offsets` and
        `counts` gathered from the table ([bs] int32), with no host-to-device copy;
        None when no row has a logit_bias."""
        if not self.has_logit_bias_host[slots].any():
            return None
        num_entries = int(self.counts_host[slots].sum())
        if _use_triton and offsets.is_cuda:
            return LogitBiasRows(
                *gather_logit_bias(self.buffer, offsets, counts, num_entries)
            )
        device = offsets.device
        counts = counts.long()
        rows = torch.repeat_interleave(counts, output_size=num_entries)
        # Entry j of row r is the r-th run's j-th: its offset minus the entries
        # before row r, plus its index among all entries.
        starts = offsets.long() - (counts.cumsum(0) - counts)
        positions = torch.arange(num_entries, device=device) + starts[rows]
        entries = self.buffer[:, positions]
        return LogitBiasRows(
            rows=rows,
            token_ids=entries[0].long(),
            values=entries[1].view(torch.float32),
        )


def apply_logit_bias(
    logits: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    *,
    rows_per_request: int = 1,
) -> None:
    """Add each request's bias to its `rows_per_request` consecutive logits rows."""
    if sampling_info.logit_bias is not None:
        sampling_info.logit_bias.apply(logits, rows_per_request)
