import random

import torch

_SUM_CHUNK_BYTES = 8 << 20
_MIN_SAMPLES_PER_REDUCTION = 8


class IntervalWindow:
    """Rank-local logical expert counts, retained across layout checks and exports."""

    def __init__(self, metadata, buffer_size, device):
        self._metadata = metadata
        self._buffer = torch.zeros(
            (buffer_size, metadata.num_layers, metadata.num_logical_experts),
            dtype=torch.int32,
            device=device,
        )
        # Some backends widen the input before reducing. Bound that workspace
        # to one chunk, or one row if a single row exceeds the budget.
        self._chunk_rows = max(1, _SUM_CHUNK_BYTES // (8 * self._buffer[0].numel()))
        self._chunks = self._buffer.split(self._chunk_rows)
        self._chunk_sums = (
            self._buffer.new_empty(
                (len(self._chunks), metadata.num_layers, metadata.num_logical_experts),
                dtype=torch.int64,
            )
            if len(self._chunks) > 1
            else None
        )
        self._summed_at = None
        self.samples_written = 0
        self.generation = 0

    def append(self, physical_counts):
        # Resolve this forward's IDs before another layout is installed.
        row = self._buffer[self.samples_written % len(self._buffer)]
        slots = self._metadata.physical_to_logical_map
        if slots.dtype != torch.int64:
            slots = slots.long()
        row.zero_().scatter_add_(1, slots, physical_counts.to(row.dtype))
        self.samples_written += 1

    def sum_steps(self):
        if self._chunk_sums is None:
            return self._buffer.sum(dim=0, dtype=torch.int64)

        size = len(self._buffer)
        written = (
            size
            if self._summed_at is None
            else min(size, self.samples_written - self._summed_at)
        )
        if written:
            # The counter identifies every overwritten slot since the last
            # read. A wrapped write dirties [first, size) and [0, end - size).
            first = (self.samples_written - written) % size
            end = first + written
            for i, chunk in enumerate(self._chunks):
                start = i * self._chunk_rows
                stop = start + len(chunk)
                if (first < stop and start < end) or start < end - size:
                    torch.sum(chunk, dim=0, dtype=torch.int64, out=self._chunk_sums[i])
            self._summed_at = self.samples_written

        # Callers reduce the result in place across ranks. Keep the cached
        # local sums private even when no chunk has changed.
        return self._chunk_sums.sum(dim=0)

    def accumulate_samples(self, rows, totals):
        """Add still-live rows identified by their zero-based write counters."""
        slots = [row % len(self._buffer) for row in rows]
        if len(slots) < _MIN_SAMPLES_PER_REDUCTION:
            for slot in slots:
                row = self._buffer[slot]
                if totals is None:
                    totals = row.to(dtype=torch.int64)
                else:
                    totals.add_(row)
            return totals

        counts = self._select_rows(slots).sum(dim=0, dtype=torch.int64)
        return counts if totals is None else totals.add_(counts)

    def _select_rows(self, slots):
        # Avoid an implicit synchronous index upload from Python lists on NPU.
        indices = torch.tensor(
            slots, dtype=torch.long, device="cpu", pin_memory=not self._buffer.is_cpu
        ).to(self._buffer.device, non_blocking=True)
        return self._buffer.index_select(0, indices)

    def sample_recent(self, steps: int, sample_count: int, seed: int = 0):
        """Stratified rows from the last block, in chronological order."""
        if not 0 < steps <= min(len(self._buffer), self.samples_written):
            raise ValueError("Requested steps are outside the recorder window")
        size = len(self._buffer)
        start = (self.samples_written - steps) % size
        if steps <= sample_count:
            if start + steps <= size:
                return self._buffer[start : start + steps].clone()
            return torch.cat(
                (self._buffer[start:], self._buffer[: start + steps - size])
            )

        rng = random.Random(seed)
        n = sample_count
        return self._select_rows(
            [
                (start + rng.randrange(i * steps // n, (i + 1) * steps // n)) % size
                for i in range(n)
            ]
        )

    def snapshot(self):
        """Owned chronological rows for export; unused rows follow the valid prefix."""
        oldest = max(0, self.samples_written - len(self._buffer)) % len(self._buffer)
        return self._buffer.roll(-oldest, dims=0)

    def reset(self):
        self._buffer[...] = 0
        self._summed_at = None
        self.samples_written = 0
        self.generation += 1
