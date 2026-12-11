"""Bounded LRU of exact input scores for complete runs of computation IDs."""

from collections import OrderedDict

import numpy as np


class ScoreBlocks:
    # Storage granularity is independent of the scorer and the engine's KV pages.
    ROWS = 64
    BLOCK_OVERHEAD_BYTES = 512

    def __init__(self, budget):
        self.budget = budget
        self._blocks = OrderedDict()
        self._block_bytes = 0

    @property
    def bytes(self):
        return len(self._blocks) * self._block_bytes

    def put(self, root, origins, start, tokens, scores):
        first_row = -start % self.ROWS
        if len(tokens) - first_row < self.ROWS:
            return
        ids = np.asarray(origins, dtype=np.int64)
        tokens = np.asarray(tokens, dtype=np.int64)
        columns = [score.detach().float().numpy() for score in scores]
        logits = columns[0] if len(columns) == 1 else np.concatenate(columns, axis=1)
        self._block_bytes = self.BLOCK_OVERHEAD_BYTES + self.ROWS * (
            tokens.itemsize + logits.shape[1] * logits.itemsize
        )
        if self._block_bytes > self.budget:
            return
        for i in range(first_row, len(tokens) - self.ROWS + 1, self.ROWS):
            span = slice(i, i + self.ROWS)
            high, first = map(int, ids[i])
            if (
                first > (1 << 63) - self.ROWS
                or not np.all(ids[span, 0] == high)
                or not np.all(np.diff(ids[span, 1]) == 1)
            ):
                continue
            key = (root, high, first, start + i)
            record = (tokens[span].tobytes(), logits[span].tobytes())
            if key in self._blocks:
                if self._blocks[key] != record:
                    raise ValueError("Immutable computation block changed")
                continue
            while self.bytes + self._block_bytes > self.budget:
                self._blocks.popitem(last=False)
            self._blocks[key] = record

    def fill(self, root, origins, start, tokens, results):
        if not self._blocks or not len(origins):
            return
        ids = np.asarray(origins, dtype=np.int64)
        positions = np.arange(start, start + len(origins), dtype=np.int64)
        offsets = positions % self.ROWS
        starts = positions - offsets
        first = ids[:, 1] - offsets
        # Split reads at block boundaries and wherever the computation changes.
        splits = (
            (starts[1:] != starts[:-1])
            | (ids[1:, 0] != ids[:-1, 0])
            | (first[1:] != first[:-1])
        )
        lo = 0
        for hi in (*np.flatnonzero(splits) + 1, len(ids)):
            key = (root, int(ids[lo, 0]), int(first[lo]), int(starts[lo]))
            block = self._blocks.get(key)
            if block is not None:
                stored_tokens, stored_logits = block
                span = slice(offsets[lo], offsets[lo] + hi - lo)
                if not np.array_equal(
                    np.frombuffer(stored_tokens, np.int64)[span], tokens[lo:hi]
                ):
                    raise ValueError("Cached computation token mismatch")
                self._blocks.move_to_end(key)
                rows = np.frombuffer(stored_logits, np.float32).reshape(self.ROWS, -1)
                column = 0
                for result in results:
                    width = result.shape[1]
                    result.numpy()[lo:hi] = rows[span, column : column + width]
                    column += width
            lo = hi
