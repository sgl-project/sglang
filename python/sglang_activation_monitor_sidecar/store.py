"""Byte-bounded, process-local exact prefix state, independent of engine caches."""

import hashlib
import math
import struct
from dataclasses import dataclass

import torch

from .score_blocks import ScoreBlocks

_PAIR = struct.Struct("!qq")


def _pack_pair(first, second):
    try:
        return _PAIR.pack(first, second)
    except struct.error as error:
        raise ValueError(
            "Computation metadata must fit signed 64-bit integers"
        ) from error


def _key(root, origin):
    return root + _pack_pair(*origin)


def namespace(model_id, compatibility_ids):
    digest = hashlib.sha256()
    for value in (model_id, *compatibility_ids):
        encoded = value.encode()
        digest.update(struct.pack("!I", len(encoded)))
        digest.update(encoded)
    return digest.digest()[:24]


@dataclass(frozen=True)
class PrefixBatch:
    states: tuple[dict[str, torch.Tensor], ...]
    scores: tuple[torch.Tensor, ...]


class PrefixStore:
    """Keep one immutable record per computed row, selected by KV provenance.

    History may combine rows from different computations after cache adoption.
    Accounting includes tensor bytes and a conservative per-record allowance,
    including 64 additional bytes when protected retention is enabled. The limit
    bounds retained rows, not process RSS, active requests or CUDA caches.
    """

    RECORD_OVERHEAD_BYTES = 512

    def __init__(self, max_bytes, *, protected_fraction=0.0, input_score_cache_bytes=0):
        if max_bytes < 0 or not 0 <= protected_fraction <= 1:
            raise ValueError("Invalid history budget or protected fraction")
        if input_score_cache_bytes and not 0 < input_score_cache_bytes < max_bytes:
            raise ValueError(
                "Input score cache must be positive and smaller than the history budget when enabled"
            )
        self.score_blocks = ScoreBlocks(input_score_cache_bytes)
        self.max_bytes = max_bytes - input_score_cache_bytes
        self.protected_fraction = protected_fraction
        self.record_overhead = self.RECORD_OVERHEAD_BYTES + (
            64 if protected_fraction else 0
        )
        self.bytes = 0
        self.hits = self.misses = self.evictions = 0
        # Plain dicts of bytes stay outside cyclic GC, including protected keys.
        self.rows, self._previous, self._next = {}, {}, {}
        self._oldest = self._newest = b""
        self._protected = {}
        self._protected_oldest = self._protected_newest = b""
        self.layout = None
        self.row_bytes = 0

    def capacity_tokens(self, scorers):
        """Capacity under the same packed-row accounting used by put_batch."""
        size = 0
        for scorer in scorers:
            fields = [
                *scorer.state_shapes.values(),
                ((len(scorer.outputs),), torch.float32),
            ]
            for shape, dtype in fields:
                size = (size + 7) // 8 * 8
                size += math.prod(shape) * torch.empty(0, dtype=dtype).element_size()
        size = (size + 7) // 8 * 8 + self.record_overhead
        return self.max_bytes // size

    def _unlink(self, key):
        protected = key in self._protected
        oldest = "_protected_oldest" if protected else "_oldest"
        newest = "_protected_newest" if protected else "_newest"
        previous, following = self._previous[key], self._next[key]
        if previous:
            self._next[previous] = following
        else:
            setattr(self, oldest, following)
        if following:
            self._previous[following] = previous
        else:
            setattr(self, newest, previous)

    def _touch(self, key, *, promote=False):
        protected = key in self._protected
        promoting = promote and self.protected_fraction > 0 and not protected
        newest = self._protected_newest if protected else self._newest
        if key == newest and not promoting:
            return
        if key in self._previous:
            previous = self._previous[key]
            # Retain the stored key rather than another equal bytes object.
            key = (
                self._next[previous]
                if previous
                else (self._protected_oldest if protected else self._oldest)
            )
            self._unlink(key)
        if promoting:
            self._protected[key] = True
        self._append(key)

    def _append(self, key):
        protected = key in self._protected
        oldest = "_protected_oldest" if protected else "_oldest"
        newest = "_protected_newest" if protected else "_newest"
        tail = getattr(self, newest)
        self._previous[key], self._next[key] = tail, b""
        if tail:
            self._next[tail] = key
        else:
            setattr(self, oldest, key)
        setattr(self, newest, key)

    def _rebalance(self):
        capacity = self.max_bytes // (self.record_overhead + self.row_bytes)
        quota = int(capacity * self.protected_fraction)
        while len(self._protected) > quota:
            key = self._protected_oldest
            self._unlink(key)
            del self._protected[key]
            self._append(key)

    def put_batch(
        self,
        root,
        origins,
        start,
        tokens,
        states,
        scores,
        *,
        page_size=None,
        history_window=1,
        archive_input_scores=False,
    ):
        if len(origins) != len(tokens):
            raise ValueError("Computed rows require one origin per token")
        if page_size is not None and page_size <= 0 or history_window <= 0:
            raise ValueError("Page size and history window must be positive")
        if not tokens or not self.max_bytes:
            return
        # Pack once per scoring batch. Each immutable byte slice owns exactly
        # one row, without retaining Tensor objects or an entire batch buffer.
        columns = [
            (i, name, value)
            for i, (state, score) in enumerate(zip(states, scores, strict=True))
            for name, value in (*state.items(), (None, score))
        ]
        if self.layout is None:
            self.layout = []
            for i, name, value in columns:
                size = value[0].numel() * value.element_size()
                self.row_bytes = (self.row_bytes + 7) // 8 * 8
                self.layout.append(
                    (i, name, value.shape[1:], value.dtype, self.row_bytes, size)
                )
                self.row_bytes += size
            self.row_bytes = (self.row_bytes + 7) // 8 * 8
        packed = torch.zeros(len(tokens), self.row_bytes, dtype=torch.uint8)
        for (i, name, value), layout in zip(columns, self.layout, strict=True):
            monitor, field, shape, dtype, offset, size = layout
            if (i, name, value.shape[1:], value.dtype) != (
                monitor,
                field,
                shape,
                dtype,
            ) or len(value) != len(tokens):
                raise ValueError("Prefix state layout changed within a store")
            packed[:, offset : offset + size] = (
                value.detach().contiguous().view(torch.uint8).reshape(len(tokens), size)
            )
        data = packed.numpy().tobytes()
        size = self.record_overhead + self.row_bytes
        for index, (origin, token) in enumerate(zip(origins, tokens, strict=True)):
            if origin == (0, 0):
                raise ValueError("Computed row has no origin")
            key = _key(root, origin)
            row = (
                _pack_pair(token, start + index)
                + data[index * self.row_bytes : (index + 1) * self.row_bytes]
            )
            if key in self.rows:
                if self.rows[key] != row:
                    raise ValueError("Immutable computation row changed")
                self._touch(key)
            elif size <= self.max_bytes:
                while self.bytes + size > self.max_bytes:
                    oldest = self._oldest or self._protected_oldest
                    self._unlink(oldest)
                    self._protected.pop(oldest, None)
                    del self.rows[oldest], self._previous[oldest], self._next[oldest]
                    self.bytes -= size
                    self.evictions += 1
                self.rows[key] = row
                self._touch(key)
                self.bytes += size
            if (
                self.protected_fraction
                and page_size is not None
                and key in self.rows
                and (start + index) % page_size >= page_size - history_window
            ):
                self._touch(key, promote=True)
                self._rebalance()

        if archive_input_scores and self.score_blocks.budget:
            self.score_blocks.put(root, origins, start, tokens, scores)

    def missing(self, root, origins):
        return next(
            (origin for origin in origins if _key(root, origin) not in self.rows), None
        )

    def matches(self, root, origin, position, token):
        row = self.rows.get(_key(root, origin))
        return row is not None and _PAIR.unpack_from(row) == (token, position)

    def restore(
        self, root, origins, start, tokens, *, count_lookup=True, protect=False
    ):
        if not origins or len(origins) != len(tokens):
            raise ValueError("Prefix restore requires explicit origins and tokens")
        rows = []
        for index, (origin, token) in enumerate(zip(origins, tokens, strict=True)):
            key = _key(root, origin)
            row = self.rows.get(key)
            if row is None:
                if count_lookup:
                    self.misses += 1
                return None
            if _PAIR.unpack_from(row) != (token, start + index):
                raise ValueError("Cached computation token or position mismatch")
            self._touch(key)
            rows.append(row[_PAIR.size :])
        if count_lookup:
            self.hits += 1
        if protect and self.protected_fraction:
            for origin in origins:
                self._touch(_key(root, origin), promote=True)
            self._rebalance()
        count = len(rows)
        packed = torch.frombuffer(bytearray(b"".join(rows)), dtype=torch.uint8).reshape(
            count, self.row_bytes
        )
        states, scores = [], []
        for monitor, name, shape, dtype, offset, size in self.layout:
            if len(states) <= monitor:
                states.append({})
            value = (
                packed[:, offset : offset + size]
                .contiguous()
                .view(dtype)
                .reshape(count, *shape)
            )
            if name is None:
                scores.append(value)
            else:
                states[monitor][name] = value
        return PrefixBatch(tuple(states), tuple(scores))

    def scores(self, root, origins, start, tokens, widths):
        """Read only score columns; absent exact computations remain unknown."""
        rows = []
        for index, (origin, token) in enumerate(zip(origins, tokens, strict=True)):
            key = _key(root, origin)
            row = self.rows.get(key)
            if row is not None:
                if _PAIR.unpack_from(row) != (token, start + index):
                    raise ValueError("Cached computation token or position mismatch")
                self._touch(key)
            rows.append(row)
        result = [torch.full((len(origins), width), float("nan")) for width in widths]
        for monitor, name, shape, dtype, offset, size in self.layout or ():
            if name is not None:
                continue
            missing = result[monitor][0].numpy().tobytes()
            data = bytearray(
                b"".join(
                    missing
                    if row is None
                    else row[_PAIR.size + offset : _PAIR.size + offset + size]
                    for row in rows
                )
            )
            result[monitor] = torch.frombuffer(data, dtype=dtype).reshape(
                len(rows), *shape
            )
        if self.score_blocks.budget:
            self.score_blocks.fill(root, origins, start, tokens, result)
        return result
