from collections import deque

import msgspec
import torch


class PendingBatch(msgspec.Struct, frozen=True):
    start: int
    tokens: tuple[int, ...]
    tensors: tuple[torch.Tensor, ...]
    timings: tuple[tuple[int, float, float], ...]
    origins: tuple[tuple[int, int], ...] = ()
    history_origins: tuple[tuple[int, int], ...] = ()
    cache_page_size: int | None = None

    def __len__(self):
        return len(self.tokens)


class _Segment(msgspec.Struct, frozen=True):
    start: int
    tokens: tuple[int, ...]
    tensors: tuple[torch.Tensor, ...]
    exported: float
    received: float
    origins: tuple[tuple[int, int], ...] = ()
    history_origins: tuple[tuple[int, int], ...] = ()
    history_window: int = 0
    cache_page_size: int | None = None

    @property
    def end(self):
        return self.start + len(self.tokens)

    def slice(self, start, end):
        left, right = start - self.start, end - self.start
        return _Segment(
            start,
            self.tokens[left:right],
            tuple(value[left:right] for value in self.tensors),
            self.exported,
            self.received,
            self.origins[left:right],
            (self.history_origins + self.origins[:left])[-self.history_window :]
            if self.history_window
            else (),
            self.history_window,
            self.cache_page_size,
        )


class PendingRows:
    def __init__(self):
        self._segments = deque()
        self._storages = {}
        self.bytes = 0
        self._rows = 0

    def __len__(self):
        return self._rows

    def contains(self, position):
        for segment in self._segments:
            if position < segment.start:
                return False
            if position < segment.end:
                return True
        return False

    __contains__ = contains

    @staticmethod
    def _joins(previous, current):
        return previous.cache_page_size == current.cache_page_size and (
            not current.origins
            or (
                current.history_origins
                == (previous.history_origins + previous.origins)[
                    -current.history_window :
                ]
            )
        )

    def origin_positions(self, needed):
        for segment in self._segments:
            for offset, origin in enumerate(segment.origins):
                if origin in needed:
                    yield origin, segment.start + offset
                    if not needed:
                        return

    def contiguous_length(self, start, limit):
        cursor, previous = start, None
        for segment in self._segments:
            if segment.end <= cursor:
                continue
            if segment.start > cursor or cursor >= start + limit:
                break
            if previous is not None and not self._joins(previous, segment):
                break
            cursor = min(segment.end, start + limit)
            previous = segment
        return cursor - start

    def _charge(self, segment, direction):
        self._rows += direction * len(segment.tokens)
        self.bytes += direction * (
            256
            + 40 * len(segment.tokens)
            + 128 * len(segment.tensors)
            + 128 * (len(segment.origins) + len(segment.history_origins))
        )
        for tensor in segment.tensors:
            storage = tensor.untyped_storage()
            key = (tensor.device, storage.data_ptr())
            size, references = self._storages.get(key, (storage.nbytes(), 0))
            if not references:
                self.bytes += size
            references += direction
            if references:
                self._storages[key] = (size, references)
            else:
                self.bytes -= size
                del self._storages[key]

    def add(
        self,
        start,
        tokens,
        tensors,
        exported,
        received,
        origins=(),
        history_origins=(),
        history_window=0,
        cache_page_size=None,
    ):
        if (
            start < 0
            or not tensors
            or any(
                value.ndim != 2 or len(value) != len(tokens) or value.shape[1] == 0
                for value in tensors
            )
        ):
            raise ValueError("Invalid pending feature segment")
        if not tokens:
            return 0
        if origins and len(origins) != len(tokens):
            raise ValueError("Pending origins do not match token count")
        incoming = _Segment(
            start,
            tuple(tokens),
            tuple(tensors),
            exported,
            received,
            tuple(origins),
            tuple(history_origins),
            history_window,
            cache_page_size,
        )
        if not self._segments or start >= self._segments[-1].end:
            self._segments.append(incoming)
            self._charge(incoming, 1)
            return len(tokens)
        additions, cursor = [], start
        for segment in self._segments:
            left, right = max(start, segment.start), min(incoming.end, segment.end)
            if left >= right:
                continue
            if (
                incoming.tokens[left - start : right - start]
                != segment.tokens[left - segment.start : right - segment.start]
            ):
                raise ValueError("Pending token mismatch")
            if incoming.origins and (
                incoming.origins[left - start : right - start]
                != segment.origins[left - segment.start : right - segment.start]
            ):
                raise ValueError("Pending computation changed without a new epoch")
            if incoming.origins and (
                incoming.slice(left, right).history_origins
                != segment.slice(left, right).history_origins
            ):
                raise ValueError("Immutable pending history changed")
            if incoming.origins and any(
                not torch.equal(
                    new[left - start : right - start],
                    old[left - segment.start : right - segment.start],
                )
                for new, old in zip(incoming.tensors, segment.tensors, strict=True)
            ):
                raise ValueError("Immutable pending features changed")
            if cursor < left:
                additions.append(incoming.slice(cursor, left))
            cursor = max(cursor, right)
        if cursor < incoming.end:
            additions.append(incoming.slice(cursor, incoming.end))
        if additions:
            self._segments = deque(
                sorted((*self._segments, *additions), key=lambda s: s.start)
            )
            for segment in additions:
                self._charge(segment, 1)
        return sum(len(s.tokens) for s in additions)

    def peek(self, start, max_rows):
        if max_rows <= 0:
            raise ValueError("Pending batch size must be positive")
        selected, cursor = [], start
        for segment in self._segments:
            if segment.end <= cursor:
                continue
            if segment.start > cursor or cursor >= start + max_rows:
                break
            if selected and not self._joins(selected[-1], segment):
                break
            end = min(segment.end, start + max_rows)
            selected.append(segment.slice(cursor, end))
            cursor = end
        if not selected:
            return PendingBatch(start, (), (), ())
        tensors = selected[0].tensors
        if len(selected) > 1:
            tensors = tuple(
                torch.cat(values)
                for values in zip(*(s.tensors for s in selected), strict=True)
            )
        return PendingBatch(
            start,
            tuple(token for segment in selected for token in segment.tokens),
            tensors,
            tuple((len(s.tokens), s.exported, s.received) for s in selected),
            tuple(origin for segment in selected for origin in segment.origins),
            selected[0].history_origins,
            selected[0].cache_page_size,
        )

    def consume(self, start, count):
        if count < 0:
            raise ValueError("Consumed row count must be nonnegative")
        if not count:
            return
        end = start + count
        covered = 0
        for segment in self._segments:
            if segment.start >= end:
                break
            covered += max(0, min(end, segment.end) - max(start, segment.start))
        if covered != count:
            raise ValueError("Cannot consume missing pending rows")
        if self._segments[0].start == start:
            while self._segments and self._segments[0].start < end:
                segment = self._segments.popleft()
                self._charge(segment, -1)
                if segment.end > end:
                    tail = segment.slice(end, segment.end)
                    self._segments.appendleft(tail)
                    self._charge(tail, 1)
            return
        retained = deque()
        for segment in self._segments:
            if segment.end <= start or segment.start >= end:
                retained.append(segment)
                continue
            self._charge(segment, -1)
            if segment.start < start:
                head = segment.slice(segment.start, start)
                retained.append(head)
                self._charge(head, 1)
            if segment.end > end:
                tail = segment.slice(end, segment.end)
                retained.append(tail)
                self._charge(tail, 1)
        self._segments = retained

    def conflicts_with_tokens(self, token_ids):
        limit = len(token_ids)
        for segment in self._segments:
            if segment.start >= limit:
                break
            end = min(segment.end, limit)
            if segment.tokens[: end - segment.start] != tuple(
                token_ids[segment.start : end]
            ):
                return True
        return False

    def drop_range(self, start, end=None):
        if (end is not None and start >= end) or not self._segments:
            return
        retained = deque()
        for segment in self._segments:
            if segment.end <= start or (end is not None and segment.start >= end):
                retained.append(segment)
                continue
            self._charge(segment, -1)
            if segment.start < start:
                head = segment.slice(segment.start, start)
                retained.append(head)
                self._charge(head, 1)
            if end is not None and segment.end > end:
                tail = segment.slice(end, segment.end)
                retained.append(tail)
                self._charge(tail, 1)
        self._segments = retained

    def clear(self):
        self._segments.clear()
        self._storages.clear()
        self.bytes = self._rows = 0
