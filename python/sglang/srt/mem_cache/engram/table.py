"""Model-facing lifecycle for one immutable global embedding table."""

import threading
from bisect import bisect_right
from contextlib import ExitStack, contextmanager
from functools import partial

import torch

from sglang.srt.mem_cache.engram import get_engram_store
from sglang.srt.mem_cache.engram.checkpoint import SafetensorRows


class EngramCheckpoint:
    """Assemble global row ranges for each named column of a packed byte row.

    Rows are numbered globally except where a name says otherwise: a store
    addresses the rows it asked this worker for from ``self.start``, and a
    deferred source addresses its own rows from the global row it begins at.
    """

    def __init__(self, num_rows, columns, *, needs_population, row_range=None):
        self.num_rows = num_rows
        self.start, self.stop = row_range or (0, num_rows)
        self.columns = {}
        self.ranges = {name: [] for name in columns}
        self.lock = threading.Lock()
        offset = 0
        for name, (width, dtype) in columns.items():
            end = offset + width * dtype.itemsize
            self.columns[name] = (slice(offset, end), width, dtype)
            offset = end
        self.row_bytes = offset
        # False when the store will not ask this worker for rows: ranges are
        # still validated, but no payload is kept or read.
        self.needs_population = needs_population
        self.rows = None
        self.sources = {name: {} for name in columns}

    def load(self, component, tensor, *, start=None):
        column, width, dtype = self.columns[component]
        deferred = isinstance(tensor, SafetensorRows)
        if start is None:
            if (
                tensor.dtype != dtype
                or tuple(tensor.shape) != (self.num_rows, width)
                or (
                    not deferred
                    and (tensor.device.type != "cpu" or not tensor.is_contiguous())
                )
            ):
                raise ValueError(
                    "Engram checkpoint component does not match the model layout"
                )
            start = 0
        if len(tensor.shape) != 2 or tensor.shape[1] != width:
            raise ValueError("Invalid Engram checkpoint row shape")
        end = start + tensor.shape[0]
        if not 0 <= start < end <= self.num_rows:
            raise ValueError("Invalid Engram checkpoint row range")

        with self.lock:
            ranges = self.ranges[component]
            if (start, end) in ranges:
                raise RuntimeError(f"Duplicate Engram checkpoint range for {component}")
            lo, hi = max(start, self.start), min(end, self.stop)
            if self.needs_population and lo < hi:
                if deferred:
                    self.sources[component][start] = tensor
                else:
                    # Tensor-only loaders may reuse their input as soon as this returns.
                    if self.rows is None:
                        self.rows = torch.empty(
                            (self.stop - self.start, self.row_bytes),
                            device="cpu",
                            dtype=torch.uint8,
                        )
                    target = self.rows[lo - self.start : hi - self.start, column]
                    target.view(dtype).copy_(tensor.detach()[lo - start : hi - start])
            ranges.append((start, end))

    def validate(self):
        for name, ranges in self.ranges.items():
            ranges.sort()
            end = 0
            for start, stop in ranges:
                if start != end:
                    raise ValueError(
                        f"Engram checkpoint has missing or overlapping rows for {name}"
                    )
                end = stop
            if end != self.num_rows:
                raise ValueError(f"Incomplete Engram checkpoint for {name}")

    def _owned_sources(self):
        """Yield each deferred source with the global rows this worker reads from it."""
        for name, sources in self.sources.items():
            for source_start, source in sources.items():
                lo = max(source_start, self.start)
                hi = min(source_start + source.shape[0], self.stop)
                yield name, source, source_start, lo, hi

    @contextmanager
    def open_rows(self):
        """Yield the ``(rows, read_rows_into)`` pair that ``EngramStore.publish`` takes.

        Both are None when this worker only attaches. The reader borrows the
        source files, which close when the context exits.
        """
        with self.lock, ExitStack() as resources:
            self.validate()
            if not self.needs_population:
                yield None, None
                return

            files = {}
            for _, source, *_ in self._owned_sources():
                if source.path not in files:
                    file = resources.enter_context(open(source.path, "rb", buffering=0))
                    files[source.path] = file.fileno()
            resources.callback(self._drop_cached_sources, files)
            if self.rows is None:
                yield None, partial(self.read_rows_into, files=files)
                return

            for name, source, source_start, lo, hi in self._owned_sources():
                column, _, dtype = self.columns[name]
                target = self.rows[lo - self.start : hi - self.start, column]
                source.copy_into(
                    files[source.path], lo - source_start, target.view(dtype)
                )
            yield self.rows, None

    def _drop_cached_sources(self, files):
        # Each read drops only its whole pages; this takes the pages that
        # straddle two reads of the same source.
        for _, source, source_start, lo, hi in self._owned_sources():
            source.drop_cached_rows(
                files[source.path], lo - source_start, hi - source_start
            )

    def read_rows_into(self, local_start, buffer, *, files):
        """Fill one caller-owned chunk, even when it crosses source shard boundaries.

        ``local_start`` counts from the first row this worker populates.
        """
        rows = torch.from_numpy(buffer)
        begin = self.start + local_start
        end = begin + len(rows)
        if not self.start <= begin <= end <= self.stop:
            raise ValueError("Engram reader request exceeds its table shard")
        for name, (column, _, dtype) in self.columns.items():
            ranges = self.ranges[name]
            index = bisect_right(ranges, (begin, self.num_rows)) - 1
            at = begin
            while at < end:
                source_start, source_stop = ranges[index]
                upto = min(source_stop, end)
                target = rows[at - begin : upto - begin, column].view(dtype)
                source = self.sources[name][source_start]
                source.copy_into(files[source.path], at - source_start, target)
                at = upto
                index += 1


class HiCacheEngramTable:
    """Publish or attach one table and look up the global IDs owned by this rank."""

    def __init__(
        self,
        *,
        table_id,
        layout,
        num_rows,
        columns,
        owned_range,
    ):
        self.owned_start, self.owned_end = owned_range
        row_bytes = sum(width * dtype.itemsize for width, dtype in columns.values())
        self.store = get_engram_store(layout=layout)
        registration = self.store.register_table(
            table_id, num_rows, row_bytes, owned_range=owned_range
        )
        self.table_key = registration.key
        self._row_range = registration.row_range
        self.max_lookup_rows = registration.max_lookup_rows
        self.checkpoint = EngramCheckpoint(
            num_rows,
            columns,
            needs_population=registration.needs_population,
            row_range=registration.row_range,
        )

    def load_checkpoint_component(self, component, tensor, *, start=None):
        if self.checkpoint is None:
            raise RuntimeError("Live Engram weight reload requires an engine restart")
        self.checkpoint.load(component, tensor, start=start)

    def initialize(self):
        if self.checkpoint is None:
            raise RuntimeError("Engram table is already initialized")
        with self.checkpoint.open_rows() as (rows, read_rows_into):
            self.store.publish(self.table_key, rows, read_rows_into=read_rows_into)
        self.checkpoint = None

    @property
    def supports_cuda_graph(self):
        return self.store.supports_cuda_graph

    @property
    def reuses_lookup_buffer(self):
        return self.store.reuses_lookup_buffer

    def _owned_ids(self, ids):
        mask = (ids < self.owned_start) | (ids >= self.owned_end)
        if self._row_range is not None:
            ids = ids - self._row_range[0]
        return ids.masked_fill(mask, -1)

    def lookup_into(self, ids, out, *, convert_rows) -> None:
        """Write embeddings into out. convert_rows(packed, dest) must consume
        the borrowed packed rows on the current stream before returning.
        """
        for tile_ids, dest in self._iter_tiles(ids, out):
            rows = self.store.lookup(self.table_key, self._owned_ids(tile_ids))
            convert_rows(rows, dest)

    def _iter_tiles(self, ids, out):
        limit = self.max_lookup_rows
        if limit is None or ids.numel() <= limit:
            yield ids, out
            return
        if limit < 1:
            raise ValueError("GPU Engram output pool cannot fit one aligned row")
        # Keep complete trailing dimensions where possible. Slicing the caller's
        # output also preserves its strides when it is a view into a larger buffer.
        trailing = ids.numel() // ids.size(0)
        if trailing > limit:
            for i in range(ids.size(0)):
                yield from self._iter_tiles(ids[i], out[i])
            return
        step = limit // trailing
        for start in range(0, ids.size(0), step):
            tile = slice(start, start + step)
            yield ids[tile], out[tile]

    def prefetch_rows_async(self, ids, stream):
        """Return a Future of owned packed rows from a CPU-issued lookup."""
        return self.store.prefetch(self.table_key, self._owned_ids(ids), stream)
