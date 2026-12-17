"""Model-facing lifecycle for one immutable global embedding table."""

from sglang.srt.mem_cache.engram import get_engram_store
from sglang.srt.mem_cache.engram.checkpoint import EngramCheckpoint


class HiCacheEngramTable:
    """Publish one table and look up the global IDs owned by this rank."""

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
        self.checkpoint = EngramCheckpoint(
            num_rows,
            columns,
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

    def _owned_ids(self, ids):
        mask = (ids < self.owned_start) | (ids >= self.owned_end)
        if self._row_range is not None:
            ids = ids - self._row_range[0]
        return ids.masked_fill(mask, -1)

    def lookup_into(self, ids, out, *, convert_rows) -> None:
        """Convert rows into out on the current stream before buffer reuse."""
        rows = self.store.lookup(self.table_key, self._owned_ids(ids))
        convert_rows(rows, out)
