"""Rank-owned local Mooncake snapshots for immutable Engram tables."""

import logging
import threading
from pathlib import Path

import torch

from sglang.srt.mem_cache.engram.store import (
    EngramOptions,
    EngramStore,
    TableRegistration,
)

logger = logging.getLogger(__name__)


def _local_dir(options):
    unknown = options.keys() - {"local_dir"}
    if unknown:
        raise ValueError(f"Unknown --hi-engram-config options: {sorted(unknown)}")
    local_dir = options.get("local_dir", "/dev/shm/sglang-engram")
    if not isinstance(local_dir, str) or not local_dir:
        raise ValueError("--hi-engram-config local_dir must be a nonempty string")
    return local_dir


class MooncakeEngramStore(EngramStore):
    @staticmethod
    def resolve_options(options, *, backend):
        _local_dir(options)
        return EngramOptions(
            backend=backend,
            supports_cuda_graph=True,
            requires_cuda=False,
        )

    def __init__(self, options, *, layout):
        super().__init__(options, layout=layout)
        self.local_dir = Path(_local_dir(options)).resolve()
        self._lock = threading.Lock()
        self._specs = {}
        # Opened by the first publication with every table registered by then.
        self._native = None
        self._loaded = set()

    def register_table(self, table_id, num_rows, row_bytes, *, owned_range=None):
        if owned_range is not None:
            num_rows = owned_range[1] - owned_range[0]
        with self._lock:
            if self.closed:
                raise RuntimeError("Mooncake Engram store is closed")
            if self._native is not None:
                raise RuntimeError(
                    "Mooncake fixes an Engram store's tables at the first "
                    f"publication; register {table_id!r} before it"
                )
            # table_id may repeat within a store; the count makes each key unique.
            key = f"{len(self._specs)}/{table_id}"
            self._specs[key] = {"num_rows": num_rows, "row_bytes": row_bytes}
            return TableRegistration(key, row_range=owned_range)

    def publish(self, key, rows=None, *, read_rows_into=None):
        with self._lock:
            if self.closed:
                raise RuntimeError("Mooncake Engram store is closed")
            if key in self._loaded:
                raise RuntimeError("Engram table is already initialized")
            if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up Engram tables before CUDA graph capture")

            spec = self._specs[key]
            shape = (spec["num_rows"], spec["row_bytes"])
            if read_rows_into is None and (
                rows is None
                or rows.device.type != "cpu"
                or rows.dtype != torch.uint8
                or rows.shape != shape
            ):
                raise ValueError(
                    f"Engram initialization requires a CPU byte matrix of shape {shape}"
                )
            if self._native is None:
                from mooncake.engram import EngramStore as NativeEngramStore

                self._native = NativeEngramStore(
                    tables=self._specs,
                    namespace="sglang-v1",
                    local_dir=self.local_dir,
                    persistent=False,
                )
            if read_rows_into is not None:
                rows = torch.empty(shape, dtype=torch.uint8, device="cpu")
                read_rows_into(0, rows.numpy())
            self._native.populate(key, rows.detach().contiguous().numpy())
            self._loaded.add(key)
            logger.info("Mooncake Engram: published %s rows of %s bytes", *shape)

    def lookup(self, key, ids):
        if key not in self._loaded:
            raise RuntimeError("Initialize Engram storage before lookup")
        if ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("Engram row IDs must be int32 or int64")
        width = self._specs[key]["row_bytes"]
        native = self._native
        indices = ids.reshape(-1, 1).contiguous()
        output = torch.zeros(
            (indices.shape[0], 1, width), dtype=torch.uint8, device=ids.device
        )
        if indices.numel():
            if ids.is_cuda:
                native.lookup(
                    [key],
                    indices,
                    output,
                    stream=torch.cuda.current_stream(ids.device).cuda_stream,
                )
            else:
                native.lookup([key], indices.numpy(), output.numpy())
        return output.view(*ids.shape, width)

    def close(self):
        with self._lock:
            if self._native is not None:
                self._native.close()
                self._native = None
            self.closed = True
            self._loaded.clear()
            self._specs.clear()
