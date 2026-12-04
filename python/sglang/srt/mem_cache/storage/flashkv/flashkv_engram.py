"""Online FlashKV byte-row lookup for immutable Engram tables.

Model hashing, computational sharding, dequantization and graph segmentation
stay in SGLang. Object placement and TCP/RDMA selection stay in FlashKV.
"""

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import partial

import torch

from sglang.srt.mem_cache.engram.store import (
    EngramOptions,
    EngramStore,
    TableRegistration,
)
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

_TABLE_WAIT_SECONDS = 1800


class _LookupBuffer:
    """Own one reusable allocation, its native registration and pending GPU copy.

    Unlike a persistent host table, this buffer grows with the request size.
    Wait before reuse/release; register only on allocation, never on lookup.
    """

    def __init__(self, store, width, device, pinned):
        self.store = store
        self.width = width
        self.device = device
        self.pinned = pinned
        self.tensor = None
        self.rows = None
        self._registration = None
        self._copy = None
        self._release_failed = False

    def wait(self):
        if self._copy is not None:
            self._copy.synchronize()

    def reserve(self, count):
        if self._release_failed:
            raise RuntimeError("Lookup buffer release failed; restart storage")
        if self.tensor is not None and len(self.tensor) >= count:
            self.wait()
            return

        self.close()
        capacity = 1 << (max(1, count) - 1).bit_length()
        tensor = torch.empty(
            (capacity, 1, self.width),
            dtype=torch.uint8,
            device=self.device,
            pin_memory=self.pinned,
        )

        rows = tensor if tensor.is_cuda else tensor.numpy()
        registration = self.store.register_buffer(rows)
        registration.__enter__()
        self.tensor, self.rows, self._registration = tensor, rows, registration

    def read(self, table_id, indices, device):
        """Read into registered storage and return owned rows on the consumer device."""
        self.reserve(indices.size)
        buffer = self.tensor[: indices.size]
        rows = self.rows[: indices.size]
        try:
            # RFC -1 preserves output; this adapter returns zero for missing IDs.
            if buffer.is_cuda:
                rows.zero_()
            else:
                rows.fill(0)

            self.store.lookup([table_id], indices, rows, registered=True)
            if device.type == "cuda" and not buffer.is_cuda:
                return buffer.to(device, non_blocking=True)
            return buffer.clone()
        finally:
            # Even a failed read/copy may have queued scatter or copy work.
            if device.type == "cuda":
                if self._copy is None:
                    self._copy = torch.cuda.Event()
                self._copy.record(torch.cuda.current_stream(device))

    def close(self):
        if self._release_failed:
            raise RuntimeError("Lookup buffer release failed; restart storage")
        self.wait()
        if self._registration is not None:
            # If release raises (including interruption), retain the allocation
            # and fail closed. Its registration state can no longer be assumed.
            self._release_failed = True
            self._registration.__exit__(None, None, None)
            self._registration = None
            self._release_failed = False
        self.tensor = self.rows = self._copy = None


def _copy_rows_into(rows, start, chunk):
    chunk[:] = rows[start : start + len(chunk)]


def _validated_options(options: dict) -> tuple[str, bool]:
    """Read namespace and gpu_read; shared with config-time resolution."""
    unknown = options.keys() - {"namespace", "gpu_read"}
    if unknown:
        raise ValueError(f"Unknown --hi-engram-config options: {sorted(unknown)}")
    namespace = options.get("namespace")
    if not isinstance(namespace, str) or not namespace:
        raise ValueError(
            "Engram namespace must identify the checkpoint and layout revision"
        )
    gpu_read = options.get("gpu_read", True)
    if type(gpu_read) is not bool:
        raise ValueError("gpu_read must be a boolean")
    return namespace, gpu_read


class FlashKVEngramStore(EngramStore):
    """One FlashKV namespace on this rank: connection, GPU reader, staging pools.

    Model layers register their byte tables here as the model is built. The first
    publication opens one FlashKV connection (its IO pool and transfer engine) for
    all of them, and the rank mounts one GPU reader instead of one per layer. Each
    table stays an immutable byte matrix; this object only owns what the layers
    share.
    """

    @staticmethod
    def resolve_options(options: dict, *, backend: str) -> EngramOptions:
        # CPU-issued reads copy lookup IDs host-side, which a full graph cannot
        # replay; GPU-initiated reads keep the lookup on the captured stream.
        _, gpu_read = _validated_options(options)
        return EngramOptions(
            backend=backend,
            supports_cuda_graph=gpu_read,
            requires_cuda=True,
        )

    def __init__(self, options, *, layout):
        super().__init__(options, layout=layout)
        namespace, gpu_read = _validated_options(options)

        self.namespace = f"{namespace}/{layout}"
        self.device = torch.cuda.current_device() if torch.cuda.is_initialized() else -1
        self.supports_cuda_graph = gpu_read
        self.reuses_lookup_buffer = gpu_read
        self._is_writer = get_parallel().tp_rank == 0
        self._table_lock = threading.Lock()
        self._specs = {}
        # Opened by the first publication with every table registered by then.
        self.engram = None
        self.loaded = set()
        self._buffers = {}
        self._cpu_lookup_lock = threading.Lock()
        self._gpu_tables = {}
        self._executor = None
        self._gpu_reader = self._create_gpu_reader() if gpu_read else None

    def _create_gpu_reader(self):
        from flashkv.engram.gpu.client import GpuReadClient

        capacity = GpuReadClient.DEFAULT_OUTPUT_BYTES
        output = torch.empty(
            capacity + GpuReadClient.OUTPUT_TRAILER_BYTES,
            dtype=torch.uint8,
            device=torch.device("cuda", self.device),
        )
        reader = GpuReadClient(output_buffer=output)
        logger.info(
            "Engram GPU RDMA output pool on %s: %d payload bytes",
            output.device,
            capacity,
        )
        return reader

    def _check_open(self):
        if self.closed:
            raise RuntimeError("FlashKV Engram storage is closed")

    def _max_lookup_rows(self, row_bytes):
        """Rows one lookup may request from the shared GPU output pool."""
        if self._gpu_reader is None:
            return None
        capacity = self._gpu_reader.output_capacity // 256 * 256
        rows = capacity // row_bytes
        if not rows:
            raise ValueError("GPU reader output pool must fit one aligned row")
        return rows

    def register_table(self, table_id, num_rows, row_bytes, *, owned_range=None):
        """Register a named table. Repeated registrations must use the same row layout."""
        spec = {"num_rows": num_rows, "row_bytes": row_bytes}
        with self._table_lock:
            self._check_open()
            if self.engram is not None:
                raise RuntimeError(
                    "FlashKV fixes an Engram store's tables at the first "
                    f"publication; register {table_id!r} before it"
                )
            if self._specs.setdefault(table_id, spec) != spec:
                raise ValueError(
                    f"Engram table {table_id!r} already has another layout"
                )
            return TableRegistration(
                table_id,
                # Whether the namespace already holds the table is only known once
                # the client is open; publication then skips the upload.
                needs_population=self._is_writer,
                max_lookup_rows=self._max_lookup_rows(row_bytes),
            )

    def publish(self, key, rows=None, *, read_rows_into=None):
        """Publish complete byte rows, or attach an existing table with rows=None."""
        with self._table_lock:
            self._check_open()
            if key in self.loaded:
                if rows is not None or read_rows_into is not None:
                    raise RuntimeError(
                        "Live Engram weight reload is unsupported; restart the engine"
                    )
                # The rank already attached this table; there is nothing left to wait
                # for, so a second table object sharing it is a no-op.
                return

            spec = self._specs[key]
            expected = (spec["num_rows"], spec["row_bytes"])
            if rows is not None and (
                not isinstance(rows, torch.Tensor)
                or rows.device.type != "cpu"
                or rows.dtype != torch.uint8
                or not rows.is_contiguous()
                or rows.shape != expected
            ):
                raise ValueError(
                    f"Engram checkpoint does not match global byte table {key}"
                )
            if self.engram is None:
                from flashkv.engram import EngramStore as FlashKVClient

                self.engram = FlashKVClient(
                    tables=self._specs,
                    namespace=self.namespace,
                    gpu_device_id=self.device,
                )

            deadline = time.monotonic() + _TABLE_WAIT_SECONDS
            while not self.engram.is_populated(key):
                if self._is_writer:
                    if rows is None and read_rows_into is None:
                        raise ValueError(
                            f"Publishing Engram table {key} requires complete byte rows"
                        )
                    logger.info(
                        "FlashKV Engram publishing %s: %s global rows", key, expected
                    )
                    if read_rows_into is None:
                        # Copying chunks keeps FlashKV's registration to its
                        # slot pool instead of the whole assembled table.
                        read_rows_into = partial(_copy_rows_into, rows.detach().numpy())
                    self.engram.populate(key, read_rows_into=read_rows_into)
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Waiting for visible FlashKV Engram table: {key}"
                    )
                time.sleep(0.1)

            if self._gpu_reader is not None:
                self._gpu_tables[key] = self._gpu_reader.prepare(self.engram, key)

            self.loaded.add(key)
            logger.info(
                "FlashKV Engram attached %s: %s global rows for online lookup",
                key,
                expected,
            )

    def lookup(self, key, ids):
        (rows,) = self.lookup_many((key,), ids)
        return rows

    def lookup_many(self, table_ids, ids):
        """Fetch global IDs once for multiple byte tables (e.g. weights/scales).

        CPU-issued I/O uses an eager graph segment and returns owned tensors.
        GPU-issued I/O is graph-safe and borrows the shared pool: consume its rows
        on the same stream before the next lookup, as the embedding does.
        """
        self._check_open()
        table_ids = tuple(table_ids)
        if not table_ids or any(name not in self.loaded for name in table_ids):
            raise RuntimeError("Initialize Engram tables before lookup")
        if ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("Engram IDs must be int32 or int64")
        unique_tables = dict.fromkeys(table_ids)
        if self._gpu_reader is not None:
            outputs = self._lookup_gpu(unique_tables, ids)
        else:
            # Synchronous lookups and the prefetch worker borrow the same pools.
            with self._cpu_lookup_lock:
                outputs = self._lookup_cpu(unique_tables, ids)
        return tuple(outputs[name] for name in table_ids)

    def _lookup_cpu(self, table_ids, ids):
        """CPU-issued I/O, with registered GPU destinations or pinned CPU staging."""
        if ids.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("FlashKV online lookup requires breakable CUDA graphs")
        direct = ids.is_cuda and self.engram.supports_direct_gpu_read
        device = ids.device if direct else torch.device("cpu")
        indices = ids.detach().reshape(-1, 1).cpu().contiguous().numpy()
        outputs = {}
        for name in table_ids:
            # Key by the consumer device: a pinned CPU pool's completion event
            # also belongs to that GPU and cannot be re-recorded on another one.
            width = self._specs[name]["row_bytes"]
            key = (width, ids.device, device)
            pool = self._buffers.get(key)
            if pool is None:
                pool = _LookupBuffer(
                    self.engram,
                    width,
                    device,
                    ids.is_cuda and not direct,
                )
                self._buffers[key] = pool
            output = pool.read(name, indices, ids.device)
            outputs[name] = output.view(*ids.shape, width)
        return outputs

    def _lookup_gpu(self, table_ids, ids):
        """GPU-issued I/O into nonoverlapping slices of the shared session pool."""
        if not ids.is_cuda:
            raise ValueError("GPU-initiated Engram lookup requires CUDA IDs")
        ids = ids.contiguous()
        spans = {
            name: (ids.numel() * self._specs[name]["row_bytes"] + 255) // 256 * 256
            for name in table_ids
        }
        required = sum(spans.values())
        if required > self._gpu_reader.output_capacity:
            raise ValueError(
                f"Engram lookup needs {required} bytes; GPU reader output pool is too small"
            )
        outputs = {}
        offset = 0
        for name, span in spans.items():
            outputs[name] = self._gpu_reader.lookup(
                self._gpu_tables[name], ids, offset=offset, zero_missing=True
            )
            offset += span
        return outputs

    def prefetch(self, key, ids, stream):
        self._check_open()
        if self._gpu_reader is not None:
            raise ValueError("GPU lookup is already asynchronous on its CUDA stream")
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="engram-read"
            )
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(ids.device))
        ids.record_stream(stream)

        def read():
            with torch.cuda.device(ids.device), torch.cuda.stream(stream):
                stream.wait_event(ready)
                return self.lookup(key, ids)

        return self._executor.submit(read)

    def close(self):
        if self.closed:
            return
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        for pool in self._buffers.values():
            pool.close()
        self._buffers.clear()
        if self._gpu_reader is not None:
            torch.cuda.synchronize(self._gpu_reader.device)
            self._gpu_tables.clear()
        if self.engram is not None:
            self.engram.close()
        # The reader's prepared tables borrow the connection, so it closes last.
        if self._gpu_reader is not None:
            self._gpu_reader.close()
            self._gpu_reader = None
        self.closed = True

    def __del__(self):
        with suppress(Exception):
            self.close()
