"""Publish native rank buffers as one ordinary Mooncake Gather object."""

import ctypes
import time

from mooncake.reshard.kv_cache import encode_gather_object_header
from mooncake.store import PieceTarget, PutItem


class PieceWriter:
    """Each canonical writer fills one contiguous interval of the object."""

    def __init__(self, store, manifest, rank, cohort):
        if len(manifest.part_sizes) > 128:
            raise ValueError("PiecePut supports at most 128 writers per object")
        self.store = store
        self.manifest = manifest
        self.cohort = cohort
        self.header = bytearray(encode_gather_object_header(manifest))
        self.header_ptr = None
        self.size = manifest.part_sizes[rank]
        self.total = len(self.header) + sum(manifest.part_sizes)
        self.offset = len(self.header) + sum(manifest.part_sizes[:rank]) if rank else 0

    def close(self):
        if self.header_ptr is not None:
            if self.store.unregister_buffer(self.header_ptr) != 0:
                raise RuntimeError("failed to unregister PiecePut header")
            self.header_ptr = None

    def _register_header(self):
        if self.header_ptr is None:
            ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.header))
            if self.store.register_buffer(ptr, len(self.header)) != 0:
                raise RuntimeError("failed to register PiecePut header")
            self.header_ptr = ptr

    def _missing(self, keys, indices):
        exists = self.store.batch_is_exist([keys[i] for i in indices])
        if any(code not in (0, 1) for code in exists):
            raise RuntimeError("PiecePut object lookup failed")
        return [i for i, found in zip(indices, exists, strict=True) if not found]

    def upload(self, keys, pointers, sizes, *, backup_id: int):
        if not keys:
            return []
        write_id = f"{self.cohort}-{backup_id}"
        pending = self._missing(keys, range(len(keys)))
        result = [0] * len(keys)
        if not pending:
            return result

        target = PieceTarget(self.offset, self.total, write_id)
        items = []
        for i in pending:
            ptrs, lengths = pointers[i], sizes[i]
            if sum(lengths) != self.size:
                raise ValueError("PiecePut payload size differs from the manifest")
            if self.offset == 0:
                self._register_header()
                ptrs = [self.header_ptr, *ptrs]
                lengths = [len(self.header), *lengths]
            items.append(PutItem(keys[i], ptrs, lengths, target=target))

        # A successful piece is not an acknowledgement for the whole page.
        # A concurrent writer may also win between the probe and this put.
        codes = self.store.batch_piece_put(items)
        codes_by_index = dict(zip(pending, codes, strict=True))
        deadline = time.monotonic() + 10
        delay = 0.001
        while missing := self._missing(keys, pending):
            expired = time.monotonic() >= deadline
            pending = []
            for i in missing:
                code = codes_by_index[i]
                # Successful pieces may still need peers. OBJECT_ALREADY_EXISTS
                # and UNAVAILABLE_IN_CURRENT_STATUS can race another publisher.
                if not expired and code in (0, -705, -1010):
                    pending.append(i)
                else:
                    result[i] = code or -1
            if not pending:
                break
            time.sleep(delay)
            delay = min(delay * 2, 0.02)
        return result
