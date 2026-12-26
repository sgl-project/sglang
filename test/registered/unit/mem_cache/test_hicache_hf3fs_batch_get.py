"""
Unit tests for HiCacheHF3FS._batch_get partial-hit alignment (3FS backend).

``_batch_get`` builds ``file_offsets`` only from keys whose page index is not
``None`` (partial L3 hits). The target tensors passed to ``batch_read`` must be
filtered with the same ``batch_indices``; otherwise the read result of one key
is written into another key's tensor.

These tests drive the real ``HiCacheHF3FS`` through the mock file client and
the in-memory local metadata client: each hit key is written with a distinct
payload via ``_batch_set``, then ``_batch_get`` runs over a superset of keys so
``page_indices`` contains ``None`` at controlled positions. The per-key payload
assertion fails if any read lands in the wrong tensor.

Pure CPU tests: no server, no CUDA, no 3FS deployment.
Run with:
    python3 -m pytest test/registered/unit/mem_cache/test_hicache_hf3fs_batch_get.py -v
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import os
import shutil
import tempfile

import torch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.storage.hf3fs.hf3fs_client import Hf3fsMockClient
from sglang.srt.mem_cache.storage.hf3fs.mini_3fs_metadata_server import (
    Hf3fsLocalMetadataClient,
)
from sglang.srt.mem_cache.storage.hf3fs.storage_hf3fs import (
    HiCacheHF3FS,
    _PoolStorageCtx,
)
from sglang.test.test_utils import CustomTestCase


class HiCacheHF3FSBatchGetAlignmentTest(CustomTestCase):
    """_batch_get must align file_results with batch_indices on partial hits."""

    PAGE_BYTES = 16
    NUM_PAGES = 128
    MISS_FILL = 0xFF

    def setUp(self):
        super().setUp()
        self.tmp_dir = tempfile.mkdtemp(prefix="hf3fs_batch_get_unit_")
        self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)

    def _make_storage(self, entries):
        storage = HiCacheHF3FS(
            rank=0,
            file_path=os.path.join(self.tmp_dir, f"hf3fs-entries{entries}.bin"),
            file_size=self.PAGE_BYTES * self.NUM_PAGES,
            numjobs=1,
            bytes_per_page=self.PAGE_BYTES,
            entries=entries,
            client_timeout=5,
            dtype=torch.uint8,
            metadata_client=Hf3fsLocalMetadataClient(),
            use_mock_client=True,
        )
        self.addCleanup(storage.close)
        return storage

    def _run_partial_hit(self, hit_positions, num_keys, entries):
        """Write a distinct payload per hit key, then batch-get all keys.

        Returns (results, targets, payloads) for the caller to assert on.
        """
        storage = self._make_storage(entries=entries)
        keys = [f"key-{i}" for i in range(num_keys)]
        hit_keys = [keys[i] for i in hit_positions]
        payloads = [
            torch.full((self.PAGE_BYTES,), 0xA0 + pos, dtype=torch.uint8)
            for pos in range(len(hit_positions))
        ]
        self.assertTrue(all(storage._batch_set(hit_keys, payloads)))

        targets = [
            torch.full((self.PAGE_BYTES,), self.MISS_FILL, dtype=torch.uint8)
            for _ in range(num_keys)
        ]
        results = storage._batch_get(keys, targets)
        return results, targets, payloads

    def _assert_alignment(self, hit_positions, num_keys, results, targets, payloads):
        expected = [i in hit_positions for i in range(num_keys)]
        self.assertEqual(results, expected)
        for pos, i in enumerate(hit_positions):
            self.assertTrue(
                torch.equal(targets[i], payloads[pos]),
                f"key {i} does not contain its own payload (misaligned read)",
            )
        for i in range(num_keys):
            if i not in hit_positions:
                self.assertTrue(
                    torch.equal(
                        targets[i], torch.full_like(targets[i], self.MISS_FILL)
                    ),
                    f"miss key {i} was written into",
                )

    def test_partial_hit_scattered(self):
        # Misses before/after/between hits; ragged last batch (5 hits, entries=2).
        hits = (0, 2, 4, 5, 7)
        results, targets, payloads = self._run_partial_hit(hits, num_keys=8, entries=2)
        self._assert_alignment(hits, 8, results, targets, payloads)

    def test_partial_hit_leading_miss(self):
        # A miss at position 0 shifts every subsequent offset/tensor pairing.
        hits = (1, 2, 4)
        results, targets, payloads = self._run_partial_hit(hits, num_keys=6, entries=2)
        self._assert_alignment(hits, 6, results, targets, payloads)

    def test_partial_hit_consecutive_misses(self):
        hits = (0, 3, 4)
        results, targets, payloads = self._run_partial_hit(hits, num_keys=6, entries=2)
        self._assert_alignment(hits, 6, results, targets, payloads)

    def test_all_hits(self):
        # No None entries: file_results equals the full values list.
        hits = tuple(range(6))
        results, targets, payloads = self._run_partial_hit(hits, num_keys=6, entries=2)
        self._assert_alignment(hits, 6, results, targets, payloads)

    def test_all_misses(self):
        hits = ()
        results, targets, payloads = self._run_partial_hit(hits, num_keys=4, entries=2)
        self._assert_alignment(hits, 4, results, targets, payloads)

    def test_single_entry_batches(self):
        # One page per batch: misalignment shows up as off-by-one pairings.
        hits = (1, 3, 5)
        results, targets, payloads = self._run_partial_hit(hits, num_keys=6, entries=1)
        self._assert_alignment(hits, 6, results, targets, payloads)

    def test_entries_larger_than_hits(self):
        # Single batch shorter than entries (ragged slice).
        hits = (2, 5)
        results, targets, payloads = self._run_partial_hit(hits, num_keys=7, entries=16)
        self._assert_alignment(hits, 7, results, targets, payloads)


class HiCacheHF3FSPageReuseTest(CustomTestCase):
    """A page evicted and reused between lookup and read must be a miss.

    The metadata lookup does not pin the page: a concurrent backup can evict
    the key and write another key's data to the same page before the file
    read runs. Reporting a hit then returns the other key's bytes. These
    tests wrap ``batch_read`` to run the evicting backup deterministically
    between the lookup and the read, with a shared metadata client and a
    tiny file so the next backup evicts the read key.
    """

    PAGE_BYTES = 16

    def setUp(self):
        super().setUp()
        self.tmp_dir = tempfile.mkdtemp(prefix="hf3fs_page_reuse_unit_")
        self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)
        self.metadata = Hf3fsLocalMetadataClient()

    def _make_storage(self, num_pages, file_name="pages.bin"):
        storage = HiCacheHF3FS(
            rank=0,
            file_path=os.path.join(self.tmp_dir, file_name),
            file_size=self.PAGE_BYTES * num_pages,
            numjobs=1,
            bytes_per_page=self.PAGE_BYTES,
            entries=8,
            client_timeout=5,
            dtype=torch.uint8,
            metadata_client=self.metadata,
            use_mock_client=True,
        )
        self.addCleanup(storage.close)
        return storage

    def _payload(self, value):
        return torch.full((self.PAGE_BYTES,), value, dtype=torch.uint8)

    def test_evicted_and_reused_page_is_a_miss(self):
        # One physical page: backing up B evicts A and reuses its page.
        reader = self._make_storage(num_pages=1)
        writer = self._make_storage(num_pages=1)
        self.assertEqual(writer._batch_set(["A"], [self._payload(1)]), [True])

        raw_read = reader.clients[0].batch_read

        def delayed_read(offsets, buffers):
            # Runs after the metadata lookup, before the file read.
            self.assertEqual(writer._batch_set(["B"], [self._payload(2)]), [True])
            return raw_read(offsets, buffers)

        reader.clients[0].batch_read = delayed_read
        out = torch.zeros(self.PAGE_BYTES, dtype=torch.uint8)
        self.assertEqual(reader._batch_get(["A"], [out]), [False])
        self.assertEqual(self.metadata.exists(0, ["A"]), [False])

    def test_recreated_key_on_same_page_is_a_miss(self):
        # ABA: A is evicted, B is written and read, then A is backed up
        # again onto the same page before the read is validated. The page
        # index matches again, but the buffer holds B's bytes, so this must
        # still be a miss (detected via the key's generation).
        reader = self._make_storage(num_pages=1)
        writer = self._make_storage(num_pages=1)
        self.assertEqual(writer._batch_set(["A"], [self._payload(1)]), [True])

        raw_read = reader.clients[0].batch_read

        def delayed_read(offsets, buffers):
            self.assertEqual(writer._batch_set(["B"], [self._payload(2)]), [True])
            result = raw_read(offsets, buffers)
            self.assertEqual(writer._batch_set(["A"], [self._payload(1)]), [True])
            return result

        reader.clients[0].batch_read = delayed_read
        out = torch.zeros(self.PAGE_BYTES, dtype=torch.uint8)
        self.assertEqual(reader._batch_get(["A"], [out]), [False])
        # A exists again on the same page; only the generation differs.
        self.assertEqual(self.metadata.exists(0, ["A"]), [True])

    def test_only_reused_page_misses_in_batch(self):
        # Two pages: backing up B evicts the LRU key A but not C.
        reader = self._make_storage(num_pages=2)
        writer = self._make_storage(num_pages=2)
        self.assertEqual(
            writer._batch_set(["A", "C"], [self._payload(1), self._payload(3)]),
            [True, True],
        )

        raw_read = reader.clients[0].batch_read

        def delayed_read(offsets, buffers):
            self.assertEqual(writer._batch_set(["B"], [self._payload(2)]), [True])
            return raw_read(offsets, buffers)

        reader.clients[0].batch_read = delayed_read
        outs = [torch.zeros(self.PAGE_BYTES, dtype=torch.uint8) for _ in range(2)]
        self.assertEqual(reader._batch_get(["A", "C"], outs), [False, True])
        self.assertTrue(torch.equal(outs[1], self._payload(3)))

    def test_unchanged_page_is_still_a_hit(self):
        storage = self._make_storage(num_pages=1)
        self.assertEqual(storage._batch_set(["A"], [self._payload(1)]), [True])
        out = torch.zeros(self.PAGE_BYTES, dtype=torch.uint8)
        self.assertEqual(storage._batch_get(["A"], [out]), [True])
        self.assertTrue(torch.equal(out, self._payload(1)))

    def test_pool_batch_get_reused_page_is_a_miss(self):
        # Same race on the hybrid-pool read path (_pool_batch_get): the
        # reused page must not be copied into the host pool.
        reader = self._make_storage(num_pages=1)
        writer = self._make_storage(num_pages=1)
        pool_file = os.path.join(self.tmp_dir, "pages.bin.mamba")

        class _FakeHostPool:
            page_size = 1

            def __init__(self, payload=None):
                self.payload = payload
                self.copied = []

            def get_data_page(self, host_idx, flat=True):
                return self.payload

            def get_dummy_flat_data_page(self):
                return torch.zeros(16, dtype=torch.uint8)

            def set_from_flat_data_page(self, host_idx, data):
                self.copied.append((host_idx, data.clone()))

        def attach_pool(storage, host_pool):
            ctx = _PoolStorageCtx(
                pool_name=PoolName.MAMBA,
                bytes_per_page=self.PAGE_BYTES,
                num_pages=1,
                namespace=PoolName.MAMBA,
                clients=[
                    Hf3fsMockClient(pool_file, self.PAGE_BYTES, self.PAGE_BYTES, 8)
                ],
                gb_per_page=self.PAGE_BYTES / (1 << 30),
            )
            storage._pool_storage_ctx[PoolName.MAMBA] = ctx
            storage.registered_pools = {PoolName.MAMBA: host_pool}
            self.metadata.initialize(0, 1, namespace=PoolName.MAMBA)
            return ctx

        writer_pool = _FakeHostPool(payload=self._payload(1))
        attach_pool(writer, writer_pool)
        reader_pool = _FakeHostPool()
        reader_ctx = attach_pool(reader, reader_pool)

        def pool_transfer(key):
            return PoolTransfer(
                name=PoolName.MAMBA,
                host_indices=torch.tensor([0]),
                keys=[key],
            )

        self.assertEqual(writer._pool_batch_set(pool_transfer("A")), [True])

        raw_read = reader_ctx.clients[0].batch_read

        def delayed_read(offsets, buffers):
            writer_pool.payload = self._payload(2)
            self.assertEqual(writer._pool_batch_set(pool_transfer("B")), [True])
            return raw_read(offsets, buffers)

        reader_ctx.clients[0].batch_read = delayed_read
        self.assertEqual(reader._pool_batch_get(pool_transfer("A")), [False])
        self.assertEqual(reader_pool.copied, [])


if __name__ == "__main__":
    import unittest

    unittest.main()
