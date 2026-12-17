"""CPU contracts for the Mooncake Engram adapter; no Mooncake install required."""

import sys
import unittest
from types import ModuleType
from unittest import mock

import numpy as np
import torch

from sglang.srt.mem_cache.engram import close_engram_store, get_engram_store
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _CpuEngramStore:
    """Replace only the released byte-table API, including its -1 sentinel.

    As in Mooncake, the tables are fixed at construction.
    """

    def __init__(self, *, tables, namespace, local_dir, persistent):
        self.tables = dict(tables)
        self.rows = {}
        self.close_count = 0
        self.lookup_count = 0

    def populate(self, table_id, rows):
        spec = self.tables[table_id]
        if rows.dtype != np.uint8 or rows.shape != (
            spec["num_rows"],
            spec["row_bytes"],
        ):
            raise ValueError("table metadata does not match the published rows")
        if not rows.flags.c_contiguous:
            raise ValueError("populate requires contiguous rows")
        self.rows[table_id] = rows.copy()

    def lookup(self, table_ids, indices, output):
        if len(table_ids) != 1 or indices.shape[1:] != (1,):
            raise ValueError("expected one table column")
        if not indices.flags.c_contiguous:
            raise ValueError("lookup requires contiguous IDs")
        self.lookup_count += 1
        valid = indices[:, 0] >= 0
        output[valid, 0] = self.rows[table_ids[0]][indices[valid, 0]]

    def close(self):
        self.close_count += 1


class TestMooncakeEngramStore(CustomTestCase):
    def setUp(self):
        self.stores = []
        module = ModuleType("mooncake.engram")
        module.EngramStore = self._new_store
        self.enterContext(
            mock.patch.dict(
                sys.modules,
                {"mooncake": ModuleType("mooncake"), "mooncake.engram": module},
            )
        )
        # These tests must not initialize a CUDA runtime, even on GPU hosts.
        self.enterContext(mock.patch("torch.cuda.is_initialized", return_value=False))
        self.enterContext(
            get_context().override_server_args(hi_engram_config='{"backend":"local"}')
        )
        self.addCleanup(close_engram_store)
        self.storage = get_engram_store(layout="test")

    def _new_store(self, **kwargs):
        store = _CpuEngramStore(**kwargs)
        self.stores.append(store)
        return store

    def test_publish_copies_noncontiguous_rows_and_lookup_preserves_shape(self):
        rows = torch.arange(48, dtype=torch.uint8).reshape(6, 8)[:, ::2]
        key = self.storage.register_table("rows", 6, 4).key
        expected_rows = rows.clone()
        self.storage.publish(key, rows)
        rows.zero_()  # Storage must own the data after the loader releases it.
        for dtype in (torch.int32, torch.int64):
            with self.subTest(dtype=dtype):
                ids = torch.tensor([[5, -1, 2], [0, 4, 1]], dtype=dtype).t()
                actual = self.storage.lookup(key, ids)
                expected = torch.zeros((*ids.shape, 4), dtype=torch.uint8)
                expected[ids >= 0] = expected_rows[ids[ids >= 0].long()]
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_rejected_initialization_can_be_retried(self):
        key = self.storage.register_table("rows", 2, 4).key
        for rows in (
            torch.ones((2, 4), dtype=torch.float32),
            torch.ones(8, dtype=torch.uint8),
            torch.empty((2, 4), dtype=torch.uint8, device="meta"),
        ):
            with self.subTest(shape=rows.shape, dtype=rows.dtype, device=rows.device):
                with self.assertRaisesRegex(ValueError, "CPU byte matrix"):
                    self.storage.publish(key, rows)
        self.assertEqual(self.stores, [])
        rows = torch.arange(8, dtype=torch.uint8).reshape(2, 4)
        self.storage.publish(key, rows)
        torch.testing.assert_close(
            self.storage.lookup(key, torch.tensor([1])), rows[1:]
        )

    def test_publication_failure_keeps_shared_store_for_retry(self):
        key = self.storage.register_table("rows", 2, 4).key
        rows = torch.arange(8, dtype=torch.uint8).reshape(2, 4)
        with mock.patch.object(
            _CpuEngramStore, "populate", side_effect=OSError("publish failed")
        ):
            with self.assertRaisesRegex(OSError, "publish failed"):
                self.storage.publish(key, rows)
        self.assertEqual(self.stores[0].close_count, 0)
        with self.assertRaisesRegex(RuntimeError, "Initialize"):
            self.storage.lookup(key, torch.tensor([0]))
        self.storage.publish(key, rows)
        torch.testing.assert_close(
            self.storage.lookup(key, torch.tensor([0])), rows[:1]
        )

    def test_duplicate_initialization_preserves_original_table(self):
        key = self.storage.register_table("rows", 2, 4).key
        rows = torch.arange(8, dtype=torch.uint8).reshape(2, 4)
        self.storage.publish(key, rows)
        with self.assertRaisesRegex(RuntimeError, "already initialized"):
            self.storage.publish(key, torch.zeros_like(rows))
        torch.testing.assert_close(
            self.storage.lookup(key, torch.tensor([1])), rows[1:]
        )
        self.assertEqual(len(self.stores), 1)

    def test_rank_shutdown_closes_local_table_once(self):
        key = self.storage.register_table("rows", 2, 4).key
        self.storage.publish(key, torch.zeros((2, 4), dtype=torch.uint8))
        close_engram_store()
        close_engram_store()
        self.assertEqual(self.stores[0].close_count, 1)
        with self.assertRaisesRegex(RuntimeError, "Initialize"):
            self.storage.lookup(key, torch.tensor([0]))

    def test_failed_close_retains_rank_store_for_retry(self):
        key = self.storage.register_table("rows", 2, 4).key
        self.storage.publish(key, torch.zeros((2, 4), dtype=torch.uint8))
        with mock.patch.object(self.stores[0], "close", side_effect=OSError("busy")):
            with self.assertRaisesRegex(OSError, "busy"):
                close_engram_store()
        self.assertIs(get_engram_store(layout="test"), self.storage)
        close_engram_store()
        self.assertEqual(self.stores[0].close_count, 1)

    def test_model_layers_share_one_native_store_per_rank(self):
        from sglang.srt.mem_cache.engram.table import HiCacheEngramTable

        def make_table(rank, name):
            return HiCacheEngramTable(
                table_id=name,
                layout="test",
                num_rows=5,
                columns={"weight": (4, torch.uint8)},
                owned_range=((0, 2), (2, 5))[rank],
            )

        rows = torch.arange(20, dtype=torch.uint8).view(5, 4)
        for rank in (0, 1):
            tables = [make_table(rank, name) for name in ("a", "b")]
            for idx, table in enumerate(tables):
                table.load_checkpoint_component("weight", rows + idx)
                table.initialize()
            self.assertEqual(len(self.stores), rank + 1)
            self.assertEqual(len(self.stores[-1].tables), 2)
            self.assertIs(tables[0].store, tables[1].store)
            del tables[0]
            out = torch.empty_like(rows)
            tables[0].lookup_into(
                torch.arange(5), out, convert_rows=lambda src, dst: dst.copy_(src)
            )
            expected = torch.zeros_like(rows)
            owned = slice(0, 2) if rank == 0 else slice(2, 5)
            expected[owned] = rows[owned] + 1
            torch.testing.assert_close(out, expected)
            # The next iteration represents a new TP process.
            close_engram_store()
        self.assertEqual([s.close_count for s in self.stores], [1, 1])

    def test_registration_after_first_publication_is_rejected(self):
        rows = torch.arange(8, dtype=torch.uint8).view(2, 4)
        keys = [self.storage.register_table("layer0", 2, 4).key for _ in range(2)]
        self.storage.publish(keys[0], rows)
        with self.assertRaisesRegex(RuntimeError, "register 'layer1' before it"):
            self.storage.register_table("layer1", 2, 4)
        self.storage.publish(keys[1], rows + 1)
        self.assertEqual([sorted(s.tables) for s in self.stores], [sorted(keys)])
        ids = torch.tensor([0, 1])
        for i, key in enumerate(keys):
            torch.testing.assert_close(self.storage.lookup(key, ids), rows + i)
        close_engram_store()
        self.assertEqual(self.stores[0].close_count, 1)

    def test_row_reader_fills_the_published_table(self):
        rows = torch.arange(8, dtype=torch.uint8).view(2, 4)
        key = self.storage.register_table("rows", 2, 4).key

        def read_rows_into(start, target):
            target[:] = rows[start : start + len(target)].numpy()

        self.storage.publish(key, read_rows_into=read_rows_into)
        torch.testing.assert_close(self.storage.lookup(key, torch.arange(2)), rows)

    def test_graph_capture_rejects_cold_publication(self):
        key = self.storage.register_table("rows", 2, 4).key
        with (
            mock.patch("torch.cuda.is_initialized", return_value=True),
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=True),
            self.assertRaisesRegex(RuntimeError, "before CUDA graph capture"),
        ):
            self.storage.publish(key, torch.ones((2, 4), dtype=torch.uint8))
        self.assertEqual(self.stores, [])


if __name__ == "__main__":
    unittest.main()
