"""CPU coverage of byte-row embeddings, weight ownership and TP row layout."""

import unittest
from unittest import mock

import torch

from sglang.srt.mem_cache.engram.table import HiCacheEngramTable
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_engram import (
    MooncakeEngramStore,
)
from sglang.srt.runtime_context import get_resources
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _CpuRows(MooncakeEngramStore):
    """In-memory replacement for the external storage, not the embedding logic."""

    def __init__(self):
        super().__init__({}, layout="bf16")
        self.rows = None
        self.initialize_count = 0

    def publish(self, key, rows=None, *, read_rows_into=None):
        if self.rows is not None:
            raise RuntimeError("table already published")
        self.rows = rows.clone()
        self.initialize_count += 1

    def lookup(self, key, ids):
        out = torch.zeros((*ids.shape, self.rows.shape[1]), dtype=torch.uint8)
        valid = ids >= 0
        out[valid] = self.rows[ids[valid].long()]
        return out

    def close(self):
        self.rows = None


class TestHiCacheEngramTable(CustomTestCase):
    def test_publish_retry_and_lookup_of_padded_tp_shard(self):
        rows = torch.arange(18, dtype=torch.bfloat16).reshape(6, 3)
        backend = _CpuRows()
        self.addCleanup(backend.close)
        with get_resources().override(engram_store=backend):
            # With six rows padded to eight, rank 1 owns global rows 4 and 5.
            table = HiCacheEngramTable(
                table_id="ple/rows",
                layout="bf16",
                num_rows=6,
                columns={"weight": (3, torch.bfloat16)},
                owned_range=(4, 6),
            )
        table.load_checkpoint_component("weight", rows)
        with mock.patch.object(
            backend, "publish", side_effect=OSError("publish failed")
        ):
            with self.assertRaisesRegex(OSError, "publish failed"):
                table.initialize()
        table.initialize()
        torch.testing.assert_close(backend.rows.view(torch.bfloat16), rows[4:])
        ids = torch.tensor([[-1, 3, 4], [5, 6, 7]])
        expected = torch.zeros((*ids.shape, 3), dtype=torch.bfloat16)
        expected[0, 2] = rows[4]
        expected[1, 0] = rows[5]
        for batch in (ids, ids.flip([0])):
            out = torch.empty_like(expected)
            table.lookup_into(
                batch,
                out,
                convert_rows=lambda data, dst: dst.copy_(data.view(dst.dtype)),
            )
            torch.testing.assert_close(
                out, expected if batch is ids else expected.flip([0])
            )
        self.assertEqual(backend.initialize_count, 1)


if __name__ == "__main__":
    unittest.main()
