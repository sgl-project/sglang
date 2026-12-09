"""CPU coverage of byte-row embeddings, weight ownership and TP row layout."""

import unittest
from unittest import mock

import torch

from sglang.srt.mem_cache.engram.table import HiCacheEngramTable
from sglang.srt.mem_cache.storage.mooncake_engram import (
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

    def test_checkpoint_rejects_missing_and_overlapping_shards(self):
        from sglang.srt.mem_cache.engram.checkpoint import EngramCheckpoint

        for ranges in (((0, 2), (3, 6)), ((0, 4), (3, 6)), ((0, 5),)):
            with self.subTest(ranges=ranges):
                checkpoint = EngramCheckpoint(6, {"weight": (3, torch.bfloat16)})
                for start, stop in ranges:
                    checkpoint.load("weight", torch.ones(stop - start, 3), start=start)
                with self.assertRaises(ValueError):
                    with checkpoint.open_rows():
                        self.fail("Invalid shards must not be published")

    def test_checkpoint_packing_orders_threads_and_source_lifetime(self):
        import weakref
        from concurrent.futures import ThreadPoolExecutor

        from sglang.srt.mem_cache.engram.checkpoint import EngramCheckpoint

        for mxfp4 in [False, True]:
            width = 128 if mxfp4 else 256
            for order in [("weight", "scale"), ("scale", "weight")]:
                with self.subTest(mxfp4=mxfp4, order=order):
                    packed = EngramCheckpoint(
                        31,
                        {
                            "weight": (
                                width,
                                torch.uint8 if mxfp4 else torch.float8_e4m3fn,
                            ),
                            "scale": (8, torch.float8_e8m0fnu),
                        },
                    )
                    sources = {
                        "weight": torch.arange(31 * width, dtype=torch.uint8)
                        .reshape(31, width)
                        .view(torch.uint8 if mxfp4 else torch.float8_e4m3fn),
                        "scale": torch.arange(31 * 8, dtype=torch.uint8)
                        .reshape(31, 8)
                        .view(torch.float8_e8m0fnu),
                    }
                    expected = torch.cat(
                        [
                            sources[name].view(torch.uint8)
                            for name in ["weight", "scale"]
                        ],
                        dim=1,
                    )
                    refs = [weakref.ref(tensor) for tensor in sources.values()]
                    with ThreadPoolExecutor(max_workers=2) as executor:
                        list(
                            executor.map(
                                lambda name: packed.load(name, sources[name]), order
                            )
                        )
                    sources.clear()
                    self.assertTrue(all(ref() is None for ref in refs))
                    with packed.open_rows() as (result, read_rows_into):
                        self.assertIsNone(read_rows_into)
                        self.assertTrue(result.is_contiguous())
                        torch.testing.assert_close(result, expected, rtol=0, atol=0)
                    with self.assertRaisesRegex(RuntimeError, "Duplicate"):
                        packed.load(
                            "scale",
                            torch.zeros((31, 8), dtype=torch.uint8).view(
                                torch.float8_e8m0fnu
                            ),
                        )

    def test_checkpoint_sharded_reads_and_mixed_sources(self):
        import tempfile
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path

        from sglang.srt.mem_cache.engram.checkpoint import (
            EngramCheckpoint,
            SafetensorRows,
        )

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        weight = torch.arange(24, dtype=torch.float32).reshape(12, 2)
        scale = torch.arange(12, dtype=torch.float32).reshape(12, 1) + 100
        expected = torch.cat(
            [weight.half().view(torch.uint8), scale.view(torch.uint8)], dim=1
        )[2:11]
        for mixed in (False, True):
            with self.subTest(mixed=mixed):
                checkpoint = EngramCheckpoint(
                    12,
                    {"weight": (2, torch.float16), "scale": (1, torch.float32)},
                    row_range=(2, 11),
                )
                for name, matrix, bounds in (
                    ("weight", weight, (0, 4, 9, 12)),
                    ("scale", scale, (0, 7, 12)),
                ):
                    for start, stop in reversed(list(zip(bounds, bounds[1:]))):
                        shard = matrix[start:stop].clone()
                        if mixed and (name == "scale" or start == 4):
                            checkpoint.load(name, shard, start=start)
                            shard.zero_()  # The loader may reuse a Tensor input.
                        else:
                            path = root / f"{name}-{start}.bin"
                            path.write_bytes(shard.numpy().tobytes())
                            source = SafetensorRows(
                                str(path), shard.shape, shard.dtype, 0
                            )
                            checkpoint.load(name, source, start=start)

                with checkpoint.open_rows() as (rows, fill):
                    if mixed:
                        self.assertIsNone(fill)
                        torch.testing.assert_close(rows, expected)
                        continue
                    self.assertIsNone(rows)

                    def read(span):
                        start, count = span
                        out = torch.empty(count, 8, dtype=torch.uint8)
                        fill(start, out.numpy())
                        torch.testing.assert_close(out, expected[start : start + count])

                    with ThreadPoolExecutor(max_workers=4) as executor:
                        list(
                            executor.map(read, [(7, 2), (0, 3), (3, 4), (2, 5), (9, 0)])
                        )
                    for start, count in ((-1, 1), (8, 2), (10, 0)):
                        with self.assertRaisesRegex(ValueError, "exceeds"):
                            fill(
                                start, torch.empty(count, 8, dtype=torch.uint8).numpy()
                            )
                    self.assertIsNone(checkpoint.rows)


if __name__ == "__main__":
    unittest.main()
