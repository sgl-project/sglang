"""Row tiling of replicated shared experts must preserve output and bound tiles."""

import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu.moe.shared_expert import (
    launch_tiled_shared_expert,
    tiled_shared_expert,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestTiledSharedExpert(unittest.TestCase):
    def test_row_local_equivalence(self):
        x = torch.arange(55, dtype=torch.bfloat16).view(11, 5)
        for tile_rows in (1, 4, 11, 20):
            seen = []

            def mlp(tile, *, fuse_npu_swiglu_quant):
                self.assertTrue(fuse_npu_swiglu_quant)
                seen.append(tile.shape[0])
                return tile * 2 + 1

            result = tiled_shared_expert(mlp, x, tile_rows)
            self.assertTrue(torch.equal(result, x * 2 + 1))
            self.assertEqual(sum(seen), len(x))
            self.assertLessEqual(max(seen), tile_rows)

    def test_default_launch_keeps_same_stream(self):
        x = torch.ones(3, 2)
        output, stream = launch_tiled_shared_expert(
            lambda tile, **kwargs: tile * 2, x, 2
        )
        self.assertTrue(torch.equal(output, x * 2))
        self.assertIsNone(stream)

    def test_overlap_launch_records_cross_stream_lifetimes(self):
        npu = MagicMock()
        compute = npu.current_stream.return_value
        side = MagicMock()
        x = MagicMock()
        output = MagicMock()
        with (
            patch.object(torch, "npu", npu, create=True),
            patch(
                "sglang.srt.hardware_backend.npu.moe.shared_expert.tiled_shared_expert",
                return_value=output,
            ) as tiled,
        ):
            actual, stream = launch_tiled_shared_expert(
                None, x, 4, overlap_stream=side
            )
        self.assertIs(actual, output)
        self.assertIs(stream, side)
        side.wait_stream.assert_called_once_with(compute)
        npu.stream.assert_called_once_with(side)
        x.record_stream.assert_called_once_with(side)
        tiled.assert_called_once_with(None, x, 4)
        output.record_stream.assert_called_once_with(compute)

    def test_zero_tile_rows_runs_full_batch_once(self):
        x = torch.arange(55, dtype=torch.bfloat16).view(11, 5)
        mlp = MagicMock(side_effect=lambda rows, **kwargs: rows * 2 + 1)
        output, stream = launch_tiled_shared_expert(mlp, x, 0)
        self.assertTrue(torch.equal(output, x * 2 + 1))
        self.assertIsNone(stream)
        mlp.assert_called_once_with(x, fuse_npu_swiglu_quant=True)

    def test_invalid_tile_size(self):
        with self.assertRaises(ValueError):
            tiled_shared_expert(None, torch.empty(1, 2), -1)


if __name__ == "__main__":
    unittest.main()
