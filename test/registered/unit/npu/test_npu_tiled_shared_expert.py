"""Row tiling of replicated shared experts must preserve output and bound tiles."""

import unittest

import torch

from sglang.srt.hardware_backend.npu.moe.shared_expert import tiled_shared_expert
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

    def test_invalid_tile_size(self):
        with self.assertRaises(ValueError):
            tiled_shared_expert(None, torch.empty(1, 2), 0)


if __name__ == "__main__":
    unittest.main()
