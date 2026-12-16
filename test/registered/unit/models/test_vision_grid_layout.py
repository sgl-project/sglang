"""Patch layout of the Qwen-VL vision towers: rotary positions and window order."""

import unittest

import torch

from sglang.srt.multimodal.vision_grid import (
    compute_cu_seqlens_from_grid_numpy,
    merge_block_positions,
    vision_interpolation_grid,
    vision_position_ids,
    vision_window_index,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

try:
    from transformers.vision_utils import (
        get_vision_position_ids,
        get_vision_window_index,
    )
except ImportError:
    get_vision_position_ids = get_vision_window_index = None

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# (t, h, w) patch grids: images and videos, square and not, several per request
GRIDS = [
    [[1, 28, 28]],
    [[1, 32, 24], [1, 28, 28]],
    [[1, 74, 74]],
    [[1, 128, 72]],
    [[4, 28, 28]],
    [[1, 2, 2]],
    [[2, 18, 34], [1, 6, 4], [1, 96, 60]],
]


class TestVisionGridLayout(CustomTestCase):
    def test_position_ids_follow_merge_blocks(self):
        grid_thw = torch.tensor([[1, 4, 6], [2, 2, 4]])
        position_ids = vision_position_ids(grid_thw, 2)

        self.assertEqual(position_ids.shape, (40, 2))
        self.assertEqual(
            position_ids[:8].tolist(),
            [[0, 0], [0, 1], [1, 0], [1, 1], [0, 2], [0, 3], [1, 2], [1, 3]],
        )
        # the second frame of the video repeats the first
        self.assertEqual(position_ids[24:32].tolist(), position_ids[32:].tolist())
        # and full attention keeps the two frames in separate segments
        self.assertEqual(
            compute_cu_seqlens_from_grid_numpy(grid_thw).tolist(), [0, 24, 32, 40]
        )

    def test_interpolation_follows_rotary_positions(self):
        for merge in (1, 2, 3):
            for frames in (1, 3):
                grid = [[frames, 6, 12], [1, 12, 6]]
                h, w, indices = vision_interpolation_grid(
                    grid, merge, 56, torch.device("cpu")
                )
                coords = torch.stack([h, w], dim=1)
                if frames == 1:
                    self.assertIsNone(indices)
                else:
                    coords = coords[indices]
                # A side length of 56 gives integral steps of 11 and 5.
                expected = vision_position_ids(grid, merge)
                expected[: frames * 72] *= torch.tensor([11, 5])
                expected[frames * 72 :] *= torch.tensor([5, 11])
                self.assertTrue(torch.equal(coords, expected))

    def test_window_index_permutes_merge_blocks(self):
        window_index, cu_window_seqlens = vision_window_index(
            torch.tensor([[1, 4, 4], [2, 2, 4]]),
            spatial_merge_size=2,
            window_size=8,
            patch_size=2,
        )

        self.assertEqual(sorted(window_index.tolist()), list(range(8)))
        self.assertEqual(cu_window_seqlens[0], 0)
        self.assertEqual(cu_window_seqlens[-1], 32)
        self.assertTrue(
            all(a < b for a, b in zip(cu_window_seqlens, cu_window_seqlens[1:]))
        )

    def test_tensor_grids_hit_the_position_cache(self):
        merge_block_positions.cache_clear()
        grid_thw = torch.tensor([[1, 28, 28]])
        first = vision_position_ids(grid_thw, 2)
        first.zero_()
        second = vision_position_ids(grid_thw, 2)

        self.assertEqual(merge_block_positions.cache_info().hits, 1)
        self.assertNotEqual(second.abs().sum().item(), 0)

    @unittest.skipIf(
        get_vision_window_index is None, "transformers.vision_utils missing"
    )
    def test_matches_transformers(self):
        for grid in GRIDS:
            grid_thw = torch.tensor(grid)
            with self.subTest(grid=grid):
                self.assertTrue(
                    torch.equal(
                        vision_position_ids(grid_thw, 2),
                        get_vision_position_ids(grid_thw, 2),
                    )
                )
                window_index, cu_window_seqlens = vision_window_index(
                    grid_thw, 2, 112, 14
                )
                expected_index, expected_cu = get_vision_window_index(
                    grid_thw, 2, 112, 14
                )
                self.assertTrue(torch.equal(window_index, expected_index))
                self.assertEqual(cu_window_seqlens, expected_cu.tolist())


if __name__ == "__main__":
    unittest.main()
