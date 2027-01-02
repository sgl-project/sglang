# SPDX-License-Identifier: Apache-2.0
"""Zero-copy graph pulls use peer inputs and only need the staging buffer for semaphores."""

from __future__ import annotations

import unittest

from sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2 import (
    AllReduceConfig,
    Heuristic,
    Range,
)
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    choose_algo,
)
from sglang.test.test_utils import CustomTestCase

MB = 1024 * 1024


def _config():
    return AllReduceConfig(
        graph=Heuristic(
            one_shot_push_threshold=640 * 1024,
            one_shot_pull_threshold=640 * 1024,
            two_shot_pull_threshold=128 * MB,
            mc=Range(8 * MB, 128 * MB),
            two_shot_push_threshold=8 * MB,
        ),
        eager=Heuristic(
            one_shot_push_threshold=640 * 1024,
            one_shot_pull_threshold=640 * 1024,
            two_shot_pull_threshold=64 * MB,
            mc=Range(0, 64 * MB),
            two_shot_push_threshold=8 * MB,
        ),
        num_push_blocks=148,
        num_pull_blocks=96,
        num_mc_blocks=32,
    )


class TestCustomAllReduceV2GraphPullClip(CustomTestCase):
    def test_heuristic_clip_preserves_pull_thresholds_when_decoupled(self):
        h = Heuristic(
            one_shot_push_threshold=1 * MB,
            one_shot_pull_threshold=32 * MB,
            two_shot_pull_threshold=128 * MB,
            mc=Range(8 * MB, 128 * MB),
            two_shot_push_threshold=8 * MB,
        )
        clipped = h.clip(
            max_push_bytes=2 * MB,
            max_pull_bytes=32 * MB,
            world_size=4,
            clip_pull_thresholds=False,
        )
        self.assertEqual(clipped.one_shot_pull_threshold, 32 * MB)
        self.assertEqual(clipped.two_shot_pull_threshold, 128 * MB)
        self.assertEqual(clipped.mc, Range(8 * MB, 32 * MB))
        self.assertEqual(clipped.one_shot_push_threshold, 1 * MB)
        # Four ranks can push 4 MiB using two 1 MiB chunks in each slot.
        self.assertEqual(clipped.two_shot_push_threshold, 4 * MB)
        clipped_default = h.clip(
            max_push_bytes=2 * MB,
            max_pull_bytes=32 * MB,
            world_size=4,
        )
        self.assertEqual(clipped_default.two_shot_pull_threshold, 32 * MB)

    def test_only_graph_replay_can_pull_beyond_the_workspace(self):
        clipped = _config().clip(
            max_push_bytes=8 * MB,
            max_pull_bytes=32 * MB,
            world_size=4,
            clip_graph_pull=False,
        )
        self.assertEqual(clipped.graph.two_shot_pull_threshold, 128 * MB)
        self.assertEqual(clipped.graph.mc, Range(8 * MB, 32 * MB))
        self.assertEqual(clipped.eager.two_shot_pull_threshold, 32 * MB)
        self.assertEqual(clipped.eager.mc, Range(0, 32 * MB))

        graph_choice = choose_algo(clipped, 54 * MB, can_use_graph=True)
        self.assertTrue(graph_choice.use_graph)
        self.assertFalse(graph_choice.use_multicast)
        self.assertIsNone(choose_algo(clipped, 54 * MB, can_use_graph=False))


if __name__ == "__main__":
    unittest.main(verbosity=3)
