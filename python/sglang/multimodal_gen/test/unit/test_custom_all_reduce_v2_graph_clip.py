# SPDX-License-Identifier: Apache-2.0
"""Zero-copy graph pulls use peer inputs and only need the staging buffer for semaphores."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as car_v2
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

    def _build_carv2(
        self, *, max_pull_size=None, same_node=True, is_hip=False, tms_cudagraph=False
    ):
        fake_lease = SimpleNamespace(has_multicast=True)
        with (
            patch.object(car_v2, "_is_hip", is_hip),
            patch.object(car_v2, "can_use_custom_all_reduce_v2", return_value=True),
            patch.object(car_v2.dist, "get_rank", return_value=0),
            patch.object(car_v2.dist, "get_world_size", return_value=4),
            patch.object(car_v2, "in_the_same_node_as", return_value=[same_node] * 4),
            patch.object(car_v2, "get_all_reduce_config", return_value=_config()),
            patch.object(car_v2, "register_v2_push_slot_bytes"),
            patch.object(car_v2, "request_symm_workspace", return_value=fake_lease),
            patch.object(car_v2, "get_all_reduce_module"),
            patch.object(car_v2, "_is_gfx1250", return_value=False),
            patch.object(car_v2, "is_gfx1250_supported", return_value=False),
            patch.object(car_v2, "IPCManager"),
            patch.object(car_v2, "VmmGraphInputManager"),
            patch.object(
                car_v2.envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH,
                "get",
                return_value=tms_cudagraph,
            ),
            patch.object(torch, "zeros", return_value=torch.empty(0)),
        ):
            comm = car_v2.CustomAllReduceV2(
                group=object(),
                device=torch.device("cpu"),
                max_size=32 * MB,
                max_pull_size=max_pull_size,
            )
            comm.close = lambda: None
            return comm

    def test_graph_pull_requires_zero_copy(self):
        comm = self._build_carv2()
        self.assertFalse(comm.disabled)
        self.assertEqual(comm._max_pull_size, 32 * MB)
        self.assertEqual(comm.config.graph.two_shot_pull_threshold, 128 * MB)

        x = torch.empty(54 * MB // 2, dtype=torch.bfloat16)
        comm._in_capture = True
        with patch.object(comm, "_can_use_graph", return_value=True):
            self.assertFalse(comm.should_custom_ar(x))
            self.assertTrue(comm.should_custom_ar(x, allow_inplace=True))

        for options in (
            {"same_node": False},
            {"is_hip": True},
            {"tms_cudagraph": True},
        ):
            with self.subTest(**options):
                clipped = self._build_carv2(**options)
                self.assertEqual(clipped.config.graph.two_shot_pull_threshold, 32 * MB)

        comm_push_only = self._build_carv2(max_pull_size=0)
        self.assertFalse(comm_push_only._has_pull)
        self.assertEqual(comm_push_only.config.graph.two_shot_pull_threshold, 0)


if __name__ == "__main__":
    unittest.main(verbosity=3)
