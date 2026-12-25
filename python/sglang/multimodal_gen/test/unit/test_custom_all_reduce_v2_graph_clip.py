# SPDX-License-Identifier: Apache-2.0
"""Unit tests verifying zero-copy CUDA-graph pull thresholds in CustomAllReduceV2.

Zero-copy graph-mode pull kernels (1shot_pull / 2shot_pull) reduce directly over
registered peer graph-input pointers and pass 0 bytes to the pull staging
workspace (borrowing only its semaphores). Clipping their thresholds to the
eager staging buffer size unnecessarily falls back to NCCL for large diffusion
activations (e.g. 48-54 MiB in FLUX.2 at 1024x1024) even when the tuned SM100
graph heuristic covers up to 128 MiB.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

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
            max_push_bytes=4 * MB,
            max_pull_bytes=32 * MB,
            world_size=4,
            clip_pull_thresholds=False,
        )
        # Zero-copy pull thresholds stay intact.
        self.assertEqual(clipped.one_shot_pull_threshold, 32 * MB)
        self.assertEqual(clipped.two_shot_pull_threshold, 128 * MB)
        # Multicast and push paths still stage through workspaces and stay clipped.
        self.assertEqual(clipped.mc, Range(8 * MB, 32 * MB))
        self.assertEqual(clipped.one_shot_push_threshold, 1 * MB)
        self.assertLessEqual(clipped.two_shot_push_threshold, 8 * MB)

        # Default behavior (clip_pull_thresholds=True) still clips pull thresholds.
        clipped_default = h.clip(
            max_push_bytes=4 * MB,
            max_pull_bytes=32 * MB,
            world_size=4,
        )
        self.assertEqual(clipped_default.two_shot_pull_threshold, 32 * MB)

    def test_all_reduce_config_clip_graph_pull_decouples_graph_from_eager(self):
        cfg = AllReduceConfig(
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
        clipped = cfg.clip(
            max_push_bytes=8 * MB,
            max_pull_bytes=32 * MB,
            world_size=4,
            clip_graph_pull=False,
        )
        self.assertEqual(clipped.graph.two_shot_pull_threshold, 128 * MB)
        self.assertEqual(clipped.graph.mc, Range(8 * MB, 32 * MB))
        self.assertEqual(clipped.eager.two_shot_pull_threshold, 32 * MB)
        self.assertEqual(clipped.eager.mc, Range(0, 32 * MB))

        # 54 MiB (e.g. 4608x6144 BF16): graph picks zero-copy 2shot_pull, eager falls back.
        graph_choice = choose_algo(clipped, 54 * MB, can_use_graph=True)
        self.assertIsNotNone(graph_choice)
        self.assertTrue(graph_choice.use_graph)
        self.assertFalse(graph_choice.use_multicast)
        self.assertIsNone(choose_algo(clipped, 54 * MB, can_use_graph=False))

    def _build_carv2(
        self,
        *,
        max_size: int = 32 * MB,
        max_pull_size: int | None = None,
        same_node: bool = True,
        is_hip: bool = False,
        tms_cudagraph: bool = False,
    ):
        base_cfg = AllReduceConfig(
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
        fake_lease = SimpleNamespace(has_multicast=True)
        with (
            patch.object(car_v2, "_is_hip", is_hip),
            patch.object(car_v2, "can_use_custom_all_reduce_v2", return_value=True),
            patch.object(car_v2.dist, "get_rank", return_value=0),
            patch.object(car_v2.dist, "get_world_size", return_value=4),
            patch.object(car_v2, "in_the_same_node_as", return_value=[same_node] * 4),
            patch.object(car_v2, "get_all_reduce_config", return_value=base_cfg),
            patch.object(car_v2, "register_v2_push_slot_bytes"),
            patch.object(car_v2, "request_symm_workspace", return_value=fake_lease),
            patch.object(car_v2, "get_all_reduce_module"),
            patch.object(car_v2, "is_gfx1250_supported", return_value=False),
            patch.object(car_v2, "IPCManager", return_value=MagicMock()),
            patch.object(car_v2, "VmmGraphInputManager", return_value=MagicMock()),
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
                max_size=max_size,
                max_pull_size=max_pull_size,
            )
            comm.close = lambda: None
            return comm

    def test_carv2_init_decouples_graph_pull_only_when_zero_copy_supported(self):
        # Single-node CUDA with pull plane: keeps 128 MiB graph 2shot_pull on 32 MiB workspace.
        comm = self._build_carv2(max_size=32 * MB)
        self.assertFalse(comm.disabled)
        self.assertEqual(comm._max_pull_size, 32 * MB)
        self.assertEqual(comm.config.graph.two_shot_pull_threshold, 128 * MB)
        self.assertEqual(comm.config.graph.mc, Range(8 * MB, 32 * MB))
        self.assertEqual(comm.config.eager.two_shot_pull_threshold, 32 * MB)

        # Multi-node (no zero-copy graph inputs): stays clipped to 32 MiB.
        comm_mn = self._build_carv2(max_size=32 * MB, same_node=False)
        self.assertEqual(comm_mn.config.graph.two_shot_pull_threshold, 32 * MB)

        # ROCm (no zero-copy graph inputs): stays clipped to 32 MiB.
        comm_hip = self._build_carv2(max_size=32 * MB, is_hip=True)
        self.assertEqual(comm_hip.config.graph.two_shot_pull_threshold, 32 * MB)

        # TMS CUDA graph (no zero-copy graph inputs): stays clipped to 32 MiB.
        comm_tms = self._build_carv2(max_size=32 * MB, tms_cudagraph=True)
        self.assertEqual(comm_tms.config.graph.two_shot_pull_threshold, 32 * MB)

        # Push-only (max_pull_size=0, no pull semaphores): stays clipped to 0.
        comm_push_only = self._build_carv2(max_size=32 * MB, max_pull_size=0)
        self.assertFalse(comm_push_only._has_pull)
        self.assertEqual(comm_push_only.config.graph.two_shot_pull_threshold, 0)


if __name__ == "__main__":
    unittest.main(verbosity=3)
