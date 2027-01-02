# SPDX-License-Identifier: Apache-2.0
"""Unit tests for DecodingStage pre-VAE CUDA cache reclamation and auto-tiling guard."""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import DecodingStage


def test_pre_vae_cache_reclaim_skips_when_free_memory_is_ample():
    device = torch.device("cuda:0")
    with (
        patch.object(
            torch.cuda, "mem_get_info", return_value=(60 * 1024**3, 140 * 1024**3)
        ),
        patch.object(torch.cuda, "memory_reserved", return_value=79 * 1024**3),
        patch.object(torch.cuda, "memory_allocated", return_value=59 * 1024**3),
        patch.object(torch.cuda, "empty_cache") as mock_empty_cache,
    ):
        free = DecodingStage._maybe_reclaim_cuda_cache_before_decode(device)

    assert free == 60 * 1024**3
    mock_empty_cache.assert_not_called()


def test_pre_vae_cache_reclaim_clears_when_tight_and_fragmented():
    device = torch.device("cuda:0")
    with (
        patch.object(
            torch.cuda,
            "mem_get_info",
            side_effect=[
                (4 * 1024**3, 80 * 1024**3),
                (20 * 1024**3, 80 * 1024**3),
            ],
        ),
        patch.object(torch.cuda, "memory_reserved", return_value=75 * 1024**3),
        patch.object(torch.cuda, "memory_allocated", return_value=59 * 1024**3),
        patch.object(torch.cuda, "empty_cache") as mock_empty_cache,
    ):
        free = DecodingStage._maybe_reclaim_cuda_cache_before_decode(device)

    assert free == 20 * 1024**3
    mock_empty_cache.assert_called_once()


def test_auto_tiling_guard_only_triggers_below_working_set():
    stage = DecodingStage.__new__(DecodingStage)
    stage.vae = SimpleNamespace(
        use_tiling=False,
        spatial_compression_ratio=8,
        enable_tiling=lambda: None,
        disable_tiling=lambda: None,
    )
    # 1280x720 video latents: 16x21x90x160
    latents = torch.empty((1, 16, 21, 90, 160), dtype=torch.float32)

    # 20 GiB free -> stays untiled (bit-exact)
    assert not stage._should_auto_enable_tiling_for_decode(
        latents, torch.float32, 20 * 1024**3
    )
    # 6 GiB free -> triggers tight-VRAM safety valve
    assert stage._should_auto_enable_tiling_for_decode(
        latents, torch.float32, 6 * 1024**3
    )
