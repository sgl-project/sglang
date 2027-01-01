# SPDX-License-Identifier: Apache-2.0
"""ParallelTiledVAE tiling: SP-group communication under TP x SP, seam blending."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.multimodal_gen.configs.models.vaes.base import VAEArchConfig, VAEConfig
from sglang.multimodal_gen.runtime.models.vaes import common


class _IdentityVAE(common.ParallelTiledVAE):
    def _encode(self, x):
        return x

    def _decode(self, z):
        return z


def _decode_in_sp_group(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=45),
    )
    try:
        groups = [dist.new_group(ranks) for ranks in ([0, 2], [1, 3])]
        group = groups[rank % 2]
        coordinator = SimpleNamespace(
            world_size=2,
            rank_in_group=rank // 2,
            device_group=group,
            cpu_group=group,
        )
        config = VAEConfig(
            arch_config=VAEArchConfig(
                temporal_compression_ratio=1, spatial_compression_ratio=1
            ),
            tile_sample_min_height=2,
            tile_sample_min_width=2,
            tile_sample_stride_height=1,
            tile_sample_stride_width=1,
            tile_sample_min_num_frames=4,
            tile_sample_stride_num_frames=3,
        )
        vae = _IdentityVAE(config)
        # Different content in each group detects cross-group contamination.
        z = torch.arange(45, dtype=torch.float32).reshape(1, 1, 5, 3, 3)
        z = z + 1000 * (rank % 2)
        expected = vae.tiled_decode(z)
        with patch.object(
            common, "get_decode_parallel_group_coordinator", return_value=coordinator
        ):
            actual = vae.parallel_tiled_decode(z)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            patch_config = VAEConfig(
                arch_config=config.arch_config,
                tile_sample_min_height=4,
                tile_sample_min_width=4,
                tile_sample_stride_height=2,
                tile_sample_stride_width=2,
            )
            patches = torch.arange(64, dtype=torch.float32).reshape(
                1, 2, 2, 4, 4
            ) + 1000 * (rank % 2)
            decoded = _IdentityVAE(patch_config).parallel_patch_decode(patches)
            torch.testing.assert_close(decoded, patches, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_tiled_and_patch_decode_use_their_subgroup(tmp_path):
    rendezvous = (tmp_path / "rendezvous").as_uri()
    mp.spawn(_decode_in_sp_group, args=(rendezvous,), nprocs=4)


class _CausalSumVAE(_IdentityVAE):
    def _decode(self, z):
        # depends on every earlier frame, so a temporal split shows up
        return z.cumsum(dim=2)


def _decode_spatial_tiles_in_sp_group(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        coordinator = SimpleNamespace(
            world_size=2,
            rank_in_group=rank,
            device_group=dist.group.WORLD,
            cpu_group=dist.group.WORLD,
        )
        config = VAEConfig(
            arch_config=VAEArchConfig(
                temporal_compression_ratio=1, spatial_compression_ratio=1
            ),
            tile_sample_min_height=2,
            tile_sample_min_width=2,
            tile_sample_stride_height=1,
            tile_sample_stride_width=1,
            tile_sample_min_num_frames=4,
            tile_sample_stride_num_frames=3,
            use_temporal_tiling=False,
        )
        vae = _CausalSumVAE(config)
        z = torch.arange(63, dtype=torch.float32).reshape(1, 1, 7, 3, 3)
        expected = vae.spatial_tiled_decode(z)
        with patch.object(
            common, "get_decode_parallel_group_coordinator", return_value=coordinator
        ):
            actual = vae.parallel_tiled_decode(z)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_parallel_decode_without_temporal_tiling_matches_spatial_tiles(tmp_path):
    rendezvous = (tmp_path / "rendezvous").as_uri()
    mp.spawn(_decode_spatial_tiles_in_sp_group, args=(rendezvous,), nprocs=2)


def _scale(x, w):
    # The loop's tensor-times-Python-float runs in fp32 op-math on CUDA, which
    # is what _blend reproduces. ROCm's fp16 tensor-times-scalar kernel does not
    # round the same way (it matches multiplying by the weight rounded to fp16),
    # so on ROCm spell out the fp32 multiply the reference stands for.
    if torch.version.hip is not None and x.dtype == torch.float16:
        return (x.float() * w).to(x.dtype)
    return x * w


def _blend_per_slice(a, b, blend_extent, dim):
    blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)
    for i in range(blend_extent):
        b.select(dim, i).copy_(
            _scale(a.select(dim, a.shape[dim] - blend_extent + i), 1 - i / blend_extent)
            + _scale(b.select(dim, i), i / blend_extent)
        )
    return b


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("dim", [-3, -2, -1])
@pytest.mark.parametrize("blend_extent", [1, 7, 64, 100])
def test_blend_matches_per_slice_loop(dtype, dim, blend_extent):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device="cpu").manual_seed(0)
    a = torch.randn(1, 3, 9, 70, 66, generator=generator).to(device, dtype)
    b = torch.randn(1, 3, 9, 70, 66, generator=generator).to(device, dtype)
    expected = _blend_per_slice(a, b.clone(), blend_extent, dim)
    actual = common.ParallelTiledVAE._blend(a, b.clone(), blend_extent, dim)
    assert torch.equal(actual, expected)


def _decode_balanced_tiles_four_ranks(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=45),
    )
    try:
        coordinator = SimpleNamespace(
            world_size=4,
            rank_in_group=rank,
            device_group=dist.group.WORLD,
            cpu_group=dist.group.WORLD,
        )
        # 2x3 = 6 spatial tiles across 4 ranks -> balanced (2, 2, 1, 1) instead of (2, 2, 2, 0).
        config = VAEConfig(
            arch_config=VAEArchConfig(
                temporal_compression_ratio=1, spatial_compression_ratio=1
            ),
            tile_sample_min_height=2,
            tile_sample_min_width=2,
            tile_sample_stride_height=1,
            tile_sample_stride_width=1,
            use_temporal_tiling=False,
        )
        vae = _IdentityVAE(config)
        z = torch.arange(36, dtype=torch.float32).reshape(1, 2, 3, 2, 3)
        expected = vae.spatial_tiled_decode(z)
        with (
            patch.object(
                common,
                "get_decode_parallel_group_coordinator",
                return_value=coordinator,
            ),
            patch.object(vae, "_decode", wraps=vae._decode) as decode,
        ):
            actual = vae.parallel_tiled_decode(z)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert decode.call_count == (2 if rank < 2 else 1)
    finally:
        dist.destroy_process_group()


def test_tiled_decode_balances_tiles_across_four_decode_ranks(tmp_path):
    rendezvous = (tmp_path / "rendezvous").as_uri()
    mp.spawn(_decode_balanced_tiles_four_ranks, args=(rendezvous,), nprocs=4)


@pytest.mark.parametrize("enabled", [True, False])
def test_tiled_decode_respects_parallel_flag(enabled):
    config = VAEConfig(
        arch_config=VAEArchConfig(
            temporal_compression_ratio=1, spatial_compression_ratio=1
        ),
        parallel_decode_mode="tiled",
        use_tiling=True,
        use_parallel_tiling=True,
        use_parallel_decode=enabled,
    )
    z = torch.randn(1, 1, 1, 2, 2)
    vae = _IdentityVAE(config)
    with (
        patch.object(common, "_decode_parallel_world_size", return_value=4),
        patch.object(vae, "parallel_tiled_decode", return_value=z) as parallel,
    ):
        vae.decode(z)
    if enabled:
        parallel.assert_called_once_with(z)
    else:
        parallel.assert_not_called()
