# SPDX-License-Identifier: Apache-2.0
"""Distributed regression tests for Cache-DiT under hybrid TP x SP x CFG parallelism."""

from __future__ import annotations

import importlib.util
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from sglang.multimodal_gen.runtime.distributed import group_coordinator
from sglang.multimodal_gen.runtime.distributed import parallel_state as ps
from sglang.multimodal_gen.runtime.platforms.cpu import CpuPlatform

_HAS_CACHE_DIT = importlib.util.find_spec("cache_dit") is not None


class _TinyWanBlock(nn.Module):
    """Minimal Wan2.2-style Pattern_2 block: (hidden_states, encoder_hidden_states) -> hidden_states."""

    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale
        self.call_count = 0

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        self.call_count += 1
        return hidden_states + self.scale * (
            0.5 * hidden_states + 0.5 * encoder_hidden_states
        )


class _TinyWanTransformer(nn.Module):
    def __init__(self, num_blocks: int = 4):
        super().__init__()
        self.blocks = nn.ModuleList(
            [_TinyWanBlock(scale=0.1 * (idx + 1)) for idx in range(num_blocks)]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        for block in self.blocks:
            hidden_states = block(hidden_states, encoder_hidden_states)
        return hidden_states


def _init_cpu_parallel_env(
    rank: int,
    world_size: int,
    rendezvous: str,
    *,
    tp_degree: int,
    sp_degree: int,
    ulysses_degree: int,
    ring_degree: int,
    cfg_degree: int,
) -> None:
    with patch.object(group_coordinator, "current_platform", CpuPlatform()):
        ps.init_distributed_environment(
            world_size=world_size,
            rank=rank,
            distributed_init_method=rendezvous,
            local_rank=rank,
            backend="gloo",
            timeout=120,
        )
        ps.initialize_model_parallel(
            tensor_parallel_degree=tp_degree,
            sequence_parallel_degree=sp_degree,
            ulysses_degree=ulysses_degree,
            ring_degree=ring_degree,
            classifier_free_guidance_degree=cfg_degree,
            backend="gloo",
        )


def _worker_tp_sp_topology(
    rank: int,
    world_size: int,
    rendezvous: str,
    tp_degree: int,
    sp_degree: int,
    cfg_degree: int,
) -> None:
    _init_cpu_parallel_env(
        rank,
        world_size,
        rendezvous,
        tp_degree=tp_degree,
        sp_degree=sp_degree,
        ulysses_degree=sp_degree,
        ring_degree=1,
        cfg_degree=cfg_degree,
    )
    try:
        tp_sp = ps.get_tp_sp_group()
        expected_branch = rank // (tp_degree * sp_degree)
        expected_ranks = list(
            range(
                expected_branch * tp_degree * sp_degree,
                (expected_branch + 1) * tp_degree * sp_degree,
            )
        )
        assert tp_sp.ranks == expected_ranks, (
            f"rank {rank}: expected tp-sp ranks {expected_ranks}, got {tp_sp.ranks}"
        )
        assert tp_sp.world_size == tp_degree * sp_degree

        if world_size == 1:
            assert tp_sp is ps.get_world_group()
        elif tp_degree > 1 and sp_degree > 1 and cfg_degree == 1:
            assert tp_sp is ps.get_replica_group()
        elif tp_degree == 1 and sp_degree > 1:
            assert tp_sp is ps.get_sp_group()
        elif tp_degree > 1 and sp_degree > 1 and cfg_degree > 1:
            assert dist.get_world_size(ps.get_dit_group()) == world_size
            assert dist.get_world_size(tp_sp.device_group) == tp_degree * sp_degree
            assert tp_sp.device_group is not ps.get_dit_group()
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()

    with pytest.raises(AssertionError):
        ps.get_tp_sp_group()


def _worker_wan22_dual_cache_dit_hybrid_ranks(rank: int, rendezvous: str) -> None:
    import cache_dit

    from sglang.multimodal_gen.runtime.cache.cache_dit_integration import (
        CacheDitConfig,
        disable_cache_on_transformer,
        enable_cache_on_dual_transformer,
        refresh_context_on_dual_transformer,
    )

    world_size = 8
    _init_cpu_parallel_env(
        rank,
        world_size,
        rendezvous,
        tp_degree=2,
        sp_degree=2,
        ulysses_degree=2,
        ring_degree=1,
        cfg_degree=2,
    )
    try:
        sp_group = ps.get_sp_group().device_group
        tp_group = ps.get_tp_group().device_group
        tp_sp = ps.get_tp_sp_group()
        tp_sp_group = tp_sp.device_group
        cfg_rank = ps.get_classifier_free_guidance_rank()

        expected_branch = rank // 4
        expected_ranks = list(range(expected_branch * 4, (expected_branch + 1) * 4))
        assert tp_sp.ranks == expected_ranks, (
            f"rank {rank}: expected tp-sp ranks {expected_ranks}, got {tp_sp.ranks}"
        )
        assert dist.get_world_size(ps.get_dit_group()) == world_size
        assert tp_sp_group is not ps.get_dit_group()

        high_noise = _TinyWanTransformer(num_blocks=4)
        low_noise = _TinyWanTransformer(num_blocks=4)

        num_high_steps = 6
        num_low_steps = 6
        primary_cfg = CacheDitConfig(
            enabled=True,
            Fn_compute_blocks=1,
            Bn_compute_blocks=1,
            max_warmup_steps=2,
            residual_diff_threshold=0.25,
            max_continuous_cached_steps=3,
            num_inference_steps=num_high_steps,
        )
        secondary_cfg = CacheDitConfig(
            enabled=True,
            Fn_compute_blocks=1,
            Bn_compute_blocks=1,
            max_warmup_steps=2,
            residual_diff_threshold=0.25,
            max_continuous_cached_steps=3,
            num_inference_steps=num_low_steps,
        )

        # Must succeed on all 8 ranks (previously CFG branch 1 ranks 4..7 raised
        # RuntimeError inside cache_dit.ParallelismConfig._maybe_init_hybrid_meshes,
        # the same failure mode seen on ranks 8..15 for 16-device Wan2.2).
        high_noise, low_noise = enable_cache_on_dual_transformer(
            high_noise,
            low_noise,
            primary_cfg,
            secondary_cfg,
            model_name="wan2.2",
            sp_group=sp_group,
            tp_group=tp_group,
            has_separate_cfg=False,
        )

        # Verify per-branch TP x SP group binding (4 ranks, not 8-rank DiT group).
        assert high_noise._context_manager._sglang_tp_sp_group is tp_sp_group
        assert low_noise._context_manager._sglang_tp_sp_group is tp_sp_group
        assert dist.get_world_size(tp_sp_group) == 4

        # Run denoising steps with asymmetric CFG branches:
        # - Positive branch (cfg_rank == 0, ranks 0..3): smooth trajectory -> caches
        #   middle blocks on post-warmup steps. On step 2, rank 0 has a larger local
        #   diff (> 0.25) while ranks 1..3 have tiny diffs so only the 4-rank tp-sp
        #   all_reduce decides to cache, ensuring branch-wide agreement.
        # - Negative branch (cfg_rank == 1, ranks 4..7): volatile trajectory ->
        #   exceeds threshold on every post-warmup step -> never caches, and never
        #   deadlocks or gets polluted by branch 0.
        def _run_denoising_pass() -> None:
            for model, steps in (
                (high_noise, num_high_steps),
                (low_noise, num_low_steps),
            ):
                for step in range(steps):
                    hidden = torch.ones(1, 4, 8, dtype=torch.float32)
                    if cfg_rank == 0:
                        if step == 2 and rank == 0:
                            enc_val = 2.0
                        else:
                            enc_val = 1.0 + 0.01 * step
                    else:
                        enc_val = 1.0 if step % 2 == 0 else 8.0
                    enc = torch.full((1, 4, 8), enc_val, dtype=torch.float32)
                    out = model(hidden, enc)
                    assert torch.isfinite(out).all()

        _run_denoising_pass()

        # Check block execution counts on both experts.
        high_mid_calls = high_noise.blocks[1].call_count
        low_mid_calls = low_noise.blocks[1].call_count
        high_fn_calls = high_noise.blocks[0].call_count
        low_fn_calls = low_noise.blocks[0].call_count

        assert high_fn_calls == num_high_steps
        assert low_fn_calls == num_low_steps

        if cfg_rank == 0:
            # Positive branch must skip middle blocks on post-warmup steps.
            assert high_mid_calls < num_high_steps, (
                f"rank {rank}: expected positive high-noise middle blocks to cache, "
                f"got {high_mid_calls}/{num_high_steps} calls"
            )
            assert low_mid_calls < num_low_steps, (
                f"rank {rank}: expected positive low-noise middle blocks to cache, "
                f"got {low_mid_calls}/{num_low_steps} calls"
            )
        else:
            # Negative branch must execute all middle blocks without cross-CFG pollution.
            assert high_mid_calls == num_high_steps, (
                f"rank {rank}: negative high-noise branch unexpectedly cached "
                f"({high_mid_calls}/{num_high_steps})"
            )
            assert low_mid_calls == num_low_steps, (
                f"rank {rank}: negative low-noise branch unexpectedly cached "
                f"({low_mid_calls}/{num_low_steps})"
            )

        # Verify all 4 ranks inside each CFG branch made identical cache decisions.
        counts = torch.tensor([high_mid_calls, low_mid_calls], dtype=torch.int64)
        gathered = [torch.zeros_like(counts) for _ in range(4)]
        dist.all_gather(gathered, counts, group=tp_sp_group)
        for peer_counts in gathered:
            assert torch.equal(peer_counts, counts), (
                f"rank {rank}: divergent cache decisions within tp-sp branch: "
                f"{counts.tolist()} vs {peer_counts.tolist()}"
            )

        # Verify summary() and strify() work with _SglangParallelismMetadata on all ranks.
        summary_stats = cache_dit.summary(high_noise, logging=False)
        stats = summary_stats[-1] if isinstance(summary_stats, list) else summary_stats
        assert stats.parallelism_config is not None
        assert "Ulysses2" in stats.parallelism_config.strify()
        assert "TP2" in stats.parallelism_config.strify()
        assert "CFG2" in stats.parallelism_config.strify()
        summary_tag = cache_dit.strify(high_noise)
        assert "Ulysses2_Ring1_TP2_CFG2" in summary_tag

        # Verify multi-request refresh preserves per-branch tp-sp group and caching.
        refresh_context_on_dual_transformer(
            high_noise,
            low_noise,
            num_high_steps,
            num_low_steps,
        )
        assert high_noise._context_manager._sglang_tp_sp_group is tp_sp_group
        prev_high_mid = high_noise.blocks[1].call_count
        _run_denoising_pass()
        delta_high_mid = high_noise.blocks[1].call_count - prev_high_mid
        if cfg_rank == 0:
            assert delta_high_mid < num_high_steps
        else:
            assert delta_high_mid == num_high_steps

        disable_cache_on_transformer(high_noise)
        assert not hasattr(high_noise, "_is_cached")
        assert not hasattr(low_noise, "_is_cached")
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()

    with pytest.raises(AssertionError):
        ps.get_tp_sp_group()


def _worker_wan22_non_regression(
    rank: int,
    world_size: int,
    rendezvous: str,
    tp_degree: int,
    sp_degree: int,
    cfg_degree: int,
) -> None:
    from sglang.multimodal_gen.runtime.cache.cache_dit_integration import (
        CacheDitConfig,
        enable_cache_on_dual_transformer,
    )

    _init_cpu_parallel_env(
        rank,
        world_size,
        rendezvous,
        tp_degree=tp_degree,
        sp_degree=sp_degree,
        ulysses_degree=sp_degree,
        ring_degree=1,
        cfg_degree=cfg_degree,
    )
    try:
        sp_group = ps.get_sp_group().device_group if sp_degree > 1 else None
        tp_group = ps.get_tp_group().device_group if tp_degree > 1 else None

        high_noise = _TinyWanTransformer(num_blocks=4)
        low_noise = _TinyWanTransformer(num_blocks=4)
        cfg = CacheDitConfig(
            enabled=True,
            Fn_compute_blocks=1,
            Bn_compute_blocks=1,
            max_warmup_steps=2,
            residual_diff_threshold=0.25,
            max_continuous_cached_steps=3,
            num_inference_steps=6,
        )
        high_noise, low_noise = enable_cache_on_dual_transformer(
            high_noise,
            low_noise,
            cfg,
            cfg,
            model_name="wan2.2",
            sp_group=sp_group,
            tp_group=tp_group,
            has_separate_cfg=(cfg_degree == 1),
        )

        # Under serial CFG (cfg_degree == 1), each step performs cond + uncond calls.
        calls_per_step = 2 if cfg_degree == 1 else 1
        for model in (high_noise, low_noise):
            for step in range(6):
                for _ in range(calls_per_step):
                    hidden = torch.ones(1, 4, 8, dtype=torch.float32)
                    enc = torch.full((1, 4, 8), 1.0 + 0.01 * step, dtype=torch.float32)
                    out = model(hidden, enc)
                    assert torch.isfinite(out).all()

        total_calls = 6 * calls_per_step
        assert high_noise.blocks[0].call_count == total_calls
        assert high_noise.blocks[1].call_count < total_calls
        assert low_noise.blocks[1].call_count < total_calls
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


def _configure_cpu_mp_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
    monkeypatch.setenv("SGLANG_DIFFUSION_IPC_A2A", "0")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")


@pytest.mark.skipif(
    torch.version.hip is not None,
    reason="ROCm builds query GPU 0 while importing sglang, which fails with hidden GPUs",
)
@pytest.mark.parametrize(
    ("world_size", "tp_degree", "sp_degree", "cfg_degree"),
    [
        (1, 1, 1, 1),
        (4, 2, 2, 1),
        (4, 1, 2, 2),
    ],
)
def test_tp_sp_group_topology(
    tmp_path, monkeypatch, world_size, tp_degree, sp_degree, cfg_degree
):
    _configure_cpu_mp_env(monkeypatch)
    rendezvous = (
        tmp_path / f"rendezvous_{world_size}_{tp_degree}_{sp_degree}"
    ).as_uri()
    mp.spawn(
        _worker_tp_sp_topology,
        args=(world_size, rendezvous, tp_degree, sp_degree, cfg_degree),
        nprocs=world_size,
    )


@pytest.mark.skipif(
    not _HAS_CACHE_DIT or torch.version.hip is not None,
    reason="requires cache_dit and CPU gloo workers",
)
def test_wan22_dual_transformer_cache_dit_hybrid_tp_sp_cfg(tmp_path, monkeypatch):
    _configure_cpu_mp_env(monkeypatch)
    rendezvous = (tmp_path / "rendezvous_wan22_hybrid_8").as_uri()
    mp.spawn(
        _worker_wan22_dual_cache_dit_hybrid_ranks,
        args=(rendezvous,),
        nprocs=8,
    )


@pytest.mark.skipif(
    not _HAS_CACHE_DIT or torch.version.hip is not None,
    reason="requires cache_dit and CPU gloo workers",
)
@pytest.mark.parametrize(
    ("world_size", "tp_degree", "sp_degree", "cfg_degree"),
    [
        (1, 1, 1, 1),
        (2, 1, 1, 2),
        (4, 2, 2, 1),
    ],
)
def test_wan22_dual_transformer_cache_dit_non_regression(
    tmp_path, monkeypatch, world_size, tp_degree, sp_degree, cfg_degree
):
    _configure_cpu_mp_env(monkeypatch)
    rendezvous = (
        tmp_path / f"rendezvous_wan22_{world_size}_{tp_degree}_{sp_degree}_{cfg_degree}"
    ).as_uri()
    mp.spawn(
        _worker_wan22_non_regression,
        args=(world_size, rendezvous, tp_degree, sp_degree, cfg_degree),
        nprocs=world_size,
    )
