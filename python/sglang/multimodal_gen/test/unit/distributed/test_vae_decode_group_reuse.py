# SPDX-License-Identifier: Apache-2.0
"""Multi-rank VAE decode reuses a matching initialized parallel group coordinator."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.multimodal_gen.runtime.distributed import group_coordinator
from sglang.multimodal_gen.runtime.distributed import parallel_state as ps
from sglang.multimodal_gen.runtime.distributed.utils import RankGenerator
from sglang.multimodal_gen.runtime.platforms.cpu import CpuPlatform

_SKIP_ROCM = pytest.mark.skipif(
    torch.version.hip is not None,
    reason="ROCm builds query GPU 0 while importing sglang, which fails with GPUs hidden",
)


def _cand(ranks: list[int], *, local_rank: int = 0, backend: str = "nccl"):
    return SimpleNamespace(
        ranks=list(ranks),
        world_size=len(ranks),
        local_rank=local_rank,
        device_group=backend,
    )


def _check_gloo_topologies(
    rank: int, world_size: int, rendezvous: str, cases: tuple
) -> None:
    with patch.object(group_coordinator, "current_platform", CpuPlatform()):
        ps.init_distributed_environment(
            world_size=world_size,
            rank=rank,
            distributed_init_method=rendezvous,
            local_rank=rank,
            backend="gloo",
            timeout=60,
        )
        try:
            world = ps.get_world_group()
            pg_map = dist.distributed_c10d._world.pg_map
            initial_pgs = len(pg_map)
            for init_kwargs, getter_name, expect_not_world in cases:
                ps.initialize_model_parallel(backend="gloo", **init_kwargs)
                try:
                    decode_group = ps.get_decode_parallel_group_coordinator()
                    assert decode_group is getattr(ps, getter_name)()
                    if expect_not_world:
                        assert decode_group is not world
                    gathered = decode_group.all_gather(
                        torch.tensor([rank], dtype=torch.int64), dim=0
                    )
                    assert gathered.tolist() == list(decode_group.ranks)
                finally:
                    ps.destroy_model_parallel()
                assert not ps.model_parallel_is_initialized()
                assert len(pg_map) == initial_pgs
                world.barrier()
        finally:
            ps.destroy_distributed_environment()


def test_find_reusable_group_coordinator_priority_and_guards():
    def pick(group_ranks, candidates, *, rank=0, local_rank=0, backend="nccl"):
        return ps._find_reusable_group_coordinator(
            group_ranks=group_ranks,
            rank=rank,
            local_rank=local_rank,
            backend=backend,
            candidates=candidates,
        )

    with patch.object(dist, "get_backend", side_effect=lambda group: group):
        one = _cand([0], backend="gloo")
        r4, w4 = _cand([0, 1, 2, 3]), _cand([0, 1, 2, 3])
        sp4, tp4, tp_sp4 = _cand([0, 1, 2, 3]), _cand([0, 1, 2, 3]), _cand([0, 1, 2, 3])

        # Prefer active DiT axis groups (_SP / _TP / _TP_SP) over _REPLICA / _WORLD.
        assert pick([[0, 1, 2, 3]], (sp4, one, one, one, sp4, r4, w4)) is sp4
        assert pick([[0, 1, 2, 3]], (one, tp4, one, one, tp4, r4, w4)) is tp4
        assert (
            pick(
                [[0, 1, 2, 3]], (_cand([0, 2]), _cand([0, 1]), one, one, tp_sp4, r4, w4)
            )
            is tp_sp4
        )

        # Hybrid SP=4 x CFG=2 and multi-replica SP=2 x CFG=2 x DP=2 reuse _REPLICA.
        hyb = ps._get_vae_decode_group_ranks(
            RankGenerator(1, 4, 1, 2, 1, "tp-sp-pp-cfg-dp")
        )
        rep8 = _cand(list(range(8)))
        assert (
            pick(
                hyb,
                (_cand([0, 1, 2, 3]), one, _cand([0, 4]), rep8, _cand(list(range(8)))),
            )
            is rep8
        )

        dp = ps._get_vae_decode_group_ranks(
            RankGenerator(1, 2, 1, 2, 2, "tp-sp-pp-cfg-dp")
        )
        rep_dp = _cand([4, 5, 6, 7], local_rank=5)
        assert (
            pick(
                dp,
                (
                    _cand([4, 5], local_rank=5),
                    rep_dp,
                    _cand(list(range(8)), local_rank=5),
                ),
                rank=5,
                local_rank=5,
            )
            is rep_dp
        )

        # Reject unmatched/disaggregated, non-uniform, empty, backend, and local_rank mismatches.
        assert pick([[0, 1, 2, 3]], (_cand([0, 1]), _cand(list(range(6))))) is None
        assert pick([[0], [1, 2]], (one,)) is None
        assert pick([], (one,)) is None
        assert pick([[0, 1]], (_cand([0, 1], backend="gloo"),)) is None
        assert pick([[0], [1]], (_cand([0], backend="nccl"),)) is None
        assert pick([[0], [1]], (one,)) is one
        assert pick([[0, 1]], (_cand([0, 1], local_rank=1),)) is None


@_SKIP_ROCM
def test_two_rank_gloo_reuses_axis_groups_and_destroys_cleanly(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
    monkeypatch.setenv("SGLANG_DIFFUSION_IPC_A2A", "0")
    cases = (
        (
            {
                "tensor_parallel_degree": 1,
                "sequence_parallel_degree": 2,
                "ulysses_degree": 2,
                "ring_degree": 1,
            },
            "get_sp_group",
            True,
        ),
        (
            {
                "tensor_parallel_degree": 2,
                "sequence_parallel_degree": 1,
                "ulysses_degree": 1,
                "ring_degree": 1,
            },
            "get_tp_group",
            True,
        ),
        (
            {
                "tensor_parallel_degree": 1,
                "sequence_parallel_degree": 1,
                "ulysses_degree": 1,
                "ring_degree": 1,
                "classifier_free_guidance_degree": 2,
            },
            "get_cfg_group",
            True,
        ),
    )
    mp.spawn(
        _check_gloo_topologies, args=(2, (tmp_path / "r2").as_uri(), cases), nprocs=2
    )


@_SKIP_ROCM
def test_four_rank_gloo_reuses_tp_sp_and_replica_and_destroys_cleanly(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
    monkeypatch.setenv("SGLANG_DIFFUSION_IPC_A2A", "0")
    cases = (
        (
            {
                "tensor_parallel_degree": 2,
                "sequence_parallel_degree": 2,
                "ulysses_degree": 2,
                "ring_degree": 1,
            },
            "get_tp_sp_group",
            False,
        ),
        (
            {
                "tensor_parallel_degree": 1,
                "sequence_parallel_degree": 2,
                "ulysses_degree": 2,
                "ring_degree": 1,
                "classifier_free_guidance_degree": 2,
            },
            "get_replica_group",
            False,
        ),
        (
            {
                "tensor_parallel_degree": 1,
                "sequence_parallel_degree": 2,
                "ulysses_degree": 2,
                "ring_degree": 1,
                "data_parallel_size": 2,
            },
            "get_sp_group",
            True,
        ),
    )
    mp.spawn(
        _check_gloo_topologies, args=(4, (tmp_path / "r4").as_uri(), cases), nprocs=4
    )
