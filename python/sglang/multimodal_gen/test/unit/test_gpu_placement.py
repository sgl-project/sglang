# SPDX-License-Identifier: Apache-2.0
"""GPU placement before workers load a model or initialize process groups."""

from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID

import pytest

from sglang.multimodal_gen.runtime.distributed import cuda_topology, placement
from sglang.multimodal_gen.runtime.entrypoints import launch_server
from sglang.multimodal_gen.runtime.platforms import cuda, current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.argparse import FlexibleArgumentParser


def _topology(monkeypatch, near, far="SYS"):
    paths = [["X" if i == j else far for j in range(4)] for i in range(4)]
    for i, j, kind in near:
        paths[i][j] = paths[j][i] = kind
    peers = [[i != j for j in range(4)] for i in range(4)]
    monkeypatch.setattr(placement, "query_gpu_topology", lambda _: (paths, peers))
    return peers


def test_launcher_preserves_logical_ranks_and_uses_visible_ordinals(monkeypatch):
    # One GPU on NUMA 0, three on NUMA 1. Only devices 1 and 2 share a switch.
    _topology(monkeypatch, [(1, 2, "PXB"), (1, 3, "NODE"), (2, 3, "NODE")])
    parser = FlexibleArgumentParser()
    ServerArgs.add_cli_args(parser)
    with patch.object(ServerArgs, "__post_init__", lambda self: None):
        args = ServerArgs(
            model_path="unused",
            num_gpus=4,
            tp_size=2,
            sp_degree=1,
            cfg_parallel_degree=2,
        )
    monkeypatch.setattr(launch_server, "configure_logger", lambda args: None)
    monkeypatch.setattr(
        launch_server,
        "_start_scheduler_processes",
        lambda payload, ranks, *a, **kw: ranks,
    )
    for flags, expected in [
        ([], [0, 1, 2, 3]),
        (["--enable-topology-aware-placement"], [0, 3, 1, 2]),
    ]:
        args.enable_topology_aware_placement = parser.parse_args(
            flags
        ).enable_topology_aware_placement
        assert launch_server.launch_server(args, launch_http_server=False) == list(
            zip(expected, range(4))
        )


def _args(tp=1, ulysses=1, ring=1, pp=1, cfg=1, dp=1):
    return SimpleNamespace(
        num_gpus=tp * ulysses * ring * pp * cfg * dp,
        tp_size=tp,
        sp_degree=ulysses * ring,
        ulysses_degree=ulysses,
        ring_degree=ring,
        pp_size=pp,
        cfg_parallel_degree=cfg,
        dp_size=dp,
    )


@pytest.mark.parametrize(
    "is_cuda, sp_degree, error",
    [(False, 1, "NVIDIA"), (True, 2, "requires at least 8 GPUs.*got 4")],
)
def test_placement_validation(monkeypatch, is_cuda, sp_degree, error):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: is_cuda)
    with patch.object(ServerArgs, "__post_init__", lambda self: None):
        args = ServerArgs(
            model_path="unused",
            hsdp_shard_dim=1,
            kv_gather_degree=1,
            enable_cfg_parallel=True,
            **vars(_args(tp=2, cfg=2, ulysses=sp_degree)),
        )
    args.num_gpus = 4
    args._validate_parallelism()
    args.enable_topology_aware_placement = True
    with pytest.raises(ValueError, match=error):
        args._validate_parallelism()


def test_only_topology_discovery_requires_nvml(monkeypatch):
    """CUDA-compatible backends can expose torch.cuda without NVIDIA NVML."""
    monkeypatch.setattr(cuda, "nvml_available", False)
    assert placement.plan_gpu_placement(_args()) == (0,)
    assert placement.plan_gpu_placement(_args(dp=2)) == (0, 1)
    with pytest.raises(ValueError, match="NVML"):
        placement.plan_gpu_placement(_args(tp=2))


@pytest.mark.parametrize(
    "args",
    [_args(tp=2, ulysses=2), _args(ulysses=2, pp=2), _args(pp=2, cfg=2)],
)
def test_inner_axis_gets_the_better_worst_link(monkeypatch, args):
    # One NVLink plus one SYS would win a sum of tiers. The inner axis
    # should instead get two NODE paths, leaving NVLink + SYS to the outer.
    _topology(monkeypatch, [(0, 1, 18), (0, 2, "NODE"), (1, 3, "NODE")])
    assert placement.plan_gpu_placement(args) == (0, 2, 1, 3)


def test_nvlink_tie_break_avoids_narrow_edge_on_both_axes(monkeypatch):
    # Swapping TP and CFG alone would move the narrower link to CFG.
    _topology(monkeypatch, [(0, 1, 5)], far=6)
    assert placement.plan_gpu_placement(_args(tp=2, cfg=2)) == (0, 2, 3, 1)


def test_same_switch_tier_keeps_input_order(monkeypatch):
    _topology(monkeypatch, [(0, 2, "PIX"), (1, 3, "PIX")], far="PXB")
    assert placement.plan_gpu_placement(_args(tp=2, dp=2)) == (0, 1, 2, 3)


def test_tp_prefers_pairs_with_peer_access(monkeypatch):
    peers = _topology(monkeypatch, [(0, 1, 18), (2, 3, 18)])
    peers[0][1] = peers[1][0] = False
    assert placement.plan_gpu_placement(_args(tp=2, dp=2)) == (0, 2, 1, 3)


def test_strided_sp_stays_within_each_replica():
    pairs = placement._rank_pairs(_args(tp=2, ulysses=2, dp=2))
    assert set(pairs) == {"tp", "sp"}
    assert set(pairs["sp"]) == {(0, 2), (1, 3), (4, 6), (5, 7)}


def test_hybrid_sp_uses_ulysses_pairs_and_ring_neighbors():
    pairs = placement._rank_pairs(_args(ulysses=2, ring=4))
    assert set(pairs["sp"]) == {
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),  # Ulysses
        (0, 2),
        (2, 4),
        (4, 6),
        (0, 6),  # Ring over even ranks
        (1, 3),
        (3, 5),
        (5, 7),
        (1, 7),  # Ring over odd ranks
    }


def test_topology_preserves_group_order_with_restricted_cpu_set(monkeypatch):
    from cuda.bindings import driver

    monkeypatch.setattr(cuda, "nvml_available", True)
    ok = driver.CUresult.CUDA_SUCCESS
    monkeypatch.setattr(driver, "cuInit", lambda flags: (ok,))
    monkeypatch.setattr(driver, "cuDeviceGet", lambda i: (ok, i))
    monkeypatch.setattr(driver, "cuDeviceGetUuid", lambda d: (ok, UUID(int=d)))
    monkeypatch.setattr(
        driver, "cuDeviceCanAccessPeer", lambda a, b: (ok, (a, b) != (2, 5))
    )

    nvml = cuda_topology.nvml
    monkeypatch.setattr(nvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(nvml, "nvmlShutdown", lambda: None)
    monkeypatch.setattr(nvml, "nvmlDeviceGetHandleByUUID", lambda u: UUID(u[4:]).int)
    monkeypatch.setattr(nvml, "nvmlDeviceGetNvLinkState", lambda h, i: False)
    monkeypatch.setattr(
        nvml, "nvmlDeviceGetPciInfo", lambda h: SimpleNamespace(busId=h)
    )
    monkeypatch.setattr(
        nvml,
        "nvmlDeviceGetTopologyCommonAncestor",
        lambda a, b: nvml.NVML_TOPOLOGY_NODE,
    )
    monkeypatch.setattr(
        nvml, "nvmlDeviceGetMemoryAffinity", lambda h, size, scope: [1 << (h // 2)]
    )
    # Only 5 and 4 share a NUMA node. Peer access fails only from 2 to 5.
    paths, peers = cuda_topology.query_gpu_topology([5, 2, 4])
    assert paths == [
        ["X", "SYS", "NODE"],
        ["SYS", "X", "SYS"],
        ["NODE", "SYS", "X"],
    ]
    assert peers == [
        [False, False, True],
        [False, False, True],
        [True, True, False],
    ]
