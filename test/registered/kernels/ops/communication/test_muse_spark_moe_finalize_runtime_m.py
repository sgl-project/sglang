"""Run-time-M builds of the fused Muse Spark MoE finalize + all-reduce.

A fused all-reduce build up to ``RUNTIME_NUM_TOKENS_MAX`` rows takes M at launch
and serves every M with the same launch structure. The run-time-M output must be
bitwise equal to the exact-M build's on every rank, across the one-shot, two-shot,
two-row and persistent structures, while compiling fewer kernels than row counts.

Run with ``python <this file>``; it relaunches under torchrun on 4 GPUs.
"""

from __future__ import annotations

import atexit
import logging
import os

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.communication import muse_spark_moe_finalize_all_reduce_cutedsl
from sglang.kernels.ops.communication.muse_spark_moe_finalize_all_reduce import (
    FusedPostExpertNormWeightedSumTRTLLM,
)
from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.distributed.device_communicators.symm_workspace import (
    WorkspaceRequest,
    finalize_symm_workspaces,
    request_group_workspace,
    v2_push_slot_bytes,
)
from sglang.srt.layers.communication.muse_spark_finalize_workspace import (
    FinalizePushWorkspace,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=180, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not muse_spark_moe_finalize_all_reduce_cutedsl.HAS_CUTEDSL,
    reason="needs the CuTeDSL runtime",
)

HIDDEN = 4096
TOP_K = 8
PADDED = HIDDEN + 64
# Single tokens (clusters), the C=1 one-row and two-row grids, and the
# persistent grid past the SM count, up to the one-shot capacity.
ROW_COUNTS = (1, 3, 8, 17, 40, 64, 65, 96, 150, 161, 200, 257, 300, 384)


@cache_once
def _init():
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(world_size)), local_rank=local_rank, backend="nccl"
    )
    get_parallel().override_permanently(world_group=coord)
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    comm = CustomAllReduceV2(
        coord.cpu_group,
        torch.device(f"cuda:{local_rank}"),
        max_pull_size=0,
        max_pull_blocks=0,
        max_push_size=8 * 1024 * 1024,
        max_push_blocks=512,
    )
    assert not comm.disabled
    register_comm_cleanup(comm)
    lease = request_group_workspace(
        coord,
        WorkspaceRequest(
            owner="test_finalize_runtime_m",
            push_slot_bytes=v2_push_slot_bytes(coord.cpu_group),
        ),
    )
    assert lease is not None
    finalize_symm_workspaces()
    return coord, comm, lease


def _workspace(multicast: bool) -> FinalizePushWorkspace:
    coord, comm, lease = _init()
    return FinalizePushWorkspace(
        lease,
        comm,
        hidden_dim=HIDDEN,
        device_group=coord.device_group,
        multicast=multicast,
    )


def _inputs(rows: int):
    coord, _, _ = _init()
    g = torch.Generator(device="cuda").manual_seed(rows * 131 + coord.rank)
    slots = rows * TOP_K
    gemm2 = torch.randn(slots, PADDED, device="cuda", dtype=torch.bfloat16, generator=g)
    weights = torch.rand(rows, TOP_K, device="cuda", generator=g).bfloat16()
    idx = torch.randperm(slots, device="cuda", generator=g).int()
    idx[torch.rand(slots, device="cuda", generator=g) < 0.2] = -1
    norm = (1 + 0.1 * torch.randn(HIDDEN, device="cuda", generator=g)).bfloat16()
    return gemm2, weights, idx, norm


def _finalize_all(ws: FinalizePushWorkspace) -> dict[int, torch.Tensor]:
    op = FusedPostExpertNormWeightedSumTRTLLM(topk=TOP_K, hidden_dim=HIDDEN, eps=1e-6)
    outs = {}
    for rows in ROW_COUNTS:
        if rows > ws.max_tokens:
            continue
        out = torch.empty(rows, HIDDEN, device="cuda", dtype=torch.bfloat16)
        op.forward_cute_dsl(*_inputs(rows), out, ar_workspace=ws)
        torch.cuda.synchronize()
        outs[rows] = out
    return outs


@pytest.mark.parametrize("multicast", [False, True])
def test_runtime_m_matches_exact_m_bitwise(multicast, monkeypatch):
    coord, _, lease = _init()
    if multicast and not lease.has_multicast:
        pytest.skip("no multicast mapping on this group")
    module = muse_spark_moe_finalize_all_reduce_cutedsl
    ws = _workspace(multicast)

    runtime_max = module.RUNTIME_NUM_TOKENS_MAX
    assert max(ROW_COUNTS) <= runtime_max

    # RUNTIME_NUM_TOKENS_MAX = 0 makes every build an exact-M build.
    exact_cache: dict = {}
    monkeypatch.setattr(module, "_compile_cache", exact_cache)
    monkeypatch.setattr(module, "RUNTIME_NUM_TOKENS_MAX", 0)
    exact = _finalize_all(ws)

    runtime_cache: dict = {}
    monkeypatch.setattr(module, "_compile_cache", runtime_cache)
    monkeypatch.setattr(module, "RUNTIME_NUM_TOKENS_MAX", runtime_max)
    runtime = _finalize_all(ws)

    assert exact.keys() == runtime.keys() and exact
    for rows in exact:
        assert torch.equal(
            exact[rows].view(torch.int16), runtime[rows].view(torch.int16)
        ), f"M={rows}: run-time-M build differs from the exact-M build"

    exact_builds = len({id(v) for v in exact_cache.values()})
    runtime_builds = len({id(v) for v in runtime_cache.values()})
    assert exact_builds == len(exact)
    assert runtime_builds < exact_builds, (runtime_builds, exact_builds)

    # The result is the all-reduce, so every rank holds the same bits.
    for rows, out in runtime.items():
        gathered = [torch.empty_like(out) for _ in range(coord.world_size)]
        dist.all_gather(gathered, out, group=coord.device_group)
        for i, other in enumerate(gathered):
            assert torch.equal(other.view(torch.int16), out.view(torch.int16)), (
                f"M={rows}: rank {i} differs"
            )


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
