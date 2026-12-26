"""SM103 wide-row launch of the Muse Spark all-gather + norm + residual kernel.

Inside the SM103 row window the public op must run the one-CTA-per-row 1024-thread
build, elsewhere the shared norm-residual launch, and both must match an FP64
reference of the gathered rows.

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
from sglang.kernels.ops.communication import muse_spark_all_gather_norm_residual as agn
from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import (
    norm_residual_launch_config,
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
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=120, stage="base-c", runner_config="4-gpu-gb300")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the wide-row launch is SM103 only",
)

HIDDEN = 8192
EPS = 1e-6
WIDE = (1, 1024, True)
# Both edges of the wide-row window [96, 512].
ROW_COUNTS = (64, 95, 96, 256, 512, 513)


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
            owner="test_all_gather_norm_residual",
            push_slot_bytes=max(
                v2_push_slot_bytes(coord.cpu_group) or 0,
                max(ROW_COUNTS) * HIDDEN * 2,
            ),
        ),
    )
    assert lease is not None
    finalize_symm_workspaces()
    return coord, lease


def _inputs(rows: int, gated: bool, rank: int, world_size: int):
    g = torch.Generator(device="cuda").manual_seed(rows * 7 + gated)
    full = (2 * torch.randn(rows, HIDDEN, device="cuda", generator=g)).bfloat16()
    stream = 4 * torch.randn(rows, HIDDEN, device="cuda", generator=g)
    weights = dict(
        post_weight=(
            1 + 0.1 * torch.randn(HIDDEN, device="cuda", generator=g)
        ).bfloat16(),
        pre_weight=(
            1 + 0.1 * torch.randn(HIDDEN, device="cuda", generator=g)
        ).bfloat16(),
        alpha=None,
        beta=None,
    )
    if gated:
        weights["alpha"] = 0.9 + 0.1 * torch.rand(HIDDEN, device="cuda", generator=g)
        weights["beta"] = 0.5 + 0.5 * torch.rand(HIDDEN, device="cuda", generator=g)
    shard = HIDDEN // world_size
    local = full[:, rank * shard : (rank + 1) * shard].contiguous()
    return full, local, stream, weights


def _run_build(lease, local, stream, config, weights):
    module = agn._jit_module(
        HIDDEN,
        lease.world_size,
        config,
        False,
        True,
        weights["alpha"] is not None,
    )
    out = torch.empty(local.shape[0], HIDDEN, device="cuda", dtype=torch.bfloat16)
    new_stream = torch.empty_like(stream)
    module.run(
        lease.get_communicator(),
        local,
        stream,
        out,
        new_stream,
        weights["post_weight"],
        weights["pre_weight"],
        weights["alpha"],
        weights["beta"],
        EPS,
        EPS,
    )
    return out, new_stream


def _reference(full, stream, weights):
    post = full.double()
    post = post * torch.rsqrt(post.pow(2).mean(-1, keepdim=True) + EPS)
    post = post * weights["post_weight"].double()
    if weights["alpha"] is None:
        new_stream = stream.double() + post
    else:
        new_stream = (
            weights["alpha"].double() * stream.double()
            + weights["beta"].double() * post
        )
    out = new_stream * torch.rsqrt(new_stream.pow(2).mean(-1, keepdim=True) + EPS)
    return out * weights["pre_weight"].double(), new_stream


@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("rows", ROW_COUNTS)
def test_wide_row_window(rows, gated):
    coord, lease = _init()
    if not lease.has_multicast:
        pytest.skip("no multicast mapping on this group")
    assert agn.all_gather_norm_residual_supported(lease, rows, HIDDEN)
    full, local, stream, weights = _inputs(rows, gated, coord.rank, coord.world_size)

    out, new_stream = agn.all_gather_norm_residual(
        lease, local, stream, EPS, EPS, **weights
    )
    expected_config = (
        WIDE
        if 96 <= rows <= 512
        else norm_residual_launch_config(hidden_size=HIDDEN, num_tokens=rows)
    )
    build_out, build_stream = _run_build(lease, local, stream, expected_config, weights)
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int16), build_out.view(torch.int16))
    assert torch.equal(new_stream, build_stream)

    # Max error on GB300 for either launch: 1.8e-2 (out) and 1.6e-2 (residual).
    ref_out, ref_stream = _reference(full, stream, weights)
    torch.testing.assert_close(out.double(), ref_out, atol=4e-2, rtol=2e-2)
    torch.testing.assert_close(new_stream.double(), ref_stream, atol=4e-2, rtol=2e-2)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
