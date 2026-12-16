"""Multi-GPU test: a TGV GEMM that publishes its output straight into the
all-gather norm's push plane, followed by the published-slice norm, writes the
same bytes as the GEMM into memory followed by the pushing norm. Covers both
published modes, both push-plane phases, the decode rows the row kernel runs, and
the wide SM103 launch (hidden 8192).

Usage::

    python test/registered/kernels/ops/communication/test_muse_spark_all_gather_norm_residual_publish.py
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
from sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual import (
    all_gather_norm_residual,
    all_gather_norm_residual_published,
    prepare_all_gather_norm_residual_published,
    publish_plane,
)
from sglang.kernels.ops.gemm.cutedsl_bf16_gemm import (
    TgvPublish,
    cutedsl_bf16_gemm,
    cutedsl_bf16_gemm_publish,
    prepare_cutedsl_bf16_gemm_publish,
)
from sglang.srt.distributed.device_communicators.symm_workspace import (
    WorkspaceRequest,
    request_group_workspace,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=120, stage="base-c", runner_config="4-gpu-gb300")

HIDDENS, K, EPS = (4096, 8192), 1024, 1e-6
# Rows past 64 launch one CTA per row (cluster size 1), which a published slice needs.
ROWS = [96, 112, 128, 144, 200, 384]
MAX_ROWS = max(ROWS)


@cache_once
def _lease():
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
    lease = request_group_workspace(
        coord,
        WorkspaceRequest(
            owner="test_publish", push_slot_bytes=MAX_ROWS * max(HIDDENS) * 2
        ),
    )
    if lease is None or not lease.has_multicast:
        pytest.skip("needs a multicast symmetric workspace")
    return lease


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="the TGV GEMM is SM10x only",
)
@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("hidden", HIDDENS)
@torch.inference_mode()
def test_published_gemm_matches_gemm_then_push(hidden, rows, early):
    lease = _lease()
    world, rank = lease.world_size, lease.rank
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(rows * 31 + rank)
    x = torch.randn(rows, K, device=device, dtype=torch.bfloat16, generator=gen)
    weight = (
        torch.randn(
            hidden // world, K, device=device, dtype=torch.bfloat16, generator=gen
        )
        / K**0.5
    )
    # A zero row exercises the Lamport marker substitution of +0.0 words.
    x[0].zero_()
    shared = torch.Generator(device=device).manual_seed(rows)
    stream = torch.randn(rows, hidden, device=device, generator=shared)
    weights = tuple(
        1.0
        + 0.1
        * torch.randn(hidden, device=device, dtype=torch.bfloat16, generator=shared)
        for _ in range(2)
    )
    plane = publish_plane(lease)
    assert plane is not None and plane.world_size == world
    publish = TgvPublish(
        multicast_ptr=plane.multicast_ptr,
        phase_word_ptr=plane.phase_word_ptr,
        half_bytes=plane.half_bytes,
        rank=plane.rank,
        trigger_after_wait=early,
    )

    post_weight, pre_weight = weights
    norm_kwargs = dict(post_weight=post_weight, pre_weight=pre_weight)
    shape = torch.empty(rows, hidden // world, device=device, dtype=torch.bfloat16)
    prepare_cutedsl_bf16_gemm_publish(x, weight, shape, publish=publish)
    prepare_all_gather_norm_residual_published(
        lease, rows, hidden, early=early, has_post_weight=True
    )

    def pushed():
        local = cutedsl_bf16_gemm(x, weight)
        return all_gather_norm_residual(
            lease, local, stream.clone(), EPS, EPS, **norm_kwargs
        )

    def published():
        residual = stream.clone()
        # Queue the GEMM behind a delay so the host launches the norm before the GEMM
        # starts; an early norm then runs its pre-wait polling while the GEMM runs.
        torch.cuda._sleep(2_000_000)
        cutedsl_bf16_gemm_publish(x, weight, shape, publish=publish)
        return all_gather_norm_residual_published(
            lease, shape, residual, EPS, EPS, early=early, **norm_kwargs
        )

    # Every norm flips the push-plane phase; publishing after, then before, the
    # pushing norm publishes into both phases. The repeated first round warms the
    # caching allocator, so later rounds reach no cudaMalloc between the launches.
    for publish_first in (False, False, True):
        if publish_first:
            got, want = published(), pushed()
        else:
            want, got = pushed(), published()
        torch.cuda.synchronize()
        assert all(
            torch.equal(g.view(torch.uint8), w.view(torch.uint8))
            for g, w in zip(got, want)
        )
        del got, want


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(2, 4))
