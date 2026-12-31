"""DFlash TP-split fc gather: the multicast all-gather against NCCL and the fallback.

Usage::

python test/registered/kernels/ops/communication/test_dflash_fc_all_gather.py   # relaunches under torchrun
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.communication import muse_spark_all_gather as gather
from sglang.srt.distributed.device_communicators.symm_workspace import (
    WorkspaceLease,
    WorkspaceRequest,
    request_symm_workspace,
)
from sglang.srt.models import dflash
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.multigpu import init_nccl_group_once, init_world_group_once
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=99, stage="base-c", runner_config="4-gpu-b200")

HIDDEN = 8192  # Muse Spark
TOKENS = [1, 8, 64, gather.MAX_TOKENS]


def _device() -> torch.device:
    return torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")


@cache_once
def _lease() -> Optional[WorkspaceLease]:
    lease = request_symm_workspace(
        init_world_group_once().cpu_group,
        _device(),
        WorkspaceRequest(
            owner="dflash_fc_test", push_slot_bytes=gather.MAX_TOKENS * HIDDEN * 2
        ),
    )
    return lease if lease is not None and lease.has_multicast else None


def _draft(comm: Optional[WorkspaceLease]) -> SimpleNamespace:
    """The fields ``DFlashDraftModel._gather_fc_columns`` reads."""
    rank, width = dist.get_rank(), HIDDEN // dist.get_world_size()
    return SimpleNamespace(
        _fc_ag_comm=comm,
        config=SimpleNamespace(hidden_size=HIDDEN),
        fc_tp_columns=(rank * width, (rank + 1) * width),
    )


def _gather(comm: Optional[WorkspaceLease], local: torch.Tensor) -> torch.Tensor:
    tp_group = SimpleNamespace(
        all_reduce=lambda t: (dist.all_reduce(t, group=init_nccl_group_once()), t)[1]
    )
    with patch.object(
        dflash, "get_parallel", return_value=SimpleNamespace(tp_group=tp_group)
    ):
        return dflash.DFlashDraftModel._gather_fc_columns(_draft(comm), local)


def _local(num_tokens: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed * 1009 + dist.get_rank())
    width = HIDDEN // dist.get_world_size()
    return torch.randn(num_tokens, width, generator=g).to(_device(), torch.bfloat16)


def _nccl_ref(local: torch.Tensor) -> torch.Tensor:
    parts = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, local, group=init_nccl_group_once())
    return torch.cat(parts, dim=1)


def _require_lease() -> WorkspaceLease:
    init_world_group_once()
    lease = _lease()
    if lease is None:
        pytest.skip("the fc multicast gather needs a multicast symmetric workspace")
    return lease


@pytest.mark.parametrize("num_tokens", TOKENS)
@torch.inference_mode()
def test_multicast_and_fallback_match_nccl(num_tokens: int):
    lease = _require_lease()
    local = _local(num_tokens, num_tokens)
    ref = _nccl_ref(local)
    torch.testing.assert_close(_gather(lease, local), ref, atol=0, rtol=0)
    torch.testing.assert_close(_gather(None, local), ref, atol=0, rtol=0)


@torch.inference_mode()
def test_repeated_calls():
    lease = _require_lease()
    for it in range(24):
        local = _local(TOKENS[it % len(TOKENS)], 100 + it)
        ref = _nccl_ref(local)
        torch.testing.assert_close(_gather(lease, local), ref, atol=0, rtol=0)


@torch.inference_mode()
def test_over_max_tokens_falls_back():
    lease = _require_lease()
    local = _local(gather.MAX_TOKENS + 1, 7)
    with patch.object(gather, "all_gather") as multicast:
        out = _gather(lease, local)
    multicast.assert_not_called()
    torch.testing.assert_close(out, _nccl_ref(local), atol=0, rtol=0)


@torch.inference_mode()
def test_graph_replay():
    lease = _require_lease()
    num_tokens = 8
    local = _local(num_tokens, 0).zero_()
    _gather(lease, local)  # eager first: finalizes the workspace before capture
    torch.cuda.synchronize()
    dist.barrier(group=init_world_group_once().cpu_group)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _gather(lease, local)

    for it in range(4):
        local.copy_(_local(num_tokens, 500 + it))
        ref = _nccl_ref(local)
        dist.barrier(group=init_world_group_once().cpu_group)
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, ref, atol=0, rtol=0)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(2, 4, 8))
