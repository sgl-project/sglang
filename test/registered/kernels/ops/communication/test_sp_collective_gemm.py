"""4-GPU Blackwell tests for SP cuBLAS AG+GEMM direct staging and event overlap.

Usage::

    python test/registered/kernels/ops/communication/test_sp_collective_gemm.py
"""

import atexit
import os

import pytest
import torch
import torch.distributed as dist

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.communication.sp_collective_gemm import all_gather_matmul
from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
    SPCollectiveAGStager,
    sp_collective_gemm_workspace,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=60, stage="base-c", runner_config="4-gpu-b200")

HIDDEN = 256
OUT_DIM = 512


def _device() -> torch.device:
    return torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")


@cache_once
def _init_group() -> dist.ProcessGroup:
    if not torch.cuda.is_available() or not current_arch().is_sm(10):
        pytest.skip("SP collective GEMM requires SM10x Blackwell GPUs")
    torch.cuda.set_device(_device())
    dist.init_process_group(backend="nccl", device_id=_device())
    atexit.register(dist.destroy_process_group)
    torch.cuda.set_stream(torch.cuda.Stream())
    return dist.new_group(backend="nccl", device_id=_device())


def _make_inputs(rows: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    rank = dist.get_rank()
    gx = torch.Generator(device="cpu").manual_seed(seed * 1009 + rank)
    gw = torch.Generator(device="cpu").manual_seed(seed * 7919)
    x = torch.randn(rows, HIDDEN, generator=gx).to(_device(), torch.bfloat16) * 0.1
    w = torch.randn(OUT_DIM, HIDDEN, generator=gw).to(_device(), torch.bfloat16) * 0.1
    return x, w


def _ref_ag_mm(
    x: torch.Tensor, w: torch.Tensor, group: dist.ProcessGroup
) -> torch.Tensor:
    parts = [torch.empty_like(x) for _ in range(dist.get_world_size(group))]
    dist.all_gather(parts, x, group=group)
    return torch.mm(torch.cat(parts, dim=0), w.t())


def _ag_mm(x, w, group, **kwargs):
    return all_gather_matmul(
        x, w, group, workspace=sp_collective_gemm_workspace, backend="cublas", **kwargs
    )


def _check(out, x, w, group):
    torch.testing.assert_close(out, _ref_ag_mm(x, w, group), rtol=1e-2, atol=2e-2)


@pytest.mark.parametrize("rows", [512, 520, 1024, 1280])
@torch.inference_mode()
def test_ag_matmul_cublas_parity(rows: int):
    group = _init_group()
    if dist.get_world_size(group) != 4:
        pytest.skip("TP4 SP AG test requires 4 GPUs")
    x, w = _make_inputs(rows, seed=rows)
    _check(_ag_mm(x, w, group), x, w, group)


@torch.inference_mode()
def test_back_to_back_calls_and_direct_staging():
    group = _init_group()
    if dist.get_world_size(group) != 4:
        pytest.skip("TP4 SP AG test requires 4 GPUs")
    rows = 512
    stager = SPCollectiveAGStager(group)
    x0, w0 = _make_inputs(rows, seed=1)
    _check(_ag_mm(x0, w0, group), x0, w0, group)

    # Ineligible shapes/dtypes fall back without returning a staging view.
    assert stager.stage(x0[:256]) is None
    assert stager.stage(x0.to(torch.float16)) is None
    assert (
        stager.stage(torch.empty((HIDDEN, rows), dtype=x0.dtype, device=x0.device).t())
        is None
    )

    # Default calls protect the previous call's peer reads with no collective between.
    inputs = [_make_inputs(rows, seed=10 + i) for i in range(4)]
    outs = [_ag_mm(x, w, group) for x, w in inputs]
    for out, (x, w) in zip(outs, inputs):
        _check(out, x, w, group)

    # Direct staging + prior_collective: the reference all_gather is the collective.
    ws = sp_collective_gemm_workspace("ag", group, rows, HIDDEN, x0)
    for step in range(4):
        x, w = _make_inputs(rows, seed=20 + step)
        ref = _ref_ag_mm(x, w, group)
        staged = stager.stage(x)
        assert staged is not None and staged.data_ptr() == ws.storage.data_ptr()
        staged.copy_(x)
        out = _ag_mm(staged, w, group, prior_collective=True)
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=2e-2)


@torch.inference_mode()
def test_cuda_graph_replay_with_direct_staging():
    group = _init_group()
    if dist.get_world_size(group) != 4:
        pytest.skip("TP4 SP AG graph test requires 4 GPUs")
    rows = 512
    stager = SPCollectiveAGStager(group)
    x_in0, w0 = _make_inputs(rows, seed=200)
    x_in1, w1 = _make_inputs(rows, seed=201)
    _ag_mm(x_in0, w0, group)  # create the workspace outside capture
    torch.cuda.synchronize()
    dist.barrier(group=group)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        staged = stager.stage(x_in0)
        assert staged is not None
        staged.copy_(x_in0)
        y0 = _ag_mm(staged, w0, group, prior_collective=True)
        # No collective since y0: keep the default peer-read barrier.
        y1 = _ag_mm(x_in1, w1, group)

    for rep in range(4):
        x_in0.copy_(_make_inputs(rows, seed=300 + rep * 2)[0])
        x_in1.copy_(_make_inputs(rows, seed=301 + rep * 2)[0])
        ref0 = _ref_ag_mm(x_in0, w0, group)
        ref1 = _ref_ag_mm(x_in1, w1, group)
        torch.cuda.synchronize()
        dist.barrier(group=group)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(y0, ref0, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(y1, ref1, rtol=1e-2, atol=2e-2)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
