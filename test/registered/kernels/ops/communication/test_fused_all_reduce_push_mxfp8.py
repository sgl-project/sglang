from __future__ import annotations

import atexit
import logging
import os

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.communication import fused_all_reduce
from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=90, stage="extra-b", runner_config="4-gpu-b200")

EPS = 1e-6
HIDDEN = 6144
CLUSTER = 6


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
        max_push_size=4 * 1024 * 1024,
        max_push_blocks=512,
    )
    assert not comm.disabled
    register_comm_cleanup(comm)
    return coord, comm


@pytest.mark.parametrize("num_tokens,two_shot", [(1, False), (4, False), (32, True)])
def test_all_reduce_residual_norm_mxfp8_bit_exact(num_tokens: int, two_shot: bool):
    coord, comm = _init()
    dev = torch.device(f"cuda:{coord.local_rank}")
    gen = torch.Generator(device=dev).manual_seed(17600 + coord.local_rank)
    partial = torch.randn(
        (num_tokens, HIDDEN), device=dev, dtype=torch.bfloat16, generator=gen
    )
    shared_gen = torch.Generator(device=dev).manual_seed(17699)
    residual = torch.randn(
        (num_tokens, HIDDEN), device=dev, dtype=torch.bfloat16, generator=shared_gen
    )
    weight = (
        torch.randn(HIDDEN, device=dev, dtype=torch.bfloat16, generator=shared_gen)
        * 0.5
        + 1.0
    )

    out_ref, res_ref = fused_all_reduce.push.all_reduce_residual_norm(
        comm.obj,
        partial,
        residual,
        weight,
        EPS,
        cluster_size=CLUSTER,
        two_shot=two_shot,
        residual_out=torch.empty_like(residual),
    )
    from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

    q_ref, s_ref = flashinfer_mxfp8_quantize(out_ref, True)
    s_ref_u8 = s_ref.view(torch.uint8).reshape(-1)

    out_got, res_got, (q_got, s_got) = fused_all_reduce.push.all_reduce_residual_norm(
        comm.obj,
        partial,
        residual,
        weight,
        EPS,
        cluster_size=CLUSTER,
        two_shot=two_shot,
        residual_out=torch.empty_like(residual),
        mxfp8_quant=True,
    )
    assert torch.equal(out_got, out_ref)
    assert torch.equal(res_got, res_ref)
    assert torch.equal(q_got.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s_got, s_ref_u8)


def test_all_reduce_residual_norm_mxfp8_cuda_graph_200x():
    coord, comm = _init()
    dev = torch.device(f"cuda:{coord.local_rank}")
    num_tokens = 4
    partial = torch.randn((num_tokens, HIDDEN), device=dev, dtype=torch.bfloat16)
    residual = torch.randn((num_tokens, HIDDEN), device=dev, dtype=torch.bfloat16)
    weight = torch.ones(HIDDEN, device=dev, dtype=torch.bfloat16)

    out_ref, res_ref, (q_ref, s_ref) = fused_all_reduce.push.all_reduce_residual_norm(
        comm.obj,
        partial,
        residual,
        weight,
        EPS,
        cluster_size=CLUSTER,
        two_shot=False,
        residual_out=torch.empty_like(residual),
        mxfp8_quant=True,
    )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_g, res_g, (q_g, s_g) = fused_all_reduce.push.all_reduce_residual_norm(
            comm.obj,
            partial,
            residual,
            weight,
            EPS,
            cluster_size=CLUSTER,
            two_shot=False,
            residual_out=torch.empty_like(residual),
            mxfp8_quant=True,
        )
    for _ in range(200):
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g, out_ref)
    assert torch.equal(res_g, res_ref)
    assert torch.equal(q_g.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s_g, s_ref)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
