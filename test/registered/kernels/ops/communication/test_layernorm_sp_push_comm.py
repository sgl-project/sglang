"""The TP2 LayerNorm-SP symmetric-memory comm matches NCCL bitwise.

Run: python test_layernorm_sp_push_comm.py (relaunches under torchrun, 2 GPUs).
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from sglang.srt.layers import layernorm_sp
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=60, stage="extra-b", runner_config="4-gpu-b200")

HIDDEN = 512
MAX_TOKENS = 1024


def _comm():
    if not dist.is_initialized():
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    group = SimpleNamespace(
        world_size=2,
        rank_in_group=dist.get_rank(),
        device_group=dist.group.WORLD,
    )
    comm = layernorm_sp._PushComm(
        group=group,
        max_tokens=MAX_TOKENS,
        hidden=HIDDEN,
        dtype=torch.bfloat16,
        device=torch.device("cuda"),
        gather_mxfp8=True,
    )
    return dist.get_rank(), group, comm


def _rand(rows, seed, *, cols=HIDDEN):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(rows, cols, generator=gen, device="cuda").bfloat16()


def _nccl_gather(x):
    out = x.new_empty((2 * x.shape[0], *x.shape[1:]))
    dist.all_gather_into_tensor(out, x)
    return out


def _nccl_reduce_scatter(x):
    out = x.new_empty((x.shape[0] // 2, *x.shape[1:]))
    dist.reduce_scatter_tensor(out, x)
    return out


@pytest.mark.parametrize("rows", [1, 128, 511, MAX_TOKENS // 2])
def test_all_gather_and_reduce_scatter_match_nccl(rows):
    rank, _, comm = _comm()
    # Back-to-back calls cycle both buffer generations twice.
    for step in range(4):
        shard = _rand(rows, seed=100 * step + rank)
        torch.testing.assert_close(
            comm.all_gather(shard), _nccl_gather(shard), rtol=0, atol=0
        )
        partial = _rand(2 * rows, seed=100 * step + 10 + rank)
        torch.testing.assert_close(
            comm.reduce_scatter(partial),
            _nccl_reduce_scatter(partial),
            rtol=0,
            atol=0,
        )
        sink = comm.partial_sink(2 * rows)
        sink.copy_(_rand(2 * rows, seed=100 * step + 20 + rank))
        expected = _nccl_reduce_scatter(sink.clone())
        torch.testing.assert_close(
            comm.pull_reduce_scatter(2 * rows), expected, rtol=0, atol=0
        )


@pytest.mark.parametrize("rows", [128, 256])
def test_all_gather_mxfp8_matches_nccl(rows):
    rank, _, comm = _comm()
    sf_bytes = rows * (HIDDEN // 32)
    for step in range(4):
        gen = torch.Generator(device="cuda").manual_seed(100 * step + rank)
        data = torch.randint(
            0, 256, (rows, HIDDEN), generator=gen, device="cuda", dtype=torch.uint8
        )
        scales = torch.randint(
            0, 256, (sf_bytes,), generator=gen, device="cuda", dtype=torch.uint8
        )
        q, s = comm.all_gather_mxfp8(data.view(torch.float8_e4m3fn), scales)
        torch.testing.assert_close(
            q.view(torch.uint8), _nccl_gather(data), rtol=0, atol=0
        )
        torch.testing.assert_close(s, _nccl_gather(scales), rtol=0, atol=0)


@pytest.mark.parametrize("num_tokens", [255, 256, 777])
def test_sp_gathered_compute_matches_all_reduce(num_tokens):
    """The SP stage result is the replicated path's all-reduce, sliced to this
    rank's rows, with and without the in-place partial sink."""
    rank, group, comm = _comm()
    comm.reset()
    full_input = _rand(num_tokens, seed=7)
    weight = _rand(HIDDEN, seed=11 + rank)
    padded = num_tokens + num_tokens % 2
    shard = torch.nn.functional.pad(full_input, (0, 0, 0, padded - num_tokens))[
        rank * padded // 2 : (rank + 1) * padded // 2
    ]

    def compute(full):
        sink = layernorm_sp.take_partial_sink(full)
        return torch.matmul(full, weight, out=sink)

    expected = full_input @ weight
    dist.all_reduce(expected)
    expected = torch.nn.functional.pad(expected, (0, 0, 0, padded - num_tokens))[
        rank * padded // 2 : (rank + 1) * padded // 2
    ]
    parallel = SimpleNamespace(tp_size=2, tp_group=group)
    resources = SimpleNamespace(layernorm_sp_push_comm=comm)
    with (
        patch.object(layernorm_sp, "get_parallel", return_value=parallel),
        patch.object(layernorm_sp, "get_resources", return_value=resources),
    ):
        layernorm_sp.set_sp_num_tokens(num_tokens)
        for _ in range(3):
            out = layernorm_sp.sp_gathered_compute(compute, shard)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=[2])
