"""The attention-TP2 symmetric-memory push comm matches NCCL bitwise, eager
and under CUDA graph replay.

Run: python test_attn_tp_push_comm_exchange.py (relaunches under torchrun, 2 GPUs).
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from sglang.srt.layers.attn_tp_push_comm import _AttnTpPushComm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=60, stage="extra-b", runner_config="4-gpu-b200")

HIDDEN = 1024
MAX_ROWS = 512


def _comm():
    if not dist.is_initialized():
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    group = SimpleNamespace(
        rank_in_group=dist.get_rank(), device_group=dist.group.WORLD
    )
    comm = _AttnTpPushComm(
        group=group,
        max_rows=MAX_ROWS,
        hidden=HIDDEN,
        device=torch.device("cuda", torch.cuda.current_device()),
    )
    return dist.get_rank(), comm


def _rand(rows, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(rows, HIDDEN, generator=gen, device="cuda").bfloat16()


def _nccl_gather(shard):
    out = shard.new_empty((2 * shard.shape[0], HIDDEN))
    dist.all_gather_into_tensor(out, shard)
    return out


def _nccl_reduce_scatter(full):
    out = full.new_empty((full.shape[0] // 2, HIDDEN))
    dist.reduce_scatter_tensor(out, full)
    return out


@pytest.mark.parametrize("rows", [1, 7, MAX_ROWS // 2])
def test_back_to_back_calls_match_nccl(rows):
    rank, comm = _comm()
    gathered = torch.empty(2 * rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    scattered = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    # Several layers' worth of calls with no host sync between them reuse each
    # slot immediately; every result is checked after the whole sequence.
    results = []
    for step in range(6):
        shard = _rand(rows, 100 * step + rank)
        full = _rand(2 * rows, 100 * step + 50 + rank)
        assert comm.takes(gathered, shard) and comm.takes(full, scattered)
        comm.all_gather_into_tensor(gathered, shard)
        comm.reduce_scatter_tensor(scattered, full)
        results.append((gathered.clone(), _nccl_gather(shard), scattered.clone(), full))
    for got_gather, want_gather, got_scatter, full in results:
        torch.testing.assert_close(got_gather, want_gather, rtol=0, atol=0)
        torch.testing.assert_close(
            got_scatter, _nccl_reduce_scatter(full), rtol=0, atol=0
        )


class _LateReaderBarrier:
    """Rank 1 stalls after the data barrier, so a peer that reuses the slot
    without waiting on the exit barrier overwrites rows rank 1 has not read."""

    def __init__(self, handle, rank):
        self._handle = handle
        self._rank = rank

    def barrier(self, channel):
        self._handle.barrier(channel=channel)
        if channel == 0 and self._rank == 1:
            torch.cuda._sleep(2_000_000)


@pytest.mark.parametrize("op", ["gather", "scatter"])
def test_same_op_back_to_back_with_a_late_reader_matches_nccl(op):
    rank, comm = _comm()
    comm.slots = {
        kind: (local, peer, _LateReaderBarrier(handle, rank))
        for kind, (local, peer, handle) in comm.slots.items()
    }
    rows, calls = 64, 6
    inputs, outputs = [], []
    for call in range(calls):
        if op == "gather":
            x = _rand(rows, 100 * call + rank)
            out = x.new_empty((2 * rows, HIDDEN))
            comm.all_gather_into_tensor(out, x)
        else:
            x = _rand(2 * rows, 100 * call + rank)
            out = x.new_empty((rows, HIDDEN))
            comm.reduce_scatter_tensor(out, x)
        inputs.append(x)
        outputs.append(out)
    reference = _nccl_gather if op == "gather" else _nccl_reduce_scatter
    wants = [reference(x) for x in inputs]
    for out, want in zip(outputs, wants):
        torch.testing.assert_close(out, want, rtol=0, atol=0)


def test_cuda_graph_replays_match_nccl():
    rank, comm = _comm()
    rows, layers = 16, 4
    shard = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    full = torch.empty(2 * rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    gathered = [torch.empty_like(full) for _ in range(layers)]
    scattered = [torch.empty_like(shard) for _ in range(layers)]

    def step():
        for layer in range(layers):
            comm.all_gather_into_tensor(gathered[layer], shard + layer)
            comm.reduce_scatter_tensor(scattered[layer], full * (layer + 1))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for replay in range(3):
        shard.copy_(_rand(rows, 1000 * replay + rank))
        full.copy_(_rand(2 * rows, 1000 * replay + 500 + rank))
        graph.replay()
        graph.replay()
        for layer in range(layers):
            torch.testing.assert_close(
                gathered[layer], _nccl_gather(shard + layer), rtol=0, atol=0
            )
            torch.testing.assert_close(
                scattered[layer],
                _nccl_reduce_scatter(full * (layer + 1)),
                rtol=0,
                atol=0,
            )


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=[2])
