"""The attention-TP2 symmetric-memory push comm matches NCCL bitwise, eager
and under CUDA graph replay.

Run: python test_attn_tp_push_comm_exchange.py (relaunches under torchrun, 2 GPUs).
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from sglang.srt.layers import attn_tp_push_comm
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
    if comm._fused_available:
        comm._late_reader_cycles = 2_000_000 if rank == 1 else 0
    else:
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


@pytest.mark.parametrize("layers", [1, 3, 4])
def test_cuda_graph_replays_match_nccl(layers):
    rank, comm = _comm()
    rows = 16
    if comm._fused_available:
        comm._late_reader_cycles = 500_000 if rank == 1 else 0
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


def test_varying_rows_strided_and_one_sided_unaligned_match_nccl():
    rank, comm = _comm()
    assert comm._fused_available
    # Varying row counts across consecutive calls verify fixed-grid generation lockstep.
    for step, rows in enumerate([1, 256, 3, 128, 7, 64, 2]):
        shard = _rand(rows, 200 * step + rank)
        full = _rand(2 * rows, 200 * step + 100 + rank)
        got_ag = torch.empty_like(full)
        got_rs = torch.empty_like(shard)
        comm.all_gather_into_tensor(got_ag, shard)
        comm.reduce_scatter_tensor(got_rs, full)
        torch.testing.assert_close(got_ag, _nccl_gather(shard), rtol=0, atol=0)
        torch.testing.assert_close(got_rs, _nccl_reduce_scatter(full), rtol=0, atol=0)

    # Non-contiguous row-strided views (stride(0) > hidden, multiple of 8).
    rows = 16
    full_backing = torch.empty(
        2 * rows, HIDDEN + 16, dtype=torch.bfloat16, device="cuda"
    )
    shard_backing = torch.empty(rows, HIDDEN + 16, dtype=torch.bfloat16, device="cuda")
    shard_view = shard_backing[:, :HIDDEN]
    full_view = full_backing[:, :HIDDEN]
    shard_view.copy_(_rand(rows, 900 + rank))
    comm.all_gather_into_tensor(full_view, shard_view)
    torch.testing.assert_close(
        full_view, _nccl_gather(shard_view.contiguous()), rtol=0, atol=0
    )

    full_view.copy_(_rand(2 * rows, 950 + rank))
    comm.reduce_scatter_tensor(shard_view, full_view)
    torch.testing.assert_close(
        shard_view, _nccl_reduce_scatter(full_view.contiguous()), rtol=0, atol=0
    )

    # One-sided unaligned pointers: rank 0 is 16B-aligned (vectorized path)
    # while rank 1 is 2B-shifted (scalar path) with identical contiguous shape
    # and stride; both must share the same fused protocol without deadlock.
    ag_backing = torch.empty(rows * HIDDEN + 8, dtype=torch.bfloat16, device="cuda")
    rs_backing = torch.empty(2 * rows * HIDDEN + 8, dtype=torch.bfloat16, device="cuda")
    out_ag_backing = torch.empty(
        2 * rows * HIDDEN + 8, dtype=torch.bfloat16, device="cuda"
    )
    out_rs_backing = torch.empty(rows * HIDDEN + 8, dtype=torch.bfloat16, device="cuda")
    off = 1 if rank == 1 else 0
    shard_mixed = ag_backing[off : off + rows * HIDDEN].view(rows, HIDDEN)
    full_mixed = rs_backing[off : off + 2 * rows * HIDDEN].view(2 * rows, HIDDEN)
    got_ag_mixed = out_ag_backing[off : off + 2 * rows * HIDDEN].view(2 * rows, HIDDEN)
    got_rs_mixed = out_rs_backing[off : off + rows * HIDDEN].view(rows, HIDDEN)
    assert shard_mixed.is_contiguous() and full_mixed.is_contiguous()
    assert (shard_mixed.data_ptr() % 16 == 0) == (rank == 0)
    shard_mixed.copy_(_rand(rows, 990 + rank))
    full_mixed.copy_(_rand(2 * rows, 992 + rank))
    comm.all_gather_into_tensor(got_ag_mixed, shard_mixed)
    comm.reduce_scatter_tensor(got_rs_mixed, full_mixed)
    torch.testing.assert_close(
        got_ag_mixed, _nccl_gather(shard_mixed.clone()), rtol=0, atol=0
    )
    torch.testing.assert_close(
        got_rs_mixed, _nccl_reduce_scatter(full_mixed.clone()), rtol=0, atol=0
    )


def test_inplace_aliases_match_nccl():
    """Cover dp_attention's real in-place RS (`tensor_split(2)[rank]`) and AG aliases."""
    rank, comm = _comm()
    assert comm._fused_available
    for rows in (1, 16, 128, MAX_ROWS // 2):
        full = _rand(2 * rows, 1100 + rows + rank)
        want_rs = _nccl_reduce_scatter(full.clone())
        scattered = full.tensor_split(2)[rank]
        comm.reduce_scatter_tensor(scattered, full)
        torch.testing.assert_close(scattered, want_rs, rtol=0, atol=0)

        full_ag = _rand(2 * rows, 1200 + rows + rank)
        shard_alias = full_ag.tensor_split(2)[rank]
        want_ag = _nccl_gather(shard_alias.clone())
        comm.all_gather_into_tensor(full_ag, shard_alias)
        torch.testing.assert_close(full_ag, want_ag, rtol=0, atol=0)


def test_uint32_generation_wraparound_and_non_vec_hidden_match_nccl():
    """Verify 32-bit counter wraparound across UINT32_MAX and non-multiple-of-8 hidden."""
    rank, comm = _comm()
    assert comm._fused_available
    # Prime generation and flags to 0xFFFFFFFC (int32 -4), 4 calls before wraparound.
    wrap_start = -4
    for kind in ("gather", "scatter"):
        _, _, local_flags, _, local_gen, flag_handle = comm._fused_slots[kind]
        local_flags.fill_(wrap_start)
        local_gen.fill_(wrap_start)
        flag_handle.barrier(channel=0)
    torch.cuda.synchronize()
    comm._late_reader_cycles = 500_000 if rank == 1 else 0
    rows = 32
    for step in range(8):
        shard = _rand(rows, 1500 + 10 * step + rank)
        full = _rand(2 * rows, 1600 + 10 * step + rank)
        got_ag = torch.empty_like(full)
        got_rs = torch.empty_like(shard)
        comm.all_gather_into_tensor(got_ag, shard)
        comm.reduce_scatter_tensor(got_rs, full)
        torch.testing.assert_close(got_ag, _nccl_gather(shard), rtol=0, atol=0)
        torch.testing.assert_close(got_rs, _nccl_reduce_scatter(full), rtol=0, atol=0)

    # Non-multiple-of-8 hidden width uses scalar fused path cleanly.
    odd_hidden = 10
    group = SimpleNamespace(
        rank_in_group=dist.get_rank(), device_group=dist.group.WORLD
    )
    odd_comm = _AttnTpPushComm(
        group=group,
        max_rows=64,
        hidden=odd_hidden,
        device=torch.device("cuda", torch.cuda.current_device()),
    )
    assert odd_comm._fused_available
    gen = torch.Generator(device="cuda").manual_seed(1700 + rank)
    shard = torch.randn(16, odd_hidden, generator=gen, device="cuda").bfloat16()
    full = torch.randn(32, odd_hidden, generator=gen, device="cuda").bfloat16()
    got_ag = torch.empty_like(full)
    got_rs = torch.empty_like(shard)
    odd_comm.all_gather_into_tensor(got_ag, shard)
    odd_comm.reduce_scatter_tensor(got_rs, full)
    ref_ag = torch.empty_like(full)
    dist.all_gather_into_tensor(ref_ag, shard)
    ref_rs = torch.empty_like(shard)
    dist.reduce_scatter_tensor(ref_rs, full)
    torch.testing.assert_close(got_ag, ref_ag, rtol=0, atol=0)
    torch.testing.assert_close(got_rs, ref_rs, rtol=0, atol=0)


def test_one_sided_jit_failure_falls_back_uniformly():
    """If JIT warmup fails on only one rank, both ranks must fall back together."""
    if not dist.is_initialized():
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    rank = dist.get_rank()
    group = SimpleNamespace(rank_in_group=rank, device_group=dist.group.WORLD)
    device = torch.device("cuda", torch.cuda.current_device())

    if rank == 1:
        ctx = patch.object(
            attn_tp_push_comm,
            "warmup_attn_tp_push_kernel",
            side_effect=RuntimeError("simulated rank-1 JIT failure"),
        )
    else:
        ctx = patch.object(
            attn_tp_push_comm,
            "warmup_attn_tp_push_kernel",
            wraps=attn_tp_push_comm.warmup_attn_tp_push_kernel,
        )
    with ctx:
        fallback_comm = _AttnTpPushComm(
            group=group, max_rows=64, hidden=HIDDEN, device=device
        )
    assert not fallback_comm._fused_available
    rows = 16
    shard = _rand(rows, 1800 + rank)
    full = _rand(2 * rows, 1900 + rank)
    got_ag = torch.empty_like(full)
    got_rs = torch.empty_like(shard)
    fallback_comm.all_gather_into_tensor(got_ag, shard)
    fallback_comm.reduce_scatter_tensor(got_rs, full)
    torch.testing.assert_close(got_ag, _nccl_gather(shard), rtol=0, atol=0)
    torch.testing.assert_close(got_rs, _nccl_reduce_scatter(full), rtol=0, atol=0)


def test_large_shape_unrolled_path_matches_nccl():
    """Exercise the 4x-unrolled 16B main loop and tail loop on realistic hidden width."""
    if not dist.is_initialized():
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    rank = dist.get_rank()
    group = SimpleNamespace(rank_in_group=rank, device_group=dist.group.WORLD)
    device = torch.device("cuda", torch.cuda.current_device())
    # shard_rows=257, hidden=6144 -> 1,579,008 bf16 elems (197,376 uint4 vecs):
    # per_cta_vecs is 3104 (64 CTAs) or 2080 (96 CTAs), hitting both the
    # 4x-unrolled kStep=2048 main loop and the tail loop on Hopper & Blackwell.
    hidden = 6144
    shard_rows = 257
    large_comm = _AttnTpPushComm(
        group=group, max_rows=520, hidden=hidden, device=device
    )
    assert large_comm._fused_available
    for step in range(3):
        gen = torch.Generator(device="cuda").manual_seed(2100 + 10 * step + rank)
        shard = torch.randn(shard_rows, hidden, generator=gen, device="cuda").bfloat16()
        full = torch.randn(
            2 * shard_rows, hidden, generator=gen, device="cuda"
        ).bfloat16()
        got_ag = torch.empty_like(full)
        got_rs = torch.empty_like(shard)
        large_comm.all_gather_into_tensor(got_ag, shard)
        large_comm.reduce_scatter_tensor(got_rs, full)
        ref_ag = torch.empty_like(full)
        dist.all_gather_into_tensor(ref_ag, shard)
        ref_rs = torch.empty_like(shard)
        dist.reduce_scatter_tensor(ref_rs, full)
        torch.testing.assert_close(got_ag, ref_ag, rtol=0, atol=0)
        torch.testing.assert_close(got_rs, ref_rs, rtol=0, atol=0)

    # In-place reduce-scatter alias on the unrolled path.
    gen = torch.Generator(device="cuda").manual_seed(2200 + rank)
    full_inplace = torch.randn(
        2 * shard_rows, hidden, generator=gen, device="cuda"
    ).bfloat16()
    ref_rs = torch.empty(shard_rows, hidden, dtype=torch.bfloat16, device="cuda")
    dist.reduce_scatter_tensor(ref_rs, full_inplace)
    out_alias = full_inplace.tensor_split(2)[rank]
    large_comm.reduce_scatter_tensor(out_alias, full_inplace)
    torch.testing.assert_close(out_alias, ref_rs, rtol=0, atol=0)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=[2])
