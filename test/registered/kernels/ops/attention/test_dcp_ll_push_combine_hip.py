"""Multi-GPU test of the one-launch DCP reduce on gfx950 (dcp_ll_push_combine_hip):
every rank holds [B, H, 128] partials of all heads with their LSE and gets back
the LSE combine of its own H / N heads, bit for bit what the pack + RCCL
all-to-all + Triton combine of dcp_a2a_lse_reduce returns.

Usage::

    python test/registered/kernels/ops/attention/test_dcp_ll_push_combine_hip.py   # relaunches under torchrun (2, 4, 6, 8 GPUs)
"""

from __future__ import annotations

import atexit
import logging
import os
import time

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once
from sglang.srt.runtime_context import SpawnRanks, get_parallel
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.parallel_groups import publish

# backend-specific: a gfx950 wave64 HIP kernel over aiter's IPC buffers.
register_amd_ci(est_time=120, suite="base-c-test-large-8-gpu-amd-mi35x")

pytestmark = pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 only")

H = 96  # Kimi-K3.1 MLA heads, all held by every DCP rank
MAX_BATCH = 144
ROWS = [6, 36, 78, 144]


@cache_once
def _setup():
    """(DCP group whose all-to-all is RCCL, as in serving; the LL communicator)."""
    from sglang.kernels.ops.attention import dcp_ll_push_combine_hip as ll

    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="gloo")
    publish(
        ServerArgs(model_path="dummy", tp_size=world),
        role="test",
        ranks=SpawnRanks(world_rank=rank),
    )
    coord = ps.init_world_group(
        ranks=list(range(world)), local_rank=rank, backend="nccl"
    )
    ps._WORLD = coord
    get_parallel().override_permanently(world_group=coord)
    group = ps.init_model_parallel_group(
        [list(range(world))],
        rank,
        "nccl",
        use_pynccl=True,
        use_custom_allreduce=False,
        use_quick_allreduce=False,
        use_mscclpp=False,
        use_torch_symm_mem_allreduce=False,
        group_name="dcp",
    )
    # serving enables it for graph capture; the all-to-all is its only user here
    group.pynccl_comm.disabled = False
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    comm = ll.create_dcp_ll_comm(
        group.cpu_group,
        torch.device(f"cuda:{rank}"),
        MAX_BATCH * (H // world),
        deadline_s=30.0,
        stop=False,
    )
    assert comm is not None
    atexit.register(comm.comm.close)  # LIFO: runs before destroy_process_group
    return group, comm


def _inputs(batch: int, rank: int, seed: int, hard: bool = True):
    g = torch.Generator(device="cuda").manual_seed(seed * 1009 + batch * 131 + rank)
    v = torch.randn(batch, H, 128, device="cuda", generator=g) * (rank + 1)
    v = v.to(torch.bfloat16)
    lse = torch.randn(batch, H, device="cuda", generator=g) * 4
    if hard:
        lse[::5, rank] = float("inf")  # no local key
        lse[1::4] *= 30  # weights down to denormals and zero
        lse[0, 8:16] = float("nan")
        lse[batch // 2, 16:24] = float("-inf")  # on every rank: weight sum 0
        lse[batch - 1, :8] = 0.0
        v[batch - 1, :, :16] = 0
        # inf x 0 and NaN partials: the NaN's bits must match too
        v[batch // 3, :, 32:40] = float("inf") if rank == 0 else 1.0
        v[batch // 3, :, 40:44] = float("nan") if rank == 1 else 2.0
    return v, lse


def _a2a_reduce(group, v, lse, base_e):
    from sglang.srt.layers.dcp import comm as dcp_comm

    assert dcp_comm._LL_PUSH_COMBINE_COMM is None  # the reference is the a2a path
    return dcp_comm.dcp_a2a_lse_reduce(v, lse, group, is_lse_base_on_e=base_e)


def _assert_bitwise(out, ref, what=""):
    assert out.shape == ref.shape and out.dtype == ref.dtype
    diff = (out.view(torch.int16) != ref.view(torch.int16)).sum().item()
    assert diff == 0, f"{what}: {diff} of {out.numel()} bf16 differ"


@pytest.mark.parametrize("base_e", [True, False])
@pytest.mark.parametrize("batch", ROWS)
def test_bitwise_matches_a2a_reduce(batch, base_e):
    from sglang.kernels.ops.attention import dcp_ll_push_combine_hip as ll

    group, comm = _setup()
    rank = group.rank_in_group
    for call in range(3):  # a row's two epoch halves, and the first one again
        v, lse = _inputs(batch, rank, call)
        assert ll.covers(comm, v, lse)
        out = ll.dcp_ll_push_combine(comm, v, lse, is_lse_base_on_e=base_e)
        _assert_bitwise(out, _a2a_reduce(group, v, lse, base_e), f"call {call}")
    assert comm.status.item() == 0


def test_row_counts_interleave():
    """A row's flag moves only when the row is live, so after small batches the
    rows past them are epochs behind the rows before."""
    from sglang.kernels.ops.attention import dcp_ll_push_combine_hip as ll

    group, comm = _setup()
    rank = group.rank_in_group
    for call, batch in enumerate([144, 6, 6, 6, 78, 7, 144, 1, 36]):
        v, lse = _inputs(batch, rank, 100 + call)
        out = ll.dcp_ll_push_combine(comm, v, lse)
        _assert_bitwise(out, _a2a_reduce(group, v, lse, True), f"batch {batch}")


@pytest.mark.parametrize("first", ["low", "high"])
def test_staggered_start(first):
    """Ranks launch tens of milliseconds apart, in either order: the early ones
    wait, and nothing ends the launch but the partials."""
    from sglang.kernels.ops.attention import dcp_ll_push_combine_hip as ll

    group, comm = _setup()
    rank, world = group.rank_in_group, group.world_size
    order = rank if first == "low" else world - 1 - rank
    for call in range(3):
        v, lse = _inputs(78, rank, 200 + call)
        torch.cuda.synchronize()
        dist.barrier()
        time.sleep(0.03 * order)
        out = ll.dcp_ll_push_combine(comm, v, lse)
        torch.cuda.synchronize()
        _assert_bitwise(out, _a2a_reduce(group, v, lse, True), f"call {call}")
    assert comm.status.item() == 0


def test_cuda_graph_replay():
    """Three reduces a graph (a replay starts on either epoch half), replayed
    with new partials and the ranks starting apart."""
    from sglang.kernels.ops.attention import dcp_ll_push_combine_hip as ll

    group, comm = _setup()
    rank = group.rank_in_group
    v, lse = _inputs(78, rank, 300)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        ll.dcp_ll_push_combine(comm, v, lse)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = [ll.dcp_ll_push_combine(comm, v, lse) for _ in range(3)]
    for replay in range(5):
        new_v, new_lse = _inputs(78, rank, 301 + replay)
        v.copy_(new_v)
        lse.copy_(new_lse)
        torch.cuda.synchronize()
        dist.barrier()
        time.sleep(0.01 * ((rank + replay) % 3))
        graph.replay()
        torch.cuda.synchronize()
        ref = _a2a_reduce(group, v, lse, True)
        for out in outs:
            _assert_bitwise(out, ref, f"replay {replay}")
    assert comm.status.item() == 0


def test_covers_only_what_the_kernel_takes():
    from sglang.kernels.ops.attention import dcp_ll_push_combine_hip as ll

    group, comm = _setup()
    v, lse = _inputs(8, group.rank_in_group, 400, hard=False)
    assert ll.covers(comm, v, lse)
    assert not ll.covers(None, v, lse)
    assert not ll.covers(comm, v.float(), lse)
    assert not ll.covers(comm, v, lse.double())
    assert not ll.covers(comm, v.repeat(1, 1, 4), lse)  # unprojected 512-wide
    assert not ll.covers(comm, v[:, : H - 1], lse[:, : H - 1])
    assert not ll.covers(comm, v.transpose(1, 2), lse)
    assert ll.covers(
        comm, v.transpose(0, 1).contiguous().transpose(0, 1), lse.t().contiguous().t()
    )
    assert not ll.covers(comm, v[:0], lse[:0])
    big = v.new_empty((MAX_BATCH + 1, H, 128))
    assert not ll.covers(comm, big, lse.new_empty((MAX_BATCH + 1, H)))


def test_a2a_reduce_takes_the_launch_when_covered(monkeypatch):
    """dcp_a2a_lse_reduce with the scratch set up: the one launch for 128-wide
    partials (no all-to-all: its epochs move), the a2a path for 512-wide ones."""
    from sglang.srt.layers.dcp import comm as dcp_comm

    group, comm = _setup()
    rank = group.rank_in_group
    v, lse = _inputs(36, rank, 450)
    wide = v.repeat(1, 1, 4)
    ref = _a2a_reduce(group, v, lse, True)
    ref_wide = _a2a_reduce(group, wide, lse, True)
    monkeypatch.setattr(dcp_comm, "_LL_PUSH_COMBINE_COMM", comm)
    epochs = comm.epochs.clone()
    out = dcp_comm.dcp_a2a_lse_reduce(v, lse, group, is_lse_base_on_e=True)
    _assert_bitwise(out, ref, "covered")
    rows = 36 * (H // group.world_size)
    assert torch.equal(comm.epochs[:rows], epochs[:rows] + 1)
    out = dcp_comm.dcp_a2a_lse_reduce(wide, lse, group, is_lse_base_on_e=True)
    _assert_bitwise(out, ref_wide, "fallback")
    assert torch.equal(comm.epochs[:rows], epochs[:rows] + 1)


@pytest.mark.parametrize("strided_gate", [False, True])
@pytest.mark.parametrize("batch", [6, 90])
def test_strided_and_gated_bitwise_matches_ref(batch, strided_gate):
    """Strided v/lse (as torch.bmm .transpose(0, 1) produces) and fused K3 MLA
    output gate (contiguous and row-strided slice) match reference bit-for-bit."""
    from sglang.kernels.ops.attention import dcp_ll_push_combine_hip as ll
    from sglang.kernels.ops.elementwise.mla_output_gate import kimi_k3_mla_output_gate

    group, comm = _setup()
    rank = group.rank_in_group
    v, lse = _inputs(batch, rank, 470 + batch + int(strided_gate))
    v_strided = v.transpose(0, 1).contiguous().transpose(0, 1)
    lse_strided = lse.t().contiguous().t()
    assert not v_strided.is_contiguous() and not lse_strided.is_contiguous()

    hpr = H // group.world_size
    g = torch.Generator(device="cuda").manual_seed(777 + batch + rank)
    gate_base = torch.randn(
        batch, hpr * 128, device="cuda", generator=g, dtype=torch.bfloat16
    )
    if strided_gate:
        # a column slice of a wider fused projection output, as K3 hands it over
        offset = 2112
        buf = torch.empty(
            batch, offset + hpr * 128 + 160, device="cuda", dtype=torch.bfloat16
        )
        buf[:, offset : offset + hpr * 128].copy_(gate_base)
        gate = buf[:, offset : offset + hpr * 128]
        assert not gate.is_contiguous()
    else:
        gate = gate_base

    assert ll.covers(comm, v_strided, lse_strided, gate=gate)
    out = ll.dcp_ll_push_combine(comm, v_strided, lse_strided, gate=gate)
    ref_comb = _a2a_reduce(group, v, lse, True)
    ref = kimi_k3_mla_output_gate(ref_comb.flatten(1, 2), gate_base).view_as(ref_comb)
    _assert_bitwise(out, ref, f"batch={batch} strided_gate={strided_gate}")
    assert comm.status.item() == 0


def test_stalled_peer_fails_the_wait():
    """Rank 0 launches alone: its wait passes the deadline, sets its status and
    flags every rank; rank 1's next wait for a missing peer then stops on the
    flag at once. Runs last: the communicator is not usable afterwards."""
    from sglang.kernels.ops.attention import dcp_ll_push_combine_hip as ll

    group, _ = _setup()
    rank = group.rank_in_group
    deadline_s = 2.0
    comm = ll.create_dcp_ll_comm(
        group.cpu_group,
        torch.device(f"cuda:{rank}"),
        8 * (H // group.world_size),
        deadline_s=deadline_s,
        stop=False,
    )
    atexit.register(comm.comm.close)
    v, lse = _inputs(8, rank, 500, hard=False)
    dist.barrier()
    if rank == 0:
        start = time.perf_counter()
        ll.dcp_ll_push_combine(comm, v, lse)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        assert comm.status.item() == ll.ERR_DEADLINE
        assert deadline_s <= elapsed < deadline_s + 10
    dist.barrier()
    if rank == 1:
        start = time.perf_counter()
        # the second launch's flags are ones no rank has sent
        ll.dcp_ll_push_combine(comm, v, lse)
        ll.dcp_ll_push_combine(comm, v, lse)
        torch.cuda.synchronize()
        assert comm.status.item() == ll.ERR_PEER
        assert time.perf_counter() - start < deadline_s / 2
    dist.barrier()


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=[2, 4, 6, 8])
