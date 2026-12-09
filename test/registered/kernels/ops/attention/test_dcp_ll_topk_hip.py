"""Multi-GPU test of the opt-in one-launch DCP top-k on gfx950 (dcp_ll_topk_hip):
every rank gets the same top-2048 as the default all-gather path, whichever of
the short, certified, chunked and fallback paths a row takes.

Usage::

    python test/registered/kernels/ops/attention/test_dcp_ll_topk_hip.py   # relaunches under torchrun (2, 4, 8 GPUs)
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
from sglang.srt.layers.dcp.layout import get_dcp_lens
from sglang.srt.runtime_context import SpawnRanks, get_parallel
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.parallel_groups import publish

# backend-specific: a gfx950 wave64 HIP kernel over aiter's IPC buffers.
register_amd_ci(est_time=90, stage="base-c", runner_config="large-8-gpu-amd-mi35x")

pytestmark = pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 only")

TOPK = 2048
PAGE = 64
MAX_ROWS = 32
# read past a row's local length, this would beat every real score
_GARBAGE = 1e30


@cache_once
def _setup():
    """(DCP group whose all-gather is RCCL, as in serving; the LL communicator)."""
    from sglang.kernels.ops.attention.dsa import dcp_ll_topk_hip as ll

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
    group.pynccl_comm.disabled = False
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    comm = ll.create_dcp_ll_topk_comm(
        group.cpu_group,
        torch.device(f"cuda:{rank}"),
        MAX_ROWS,
        deadline_s=30.0,
        stop=False,
    )
    assert comm is not None
    atexit.register(comm.comm.close)  # LIFO: runs before destroy_process_group
    return group, comm


class _Batch:
    """Global rows of scores (the same on every rank) as this rank's logits."""

    def __init__(self, scores: list[torch.Tensor], group, width: int = 0):
        world, rank = group.world_size, group.rank_in_group
        self.world, self.rank, self.span = world, rank, PAGE * world
        self.rows = len(scores)
        self.global_lens = torch.tensor(
            [s.numel() for s in scores], dtype=torch.int32
        ).cuda()
        self.local_lens = get_dcp_lens(self.global_lens, world, rank).to(torch.int32)
        width = max(width, int(self.local_lens.max()) + 64)
        logits = torch.full((self.rows, width), _GARBAGE)
        for i, s in enumerate(scores):
            # local position j is global position j * world + rank
            shard = s[rank::world]
            logits[i, : shard.numel()] = shard
        self.logits = logits.cuda()
        pages = -(-max(s.numel() for s in scores) // self.span) + 1
        gen = torch.Generator().manual_seed(self.rows * 31 + pages)
        perm = torch.randperm(self.rows * pages * 2, generator=gen)
        self.page_table = perm[: self.rows * pages].view(self.rows, pages)
        self.page_table = self.page_table.to(torch.int32).cuda()

    def ll(self, comm) -> tuple[torch.Tensor, torch.Tensor]:
        from sglang.kernels.ops.attention.dsa.dcp_ll_topk_hip import (
            dcp_ll_topk_localized_hip,
        )

        out_len = torch.full((self.rows,), -7, dtype=torch.int32, device="cuda")
        out = dcp_ll_topk_localized_hip(
            comm,
            self.logits,
            self.local_lens,
            self.global_lens,
            self.page_table,
            out_len,
            span=self.span,
        )
        return out, out_len

    def all_gather_path(self, group) -> tuple[torch.Tensor, torch.Tensor]:
        """DcpTopKHip's default path."""
        from sglang.kernels.ops.attention.dsa.dcp_topk_hip import (
            dcp_global_slots_localized_hip,
            dcp_local_candidates_hip,
        )

        scores, positions = dcp_local_candidates_hip(
            self.logits, self.local_lens, self.world, self.rank
        )
        slots = torch.empty((self.rows, TOPK), dtype=torch.int32, device="cuda")
        out_len = torch.empty((self.rows,), dtype=torch.int32, device="cuda")
        out = dcp_global_slots_localized_hip(
            group.all_gather(scores, dim=0),
            positions,
            self.global_lens,
            self.page_table,
            slots,
            out_len,
            self.span,
            self.world,
            self.rank,
        )
        return out, out_len

    def selected_scores(self, out: torch.Tensor, out_len: torch.Tensor):
        """Per row, the sorted scores of this rank's selected slots."""
        # a local slot s // world maps back through the page table to a position
        inv = torch.empty(
            int(self.page_table.max()) + 1, dtype=torch.int64, device="cuda"
        )
        result = []
        for i in range(self.rows):
            n = int(out_len[i])
            assert bool((out[i, n:] == -1).all()), f"row {i}: -1 after the count"
            inv.fill_(-1)
            inv[self.page_table[i].long()] = torch.arange(
                self.page_table.shape[1], device="cuda"
            )
            slot = out[i, :n].long() * self.world + self.rank
            pos = inv[slot // self.span] * self.span + slot % self.span
            assert bool((pos >= 0).all()) and bool(
                (pos % self.world == self.rank).all()
            )
            local = pos // self.world
            assert bool((local < self.local_lens[i]).all()), f"row {i}"
            assert local.unique().numel() == n, f"row {i}: a slot twice"
            result.append(self.logits[i, local].sort().values.cpu())
        return result


def _distinct(n: int, gen: torch.Generator) -> torch.Tensor:
    return (torch.randperm(n, generator=gen).float() - n / 2) * 2**-8


def _skewed(n: int, world: int, gen: torch.Generator) -> torch.Tensor:
    """Rank 0's share beats every other key: the certificate fails, so the row
    takes the exact histogram fallback."""
    # integers stay exact in fp32, so the scores stay distinct
    s = torch.randperm(n, generator=gen).float()
    s[0::world] += n
    return s


def _assert_same_topk(batch: _Batch, got, want, exact_slots: bool):
    out, out_len = got
    ref, ref_len = want
    if exact_slots:
        # distinct scores: a unique top-k set, so each rank's slots agree as a set
        assert torch.equal(out_len, ref_len)
        for i in range(batch.rows):
            n = int(ref_len[i])
            assert torch.equal(out[i, :n].sort().values, ref[i, :n].sort().values), (
                f"row {i}"
            )
            assert bool((out[i, n:] == -1).all()), f"row {i}"
        return
    # ties: which tied position wins may differ, the selected scores may not
    mine = batch.selected_scores(out, out_len)
    theirs = batch.selected_scores(ref, ref_len)
    every_mine = [None] * batch.world
    every_theirs = [None] * batch.world
    dist.all_gather_object(every_mine, mine)
    dist.all_gather_object(every_theirs, theirs)
    for i in range(batch.rows):
        a = torch.cat([m[i] for m in every_mine]).sort().values
        b = torch.cat([t[i] for t in every_theirs]).sort().values
        assert torch.equal(a, b), f"row {i}: the selected scores differ"
        assert a.numel() == min(int(batch.global_lens[i]), TOPK), f"row {i}"


def _lengths(world: int) -> list[int]:
    # one batch covers the short path (global <= 2048), a local share within
    # the exchanged keys, the certified path, and a register-tail local row
    return [
        1,
        1000,
        TOPK,
        TOPK + 1,
        world * 448,
        world * 448 + 1,
        world * 5000,
        world * 17500,
    ]


@pytest.mark.parametrize("chunked", [False, True], ids=["one-launch", "chunked"])
def test_matches_the_all_gather_path(chunked):
    """Distinct and skewed scores: the same slots on every rank, the same counts."""
    group, comm = _setup()
    world = group.world_size
    gen = torch.Generator().manual_seed(world)
    lengths = _lengths(world)
    if chunked:
        # a local width of 3+ register blocks takes per-chunk candidates first
        lengths = lengths[:3] + [world * 40000, world * 70000]
    scores = [_distinct(n, gen) for n in lengths]
    scores += [_skewed(n, world, gen) for n in lengths if n > world * TOPK]
    batch = _Batch(scores, group)
    _assert_same_topk(batch, batch.ll(comm), batch.all_gather_path(group), True)
    assert comm.status.item() == 0


def test_ties_select_the_same_scores():
    """Tied scores: the same multiset of selected scores across the ranks."""
    group, comm = _setup()
    world = group.world_size
    gen = torch.Generator().manual_seed(100 + world)
    scores = [
        torch.zeros(world * 3000),
        torch.randint(0, 40, (world * 5000,), generator=gen).float(),
        torch.randint(0, 3, (world * 900,), generator=gen).float(),
    ]
    batch = _Batch(scores, group)
    _assert_same_topk(batch, batch.ll(comm), batch.all_gather_path(group), False)
    assert comm.status.item() == 0


def test_row_counts_interleave():
    """A row's epoch moves only when the row is live, so after small batches the
    rows past them are epochs behind the rows before."""
    group, comm = _setup()
    world = group.world_size
    for call, rows in enumerate([MAX_ROWS, 3, 3, 1, 17, MAX_ROWS, 2]):
        gen = torch.Generator().manual_seed(200 + call)
        lengths = [world * (300 + 997 * ((call + i) % 13)) for i in range(rows)]
        batch = _Batch([_distinct(n, gen) for n in lengths], group)
        want = batch.all_gather_path(group)
        _assert_same_topk(batch, batch.ll(comm), want, True)
    assert comm.status.item() == 0


def test_cuda_graph_replay():
    """Two launches in a graph, replayed with new scores."""
    group, comm = _setup()
    world = group.world_size
    gen = torch.Generator().manual_seed(300)
    lengths = [world * 5000, world * 900, 1500, world * 12000]
    batch = _Batch([_distinct(n, gen) for n in lengths], group)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        batch.ll(comm)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = [batch.ll(comm) for _ in range(2)]
    for replay in range(4):
        fresh = _Batch([_distinct(n, gen) for n in lengths], group)
        batch.logits.copy_(fresh.logits)
        torch.cuda.synchronize()
        dist.barrier()
        graph.replay()
        torch.cuda.synchronize()
        want = batch.all_gather_path(group)
        for out in outs:
            _assert_same_topk(batch, out, want, True)
    assert comm.status.item() == 0


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=[2, 4, 8])
