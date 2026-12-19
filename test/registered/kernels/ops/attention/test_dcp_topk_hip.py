"""HIP DCP top-2048: the ranks' disjoint outputs are exactly the global top-2048 slots."""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.dsa.dcp_topk_hip import (
    TOPK,
    dcp_global_slots_hip,
    dcp_global_slots_localized_hip,
    dcp_local_candidates_hip,
)
from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import _localize_compact_kernel
from sglang.srt.layers.dcp.layout import get_dcp_lens
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=24, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

PAGE = 64
# logits past a row's local length and gathered entries past a rank's share are left
# undefined in production; this score beats every real one if a kernel reads it
_GARBAGE = 1e30
# scores per chunk; a block keeps three chunks' worth of a row resident (registers, then
# LDS) and re-reads what lies past that
_CHUNK_SCORES = 16 * 1024
# a batch whose logits (local rows + 64 below) fit two chunks runs one block per row; a
# wider batch runs chunks + merge
_SINGLE_BLOCK_MAX_LOCAL = 2 * _CHUNK_SCORES - 64


def _row_lengths(world: int) -> list[int]:
    # Each CTA follows its row's length, so one batch covers all local paths.
    return [
        0,
        1,
        1000,
        TOPK,  # global: every candidate wins
        TOPK + 1,
        world * TOPK,  # local copy/select boundary
        world * TOPK + 1,
        world * _CHUNK_SCORES,
        world * 17500,
        world * 30000,  # past the registers: the LDS column
        world * 40000,  # several chunks on the chunked path
        world * 9 * _CHUNK_SCORES,  # past 8 chunks: the last takes the rest
        world * 11 * _CHUNK_SCORES,  # a last chunk longer than a block keeps: re-read
    ]


def _scores(n: int, gen: torch.Generator) -> torch.Tensor:
    """Distinct fp32 scores of both signs and many exponents: a unique top-k set."""
    return (torch.randperm(n, generator=gen).float() - n / 2) * 2**-8


def _page_table(rows: int, pages: int, gen: torch.Generator) -> torch.Tensor:
    # distinct shuffled pages, as a column slice of a wider block table
    ids = torch.randperm(rows * (pages + 3) * 4, generator=gen)[: rows * (pages + 3)]
    return ids.view(rows, pages + 3).to(torch.int32).cuda()[:, :pages]


def _slots(pos: torch.Tensor, table_row: torch.Tensor, span: int) -> torch.Tensor:
    return table_row[pos // span].long() * span + pos % span


def _gather_candidates(scores, world):
    """(global lengths, every rank's local top-k scores concatenated as
    all_gather(dim=0) returns them, every rank's local positions)."""
    rows = len(scores)
    lens = torch.tensor([s.numel() for s in scores], dtype=torch.int32).cuda()
    gathered, positions = [], []
    for rank in range(world):
        local_lens = get_dcp_lens(lens, world, rank)
        width = int(local_lens.max()) + 64
        logits = torch.full((rows, width), _GARBAGE)
        for i, s in enumerate(scores):
            # local position j is global position j * world + rank
            shard = s[rank::world]
            logits[i, : shard.numel()] = shard
        local_scores, local_positions = dcp_local_candidates_hip(
            logits.cuda(), local_lens, world, rank
        )
        for i, n in enumerate(local_lens.tolist()):
            # prefix-only gathers leave the entries past a rank's share undefined
            local_scores[i, min(n, TOPK) :] = _GARBAGE
        gathered.append(local_scores)
        positions.append(local_positions)
    return lens, torch.cat(gathered), positions


def _dcp_topk(scores, world, table, span):
    """Every rank's own winners of the global top-k, combined into [rows, TOPK] slots."""
    rows = len(scores)
    lens, gathered, positions = _gather_candidates(scores, world)
    owned = []
    for rank in range(world):
        out = torch.full((rows, TOPK), -7, dtype=torch.int32, device="cuda")
        dcp_global_slots_hip(
            gathered, positions[rank], lens, table, out, span, world, rank
        )
        mine = out >= 0
        # a widened slot's position is slot % span, which is rank-strided
        assert bool((out[mine] % world == rank).all()), f"rank {rank}"
        assert bool((out[~mine] == -1).all()), f"rank {rank}"
        owned.append(out)
    owned = torch.stack(owned)
    num_owners = (owned >= 0).sum(dim=0)
    assert int(num_owners.max()) <= 1, "two ranks emitted the same winner"
    return owned.clamp(min=-1).max(dim=0).values, num_owners


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 kernel")
@pytest.mark.parametrize("single_block", [True, False], ids=["single-block", "chunked"])
def test_selects_the_global_topk_slots(single_block):
    """DCP8: the slots of exactly the top-min(len, 2048) global positions, -1 after
    them, whichever local path (copy, radix, LDS column, chunks + merge, re-read) each
    rank's share takes."""
    world, span = 8, PAGE * 8
    lengths = _row_lengths(world)
    if single_block:
        lengths = [n for n in lengths if -(-n // world) <= _SINGLE_BLOCK_MAX_LOCAL]
    gen = torch.Generator().manual_seed(world * 7)
    scores = [_scores(n, gen) for n in lengths]
    table = _page_table(len(lengths), -(-max(lengths) // span), gen)
    out, num_owners = _dcp_topk(scores, world, table, span)
    out, num_owners, table = out.cpu(), num_owners.cpu(), table.cpu()
    for i, s in enumerate(scores):
        k = min(s.numel(), TOPK)
        # every winner has exactly one owner
        assert bool((num_owners[i, :k] == 1).all()), f"row {i}"
        want = _slots(torch.topk(s, k).indices, table[i], span)
        msg = f"row {i} len {s.numel()}"
        assert torch.equal(
            out[i, k:], torch.full((TOPK - k,), -1, dtype=torch.int32)
        ), msg
        assert torch.equal(out[i, :k].long().sort().values, want.sort().values), msg


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 kernel")
@pytest.mark.parametrize("world", [2, 8])
def test_localized_slots_match_localize_compact(world):
    """The compaction fused into the global select writes bit for bit what
    dcp_global_slots_hip and then dcp_localize_compact return, ties included."""
    span = PAGE * world
    gen = torch.Generator().manual_seed(world * 11)
    lengths = _row_lengths(world)
    scores = [_scores(n, gen) for n in lengths]
    # tied scores: which tied slots win and their order both reach the output
    scores += [
        torch.zeros(world * 3000),
        torch.randint(0, 40, (world * 5000,), generator=gen).float(),
    ]
    rows = len(scores)
    table = _page_table(rows, -(-max(s.numel() for s in scores) // span), gen)
    lens, gathered, positions = _gather_candidates(scores, world)
    for rank in range(world):
        slots = torch.full((rows, TOPK), -7, dtype=torch.int32, device="cuda")
        dcp_global_slots_hip(
            gathered, positions[rank], lens, table, slots, span, world, rank
        )
        want = torch.empty_like(slots)
        want_lens = torch.empty(rows, dtype=torch.int32, device="cuda")
        _localize_compact_kernel[(rows,)](
            slots,
            slots.stride(0),
            want,
            want.stride(0),
            want_lens,
            world,
            rank,
            TOPK=TOPK,
        )
        got = torch.full_like(slots, -7)
        got_lens = torch.full_like(want_lens, -7)
        dcp_global_slots_localized_hip(
            gathered, positions[rank], lens, table, got, got_lens, span, world, rank
        )
        assert torch.equal(got, want), f"rank {rank}"
        assert torch.equal(got_lens, want_lens), f"rank {rank}"


def _tied_rows(lengths: list[int], gen: torch.Generator) -> list[torch.Tensor]:
    """Rows whose 2048th largest score is one of many equal ones: scores of 64 values,
    a row of one value, and mostly exact zeros under a few positives."""
    rows = [torch.randint(0, 64, (n,), generator=gen).float() / 8 - 4 for n in lengths]
    rows.append(torch.full((lengths[-1],), 0.25))
    sparse = torch.rand(lengths[-1], generator=gen)
    rows.append(torch.where(sparse < 0.97, torch.zeros_like(sparse), sparse))
    return rows


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 kernel")
@pytest.mark.parametrize("single_block", [True, False], ids=["single-block", "chunked"])
def test_local_candidates_with_ties_are_exact_and_reproducible(single_block):
    """A tie at the threshold: the candidates are torch.topk's scores, each at a position
    that holds it and none twice, and a second launch returns the same candidates in the
    same slots (the global step breaks ties by slot, and the attention reads the slots in
    order)."""
    world, rank = 8, 3
    lengths = [TOPK + 1, 5000, _CHUNK_SCORES, 17500, 30000]
    if not single_block:
        lengths += [40000, 70000, 9 * _CHUNK_SCORES + 5, 11 * _CHUNK_SCORES + 5]
    rows = _tied_rows(lengths, torch.Generator().manual_seed(11))
    local_lens = torch.tensor([r.numel() for r in rows], dtype=torch.int32).cuda()
    logits = torch.full((len(rows), int(local_lens.max()) + 64), _GARBAGE)
    for i, r in enumerate(rows):
        logits[i, : r.numel()] = r
    logits = logits.cuda()
    scores, positions = dcp_local_candidates_hip(logits, local_lens, world, rank)
    again = dcp_local_candidates_hip(logits, local_lens, world, rank)
    assert torch.equal(scores, again[0]) and torch.equal(positions, again[1])
    scores, positions = scores.cpu(), positions.cpu()
    for i, r in enumerate(rows):
        msg = f"row {i} len {r.numel()}"
        assert bool((positions[i] % world == rank).all()), msg
        local = positions[i].long() // world
        assert local.unique().numel() == TOPK, msg
        assert torch.equal(r[local], scores[i]), msg
        want = torch.topk(r, TOPK).values
        assert torch.equal(scores[i].sort(descending=True).values, want), msg


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
