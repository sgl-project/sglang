"""Check global top-k on eight gfx950 ranks across the padded graph boundary."""

import os

import pytest
import torch
import torch.distributed as dist

from sglang.kernels.ops.attention.dsa import dcp_ll_topk_hip as ll
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_amd_ci(est_time=60, suite="base-c-test-large-8-gpu-amd-mi35x")

_WORLD = 8
_SPAN = 64


@pytest.fixture(scope="module")
def communicator():
    if int(os.environ.get("WORLD_SIZE", "1")) != _WORLD or not is_gfx95_supported():
        pytest.skip("Requires torchrun on eight gfx950 GPUs")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("gloo")
    try:
        comm = ll.create_dcp_ll_topk_comm(
            dist.group.WORLD, device, max_rows=32, stop=False
        )
        assert comm is not None
        try:
            yield comm, device
        finally:
            comm.comm.close()
    finally:
        dist.destroy_process_group()


def _inputs(width, device):
    # Include both nominal and true overhang lengths, a skew that forces
    # the histogram fallback, and tied scores at the selection boundary.
    lengths = [
        1,
        2048,
        2049,
        8193,
        81921,
        130989,
        164999,
        165000,
        221921,
        262143,
        262144,
        width * _WORLD - 1,
        width * _WORLD,
        165002,
        163007,
        170002,
    ]
    rows = len(lengths)
    global_lens = torch.tensor(lengths, device=device, dtype=torch.int32)
    rank = dist.get_rank()
    local_lens = (global_lens + _WORLD - 1 - rank) // _WORLD
    # Identity pages let us recover each selected global position exactly.
    pages = (width * _WORLD + _SPAN - 1) // _SPAN
    table = torch.arange(pages, device=device, dtype=torch.int32).repeat(rows, 1)
    logits = torch.full((rows, width), float("inf"), device=device)
    reference = []
    for row, length in enumerate(lengths):
        gen = torch.Generator(device=device).manual_seed(1234 + row)
        scores = torch.randperm(length, device=device, generator=gen).float()
        if row == rows - 3:
            scores[::_WORLD] += 2**21
        elif row == rows - 2:
            scores.zero_()
        elif row == rows - 1:
            scores.floor_divide_(32.0)
        shard = scores[rank::_WORLD]
        logits[row, : shard.numel()] = shard
        reference.append(scores)
    return logits, local_lens, global_lens, table, reference


@pytest.mark.parametrize("width", [32768, 32784, 32832, 32848])
def test_padded_topk_matches_global_reference(communicator, width):
    comm, device = communicator
    assert (ll._max_chunks(width, _WORLD) == 1) == (width <= 32832)
    logits, local, lengths, table, reference = _inputs(width, device)
    counts = torch.empty_like(lengths)
    # Exercise both halves of the reusable peer buffers.
    for _ in range(2):
        slots = ll.dcp_ll_topk_localized_hip(
            comm, logits, local, lengths, table, counts, span=_SPAN
        )
        torch.cuda.synchronize(device)
        assert comm.status.item() == 0
        assert torch.equal((slots >= 0).sum(-1), counts.long())
        gathered = [torch.empty_like(slots, device="cpu") for _ in range(_WORLD)]
        dist.all_gather(gathered, slots.cpu())
        for row, scores in enumerate(reference):
            indices = torch.cat(
                [
                    ids[row][ids[row] >= 0].long() * _WORLD + rank
                    for rank, ids in enumerate(gathered)
                ]
            )
            k = min(ll.TOPK, scores.numel())
            assert indices.numel() == indices.unique().numel() == k
            assert int(indices.max()) < scores.numel()
            # Ties may select distinct positions with the same scores.
            actual = scores[indices.to(device)].sort(descending=True).values
            assert torch.equal(actual, scores.topk(k).values)
        dist.barrier()


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=[_WORLD])
