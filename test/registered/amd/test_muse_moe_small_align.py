"""Muse Spark's Triton slot alignment for up to 8 rows (moe_align_block_size_small) on AMD GPUs.

One GPU: python3 -m pytest -q test/registered/amd/test_muse_moe_small_align.py
"""

import sys
from collections import defaultdict

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    not (torch.version.hip and torch.cuda.is_available()), reason="needs an AMD GPU"
)

LAYOUTS = [(64, 64, 16), (64, 0, 64), (32, 96, 16), (32, 224, 64)]


def _topk_ids(rows: int, skewed: bool = False) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(rows)
    scores = torch.rand(rows, 256, device="cuda", generator=g)
    if skewed:  # most experts get no slot at all
        scores[:, 60:100] += 1
    return scores.topk(8, dim=1).indices.int()


def _check(ids: torch.Tensor, experts: int, first: int, block_m: int) -> None:
    """Slot for slot, the unused tail included: padding = numel, unused blocks = -1."""
    from sglang.srt.rocm_muse_spark.muse_moe_triton import moe_align_block_size_small

    n = ids.numel()
    slots, owners, num_post = (
        t.cpu() for t in moe_align_block_size_small(ids, experts, first, block_m)
    )
    local = (ids.flatten().cpu() - first).tolist()
    want_slots, want_owners = [], []
    for e in range(experts):
        mine = [slot for slot, expert in enumerate(local) if expert == e]
        blocks = -(-len(mine) // block_m)
        want_slots += mine + [n] * (blocks * block_m - len(mine))
        want_owners += [e] * blocks
    assert num_post.item() == len(want_slots)
    want_slots += [n] * (slots.numel() - len(want_slots))
    want_owners += [-1] * (owners.numel() - len(want_owners))
    assert slots.tolist() == want_slots
    assert owners.tolist() == want_owners


@pytest.mark.parametrize("skewed", [False, True])
@pytest.mark.parametrize("experts,first,block_m", LAYOUTS)
def test_up_to_8_rows_match_a_plain_python_alignment(experts, first, block_m, skewed):
    for rows in range(1, 9):
        _check(_topk_ids(rows, skewed), experts, first, block_m)


@pytest.mark.parametrize("experts,first,block_m", [*LAYOUTS, (128, 128, 16)])
def test_edge_routings_match_a_plain_python_alignment(experts, first, block_m):
    last = first + experts - 1
    for routed in (
        [first],
        [first - 1, last + 1] * 8,  # no local slot
        [first] * 64,  # one expert over several blocks
        [last] * 33,
        [first] * 17 + [last] * 15 + [last + 1],
        [first + i % experts for i in range(64)],
    ):
        ids = torch.tensor([routed], dtype=torch.int32, device="cuda")
        _check(ids, experts, first, block_m)


def test_an_expert_count_that_is_no_power_of_two_is_aligned():
    from sglang.srt.rocm_muse_spark.muse_moe_triton import moe_align_block_size

    ids = _topk_ids(8)
    slots, owners, num_post = (t.cpu() for t in moe_align_block_size(ids, 96, 96, 16))
    local = ids.flatten().cpu() - 96
    used = slots[: num_post.item()].view(-1, 16)
    got = [
        (slot, owner)
        for block, owner in zip(used.tolist(), owners.tolist())
        for slot in block
        if owner >= 0 and slot < ids.numel()
    ]
    want = [(s, e) for s, e in enumerate(local.tolist()) if 0 <= e < 96]
    assert sorted(got) == want


def test_a_new_small_row_count_does_not_compile_a_kernel(monkeypatch):
    from sglang.srt.rocm_muse_spark import muse_moe_triton as moe

    kernel = moe._align_small_kernel
    monkeypatch.setattr(kernel, "device_caches", defaultdict(kernel.create_binder))
    # device_caches[device][0] holds the kernels Triton built for that device
    built = kernel.device_caches[torch.cuda.current_device()][0]
    for i, (experts, first) in enumerate(((64, 64), (32, 96)), start=1):
        for rows in (3, 1, 2, 4, 5, 6, 7, 8):
            moe.moe_align_block_size_small(_topk_ids(rows), experts, first, 16)
            assert len(built) == i


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
