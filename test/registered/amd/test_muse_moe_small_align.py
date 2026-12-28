"""Muse Spark's Triton slot alignment for up to 8 rows (moe_align_block_size_small) on AMD GPUs.

One GPU: python3 -m pytest -q test/registered/amd/test_muse_moe_small_align.py
"""

import sys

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


@pytest.mark.parametrize("skewed", [False, True])
@pytest.mark.parametrize("experts,first,block_m", LAYOUTS)
def test_up_to_8_rows_match_the_torch_alignment(experts, first, block_m, skewed):
    """Slot for slot, the unused tail included: padding = numel, unused blocks = -1."""
    from sglang.srt.rocm_muse_spark.muse_moe_triton import moe_align_block_size_small

    for rows in range(1, 9):
        ids = _topk_ids(rows, skewed)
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


def test_a_new_small_row_count_does_not_compile_a_kernel():
    from sglang.srt.rocm_muse_spark import muse_moe_triton as moe

    def variants():
        device = torch.cuda.current_device()
        return len(moe._align_small_kernel.device_caches[device][0])

    block_m = 32  # not used by the other tests, which would have built every variant
    for experts, first in ((64, 64), (32, 96)):
        moe.moe_align_block_size_small(_topk_ids(3), experts, first, block_m)
        built = variants()
        for rows in range(1, 9):
            moe.moe_align_block_size_small(_topk_ids(rows), experts, first, block_m)
        assert variants() == built


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
