"""Muse Spark's Triton slot alignment for prefill (moe_align_block_size_triton) on AMD GPUs.

One GPU: python3 -m pytest -q test/registered/amd/test_muse_moe_prefill_align.py
"""

import sys
from collections import defaultdict

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd")

pytestmark = pytest.mark.skipif(
    not (torch.version.hip and torch.cuda.is_available()), reason="needs an AMD GPU"
)

LAYOUTS = [(64, 64, 16), (64, 0, 64), (32, 96, 64), (32, 224, 256)]


def _topk_ids(rows: int, skewed: bool = False) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(rows)
    scores = torch.rand(rows, 256, device="cuda", generator=g)
    if skewed:  # most experts get no slot at all
        scores[:, 60:100] += 1
    return scores.topk(8, dim=1).indices.int()


@pytest.mark.parametrize("skewed", [False, True])
@pytest.mark.parametrize("experts,first,block_m", LAYOUTS)
def test_every_local_slot_lands_in_its_experts_blocks(experts, first, block_m, skewed):
    from sglang.srt.rocm_muse_spark.muse_moe_triton import moe_align_block_size_triton

    for rows in (2048, 2049, 4099, 8192):
        ids = _topk_ids(rows, skewed)
        ids[::5, 0] = -1  # a slot without an expert
        n = ids.numel()
        slots, owners, num_post = (
            t.cpu() for t in moe_align_block_size_triton(ids, experts, first, block_m)
        )
        local = ids.flatten().cpu() - first
        pos = 0
        for e in range(experts):
            want = (local == e).nonzero().flatten()
            padded = -(-want.numel() // block_m) * block_m
            segment = slots[pos : pos + padded]
            assert torch.equal(segment[: want.numel()].sort().values.long(), want)
            assert (segment[want.numel() :] == n).all()
            assert (owners[pos // block_m : (pos + padded) // block_m] == e).all()
            pos += padded
        assert num_post.item() == pos


def test_a_new_prompt_length_does_not_compile_a_kernel(monkeypatch):
    """A compile here holds back every running request, for seconds, on every rank."""
    from sglang.srt.rocm_muse_spark import muse_moe_triton as moe

    kernels = (moe._align_count_kernel, moe._align_scatter_kernel)
    for kernel in kernels:  # forget what the other tests compiled
        monkeypatch.setattr(kernel, "device_caches", defaultdict(kernel.create_binder))

    # Slot and block counts on and off multiples of 16, in every combination.
    for rows in (2049, 2048, 2050, 3072, 4099, 7699, 8000, 8192):
        moe.moe_align_block_size_triton(_topk_ids(rows), 64, 64, 64)
    device = torch.cuda.current_device()
    assert [len(kernel.device_caches[device][0]) for kernel in kernels] == [1, 1]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
