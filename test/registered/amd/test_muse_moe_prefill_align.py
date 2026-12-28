"""Muse Spark's Triton slot alignment for prefill (moe_align_block_size_triton) on AMD GPUs.

One GPU: python3 -m pytest -q test/registered/amd/test_muse_moe_prefill_align.py
"""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, stage="base-a-jit-kernel-unit", runner_config="amd")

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


def test_a_new_prompt_length_does_not_compile_a_kernel():
    """A compile here holds back every running request, for seconds, on every rank."""
    from sglang.srt.rocm_muse_spark import muse_moe_triton as moe

    def variants():
        kernels = (moe._align_count_kernel, moe._align_scatter_kernel)
        device = torch.cuda.current_device()
        return [len(kernel.device_caches[device][0]) for kernel in kernels]

    moe.moe_align_block_size_triton(_topk_ids(2049), 64, 64, 64)
    built = variants()
    for rows in (2048, 3072, 4099, 7699, 8000, 8192):
        moe.moe_align_block_size_triton(_topk_ids(rows), 64, 64, 64)
    assert variants() == built


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
