"""Unit and parity tests for warp-aggregated MoE align and filtered SiLU."""

import random
import sys
from pathlib import Path

import pytest

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

try:
    import torch

    _HAS_CUDA = torch.cuda.is_available()
except ImportError:
    torch = None
    _HAS_CUDA = False

REPO_ROOT = Path(__file__).resolve().parents[5]
MOE_ALIGN_CU = REPO_ROOT / "python/sglang/kernels/jit/csrc/moe/moe_align_kernel.cu"
ACTIVATION_CUH = REPO_ROOT / "python/sglang/kernels/jit/csrc/elementwise/activation.cuh"


def _naive_expert_histogram(topk_ids, num_experts):
    counts = [0] * num_experts
    for eid in topk_ids:
        if 0 <= eid < num_experts:
            counts[eid] += 1
    return counts


def _warp_aggregated_expert_histogram(topk_ids, num_experts):
    """Exact CPU model of __match_any_sync leader-only atomic aggregation."""
    counts = [0] * num_experts
    for warp_start in range(0, len(topk_ids), 32):
        warp = topk_ids[warp_start : warp_start + 32]
        by_expert = {}
        for lane, eid in enumerate(warp):
            if 0 <= eid < num_experts:
                by_expert.setdefault(eid, []).append(lane)
        for eid, lanes in by_expert.items():
            leader = min(lanes)
            assert leader == lanes[0]
            counts[eid] += len(lanes)
    return counts


@pytest.mark.parametrize("numel", [1023, 1024, 2047, 2048, 8192])
@pytest.mark.parametrize("num_experts", [8, 32, 64])
def test_warp_aggregated_alignment_matches_naive_histogram(numel, num_experts):
    rng = random.Random(42 + numel + num_experts)
    topk_ids = [
        -1
        if rng.random() < 0.35
        else (0 if rng.random() < 0.4 else rng.randrange(num_experts))
        for _ in range(numel)
    ]
    assert _warp_aggregated_expert_histogram(
        topk_ids, num_experts
    ) == _naive_expert_histogram(topk_ids, num_experts)


def test_warp_align_and_filtered_silu_guards_and_fallback():
    align_src = MOE_ALIGN_CU.read_text(encoding="utf-8")
    assert "__CUDA_ARCH__ >= 700" in align_src
    assert "__match_any_sync" in align_src
    assert "numel >= 2048" in align_src

    act_src = ACTIVATION_CUH.read_text(encoding="utf-8")
    assert "act_and_mul_filtered_persistent_kernel" in act_src
    assert "num_tokens >= 1024" in act_src


@pytest.mark.skipif(
    not _HAS_CUDA, reason="CUDA device required for live MoE align / SiLU parity"
)
def test_moe_align_and_filtered_silu_cuda_parity():
    import torch.nn.functional as F

    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

    x = torch.randn((2048, 512), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((2048, 256), device="cuda", dtype=torch.bfloat16)
    eids = torch.randint(-1, 32, (2048,), device="cuda", dtype=torch.int32)
    silu_and_mul(x, out, expert_ids=eids, expert_step=1)
    active = eids >= 0
    ref = (F.silu(x[active, :256].float()) * x[active, 256:].float()).to(torch.bfloat16)
    torch.testing.assert_close(out[active], ref, rtol=2e-2, atol=2e-2)

    sorted_ids, expert_ids, num_tokens_post_pad = moe_align_block_size(
        eids.view(-1, 1), 16, 32
    )
    assert sorted_ids.is_cuda and expert_ids.is_cuda
    assert int(num_tokens_post_pad.item()) >= int(active.sum().item())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
