# SPDX-License-Identifier: Apache-2.0
import sys

import pytest
import torch

from sglang.kernels.ops.activation.fused_silu_mul_quant_fp8 import (
    can_use_fused_silu_mul_quant_fp8,
    fused_silu_mul_quant_fp8,
)
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _requires_sm89() -> bool:
    return (
        not torch.cuda.is_available()
        or torch.version.hip is not None
        or torch.cuda.get_device_capability() < (8, 9)
    )


def test_capability_and_env_guards_cpu():
    x = torch.randn(4, 1024, dtype=torch.bfloat16)
    assert not can_use_fused_silu_mul_quant_fp8(x)


@pytest.mark.skipif(_requires_sm89(), reason="Requires CUDA SM89 or newer")
@pytest.mark.parametrize("rows", [1, 16, 240, 480])
@pytest.mark.parametrize("inter_size", [256, 512, 1024])
@pytest.mark.parametrize("scale_col_major", [False, True])
@torch.inference_mode()
def test_fused_silu_mul_quant_fp8_bit_exact(rows, inter_size, scale_col_major):
    from sgl_kernel import silu_and_mul

    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    torch.manual_seed(rows + inter_size)
    x = torch.randn((rows, 2 * inter_size), device="cuda", dtype=torch.bfloat16) * 2.0
    act = torch.empty((rows, inter_size), device="cuda", dtype=torch.bfloat16)
    silu_and_mul(x, act)
    ref_q, ref_s = sglang_per_token_group_quant_fp8(
        act,
        128,
        column_major_scales=scale_col_major,
        scale_tma_aligned=False,
    )

    got_q, got_s = fused_silu_mul_quant_fp8(x, 128, scale_col_major=scale_col_major)
    assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(got_s.view(torch.int32), ref_s.view(torch.int32))


@pytest.mark.skipif(_requires_sm89(), reason="Requires CUDA SM89 or newer")
@torch.inference_mode()
def test_fused_silu_mul_quant_fp8_expert_mask_and_cuda_graph(monkeypatch):
    monkeypatch.setenv("SGLANG_FUSED_SWIGLU_FP8_QUANT", "1")
    assert envs.SGLANG_FUSED_SWIGLU_FP8_QUANT.get()

    rows, inter_size = 64, 512
    x = torch.randn((rows, 2 * inter_size), device="cuda", dtype=torch.bfloat16)
    expert_ids = torch.arange(rows, device="cuda", dtype=torch.int32)
    expert_ids[::4] = -1

    # Warm eagerly before graph capture.
    _ = fused_silu_mul_quant_fp8(x, 128, expert_ids=expert_ids)
    assert can_use_fused_silu_mul_quant_fp8(x)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cg_q, cg_s = fused_silu_mul_quant_fp8(x, 128, expert_ids=expert_ids)

    x.mul_(0.75)
    graph.replay()
    ref_q, ref_s = fused_silu_mul_quant_fp8(x, 128, expert_ids=expert_ids)
    live = expert_ids != -1
    assert torch.equal(cg_q[live].view(torch.uint8), ref_q[live].view(torch.uint8))
    assert torch.equal(cg_s[live].view(torch.int32), ref_s[live].view(torch.int32))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
