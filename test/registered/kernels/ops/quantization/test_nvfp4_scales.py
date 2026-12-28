# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Correctness and CUDA graph tests for JIT NVFP4 scales and draft quantized lm_head."""

import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.quantization.nvfp4_scales import compute_nvfp4_scales
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="compute_nvfp4_scales is CUDA-only",
)


def _reference_nvfp4_scales(
    x: torch.Tensor, w_scale_2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    nvfp4_max = 6.0 * 448.0
    amax = x.abs().amax().float().clamp(min=1e-6)
    x_scale_2 = (amax / nvfp4_max).reshape(1)
    return 1.0 / x_scale_2, x_scale_2 * w_scale_2


@pytest.mark.parametrize("shape", [(1, 2048), (48, 2048), (144, 2048)])
@torch.inference_mode()
def test_compute_nvfp4_scales_matches_reference(shape):
    gen = torch.Generator(device="cuda").manual_seed(shape[0])
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen) * 3.5
    w_scale_2 = torch.tensor([0.0125], device="cuda", dtype=torch.float32)

    gscale, alpha = compute_nvfp4_scales(x, w_scale_2)
    ref_gscale, ref_alpha = _reference_nvfp4_scales(x, w_scale_2)

    torch.testing.assert_close(gscale, ref_gscale, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(alpha, ref_alpha, rtol=1e-5, atol=1e-7)


@torch.inference_mode()
def test_compute_nvfp4_scales_zero_input_and_cuda_graph():
    x_zero = torch.zeros((16, 2048), device="cuda", dtype=torch.bfloat16)
    w_scale_2 = torch.tensor([0.02], device="cuda", dtype=torch.float32)
    gscale, alpha = compute_nvfp4_scales(x_zero, w_scale_2)
    ref_gscale, ref_alpha = _reference_nvfp4_scales(x_zero, w_scale_2)
    torch.testing.assert_close(gscale, ref_gscale, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(alpha, ref_alpha, rtol=1e-5, atol=1e-9)

    gen = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn((32, 2048), device="cuda", dtype=torch.bfloat16, generator=gen)
    eager_g, eager_a = compute_nvfp4_scales(x, w_scale_2)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        compute_nvfp4_scales(x, w_scale_2)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_g, graph_a = compute_nvfp4_scales(x, w_scale_2)
    for _ in range(2):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(eager_g, graph_g)
    assert torch.equal(eager_a, graph_a)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or not current_arch().is_sm_at_least(8, 9),
    reason="FP8 scaled_mm requires SM >= 8.9",
)
@torch.inference_mode()
def test_draft_quant_lm_head_fp8_accuracy():
    from sglang.srt.models.qwen4_exp_mtp import _DraftQuantLMHeadMethod

    gen = torch.Generator(device="cuda").manual_seed(7)
    weight = (
        torch.randn((256, 2048), device="cuda", dtype=torch.bfloat16, generator=gen)
        * 0.02
    )
    x = torch.randn((16, 2048), device="cuda", dtype=torch.bfloat16, generator=gen)
    method = _DraftQuantLMHeadMethod("fp8", weight)
    out = method.apply(None, x)
    ref = F.linear(x.float(), weight.float()).to(torch.bfloat16)
    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0)
    assert cos.item() > 0.995


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or not current_arch().is_sm_at_least(10, 0),
    reason="NVFP4 mm_fp4 requires SM >= 10.0",
)
@torch.inference_mode()
def test_draft_quant_lm_head_nvfp4_accuracy():
    from sglang.srt.models.qwen4_exp_mtp import _DraftQuantLMHeadMethod

    gen = torch.Generator(device="cuda").manual_seed(11)
    weight = (
        torch.randn((256, 2048), device="cuda", dtype=torch.bfloat16, generator=gen)
        * 0.02
    )
    x = torch.randn((16, 2048), device="cuda", dtype=torch.bfloat16, generator=gen)
    method = _DraftQuantLMHeadMethod("nvfp4", weight)
    out = method.apply(None, x)
    ref = F.linear(x.float(), weight.float()).to(torch.bfloat16)
    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0)
    assert cos.item() > 0.98


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
