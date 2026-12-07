"""splitk_gemm: the split-K BF16 GEMM for verify rows on gfx950 at Ergo's TP4
projection shapes (QKV [2560, 8192], O [8192, 2048]) and 7-56 rows, against an
fp32 matmul to the output's bf16 rounding, and the same bits on every run (the
FP32 partials are summed in chunk order), eagerly and in a CUDA graph."""

import pytest
import torch

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_hip()), reason="ROCm GPU only"
)

SHAPES = [(2560, 8192), (8192, 2048)]  # (N, K): QKV and O projections
ROWS = [7, 14, 21, 28, 42, 56]


def _operands(n, k, m):
    g = torch.Generator(device="cuda").manual_seed(n + k + m)
    x = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    w = (torch.randn(n, k, generator=g, device="cuda") * 0.02).to(torch.bfloat16)
    return x, w


@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("m", ROWS)
def test_matches_fp32_reference(n, k, m):
    from sglang.kernels.ops.gemm.splitk_bf16_gemm import (
        splitk_gemm,
        splitk_gemm_applies,
    )

    x, w = _operands(n, k, m)
    assert splitk_gemm_applies(x, w)
    out = splitk_gemm(x, w)
    ref = x.float() @ w.float().t()
    assert out.dtype == torch.bfloat16 and out.shape == (m, n)
    # one bf16 rounding of an fp32 sum: half an ulp (2^-8 relative), with room for
    # the fp32 sum's own order
    torch.testing.assert_close(
        out.float(), ref, rtol=2**-7, atol=1e-5 * ref.abs().max().item()
    )


@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("m", ROWS)
def test_bitwise_repeatable(n, k, m):
    from sglang.kernels.ops.gemm.splitk_bf16_gemm import splitk_gemm

    x, w = _operands(n, k, m)
    first = splitk_gemm(x, w)
    for _ in range(3):
        assert torch.equal(splitk_gemm(x, w), first)
    out = torch.empty_like(first)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        splitk_gemm(x, w, out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        splitk_gemm(x, w, out)
    for _ in range(3):
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, first)
