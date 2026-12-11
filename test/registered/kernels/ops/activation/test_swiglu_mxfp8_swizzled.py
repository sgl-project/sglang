"""SwiGLU MXFP8 producers against ``flashinfer.mxfp8_quantize`` (or the DeepGEMM
quantizer) of the bf16 tensor the unfused activation stores: payload and the
scale buffer, padding included, byte for byte."""

import sys

import pytest
import torch

from sglang.kernels.ops.activation import swiglu_mxfp8_swizzled
from sglang.kernels.ops.activation.swiglu_mxfp8_swizzled import (
    can_use_silu_mul_mxfp8,
    silu_mul_mxfp8,
    swiglu_oai_mxfp8,
    swiglu_oai_mxfp8_deepgemm,
)
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
    swiglu_no_interleaved_with_alpha_and_limit,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.mxfp8 import assert_matches_flashinfer_mxfp8

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

ROWS, HIDDEN = 333, 5376  # rows and scale columns both need padding


def test_silu_mul_mxfp8_is_byte_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    g = torch.Generator(device="cuda").manual_seed(2)
    x = (torch.randn((ROWS, 2 * HIDDEN), device="cuda", generator=g) * 2).to(
        torch.bfloat16
    )
    assert can_use_silu_mul_mxfp8(x)
    ref = torch.nn.functional.silu(x[:, :HIDDEN]) * x[:, HIDDEN:]
    _poison_scale_alloc(monkeypatch)
    assert_matches_flashinfer_mxfp8(silu_mul_mxfp8(x), ref)


def _poison_scale_alloc(monkeypatch: pytest.MonkeyPatch) -> None:
    alloc = swiglu_mxfp8_swizzled._alloc

    def poisoned(*args, **kwargs):
        q, s = alloc(*args, **kwargs)
        return q, s.fill_(0xFF)

    monkeypatch.setattr(swiglu_mxfp8_swizzled, "_alloc", poisoned)


@pytest.mark.parametrize("oai", [False, True], ids=["silu", "swiglu_oai"])
def test_nonfinite_swizzled_scale(oai: bool) -> None:
    hidden = torch.ones((1, 256), dtype=torch.bfloat16, device="cuda")
    gate, up = hidden.chunk(2, dim=-1)
    gate[0, 31] = -torch.inf
    gate[0, 64] = torch.nan
    up[0, 127] = torch.nan

    if oai:
        _, scales = swiglu_oai_mxfp8(hidden, 1.702, 7.0)
    else:
        _, scales = silu_mul_mxfp8(hidden)

    assert scales[:4].tolist() == [0xFF, 119 if oai else 118, 0xFF, 0xFF]


def test_deepgemm_nonfinite_scale_matches_group_quant() -> None:
    hidden = torch.ones((2, 256), dtype=torch.bfloat16, device="cuda")
    gate, up = hidden.chunk(2, dim=-1)
    gate[0, 0] = -torch.inf
    up[0, 32:64] = torch.nan
    ref = swiglu_no_interleaved_with_alpha_and_limit(hidden, 1.702, 7.0)
    _, expected = sglang_per_token_group_quant_fp8(
        ref, 32, column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=True
    )

    _, scales = swiglu_oai_mxfp8_deepgemm(hidden, 1.702, 7.0)

    assert torch.equal(scales, expected)


@pytest.mark.parametrize("rows", [1, 7, 128, 333])
@pytest.mark.parametrize("n", [768, 1056])
@pytest.mark.parametrize("scale", [1e-3, 1.0, 30.0])
def test_swiglu_oai_mxfp8_matches_eager_chain(
    rows: int, n: int, scale: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = torch.Generator(device="cuda").manual_seed(rows * 31 + n)
    x = (torch.randn((rows, 2 * n + 64), device="cuda", generator=g) * scale).to(
        torch.bfloat16
    )[:, : 2 * n]
    ref = swiglu_no_interleaved_with_alpha_and_limit(x, 1.702, 7.0)
    _poison_scale_alloc(monkeypatch)
    assert_matches_flashinfer_mxfp8(swiglu_oai_mxfp8(x, 1.702, 7.0), ref)


def test_swiglu_oai_mxfp8_cuda_graph_replay() -> None:
    rows, n = 40, 768
    x = torch.randn((rows, 2 * n), device="cuda").to(torch.bfloat16)
    swiglu_oai_mxfp8(x, 1.702, 7.0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = swiglu_oai_mxfp8(x, 1.702, 7.0)
    for scale in [0.0, 1e-4, 1.0, 100.0]:
        x.copy_(torch.randn_like(x, dtype=torch.float32) * scale)
        snapshot = x.clone()
        graph.replay()
        assert torch.equal(x, snapshot)
        ref = swiglu_no_interleaved_with_alpha_and_limit(x, 1.702, 7.0)
        assert_matches_flashinfer_mxfp8(got, ref)


@pytest.mark.parametrize("rows", [1, 7, 128, 333, 2050])
@pytest.mark.parametrize("n", [768, 1536])
@pytest.mark.parametrize("scale", [0.0, 1e-3, 1.0, 30.0])
def test_swiglu_oai_mxfp8_deepgemm_matches_eager_chain(
    rows: int, n: int, scale: float
) -> None:
    g = torch.Generator(device="cuda").manual_seed(rows * 31 + n)
    x = (torch.randn((rows, 2 * n + 64), device="cuda", generator=g) * scale).to(
        torch.bfloat16
    )[:, : 2 * n]
    ref_q, ref_s = sglang_per_token_group_quant_fp8(
        swiglu_no_interleaved_with_alpha_and_limit(x, 1.702, 7.0).contiguous(),
        32,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    q, s = swiglu_oai_mxfp8_deepgemm(x, 1.702, 7.0)
    assert s.shape == ref_s.shape and s.stride() == ref_s.stride()
    assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(s, ref_s)


def test_predicates_reject_unsupported_input() -> None:
    assert not can_use_silu_mul_mxfp8(
        torch.randn(4, 96, device="cuda", dtype=torch.bfloat16)
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
