"""Tests for SM103a fused Engram gate + mHC combine + RMSNorm (+ MXFP8 quant)."""

import sys

import pytest
import torch

from sglang.kernels.ops.embeddings.engram_gate_combine_norm_sm103 import (
    engram_gate_combine_norm_sm103,
    supports_engram_gate_combine_norm_sm103,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-c", runner_config="2-gpu-gb300")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or not supports_engram_gate_combine_norm_sm103(),
    reason="engram_gate_combine_norm_sm103 requires SM100 or SM103",
)

HIDDEN = 5120
HC_MULT = 4
GATE_EPS = 1e-6
CLAMP_VAL = 10.0
NORM_EPS = 1e-6


def _make_inputs(m: int, *, weight_dtype: torch.dtype = torch.bfloat16, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed + m)
    x = torch.randn(
        (m, HC_MULT, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=g
    )
    kv = torch.randn(
        (m, (HC_MULT + 1) * HIDDEN), device="cuda", dtype=torch.bfloat16, generator=g
    )
    q_weight = (torch.rand((HC_MULT, HIDDEN), device="cuda", generator=g) + 0.5).to(
        weight_dtype
    )
    k_weight = (torch.rand((HC_MULT, HIDDEN), device="cuda", generator=g) + 0.5).to(
        weight_dtype
    )
    pre = torch.rand((m, HC_MULT), device="cuda", dtype=torch.float32, generator=g)
    norm_weight = (torch.rand((HIDDEN,), device="cuda", generator=g) + 0.5).to(
        torch.bfloat16
    )
    return x, kv, q_weight, k_weight, pre, norm_weight


def _reference_chain(
    x,
    kv,
    q_weight,
    k_weight,
    pre,
    norm_weight,
    *,
    input_ids=None,
    image_token_id=None,
    quant: bool = True,
):
    from sglang.kernels.ops.embeddings.engram_gate import fused_engram_gate
    from sglang.kernels.ops.layernorm.hc_combine_norm import hc_combine_norm
    from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

    gated = fused_engram_gate(
        x,
        kv,
        q_weight,
        k_weight,
        GATE_EPS,
        CLAMP_VAL,
        input_ids=input_ids,
        image_token_id=image_token_id,
    )
    if x.shape[0] == 0:
        normed = torch.empty((0, HIDDEN), device=x.device, dtype=torch.bfloat16)
        if quant:
            return (
                gated,
                normed,
                torch.empty((0, HIDDEN), device=x.device, dtype=torch.float8_e4m3fn),
                torch.empty((0,), device=x.device, dtype=torch.uint8),
            )
        return gated, normed, None, None
    normed = hc_combine_norm(gated.flatten(1), pre, norm_weight, NORM_EPS)
    if not quant:
        return gated, normed, None, None
    q, sf = flashinfer_mxfp8_quantize(normed, True, 32)
    return gated, normed, q, sf.reshape(-1)


@pytest.mark.parametrize("m", [0, 1, 16, 48, 96, 128, 152, 288, 768, 960, 1344])
@pytest.mark.parametrize("quant", [False, True])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_engram_gate_combine_norm_sm103_parity(
    m: int, quant: bool, weight_dtype: torch.dtype
):
    x, kv, q_weight, k_weight, pre, norm_weight = _make_inputs(
        m, weight_dtype=weight_dtype, seed=7
    )
    ref_out, ref_y, ref_q, ref_sf = _reference_chain(
        x, kv, q_weight, k_weight, pre, norm_weight, quant=quant
    )
    out, y, q, sf = engram_gate_combine_norm_sm103(
        x,
        kv,
        q_weight,
        k_weight,
        pre,
        norm_weight,
        gate_eps=GATE_EPS,
        clamp_value=CLAMP_VAL,
        norm_eps=NORM_EPS,
        quant=quant,
        skip_output=False,
    )
    torch.testing.assert_close(out.float(), ref_out.float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(y.float(), ref_y.float(), rtol=1e-2, atol=1e-2)
    if m > 0:
        assert (out != ref_out).float().mean().item() < 1e-2
        assert (y != ref_y).float().mean().item() < 1e-2
    if quant:
        assert q is not None and sf is not None
        if m > 0:
            from sglang.srt.layers.quantization.fp8_utils import (
                flashinfer_mxfp8_quantize,
            )

            q_from_y, sf_from_y = flashinfer_mxfp8_quantize(y, True, 32)
            assert torch.equal(q.view(torch.uint8), q_from_y.view(torch.uint8))
            assert torch.equal(sf, sf_from_y.reshape(-1))
        else:
            assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))
            assert torch.equal(sf, ref_sf)


def test_engram_gate_combine_norm_sm103_image_mask_skip_output_and_graph():
    m = 96
    image_token_id = 128001
    x, kv, q_weight, k_weight, pre, norm_weight = _make_inputs(m, seed=23)
    input_ids = torch.arange(m, device="cuda", dtype=torch.int64)
    input_ids[::3] = image_token_id

    ref_out, ref_y, _, _ = _reference_chain(
        x,
        kv,
        q_weight,
        k_weight,
        pre,
        norm_weight,
        input_ids=input_ids,
        image_token_id=image_token_id,
        quant=True,
    )
    out, y, q, sf = engram_gate_combine_norm_sm103(
        x,
        kv,
        q_weight,
        k_weight,
        pre,
        norm_weight,
        gate_eps=GATE_EPS,
        clamp_value=CLAMP_VAL,
        norm_eps=NORM_EPS,
        input_ids=input_ids,
        image_token_id=image_token_id,
        quant=True,
        skip_output=False,
    )
    # Image rows must preserve x bitwise.
    assert torch.equal(out[::3], x[::3])
    torch.testing.assert_close(out.float(), ref_out.float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(y.float(), ref_y.float(), rtol=1e-2, atol=1e-2)

    # skip_output=True must match residual_out, q, sf bitwise.
    skip_out, skip_y, skip_q, skip_sf = engram_gate_combine_norm_sm103(
        x,
        kv,
        q_weight,
        k_weight,
        pre,
        norm_weight,
        gate_eps=GATE_EPS,
        clamp_value=CLAMP_VAL,
        norm_eps=NORM_EPS,
        input_ids=input_ids,
        image_token_id=image_token_id,
        quant=True,
        skip_output=True,
    )
    assert skip_y.shape == (m, HIDDEN) and skip_y.dtype == torch.bfloat16
    assert torch.equal(skip_out, out)
    assert torch.equal(skip_q.view(torch.uint8), q.view(torch.uint8))
    assert torch.equal(skip_sf, sf)

    # CUDA Graph capture & replay.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out, _, g_q, g_sf = engram_gate_combine_norm_sm103(
            x,
            kv,
            q_weight,
            k_weight,
            pre,
            norm_weight,
            gate_eps=GATE_EPS,
            clamp_value=CLAMP_VAL,
            norm_eps=NORM_EPS,
            input_ids=input_ids,
            image_token_id=image_token_id,
            quant=True,
            skip_output=True,
        )
    graph.replay()
    assert torch.equal(g_out, out)
    assert torch.equal(g_q.view(torch.uint8), q.view(torch.uint8))
    assert torch.equal(g_sf, sf)


if __name__ == "__main__":
    args = ["-x" if arg == "-f" else arg for arg in sys.argv[1:]]
    sys.exit(pytest.main([__file__, *args]))
