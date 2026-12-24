"""CPU layout tests for the HPC-Ops SM120 W8A8 / W4A8 fused MoE path."""

import sys

import pytest
import torch

from sglang.srt.layers.moe.moe_runner.hpc_ops import (
    _fp32_to_ue8m0,
    as_ue8m0_uint8,
    interleave_hpc_sm120_gate_up,
    is_sm120_mx_group_scale,
    is_sm120_packed_mxfp4,
    prepare_fp8_moe_layer_for_hpc_sm120,
    prepare_mx_moe_layer_for_hpc_sm120,
    to_hpc_sm120_scale_layout,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="extra-test-cpu-intel")


def _interleave_reference(w):
    num_experts, rows = w.shape[:2]
    half = rows // 2
    out = torch.empty_like(w)
    chunks = rows // 32
    for e in range(num_experts):
        for c in range(chunks):
            for g in range(2):
                for r in range(16):
                    src = g * half + c * 16 + r
                    dst = c * 32 + g * 16 + r
                    out[e, dst] = w[e, src]
    return out


def _layout_128x4_reference(scale):
    num_experts, rows, scale_k = scale.shape
    scale_u8 = scale.view(torch.uint8)
    out = torch.empty_like(scale_u8)
    for e in range(num_experts):
        flat_out = out[e].view(-1)
        for r in range(rows):
            for c in range(scale_k):
                offset = (
                    (r // 128) * (128 * scale_k)
                    + (c // 4) * 512
                    + (r % 32) * 16
                    + (r % 128 // 32) * 4
                    + c % 4
                )
                flat_out[offset] = scale_u8[e, r, c]
    return out


@pytest.mark.parametrize("shape", [(2, 64, 8), (1, 96, 3)])
def test_hpc_sm120_interleaves_gate_up_rows(shape):
    w = torch.randint(0, 256, shape, dtype=torch.uint8)
    expected = _interleave_reference(w)
    assert torch.equal(interleave_hpc_sm120_gate_up(w), expected)


@pytest.mark.parametrize("shape", [(2, 128, 4), (1, 256, 8)])
def test_hpc_sm120_layouts_ue8m0_scales(shape):
    scale = torch.randint(0, 256, shape, dtype=torch.uint8)
    expected = _layout_128x4_reference(scale)
    assert torch.equal(to_hpc_sm120_scale_layout(scale), expected)
    e8m0 = scale.view(torch.float8_e8m0fnu)
    actual = to_hpc_sm120_scale_layout(e8m0)
    assert actual.dtype == torch.uint8
    assert torch.equal(actual, expected)


def test_hpc_sm120_prepares_mx_weights():
    w13 = torch.randint(0, 256, (2, 256, 64), dtype=torch.uint8)
    w2 = torch.randint(0, 256, (2, 128, 64), dtype=torch.uint8)
    w13_scale = torch.randint(0, 256, (2, 256, 8), dtype=torch.uint8)
    w2_scale = torch.randint(0, 256, (2, 128, 8), dtype=torch.uint8)
    out_w13, out_w2, out_s13, out_s2 = prepare_mx_moe_layer_for_hpc_sm120(
        w13, w2, w13_scale, w2_scale
    )
    assert out_w2 is w2 or torch.equal(out_w2, w2)
    assert torch.equal(out_w13, _interleave_reference(w13))
    assert torch.equal(
        out_s13, _layout_128x4_reference(_interleave_reference(w13_scale))
    )
    assert torch.equal(out_s2, _layout_128x4_reference(w2_scale))


def test_hpc_sm120_ue8m0_cast_bitcasts_native_scales():
    native = torch.tensor([[[120, 121, 122, 123]]], dtype=torch.uint8)
    assert torch.equal(as_ue8m0_uint8(native), native)
    assert torch.equal(as_ue8m0_uint8(native.view(torch.float8_e8m0fnu)), native)


def test_hpc_sm120_detects_mx_group_scales():
    # Packed MXFP4: weight [E, N, K/2], scale [E, N, K/32].
    w13 = torch.empty((256, 1024, 2048), dtype=torch.uint8)
    s13 = torch.empty((256, 1024, 128), dtype=torch.uint8)
    assert is_sm120_mx_group_scale(w13, s13)
    # MXFP8: weight [E, N, K], scale [E, N, K/32].
    w8 = torch.empty((4, 256, 128), dtype=torch.uint8)
    s8 = torch.empty((4, 256, 4), dtype=torch.uint8)
    assert is_sm120_mx_group_scale(w8, s8)
    # 128-block FP8: [E, N/128, K/128] is not a per-32 map.
    block = torch.empty((256, 8, 16), dtype=torch.float32)
    fp8_w = torch.empty((256, 1024, 2048), dtype=torch.uint8)
    assert not is_sm120_mx_group_scale(fp8_w, block)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float32])
def test_hpc_sm120_ue8m0_cast_rejects_non_ue8m0_scales(dtype):
    with pytest.raises(ValueError):
        as_ue8m0_uint8(torch.ones(4, dtype=dtype))


def test_hpc_sm120_distinguishes_packed_mxfp4_from_mxfp8():
    scale = torch.empty((2, 128, 8), dtype=torch.uint8)
    assert is_sm120_packed_mxfp4(torch.empty((2, 128, 128), dtype=torch.uint8), scale)
    assert not is_sm120_packed_mxfp4(
        torch.empty((2, 128, 256), dtype=torch.float8_e4m3fn), scale
    )


def _random_finite_fp8(shape):
    # 0x7F / 0xFF are the e4m3fn NaN encodings.
    magnitude = torch.randint(0, 0x7F, shape, dtype=torch.uint8)
    sign = torch.randint(0, 2, shape, dtype=torch.uint8) << 7
    return (magnitude | sign).view(torch.float8_e4m3fn)


def _dequant_block(weight, scale):
    return weight.float() * scale.repeat_interleave(128, dim=1).repeat_interleave(
        128, dim=2
    )


def test_hpc_fp8_sm120_requants_and_broadcasts_block_scales():
    w13 = _random_finite_fp8((2, 256, 128))
    w2 = _random_finite_fp8((2, 128, 256))
    w13_scale = torch.rand((2, 2, 1)) * 0.01 + 0.001
    w2_scale = torch.rand((2, 1, 2)) * 0.01 + 0.001
    refs = [_dequant_block(w13, w13_scale), _dequant_block(w2, w2_scale)]

    # Weights and scales are requantized in place onto power-of-two scales.
    out_w13, out_w2, out_s13, out_s2 = prepare_fp8_moe_layer_for_hpc_sm120(
        w13, w2, w13_scale, w2_scale
    )
    for weight, scale, ref in ((w13, w13_scale, refs[0]), (w2, w2_scale, refs[1])):
        assert torch.isfinite(weight.float()).all()
        assert torch.equal(torch.exp2(torch.log2(scale).round()), scale)
        # Half an e4m3 ULP: 2^-4 relative for normals, 2^-10 * scale for subnormals.
        torch.testing.assert_close(
            _dequant_block(weight, scale),
            ref,
            rtol=2**-4,
            atol=scale.max().item() * 2**-10,
        )

    assert out_w13.dtype == out_w2.dtype == torch.float8_e4m3fn
    assert torch.equal(
        out_w13.view(torch.uint8), _interleave_reference(w13).view(torch.uint8)
    )
    assert torch.equal(out_w2.view(torch.uint8), w2.view(torch.uint8))
    w13_per_32 = (
        _fp32_to_ue8m0(w13_scale)
        .repeat_interleave(128, dim=1)
        .repeat_interleave(4, dim=2)
    )
    assert torch.equal(
        out_s13, _layout_128x4_reference(_interleave_reference(w13_per_32))
    )
    w2_per_32 = (
        _fp32_to_ue8m0(w2_scale)
        .repeat_interleave(128, dim=1)
        .repeat_interleave(4, dim=2)
    )
    assert torch.equal(out_s2, _layout_128x4_reference(w2_per_32))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
