import sys

import pytest
import torch

from sglang.kernels.jit.utils import get_ci_test_range
from sglang.kernels.ops.attention.mla_kv_pack_quantize_fp8 import (
    mla_kv_pack_quantize_fp8,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=60, stage="base-a-jit-kernel-unit", runner_config="amd")

DEVICE = "cuda"

SHAPES = get_ci_test_range(
    [(128, 64, 128), (64, 32, 64)],
    [(128, 64, 128)],
)
NUM_HEADS = get_ci_test_range([8, 16, 32, 64], [16, 32])
BATCH_SIZES = get_ci_test_range(
    [1, 4, 17, 64, 257, 1024, 4096, 16384],
    [1, 64, 1024, 16384],
)


def _ref(k_nope, k_pe, v, k_scale_inv, v_scale_inv, fp8_dtype):
    s, h, qk_nope = k_nope.shape
    qk_rope = k_pe.shape[-1]
    v_head = v.shape[-1]
    if k_pe.dim() == 3:
        k_pe = k_pe.squeeze(1)

    k_bf16 = torch.empty(
        (s, h, qk_nope + qk_rope), dtype=k_nope.dtype, device=k_nope.device
    )
    k_bf16[..., :qk_nope] = k_nope
    k_bf16[..., qk_nope:] = k_pe.unsqueeze(1).expand(-1, h, -1)

    k_fp8 = (k_bf16.float() * k_scale_inv).to(fp8_dtype)
    v_fp8 = (v.float() * v_scale_inv).to(fp8_dtype)
    return k_fp8, v_fp8


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("batch_size", BATCH_SIZES)
def test_correctness(dtype, shape, num_heads, batch_size):
    qk_nope, qk_rope, v_head = shape

    torch.manual_seed(0)
    k_nope = torch.randn((batch_size, num_heads, qk_nope), dtype=dtype, device=DEVICE)
    k_pe = torch.randn((batch_size, 1, qk_rope), dtype=dtype, device=DEVICE)
    v = torch.randn((batch_size, num_heads, v_head), dtype=dtype, device=DEVICE)

    k_scale_inv = 0.7
    v_scale_inv = 1.3

    k_fp8, v_fp8 = mla_kv_pack_quantize_fp8(
        k_nope, k_pe, v, k_scale_inv=k_scale_inv, v_scale_inv=v_scale_inv
    )

    k_ref, v_ref = _ref(k_nope, k_pe, v, k_scale_inv, v_scale_inv, torch.float8_e4m3fn)

    torch.testing.assert_close(k_fp8.float(), k_ref.float(), rtol=1e-2, atol=0.5)
    torch.testing.assert_close(v_fp8.float(), v_ref.float(), rtol=1e-2, atol=0.5)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_strided_inputs(dtype):
    s, h = 16, 32
    qk_nope, qk_rope, v_head = 128, 64, 128

    full = torch.randn(
        (s, h, qk_nope * 2), dtype=dtype, device=DEVICE, requires_grad=False
    )
    k_nope = full[..., qk_nope:]
    assert k_nope.stride(-1) == 1

    k_pe = torch.randn((s, 1, qk_rope), dtype=dtype, device=DEVICE)
    v = torch.randn((s, h, v_head), dtype=dtype, device=DEVICE)

    k_fp8, v_fp8 = mla_kv_pack_quantize_fp8(k_nope, k_pe, v)
    k_ref, v_ref = _ref(k_nope, k_pe, v, 1.0, 1.0, torch.float8_e4m3fn)
    torch.testing.assert_close(k_fp8.float(), k_ref.float(), rtol=1e-2, atol=0.5)
    torch.testing.assert_close(v_fp8.float(), v_ref.float(), rtol=1e-2, atol=0.5)


def test_kpe_2d_accepted():
    s, h = 8, 16
    qk_nope, qk_rope, v_head = 128, 64, 128
    dtype = torch.bfloat16

    k_nope = torch.randn((s, h, qk_nope), dtype=dtype, device=DEVICE)
    k_pe = torch.randn((s, qk_rope), dtype=dtype, device=DEVICE)
    v = torch.randn((s, h, v_head), dtype=dtype, device=DEVICE)

    k_fp8, v_fp8 = mla_kv_pack_quantize_fp8(k_nope, k_pe, v)
    k_ref, v_ref = _ref(k_nope, k_pe.unsqueeze(1), v, 1.0, 1.0, torch.float8_e4m3fn)
    torch.testing.assert_close(k_fp8.float(), k_ref.float(), rtol=1e-2, atol=0.5)
    torch.testing.assert_close(v_fp8.float(), v_ref.float(), rtol=1e-2, atol=0.5)


@pytest.mark.parametrize("s", [4, 64])
def test_fp8_e4m3fn_saturation_no_nan(s):
    h, qk_nope, qk_rope, v_head = 8, 128, 64, 128
    k_nope = torch.full((s, h, qk_nope), 600.0, dtype=torch.bfloat16, device=DEVICE)
    k_pe = torch.full((s, 1, qk_rope), -600.0, dtype=torch.bfloat16, device=DEVICE)
    v = torch.full((s, h, v_head), 1000.0, dtype=torch.bfloat16, device=DEVICE)

    k_fp8, v_fp8 = mla_kv_pack_quantize_fp8(
        k_nope, k_pe, v, fp8_dtype=torch.float8_e4m3fn, enable_pdl=False
    )
    assert not k_fp8.float().isnan().any().item()
    assert not v_fp8.float().isnan().any().item()
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    assert torch.all(k_fp8[..., :qk_nope].float() == fp8_max)
    assert torch.all(k_fp8[..., qk_nope:].float() == -fp8_max)
    assert torch.all(v_fp8.float() == fp8_max)


def test_fp8_e5m2_saturation_no_inf():
    s, h, qk_nope, qk_rope, v_head = 4, 4, 128, 64, 128
    k_nope = torch.full((s, h, qk_nope), 65000.0, dtype=torch.bfloat16, device=DEVICE)
    k_pe = torch.full((s, qk_rope), -65000.0, dtype=torch.bfloat16, device=DEVICE)
    v = torch.full((s, h, v_head), 65000.0, dtype=torch.bfloat16, device=DEVICE)

    k_fp8, v_fp8 = mla_kv_pack_quantize_fp8(
        k_nope,
        k_pe,
        v,
        k_scale_inv=2.0,
        v_scale_inv=2.0,
        fp8_dtype=torch.float8_e5m2,
        enable_pdl=False,
    )
    assert not k_fp8.float().isinf().any().item()
    assert not v_fp8.float().isinf().any().item()


@pytest.mark.parametrize("s", [4, 64])
def test_non_power_of_two_head_dims(s):
    h, qk_nope, qk_rope, v_head = 4, 192, 48, 96
    k_nope = torch.randn((s, h, qk_nope), dtype=torch.bfloat16, device=DEVICE)
    k_pe = torch.randn((s, 1, qk_rope), dtype=torch.bfloat16, device=DEVICE)
    v = torch.randn((s, h, v_head), dtype=torch.bfloat16, device=DEVICE)

    k_fp8, v_fp8 = mla_kv_pack_quantize_fp8(
        k_nope, k_pe, v, k_scale_inv=0.5, v_scale_inv=0.25, enable_pdl=False
    )
    k_ref, v_ref = _ref(k_nope, k_pe, v, 0.5, 0.25, torch.float8_e4m3fn)
    torch.testing.assert_close(k_fp8.float(), k_ref.float(), rtol=1e-2, atol=0.5)
    torch.testing.assert_close(v_fp8.float(), v_ref.float(), rtol=1e-2, atol=0.5)


def test_empty_inputs_no_launch():
    k_nope = torch.empty((0, 8, 128), dtype=torch.bfloat16, device=DEVICE)
    k_pe = torch.empty((0, 1, 64), dtype=torch.bfloat16, device=DEVICE)
    v = torch.empty((0, 8, 128), dtype=torch.bfloat16, device=DEVICE)
    k_fp8, v_fp8 = mla_kv_pack_quantize_fp8(k_nope, k_pe, v, enable_pdl=False)
    assert k_fp8.shape == (0, 8, 192)
    assert v_fp8.shape == (0, 8, 128)


def test_non_contiguous_output_rejected():
    k_nope = torch.randn((4, 4, 128), dtype=torch.bfloat16, device=DEVICE)
    k_pe = torch.randn((4, 1, 64), dtype=torch.bfloat16, device=DEVICE)
    v = torch.randn((4, 4, 128), dtype=torch.bfloat16, device=DEVICE)
    bad_k_out = torch.empty(
        (4, 192, 4), dtype=torch.float8_e4m3fn, device=DEVICE
    ).transpose(1, 2)
    with pytest.raises(AssertionError):
        mla_kv_pack_quantize_fp8(k_nope, k_pe, v, k_out=bad_k_out, enable_pdl=False)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
