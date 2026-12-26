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


@pytest.mark.parametrize("s", [5, 17])  # Partial row tiles in v0 and v1_flat.
def test_non_power_of_two_head_dims(s):
    h = 4
    dtype = torch.bfloat16
    fp8 = torch.float8_e4m3fn
    k_nope = torch.randn((s, h, 192), dtype=dtype, device=DEVICE)
    k_pe = torch.randn((s, 1, 48), dtype=dtype, device=DEVICE)
    v = torch.randn((s, h, 96), dtype=dtype, device=DEVICE)

    # Leave padding after each head to check that only logical columns are written.
    k_buf = torch.zeros((s, h, 256), dtype=fp8, device=DEVICE)
    v_buf = torch.zeros((s, h, 128), dtype=fp8, device=DEVICE)
    mla_kv_pack_quantize_fp8(
        k_nope, k_pe, v, k_out=k_buf[..., :240], v_out=v_buf[..., :96]
    )

    k_ref, v_ref = _ref(k_nope, k_pe, v, 1.0, 1.0, fp8)
    torch.testing.assert_close(
        k_buf.float(), torch.nn.functional.pad(k_ref.float(), (0, 16))
    )
    torch.testing.assert_close(
        v_buf.float(), torch.nn.functional.pad(v_ref.float(), (0, 32))
    )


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


@pytest.mark.parametrize("s", [4, 32])  # v0 and v1_flat
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16])
def test_e5m2_saturates_after_scaling(s, input_dtype):
    # SM90+ saturates natively. Run on SM80 to exercise the software conversion.
    dtype = torch.float8_e5m2
    limit = torch.finfo(dtype).max
    k_nope = torch.full((s, 4, 128), 32768.0, dtype=input_dtype, device=DEVICE)
    k_pe = torch.full((s, 64), -32768.0, dtype=input_dtype, device=DEVICE)
    v = -k_nope
    v[..., 1::2] = 1.0
    k_nope[..., 0] = 30720.0  # Scales to the E5M2 overflow midpoint (61440).
    k_pe[..., 0] = float("nan")
    v[..., 0] = float("inf")
    v[..., 1] = -float("inf")
    v[..., 3] = float("nan")

    k_out, v_out = mla_kv_pack_quantize_fp8(
        k_nope,
        k_pe,
        v,
        k_scale_inv=2.0,
        v_scale_inv=4.0,
        fp8_dtype=dtype,
        enable_pdl=False,
    )

    k = torch.cat((k_nope, k_pe[:, None, :].expand(-1, 4, -1)), dim=-1)
    torch.testing.assert_close(
        k_out.float(), (k.float() * 2.0).clamp(-limit, limit), equal_nan=True
    )
    torch.testing.assert_close(
        v_out.float(), (v.float() * 4.0).clamp(-limit, limit), equal_nan=True
    )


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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
