import sys
from unittest.mock import patch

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


@pytest.fixture
def no_dispatch():
    # A zero-sized grid can succeed even if the wrapper tries to launch it.
    with patch(
        f"{mla_kv_pack_quantize_fp8.__module__}._pick_kernel",
        side_effect=AssertionError("unexpected kernel dispatch"),
    ):
        yield


@pytest.mark.parametrize("s,h", [(0, 4), (17, 0)])
@pytest.mark.parametrize("preallocate", [False, True])
def test_empty_inputs(s, h, preallocate, no_dispatch):
    fp8 = torch.float8_e5m2
    k_nope = torch.empty((s, h, 128), dtype=torch.bfloat16, device=DEVICE)
    k_pe = torch.empty((s, 1, 64), dtype=k_nope.dtype, device=DEVICE)
    v = torch.empty_like(k_nope)
    k_shape = (s, h, 192)
    k_out = torch.empty(k_shape, dtype=fp8, device=DEVICE) if preallocate else None
    v_out = torch.empty_like(v, dtype=fp8) if preallocate else None

    k_fp8, v_fp8 = mla_kv_pack_quantize_fp8(
        k_nope, k_pe, v, k_out=k_out, v_out=v_out, fp8_dtype=fp8
    )
    assert k_fp8.shape == k_shape and v_fp8.shape == v.shape
    assert k_fp8.dtype == v_fp8.dtype == fp8
    assert k_fp8.device == v_fp8.device == k_nope.device
    if preallocate:
        assert k_fp8 is k_out and v_fp8 is v_out


@pytest.mark.parametrize("name,width", [("k_out", 192), ("v_out", 128)])
@pytest.mark.parametrize("error", ["shape", "dtype", "stride", "device"])
def test_invalid_output(name, width, error, no_dispatch):
    k_nope = torch.empty((4, 2, 128), dtype=torch.bfloat16, device=DEVICE)
    k_pe = torch.empty((4, 64), dtype=k_nope.dtype, device=DEVICE)
    v = torch.empty_like(k_nope)
    shape = (4, 2, width)
    fp8 = torch.float8_e4m3fn
    if error == "shape":
        out = torch.empty((4, 2, width + 1), device=DEVICE, dtype=fp8)
    elif error == "dtype":
        out = torch.empty(shape, device=DEVICE, dtype=torch.float8_e5m2)
    elif error == "stride":
        out = torch.empty((4, 2, width * 2), device=DEVICE, dtype=fp8)[..., ::2]
    else:
        out = torch.empty(shape, device="cpu", dtype=fp8)

    with pytest.raises(ValueError, match=f"{name}.*{error}"):
        mla_kv_pack_quantize_fp8(k_nope, k_pe, v, **{name: out})


@pytest.mark.parametrize("s", [0, 17])
def test_invalid_v_out_before_k_allocation(s, no_dispatch):
    k_nope = torch.empty((s, 2, 128), dtype=torch.bfloat16, device=DEVICE)
    k_pe = torch.empty((s, 64), dtype=k_nope.dtype, device=DEVICE)
    v = torch.empty_like(k_nope)
    v_out = torch.empty((s, 2, 127), dtype=torch.float8_e4m3fn, device=DEVICE)
    with (
        patch.object(
            torch, "empty", side_effect=AssertionError("unexpected allocation")
        ),
        pytest.raises(ValueError, match="v_out.*shape"),
    ):
        mla_kv_pack_quantize_fp8(k_nope, k_pe, v, v_out=v_out)


@pytest.mark.parametrize("s", [4, 17])
def test_padded_outputs(s):
    k_nope = torch.randn((s, 2, 128), dtype=torch.bfloat16, device=DEVICE)
    k_pe = torch.randn((s, 64), dtype=k_nope.dtype, device=DEVICE)
    v = torch.randn_like(k_nope)
    fp8 = torch.float8_e4m3fn
    k_buf = torch.ones((s, 2, 208), device=DEVICE).to(fp8)
    v_buf = torch.ones((s, 2, 144), device=DEVICE).to(fp8)
    k_out, v_out = k_buf[..., :192], v_buf[..., :128]

    k_fp8, v_fp8 = mla_kv_pack_quantize_fp8(k_nope, k_pe, v, k_out=k_out, v_out=v_out)
    assert k_fp8 is k_out and v_fp8 is v_out
    k_ref, v_ref = _ref(k_nope, k_pe, v, 1.0, 1.0, fp8)
    for buf, ref in [(k_buf, k_ref), (v_buf, v_ref)]:
        torch.testing.assert_close(
            buf.float(), torch.nn.functional.pad(ref.float(), (0, 16), value=1.0)
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
