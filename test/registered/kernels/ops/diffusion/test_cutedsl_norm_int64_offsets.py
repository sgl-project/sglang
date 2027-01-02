"""CuTe-DSL fused norm+scale/shift must use 64-bit strides.

``to_fake_cute_args`` declared every non-last stride as ``cute.sym_int()`` (32-bit).
The row offset ``b * stride_b + s * stride_s`` was then formed in 32 bits, and it
wrapped once ``(b * S + s) * D >= 2**31``. For Wan 14B (D=5120) that is from
0-based row index 419,431 on (2**31 / 5120 = 419,430.4); one request for six
81-frame 720p videos (S=75,600 each) has 453,600 rows.

The CUDA cases use that shape, B=6 and S=75,600. Each stride fits in int32 there,
but the row offsets of the last batch (b=5) do not from its row 41,431 on
(5 * 75,600 + 41,431 = 419,431). Both CuTe-DSL ops build their fake tensors with
this helper, so both are tested.
"""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def test_fake_strides_are_64_bit():
    cute = pytest.importorskip("cutlass.cute")
    from sglang.kernels.ops.diffusion.norm.cutedsl_utils import to_fake_cute_args

    fake = to_fake_cute_args(torch.empty(2, 3, 512, dtype=torch.bfloat16))
    for st in fake.stride[:-1]:
        assert isinstance(st, cute.typing.SymInt) and st.width == 64, repr(st)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_rows_past_int32_elements():
    pytest.importorskip("cutlass.cute")
    if torch.cuda.mem_get_info()[0] < 11 * (1 << 30):
        pytest.skip("needs ~11 GiB free")
    from sglang.kernels.ops.diffusion import fused_norm_scale_shift

    B, S, D, tail = 6, 75600, 5120, 4  # six 81-frame 720p Wan videos
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(0)
    x = torch.full((B, S, D), 0.5, dtype=torch.bfloat16, device=dev)
    x[-1, -tail:] = torch.randn(tail, D, generator=g, device=dev).bfloat16()
    zero = torch.zeros(D, dtype=torch.bfloat16, device=dev)
    y = fused_norm_scale_shift(x, None, None, zero, zero, "rms", 1e-5)
    xt = x[-1, -tail:].float()
    ref = xt * torch.rsqrt(xt.pow(2).mean(-1, keepdim=True) + 1e-5)
    torch.testing.assert_close(y[-1, -tail:].float(), ref, atol=0.05, rtol=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_residual_rows_past_int32_elements():
    pytest.importorskip("cutlass.cute")
    if torch.cuda.mem_get_info()[0] < 21 * (1 << 30):
        pytest.skip("needs ~21 GiB free")
    from sglang.kernels.ops.diffusion import fused_scale_residual_norm_scale_shift

    B, S, D, tail = 6, 75600, 5120, 4
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(0)
    residual = torch.full((B, S, D), 0.25, dtype=torch.bfloat16, device=dev)
    x = torch.full((B, S, D), 0.25, dtype=torch.bfloat16, device=dev)
    x[-1, -tail:] = torch.randn(tail, D, generator=g, device=dev).bfloat16()
    zero = torch.zeros(D, dtype=torch.bfloat16, device=dev)
    y, residual_out = fused_scale_residual_norm_scale_shift(
        residual, x, None, None, None, zero, zero, "rms", 1e-5
    )
    rt = residual[-1, -tail:].float() + x[-1, -tail:].float()
    ref = rt * torch.rsqrt(rt.pow(2).mean(-1, keepdim=True) + 1e-5)
    torch.testing.assert_close(
        residual_out[-1, -tail:].float(), rt, atol=0.02, rtol=0.01
    )
    torch.testing.assert_close(y[-1, -tail:].float(), ref, atol=0.05, rtol=0.02)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
