"""Regression tests for MiniMax-M2 serial QK-RMSNorm Triton kernels."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="1-gpu-small")

if not torch.cuda.is_available():
    pytest.skip("CUDA is required", allow_module_level=True)

import triton  # noqa: E402

from sglang.srt.models.minimax_m2 import (  # noqa: E402
    rms_apply_serial,
    rms_sumsq_serial,
    rmsnorm_sumsq_kernel_serial,
)

DEVICE = "cuda"
DTYPE = torch.bfloat16
EPS = 1e-5
# (B - 1) * D1 == 2**31, past signed INT32_MAX for the last-row pointer offset.
_OVERFLOW_B = 524289
_OVERFLOW_D1 = 4096
_OVERFLOW_D2 = 1024


def _rms_ref(
    x: torch.Tensor, weight: torch.Tensor, tp_world: int = 1, eps: float = EPS
) -> torch.Tensor:
    x_f = x.float()
    inv_rms = torch.rsqrt(
        x_f.pow(2).sum(dim=-1, keepdim=True) / x.shape[-1] / tp_world + eps
    )
    return (x_f * inv_rms * weight.float()).to(x.dtype)


def _sum_sq_ref(x: torch.Tensor) -> torch.Tensor:
    return x.float().pow(2).sum(dim=-1)


def _require_free_vram(need_bytes: int) -> None:
    free, _ = torch.cuda.mem_get_info()
    if free < need_bytes + (1 << 30):
        pytest.skip(
            f"needs {need_bytes / 2**30:.1f} GiB of free GPU memory "
            f"({free / 2**30:.1f} GiB free)"
        )


def _row_filled(batch: int, dim: int) -> torch.Tensor:
    # Distinct per-row constants so a wrapped last-row offset cannot match by accident.
    rows = (torch.arange(batch, device=DEVICE, dtype=torch.int32) % 17) + 1
    return rows[:, None].to(DTYPE).expand(batch, dim).contiguous()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@torch.inference_mode()
def test_serial_rmsnorm_int64_row_offset_overflow():
    """Large-B serial sum-of-squares must address the last row without wrapping."""
    B, D1, D2 = _OVERFLOW_B, _OVERFLOW_D1, _OVERFLOW_D2
    assert (B - 1) * D1 >= 2**31
    elem = torch.tensor([], dtype=DTYPE).element_size()
    _require_free_vram(B * (D1 + D2) * elem + 2 * B * 4)

    x1 = _row_filled(B, D1)
    x2 = _row_filled(B, D2)
    sum_sq = torch.empty((2, B), dtype=torch.float32, device=DEVICE)

    rmsnorm_sumsq_kernel_serial[(B,)](
        x1,
        x2,
        x1.stride(0),
        x2.stride(0),
        sum_sq,
        B,
        D1,
        D2,
        BLOCK_SIZE1=triton.next_power_of_2(D1),
        BLOCK_SIZE2=triton.next_power_of_2(D2),
    )
    torch.cuda.synchronize()

    for row in (0, B // 2, B - 1):
        torch.testing.assert_close(
            sum_sq[0, row], _sum_sq_ref(x1[row]), atol=1e-3, rtol=1e-3
        )
        torch.testing.assert_close(
            sum_sq[1, row], _sum_sq_ref(x2[row]), atol=1e-3, rtol=1e-3
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@torch.inference_mode()
def test_serial_rmsnorm_strided_input_contiguous_output():
    """Row-strided Q/K views must write dense RMSNorm outputs."""
    torch.manual_seed(0)
    B, D1, D2 = 16, 64, 32
    pad1, pad2 = 8, 8
    base1 = torch.randn(B, D1 + pad1, device=DEVICE, dtype=DTYPE)
    base2 = torch.randn(B, D2 + pad2, device=DEVICE, dtype=DTYPE)
    x1 = base1[:, :D1]
    x2 = base2[:, :D2]
    assert x1.stride(0) > D1 and x2.stride(0) > D2
    assert not x1.is_contiguous() and not x2.is_contiguous()

    w1 = torch.randn(D1, device=DEVICE, dtype=DTYPE)
    w2 = torch.randn(D2, device=DEVICE, dtype=DTYPE)

    sum_sq = rms_sumsq_serial(x1, x2)
    out1, out2 = rms_apply_serial(x1, x2, w1, w2, sum_sq, tp_world=1, eps=EPS)
    torch.cuda.synchronize()

    assert out1.is_contiguous() and out2.is_contiguous()
    assert out1.stride(0) == D1 and out2.stride(0) == D2

    x1_c = x1.contiguous()
    x2_c = x2.contiguous()
    sum_sq_c = rms_sumsq_serial(x1_c, x2_c)
    ref1, ref2 = rms_apply_serial(x1_c, x2_c, w1, w2, sum_sq_c, tp_world=1, eps=EPS)

    torch.testing.assert_close(sum_sq[:B], sum_sq_c[:B], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(
        sum_sq[B : 2 * B], sum_sq_c[B : 2 * B], atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(out1, ref1, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out2, ref2, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out1, _rms_ref(x1_c, w1), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out2, _rms_ref(x2_c, w2), atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@torch.inference_mode()
def test_serial_rmsnorm_contiguous_baseline():
    """Contiguous Q/K serial RMSNorm matches the fp32 reference."""
    torch.manual_seed(1)
    B, D1, D2 = 32, 128, 64
    x1 = torch.randn(B, D1, device=DEVICE, dtype=DTYPE)
    x2 = torch.randn(B, D2, device=DEVICE, dtype=DTYPE)
    w1 = torch.randn(D1, device=DEVICE, dtype=DTYPE)
    w2 = torch.randn(D2, device=DEVICE, dtype=DTYPE)

    sum_sq = rms_sumsq_serial(x1, x2)
    out1, out2 = rms_apply_serial(x1, x2, w1, w2, sum_sq, tp_world=1, eps=EPS)
    torch.cuda.synchronize()

    torch.testing.assert_close(sum_sq[:B], _sum_sq_ref(x1), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(sum_sq[B : 2 * B], _sum_sq_ref(x2), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out1, _rms_ref(x1, w1), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out2, _rms_ref(x2, w2), atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
