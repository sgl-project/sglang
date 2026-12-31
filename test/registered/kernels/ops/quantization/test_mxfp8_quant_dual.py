"""Byte-exact parity tests for the SM100/SM103 dual-layout MXFP8 quantizer.

Validates ``mxfp8_quant_dual`` across all three dispatch paths (Blackwell
256-bit ``v16``, 128-bit ``v8``, and the 128x128 tile fallback), padded
swizzled-scale zeroing, alignment fallbacks, and edge values against
``flashinfer.mxfp8_quantize``.
"""

import sys

import pytest
import torch

from sglang.kernels.ops.gemm.mxfp8_quant_dual import (
    _jit_module as _mxfp8_dual_jit_module,
)
from sglang.kernels.ops.gemm.mxfp8_quant_dual import (
    can_use_mxfp8_quant_dual,
    is_supported_arch,
    mxfp8_quant_dual,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


def _skip_if_unsupported() -> None:
    if not torch.cuda.is_available() or not is_supported_arch():
        pytest.skip("Requires SM100/SM103")


def _assert_matches_flashinfer(
    x: torch.Tensor,
    q_got: torch.Tensor,
    scales_lin_got: torch.Tensor,
    scales_swiz_got: torch.Tensor,
) -> None:
    from flashinfer import mxfp8_quantize as flashinfer_ref

    # Clone to a 512B-aligned buffer for the reference when testing 16B-aligned x slices.
    x_ref = x.clone()
    q_ref_swiz, s_ref_swiz = flashinfer_ref(x_ref, True, backend="cuda")
    q_ref_lin, s_ref_lin = flashinfer_ref(x_ref, False, backend="cuda")
    assert torch.equal(q_got.view(torch.uint8), q_ref_swiz.view(torch.uint8))
    assert torch.equal(q_got.view(torch.uint8), q_ref_lin.view(torch.uint8))
    assert torch.equal(
        scales_lin_got, s_ref_lin.view(torch.uint8).reshape(scales_lin_got.shape)
    )
    assert torch.equal(scales_swiz_got, s_ref_swiz.view(torch.uint8).reshape(-1))


@pytest.mark.parametrize(
    "m,k",
    [
        (1, 128),  # v8 path + heavy row padding
        (15, 256),  # v8 boundary (m < 16)
        (16, 128),  # v16 boundary (m == 16)
        (129, 6144),  # v16 multi-tile + non-multiple rows
        (512, 4096),  # v16 large batch
    ],
)
def test_mxfp8_quant_dual_parity_and_padding(m: int, k: int) -> None:
    _skip_if_unsupported()
    torch.manual_seed(301 + m + k)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    assert can_use_mxfp8_quant_dual(x)

    # Pre-poison the padded swizzled scale buffer so zero-padding is verified.
    padded_m = ((m + 127) // 128) * 128
    q_out = torch.empty((m, k), dtype=torch.float8_e4m3fn, device="cuda")
    scales_lin = torch.full((m, k // 32), 0x5A, dtype=torch.uint8, device="cuda")
    scales_swiz = torch.full(
        (padded_m * (k // 32),), 0xA5, dtype=torch.uint8, device="cuda"
    )
    _mxfp8_dual_jit_module().run(x, q_out, scales_lin, scales_swiz)
    _assert_matches_flashinfer(x, q_out, scales_lin, scales_swiz)

    q_wrap, lin_wrap, swiz_wrap = mxfp8_quant_dual(x)
    assert torch.equal(q_wrap.view(torch.uint8), q_out.view(torch.uint8))
    assert torch.equal(lin_wrap, scales_lin)
    assert torch.equal(swiz_wrap, scales_swiz)


@pytest.mark.parametrize(
    "m,k,x_offset_elems,q_offset_elems",
    [
        (64, 256, 8, 0),  # 16B-aligned x (not 32B) -> v8 fallback
        (512, 256, 8, 0),  # 16B-aligned x + m >= 512 -> 128x128 tile fallback
        (64, 256, 0, 8),  # 8B-aligned q_out (not 16B) -> v8 fallback
    ],
)
def test_mxfp8_quant_dual_alignment_fallbacks(
    m: int, k: int, x_offset_elems: int, q_offset_elems: int
) -> None:
    _skip_if_unsupported()
    torch.manual_seed(700 + m + x_offset_elems + q_offset_elems)
    x_buf = torch.randn((m * k + x_offset_elems,), device="cuda", dtype=torch.bfloat16)
    x = x_buf[x_offset_elems : x_offset_elems + m * k].view(m, k)
    assert x.data_ptr() % 16 == 0
    if x_offset_elems:
        assert x.data_ptr() % 32 != 0

    q_buf = torch.empty(
        (m * k + q_offset_elems,), device="cuda", dtype=torch.float8_e4m3fn
    )
    q_out = q_buf[q_offset_elems : q_offset_elems + m * k].view(m, k)
    assert q_out.data_ptr() % 8 == 0
    if q_offset_elems:
        assert q_out.data_ptr() % 16 != 0

    padded_m = ((m + 127) // 128) * 128
    scales_lin = torch.full((m, k // 32), 0x5A, dtype=torch.uint8, device="cuda")
    scales_swiz = torch.full(
        (padded_m * (k // 32),), 0xA5, dtype=torch.uint8, device="cuda"
    )
    _mxfp8_dual_jit_module().run(x, q_out, scales_lin, scales_swiz)
    _assert_matches_flashinfer(x, q_out, scales_lin, scales_swiz)


def test_mxfp8_quant_dual_edge_values_and_predicates() -> None:
    _skip_if_unsupported()
    from flashinfer import mxfp8_quantize as flashinfer_ref

    x = torch.zeros((20, 512), device="cuda", dtype=torch.bfloat16)
    x[0, 32:64] = torch.tensor(2**-130, dtype=torch.bfloat16)
    x[0, 64:96] = float("inf")
    x[0, 96:128] = -float("inf")
    x[0, 128:160] = float("nan")
    x[1, :] = 448.0
    x[16, :] = -448.0

    q_got, lin_got, swiz_got = mxfp8_quant_dual(x)
    q_ref_swiz, s_ref_swiz = flashinfer_ref(x, True, backend="cuda")
    _, s_ref_lin = flashinfer_ref(x, False, backend="cuda")

    finite = torch.isfinite(x)
    assert torch.equal(lin_got, s_ref_lin.view(torch.uint8).reshape(lin_got.shape))
    assert torch.equal(swiz_got, s_ref_swiz.view(torch.uint8).reshape(-1))
    assert torch.equal(
        q_got.view(torch.uint8)[finite], q_ref_swiz.view(torch.uint8)[finite]
    )
    assert (q_got.view(torch.uint8)[~finite] == 0x7F).all()

    assert not can_use_mxfp8_quant_dual(
        torch.empty((16, 128), device="cuda", dtype=torch.float16)
    )
    assert not can_use_mxfp8_quant_dual(
        torch.empty((16, 96), device="cuda", dtype=torch.bfloat16)
    )
    assert not can_use_mxfp8_quant_dual(
        torch.empty((16, 256), device="cuda", dtype=torch.bfloat16)[:, :128]
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
