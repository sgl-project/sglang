"""The swizzled MXFP8 quantizer against ``flashinfer.mxfp8_quantize``: payload and
the swizzled E8M0 scale buffer, padding included, byte for byte."""

import sys

import pytest
import torch

from sglang.kernels.ops.quantization.mxfp8_quantize_swizzled import (
    _MAX_K_V8,
)
from sglang.kernels.ops.quantization.mxfp8_quantize_swizzled import (
    _jit_module as _mxfp8_jit_module,
)
from sglang.kernels.ops.quantization.mxfp8_quantize_swizzled import (
    can_use_mxfp8_quantize_swizzled,
)
from sglang.kernels.ops.quantization.mxfp8_quantize_swizzled import (
    is_supported_arch as _is_mxfp8_jit_supported_arch,
)
from sglang.kernels.ops.quantization.mxfp8_quantize_swizzled import (
    mxfp8_quantize_swizzled as mxfp8_quantize_swizzled_jit,
)
from sglang.kernels.ops.quantization.mxfp8_swizzled_triton import (
    can_use_mxfp8_swizzled,
    mxfp8_quantize_swizzled,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.mxfp8 import assert_matches_flashinfer_mxfp8

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

ROWS, HIDDEN = 333, 5376  # rows and scale columns both need padding


def test_quantize_swizzled_is_byte_exact() -> None:
    g = torch.Generator(device="cuda").manual_seed(1)
    x = (torch.randn((ROWS, HIDDEN), device="cuda", generator=g) * 3).to(torch.bfloat16)
    x[0, :32] = 0  # an all-zero block takes the minimum exponent
    assert can_use_mxfp8_swizzled(x)
    assert_matches_flashinfer_mxfp8(mxfp8_quantize_swizzled(x), x)


def test_predicates_reject_unsupported_input() -> None:
    assert not can_use_mxfp8_swizzled(
        torch.randn(4, 64, device="cuda", dtype=torch.float16)
    )


@pytest.mark.parametrize("m,k", [(1, 128), (129, 6144), (512, 2048)])
def test_jit_mxfp8_quantize_swizzled_parity_and_padding(m: int, k: int) -> None:
    if not torch.cuda.is_available() or not _is_mxfp8_jit_supported_arch():
        pytest.skip("Requires SM100/SM103")
    from flashinfer import mxfp8_quantize as flashinfer_ref

    torch.manual_seed(247 + m)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    assert can_use_mxfp8_quantize_swizzled(x, True, 32)
    out = torch.empty((m, k), dtype=torch.float8_e4m3fn, device="cuda")
    scales = torch.full(
        (((m + 127) // 128) * 128 * (k // 32),), 0xA5, dtype=torch.uint8, device="cuda"
    )
    _mxfp8_jit_module().run(x, out, scales)
    q_ref, s_ref = flashinfer_ref(x, True, backend="cuda")
    assert torch.equal(out.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(scales, s_ref.view(torch.uint8).reshape(-1))


def test_jit_mxfp8_quantize_swizzled_edge_values_and_bounds() -> None:
    if not torch.cuda.is_available() or not _is_mxfp8_jit_supported_arch():
        pytest.skip("Requires SM100/SM103")
    from flashinfer import mxfp8_quantize as flashinfer_ref

    x = torch.zeros((4, 1024), device="cuda", dtype=torch.bfloat16)
    x[0, 32:64] = torch.tensor(2**-130, dtype=torch.bfloat16)
    x[0, 64:96], x[0, 96:128], x[0, 128:160], x[1, :] = (
        float("inf"),
        -float("inf"),
        float("nan"),
        448.0,
    )
    q_got, s_got = mxfp8_quantize_swizzled_jit(x)
    q_cuda, s_cuda = flashinfer_ref(x, True, backend="cuda")
    finite = torch.isfinite(x)
    assert torch.equal(s_got, s_cuda.view(torch.uint8).reshape(-1))
    assert torch.equal(
        q_got.view(torch.uint8)[finite], q_cuda.view(torch.uint8)[finite]
    )
    assert (q_got.view(torch.uint8)[~finite] == 0x7F).all()

    x_wide = torch.empty((1, _MAX_K_V8 + 128), device="cuda", dtype=torch.bfloat16)
    assert not can_use_mxfp8_quantize_swizzled(x_wide, True, 32)
    with pytest.raises(ValueError):
        mxfp8_quantize_swizzled_jit(x_wide)
    out_s = torch.empty((1, 128), device="cuda", dtype=torch.float8_e4m3fn)
    with pytest.raises(RuntimeError):
        _mxfp8_jit_module().run(
            x[:1, :128].contiguous(),
            out_s,
            torch.empty((100,), device="cuda", dtype=torch.uint8),
        )


def test_jit_mxfp8_quant_dual_nonfinite() -> None:
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    from sglang.kernels.ops.gemm.mxfp8_quant_dual import (
        can_use_mxfp8_quant_dual,
        mxfp8_quant_dual,
    )

    x = torch.ones((4, 128), dtype=torch.bfloat16, device="cuda")
    if not can_use_mxfp8_quant_dual(x):
        pytest.skip("Requires SM100/SM103")
    x[0] = float("nan")
    x[1] = float("inf")
    x[2] = float("-inf")
    q, scales_linear, scales_swizzled = mxfp8_quant_dual(x)
    assert scales_linear.tolist() == [
        [255] * 4,
        [254] * 4,
        [254] * 4,
        [119] * 4,
    ]
    swizzled = scales_swizzled.view(torch.uint8)
    assert [swizzled[r * 16 : r * 16 + 4].tolist() for r in range(4)] == [
        [255] * 4,
        [254] * 4,
        [254] * 4,
        [119] * 4,
    ]
    q_bytes = q.view(torch.uint8)
    assert (q_bytes[2, :] == 0x7F).all()
    assert (q_bytes[0, :] == 0x7F).all()
    assert (q_bytes[1, :] == 0x7F).all()
    assert (q_bytes[3, :] == 0x78).all()

    x = torch.ones((1, 128), dtype=torch.bfloat16, device="cuda")
    x[0, :32] = float("nan")
    q, scales_linear, scales_swizzled = mxfp8_quant_dual(x)
    assert scales_linear.tolist() == [[255, 119, 119, 119]]
    assert scales_swizzled.view(torch.uint8)[:4].tolist() == [255, 119, 119, 119]
    q_bytes = q.view(torch.uint8)
    assert (q_bytes[0, :32] == 0x7F).all()
    assert (q_bytes[0, 32:] == 0x78).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
