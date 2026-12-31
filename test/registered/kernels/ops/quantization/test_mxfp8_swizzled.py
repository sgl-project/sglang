"""The swizzled MXFP8 quantizer against ``flashinfer.mxfp8_quantize``: payload and
the swizzled E8M0 scale buffer, padding included, byte for byte. All-NaN blocks
store E8M0 NaN ``0xFF``; Inf blocks store ``254``; finite blocks keep the
ROUND_UP scale."""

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
_E8M0_NAN = 255
_E8M0_INF = 254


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


def _unswizzle_e8m0(scales: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    n_groups = k // 32
    n_col_blocks = (n_groups + 3) // 4
    r = torch.arange(rows, device=scales.device)[:, None]
    c = torch.arange(n_groups, device=scales.device)[None, :]
    off = (
        ((r // 128) * n_col_blocks + c // 4) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + (c % 4)
    )
    return scales[off]


def _finite_e8m0_from_amax(amax: torch.Tensor) -> torch.Tensor:
    """ROUND_UP E8M0 byte of a finite block amax, matching the Triton helper."""
    bits = amax.float().contiguous().view(torch.int32)
    exp = (bits >> 23) & 0xFF
    e0 = exp - 135
    thr = (((e0 + 135) << 23) | 0x600000).view(torch.float32)
    e = torch.maximum(e0 + (amax.float() > thr).to(torch.int32), e0.new_full((), -127))
    return (e + 127).to(torch.uint8)


def _finite_payload(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    scale_i = scale.to(torch.int32)
    inv = ((254 - scale_i) << 23).view(torch.float32)
    inv = torch.where(
        (scale_i == 0) | (scale_i >= _E8M0_NAN), torch.zeros_like(inv), inv
    )
    q = x.float().view(*scale.shape, 32) * inv[..., None]
    return q.reshape_as(x).to(torch.float8_e4m3fn)


@pytest.mark.parametrize(
    "fill,expected_scale",
    [
        (float("inf"), _E8M0_INF),
        (float("-inf"), _E8M0_INF),
        (float("nan"), _E8M0_NAN),
    ],
)
def test_nonfinite_blocks_store_cuda_scales(fill: float, expected_scale: int) -> None:
    # Pre-fix, Inf/NaN amax used FP32 exponent 255 and emitted finite scale 247.
    x = torch.ones((2, 64), device="cuda", dtype=torch.bfloat16)
    x[0, 0] = fill
    x[1, 32:] = fill
    _, scales = mxfp8_quantize_swizzled(x)
    got = _unswizzle_e8m0(scales, rows=2, k=64)
    if fill != fill:
        # Mixed NaN may drop out of tl.max; an all-NaN block still stores 255.
        assert got[1, 1].item() == _E8M0_NAN
    else:
        assert got[0, 0].item() == expected_scale
        assert got[1, 1].item() == expected_scale
    finite = _finite_e8m0_from_amax(torch.ones((), device="cuda"))
    assert got[0, 1].item() == finite.item()
    assert got[1, 0].item() == finite.item()


def test_finite_edge_blocks_keep_round_up_scales() -> None:
    x = torch.ones((3, 128), device="cuda", dtype=torch.bfloat16)
    x[0, :32] = 0
    x[0, 32:64] = torch.finfo(torch.bfloat16).tiny
    x[1, :32] = torch.finfo(torch.bfloat16).max
    x[1, 32:64] = 448
    x[2] = -3.5
    q, scales = mxfp8_quantize_swizzled(x)
    amax = x.float().view(3, 4, 32).abs().amax(dim=-1)
    expected = _finite_e8m0_from_amax(amax)
    got = _unswizzle_e8m0(scales, rows=3, k=128)
    assert torch.equal(got, expected)
    assert (got < _E8M0_NAN).all()
    assert torch.equal(q.view(torch.uint8), _finite_payload(x, got).view(torch.uint8))

    # Finite neighbors stay bit-exact when another block in the row is non-finite.
    mixed = x.clone()
    mixed[2, 0] = float("inf")
    q_mixed, scales_mixed = mxfp8_quantize_swizzled(mixed)
    got_mixed = _unswizzle_e8m0(scales_mixed, rows=3, k=128)
    assert got_mixed[2, 0].item() == _E8M0_INF
    assert torch.equal(got_mixed[2, 1:], got[2, 1:])
    assert torch.equal(q_mixed[2, 32:].view(torch.uint8), q[2, 32:].view(torch.uint8))
    assert torch.equal(got_mixed[:2], got[:2])
    assert torch.equal(q_mixed[:2].view(torch.uint8), q[:2].view(torch.uint8))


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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
