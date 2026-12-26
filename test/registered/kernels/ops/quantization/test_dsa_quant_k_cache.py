"""All-zero and tiny BF16 NoPE tiles must stay finite and keep zero lanes at 0."""

import sys

import pytest
import torch

from sglang.kernels.ops.quantization.dsa_quant_k_cache import (
    quantize_k_cache,
    quantize_k_cache_separate,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.dsa_k_cache_reference import _quantize_k_cache_ref

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")

_DIM_NOPE = 512
_DIM_ROPE = 64
_TILE = 128
_FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
_BF16_TINY = torch.finfo(torch.bfloat16).tiny
_BF16_SUBNORMAL = 2.0**-133
_TINY_VALUES = (1e-38, 1e-37, _BF16_TINY, _BF16_SUBNORMAL, 2.0**-126)


def _pack_cache(k_nope: torch.Tensor, k_rope: torch.Tensor) -> torch.Tensor:
    return torch.cat([k_nope, k_rope], dim=-1).view(1, k_nope.shape[0], 1, -1)


def _unpack_packed(packed: torch.Tensor, dim_nope: int = _DIM_NOPE):
    rows = packed.reshape(-1, packed.shape[-1])
    num_tiles = dim_nope // _TILE
    nope_q = rows[:, :dim_nope]
    scales = (
        rows[:, dim_nope : dim_nope + num_tiles * 4].contiguous().view(torch.float32)
    )
    rope = rows[:, dim_nope + num_tiles * 4 :].contiguous().view(torch.bfloat16)
    return nope_q, scales, rope


def _ue8m0_scale(scale: torch.Tensor) -> torch.Tensor:
    bits = torch.clamp(scale, min=1e-4).view(torch.int32)
    exponent = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    return (exponent << 23).view(torch.float32)


def _assert_finite_fp8(nope_q: torch.Tensor):
    values = nope_q.float()
    assert torch.isfinite(values).all()


def _zero_nope_rope(num_tokens: int):
    k_nope = torch.zeros(num_tokens, _DIM_NOPE, dtype=torch.bfloat16, device="cuda")
    k_rope = torch.zeros(num_tokens, _DIM_ROPE, dtype=torch.bfloat16, device="cuda")
    return k_nope, k_rope


def _assert_matches_ref(k_nope, k_rope, nope_q, scales, rope):
    ref_q, ref_s, ref_rope = _unpack_packed(
        _quantize_k_cache_ref(_pack_cache(k_nope, k_rope))
    )
    assert torch.equal(nope_q.view(torch.uint8), ref_q.view(torch.uint8))
    torch.testing.assert_close(scales, ref_s, atol=0, rtol=0)
    assert torch.equal(rope, ref_rope)


@pytest.mark.parametrize("scale_ue8m0", [False, True])
@pytest.mark.parametrize("fill", [0.0, -0.0])
def test_all_zero_tiles_store_finite_zeros(scale_ue8m0, fill):
    """A fully zero (or negative-zero) BF16 tile must not become +448, NaN, or Inf."""
    k_nope, k_rope = _zero_nope_rope(4)
    k_nope.fill_(fill)
    packed = quantize_k_cache(_pack_cache(k_nope, k_rope), scale_ue8m0=scale_ue8m0)
    nope_q, scales, rope = _unpack_packed(packed)

    _assert_finite_fp8(nope_q)
    assert torch.equal(nope_q.float(), torch.zeros_like(nope_q.float()))
    assert torch.equal(rope, k_rope)
    if scale_ue8m0:
        torch.testing.assert_close(
            scales, _ue8m0_scale(torch.zeros_like(scales)), atol=0, rtol=0
        )
    else:
        assert torch.equal(scales, torch.zeros_like(scales))
        _assert_matches_ref(k_nope, k_rope, nope_q, scales, rope)


@pytest.mark.parametrize("scale_ue8m0", [False, True])
@pytest.mark.parametrize("tiny", _TINY_VALUES)
def test_tiny_tiles_keep_zero_lanes_and_match_reference(scale_ue8m0, tiny):
    """Sparse tiny tiles must keep padded zeros at 0 instead of the tile absmax."""
    k_nope, k_rope = _zero_nope_rope(3)
    k_nope[0, 0] = tiny
    k_nope[1, 0] = -tiny
    k_nope[2, :_TILE] = tiny
    k_nope[2, 1] = 0
    packed = quantize_k_cache(_pack_cache(k_nope, k_rope), scale_ue8m0=scale_ue8m0)
    nope_q, scales, rope = _unpack_packed(packed)
    q = nope_q.float()
    zero_lanes = k_nope == 0

    _assert_finite_fp8(nope_q)
    assert torch.equal(q[zero_lanes], torch.zeros_like(q[zero_lanes]))
    dequant = q * scales.repeat_interleave(_TILE, dim=-1)
    assert torch.equal(dequant[zero_lanes], torch.zeros_like(dequant[zero_lanes]))

    if scale_ue8m0:
        raw_scale = k_nope.float().view(3, -1, _TILE).abs().amax(dim=-1) / _FP8_MAX
        torch.testing.assert_close(scales, _ue8m0_scale(raw_scale), atol=0, rtol=0)
    else:
        assert q[0, 0].item() == _FP8_MAX
        assert q[1, 0].item() == -_FP8_MAX
        _assert_matches_ref(k_nope, k_rope, nope_q, scales, rope)
        torch.testing.assert_close(
            scales[:, 0],
            k_nope[:, :_TILE].float().abs().amax(dim=-1) / _FP8_MAX,
            atol=0,
            rtol=0,
        )


@pytest.mark.parametrize("scale_ue8m0", [False, True])
def test_mixed_normal_and_zero_tiles_match_reference(scale_ue8m0):
    """Zero tiles packed beside ordinary tiles must not leak +448 into the zeros."""
    torch.manual_seed(0)
    k_nope, k_rope = _zero_nope_rope(4)
    k_nope[1] = torch.randn(_DIM_NOPE, dtype=torch.bfloat16, device="cuda")
    k_nope[2, 0] = _BF16_TINY
    k_nope[3] = torch.linspace(-2, 2, _DIM_NOPE, device="cuda", dtype=torch.bfloat16)
    k_rope[1] = torch.randn(_DIM_ROPE, dtype=torch.bfloat16, device="cuda")

    packed = quantize_k_cache(_pack_cache(k_nope, k_rope), scale_ue8m0=scale_ue8m0)
    nope_q, scales, rope = _unpack_packed(packed)
    q = nope_q.float()

    _assert_finite_fp8(nope_q)
    assert torch.equal(q[0], torch.zeros(_DIM_NOPE, device=q.device))
    assert torch.equal(q[2, 1:_TILE], torch.zeros(_TILE - 1, device=q.device))
    assert torch.equal(rope, k_rope)

    if scale_ue8m0:
        raw_scale = k_nope.float().view(4, -1, _TILE).abs().amax(dim=-1) / _FP8_MAX
        torch.testing.assert_close(scales, _ue8m0_scale(raw_scale), atol=0, rtol=0)
    else:
        _assert_matches_ref(k_nope, k_rope, nope_q, scales, rope)


def test_separate_quant_matches_packed_path_on_zero_and_tiny_tiles():
    """The split NoPE/RoPE writer shares the same kernel and must keep the same zeros."""
    k_nope, k_rope = _zero_nope_rope(3)
    k_nope[1, 0] = _BF16_TINY
    k_nope[2] = 1.0
    packed = quantize_k_cache(_pack_cache(k_nope, k_rope), scale_ue8m0=False)
    nope_part, rope_part = quantize_k_cache_separate(k_nope, k_rope, scale_ue8m0=False)
    packed_bytes = packed.reshape(3, -1).view(torch.uint8)
    separate_bytes = torch.cat([nope_part.squeeze(1), rope_part.squeeze(1)], dim=-1)
    assert torch.equal(packed_bytes, separate_bytes)

    nope_q, scales, _ = _unpack_packed(packed)
    _assert_finite_fp8(nope_q)
    assert torch.equal(nope_q[0].float(), torch.zeros(_DIM_NOPE, device="cuda"))
    assert nope_q[1, 1].float().item() == 0.0
    assert scales[0, 0].item() == 0.0


def test_normal_tiles_still_match_reference():
    """Ordinary BF16 tiles keep the reference absmax scale and FP8 payload."""
    torch.manual_seed(7)
    k_nope = torch.randn(8, _DIM_NOPE, dtype=torch.bfloat16, device="cuda")
    k_rope = torch.randn(8, _DIM_ROPE, dtype=torch.bfloat16, device="cuda")
    packed = quantize_k_cache(_pack_cache(k_nope, k_rope), scale_ue8m0=False)
    nope_q, scales, rope = _unpack_packed(packed)

    _assert_finite_fp8(nope_q)
    _assert_matches_ref(k_nope, k_rope, nope_q, scales, rope)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
