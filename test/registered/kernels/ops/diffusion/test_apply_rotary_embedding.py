"""apply_rotary_embedding matches the native RoPE on strided 4D Q/K views.

Guards last-dim slices (`stride(-1) != 1`) and multi-batch sequence slices
such as `q[:, :S]` whose batch stride is larger than `S * H * D`.
"""

import sys

import pytest
import torch
from sglang.kernels.ops.diffusion import apply_rotary_embedding
from sglang.kernels.ops.diffusion.common.fallback_torch import (
    apply_rotary_embedding_native,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# backend-specific: HIP Triton launch of apply_rotary_embedding on strided Q/K views
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DEVICE = "cuda"
BATCH, SEQ, HEADS, HEAD_DIM = 2, 16, 8, 64
DTYPES = (torch.bfloat16, torch.float16, torch.float32)
LAYOUTS = ("contiguous", "last_dim_strided", "cfg_slice", "combined")
TOLERANCES = {
    torch.float32: (1e-5, 1e-5),
    torch.float16: (1e-3, 1e-3),
    torch.bfloat16: (1e-2, 8e-2),
}


def _make_input(layout: str, dtype: torch.dtype) -> torch.Tensor:
    if layout == "contiguous":
        x = torch.randn(BATCH, SEQ, HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
        assert x.is_contiguous()
        return x
    if layout == "last_dim_strided":
        x = torch.randn(
            BATCH, SEQ, HEADS, HEAD_DIM * 2, device=DEVICE, dtype=dtype
        )[..., ::2]
        assert x.shape == (BATCH, SEQ, HEADS, HEAD_DIM)
        assert x.stride(-1) == 2
        return x
    if layout == "cfg_slice":
        packed = torch.randn(BATCH, SEQ * 2, HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
        x = packed[:, :SEQ]
        assert x.shape == (BATCH, SEQ, HEADS, HEAD_DIM)
        assert x.stride(0) > SEQ * HEADS * HEAD_DIM
        assert x.stride(-1) == 1
        return x
    if layout == "combined":
        packed = torch.randn(
            BATCH, SEQ * 2, HEADS, HEAD_DIM * 2, device=DEVICE, dtype=dtype
        )
        x = packed[:, :SEQ, :, ::2]
        assert x.shape == (BATCH, SEQ, HEADS, HEAD_DIM)
        assert x.stride(0) > SEQ * HEADS * HEAD_DIM
        assert x.stride(-1) == 2
        return x
    raise ValueError(layout)


def _make_cos_sin(
    interleaved: bool, full_width: bool, dtype: torch.dtype, strided: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    width = HEAD_DIM if full_width else HEAD_DIM // 2
    if strided:
        packed_cos = torch.randn(SEQ, width * 2, device=DEVICE, dtype=dtype)
        packed_sin = torch.randn(SEQ, width * 2, device=DEVICE, dtype=dtype)
        cos, sin = packed_cos[:, ::2], packed_sin[:, ::2]
        assert cos.stride(-1) == 2
    else:
        cos = torch.randn(SEQ, width, device=DEVICE, dtype=dtype)
        sin = torch.randn(SEQ, width, device=DEVICE, dtype=dtype)
    if not interleaved:
        assert cos.shape[-1] == HEAD_DIM // 2
    return cos, sin


def _assert_matches_native(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool
) -> None:
    actual = apply_rotary_embedding(x, cos, sin, interleaved)
    expected = apply_rotary_embedding_native(x, cos, sin, interleaved)
    assert actual.shape == x.shape
    rtol, atol = TOLERANCES[x.dtype]
    torch.testing.assert_close(actual.float(), expected.float(), rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("interleaved", [False, True])
def test_apply_rotary_embedding_matches_native_strided_layouts(
    dtype: torch.dtype, layout: str, interleaved: bool
) -> None:
    torch.manual_seed(1)
    x = _make_input(layout, dtype)
    # Half-width tables are valid for both flags; full-width tables are only
    # consumed when interleaved=True (native slices every other frequency).
    cos, sin = _make_cos_sin(interleaved, full_width=False, dtype=dtype, strided=False)
    _assert_matches_native(x, cos, sin, interleaved)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_apply_rotary_embedding_full_width_interleaved_tables(
    dtype: torch.dtype, layout: str
) -> None:
    torch.manual_seed(2)
    x = _make_input(layout, dtype)
    cos, sin = _make_cos_sin(True, full_width=True, dtype=dtype, strided=False)
    _assert_matches_native(x, cos, sin, True)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("interleaved", [False, True])
def test_apply_rotary_embedding_strided_cos_sin(
    dtype: torch.dtype, interleaved: bool
) -> None:
    torch.manual_seed(3)
    x = _make_input("cfg_slice", dtype)
    cos, sin = _make_cos_sin(interleaved, full_width=False, dtype=dtype, strided=True)
    _assert_matches_native(x, cos, sin, interleaved)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("interleaved", [False, True])
def test_apply_rotary_embedding_3d_tokens_heads_dim(
    dtype: torch.dtype, interleaved: bool
) -> None:
    torch.manual_seed(4)
    x = torch.randn(SEQ, HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    packed = torch.randn(SEQ * 2, HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    x_sliced = packed[:SEQ]
    cos, sin = _make_cos_sin(interleaved, full_width=False, dtype=dtype, strided=False)
    _assert_matches_native(x, cos, sin, interleaved)
    _assert_matches_native(x_sliced, cos, sin, interleaved)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
