"""Unit tests for FlashInfer RoPE dtype gating in rotary_embedding.utils."""

from unittest import mock

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.rotary_embedding import utils as rope_utils


class _FakeCudaTensor(torch.Tensor):
    """CPU tensor subclass reporting is_cuda=True for dispatch-guard unit tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def is_cuda(self) -> bool:
        return True


def _build_cos_sin_cache(
    seq_len: int, rope_dim: int, dtype: torch.dtype
) -> torch.Tensor:
    torch.manual_seed(42)
    angles = torch.randn(seq_len, rope_dim // 2, dtype=dtype)
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)


def _fp64_reference_rope(
    x: torch.Tensor, cos_sin_cache: torch.Tensor, *, is_neox: bool
) -> torch.Tensor:
    rope_dim = cos_sin_cache.shape[-1]
    half_dim = rope_dim // 2
    seq_len = x.shape[1]
    cos = cos_sin_cache[:seq_len, :half_dim].to(torch.float64).unsqueeze(0).unsqueeze(2)
    sin = cos_sin_cache[:seq_len, half_dim:].to(torch.float64).unsqueeze(0).unsqueeze(2)
    x64 = x.to(torch.float64)
    out = x64.clone()
    if is_neox:
        x1 = x64[..., :half_dim]
        x2 = x64[..., half_dim:rope_dim]
        out[..., :half_dim] = x1 * cos - x2 * sin
        out[..., half_dim:rope_dim] = x2 * cos + x1 * sin
    else:
        x1 = x64[..., :rope_dim:2]
        x2 = x64[..., 1:rope_dim:2]
        out[..., :rope_dim:2] = x1 * cos - x2 * sin
        out[..., 1:rope_dim:2] = x2 * cos + x1 * sin
    return out.to(x.dtype)


@pytest.mark.parametrize("is_neox", [False, True])
def test_fp32_inputs_skip_flashinfer_and_match_fp64_reference(
    monkeypatch, is_neox: bool
):
    torch.manual_seed(42)
    bsz, seq_len, num_heads, head_dim = 1, 16, 4, 128
    q = _FakeCudaTensor(
        torch.randn(bsz, seq_len, num_heads, head_dim, dtype=torch.float32)
    )
    k = _FakeCudaTensor(
        torch.randn(bsz, seq_len, num_heads, head_dim, dtype=torch.float32)
    )
    cache = _FakeCudaTensor(
        _build_cos_sin_cache(seq_len, head_dim, dtype=torch.float32)
    )

    fake_flashinfer = mock.Mock(
        side_effect=AssertionError("FlashInfer must not be called for FP32 inputs")
    )
    monkeypatch.setattr(rope_utils, "flashinfer_apply_rope_inplace", fake_flashinfer)

    q_out, k_out = rope_utils.apply_flashinfer_rope_qk_inplace(
        q, k, cache, is_neox=is_neox
    )

    fake_flashinfer.assert_not_called()
    assert q_out.dtype == torch.float32
    assert k_out.dtype == torch.float32
    torch.testing.assert_close(
        q_out, _fp64_reference_rope(q, cache, is_neox=is_neox), rtol=1e-6, atol=1e-6
    )
    torch.testing.assert_close(
        k_out, _fp64_reference_rope(k, cache, is_neox=is_neox), rtol=1e-6, atol=1e-6
    )


def test_mismatched_16bit_dtypes_skip_flashinfer(monkeypatch):
    torch.manual_seed(0)
    bsz, seq_len, num_heads, head_dim = 1, 8, 2, 64
    q = _FakeCudaTensor(
        torch.randn(bsz, seq_len, num_heads, head_dim, dtype=torch.float16)
    )
    k = _FakeCudaTensor(
        torch.randn(bsz, seq_len, num_heads, head_dim, dtype=torch.bfloat16)
    )
    cache = _FakeCudaTensor(
        _build_cos_sin_cache(seq_len, head_dim, dtype=torch.float32)
    )

    fake_flashinfer = mock.Mock(
        side_effect=AssertionError(
            "FlashInfer must not be called when q.dtype != k.dtype"
        )
    )
    monkeypatch.setattr(rope_utils, "flashinfer_apply_rope_inplace", fake_flashinfer)

    q_out, k_out = rope_utils.apply_flashinfer_rope_qk_inplace(
        q, k, cache, is_neox=False
    )

    fake_flashinfer.assert_not_called()
    assert q_out.dtype == torch.float16
    assert k_out.dtype == torch.bfloat16


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_matching_16bit_cuda_inputs_still_dispatch_to_flashinfer(
    monkeypatch, dtype: torch.dtype
):
    torch.manual_seed(0)
    bsz, seq_len, num_heads, head_dim = 1, 8, 2, 64
    q = _FakeCudaTensor(torch.randn(bsz, seq_len, num_heads, head_dim, dtype=dtype))
    k = _FakeCudaTensor(torch.randn(bsz, seq_len, num_heads, head_dim, dtype=dtype))
    cache = _FakeCudaTensor(
        _build_cos_sin_cache(seq_len, head_dim, dtype=torch.float32)
    )

    fake_flashinfer = mock.Mock()
    monkeypatch.setattr(rope_utils, "flashinfer_apply_rope_inplace", fake_flashinfer)

    q_out, k_out = rope_utils.apply_flashinfer_rope_qk_inplace(
        q, k, cache, is_neox=False
    )

    fake_flashinfer.assert_called_once()
    assert q_out.shape == q.shape
    assert k_out.shape == k.shape
