# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Hopper SM90 FA3 dispatch in MiniMax-H3 visual VAE attention."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.models.vaes import minimax_h3_vae_cuda_opt as opt


def _make_fake_attn():
    return SimpleNamespace(
        _sgl_fa3_failed=False,
        _sgl_cudnn_failed=False,
        attn=mock.MagicMock(return_value="fallback_attn"),
    )


def test_hopper_fa3_arch_and_version_guards(monkeypatch):
    opt._get_hopper_fa3_attention_fn.cache_clear()

    # Non-Hopper architectures must not select FA3.
    for cap in ((8, 0), (8, 9), (10, 0), (10, 3), (12, 0)):
        opt._get_hopper_fa3_attention_fn.cache_clear()
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0, c=cap: c)
        assert opt._get_hopper_fa3_attention_fn(0) is None

    # ROCm must not select FA3.
    opt._get_hopper_fa3_attention_fn.cache_clear()
    monkeypatch.setattr(torch.version, "hip", "6.3.0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0: (9, 0))
    assert opt._get_hopper_fa3_attention_fn(0) is None

    # Hopper SM90 with fa_ver != 3 must not select FA3.
    opt._get_hopper_fa3_attention_fn.cache_clear()
    monkeypatch.setattr(torch.version, "hip", None)
    with mock.patch(
        "sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn.fa_ver",
        2,
    ):
        assert opt._get_hopper_fa3_attention_fn(0) is None

    # Hopper SM90 with fa_ver == 3 returns flash_attn_varlen_func.
    opt._get_hopper_fa3_attention_fn.cache_clear()
    sentinel = object()
    with (
        mock.patch(
            "sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn.fa_ver",
            3,
        ),
        mock.patch(
            "sglang.kernels.ops.attention.flash_attention.flash_attn_varlen_func",
            sentinel,
        ),
    ):
        assert opt._get_hopper_fa3_attention_fn(0) is sentinel

    opt._get_hopper_fa3_attention_fn.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_can_use_hopper_fa3_shape_dtype_and_stride_guards():
    # Production H3 2-GPU & 1-GPU video tile batches (strided QKV chunk views).
    for batch_size, seq_len in ((14, 2053), (28, 2053), (1, 2053), (4, 1029)):
        for dtype in (torch.float16, torch.bfloat16):
            qkv = torch.empty(
                batch_size, seq_len, 32, 3 * 64, device="cuda", dtype=dtype
            )
            q, k, v = torch.chunk(qkv, 3, dim=-1)
            assert opt._can_use_hopper_fa3(q, k, v) is True

    # Small token counts stay on cuDNN SDPA.
    q_small = torch.empty(1, 512, 32, 64, device="cuda", dtype=torch.float16)
    assert opt._can_use_hopper_fa3(q_small, q_small, q_small) is False

    # FP32 stays off FA3.
    q_fp32 = torch.empty(14, 256, 32, 64, device="cuda", dtype=torch.float32)
    assert opt._can_use_hopper_fa3(q_fp32, q_fp32, q_fp32) is False

    # Non-unit last stride stays off FA3.
    q_nc = torch.empty(14, 256, 64, 32, device="cuda", dtype=torch.float16).transpose(
        -1, -2
    )
    assert opt._can_use_hopper_fa3(q_nc, q_nc, q_nc) is False

    # Head dim > 256 stays off FA3.
    q_big = torch.empty(14, 256, 4, 320, device="cuda", dtype=torch.float16)
    assert opt._can_use_hopper_fa3(q_big, q_big, q_big) is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fast_attention_latches_and_falls_back_to_cudnn_on_runtime_error(monkeypatch):
    attn = _make_fake_attn()
    q = torch.randn(4, 512, 32, 64, device="cuda", dtype=torch.float16)
    fa_calls = 0
    cudnn_calls = 0

    def failing_fa3(**kwargs):
        nonlocal fa_calls
        fa_calls += 1
        raise RuntimeError("synthetic FA3 failure")

    def fake_cudnn(self, query, key, value):
        nonlocal cudnn_calls
        cudnn_calls += 1
        return torch.zeros_like(query)

    monkeypatch.setattr(opt, "_get_hopper_fa3_attention_fn", lambda idx: failing_fa3)
    monkeypatch.setattr(opt, "_cudnn_attention", fake_cudnn)

    out1 = opt._fast_attention(attn, q, q, q)
    out2 = opt._fast_attention(attn, q, q, q)
    assert attn._sgl_fa3_failed is True
    assert fa_calls == 1
    assert cudnn_calls == 2
    assert out1.shape == q.shape and out2.shape == q.shape


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] != 9,
    reason="NVIDIA Hopper SM90 required",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch_size,seq_len", [(14, 2053), (1, 2053)])
def test_hopper_fa3_activates_and_matches_fp64_oracle(dtype, batch_size, seq_len):
    opt._get_hopper_fa3_attention_fn.cache_clear()
    assert opt._get_hopper_fa3_attention_fn(0) is not None

    torch.manual_seed(123)
    qkv = torch.randn(batch_size, seq_len, 32, 3 * 64, device="cuda", dtype=dtype) * 0.5
    q, k, v = torch.chunk(qkv, 3, dim=-1)
    attn = _make_fake_attn()

    with torch.no_grad():
        out_fa3 = opt._fast_attention(attn, q, k, v)
        out_cudnn = opt._cudnn_attention(attn, q, k, v)
        # Check FP64 oracle on first batch item to keep memory bounded.
        o64 = F.scaled_dot_product_attention(
            q[:1].transpose(1, 2).double(),
            k[:1].transpose(1, 2).double(),
            v[:1].transpose(1, 2).double(),
        ).transpose(1, 2)

    assert attn._sgl_fa3_failed is False
    assert out_fa3.shape == q.shape and out_fa3.dtype == dtype
    assert torch.isfinite(out_fa3).all()

    err_fa3 = out_fa3[:1].double() - o64
    err_cd = out_cudnn[:1].double() - o64
    rms_fa3 = err_fa3.pow(2).mean().sqrt().item()
    rms_cd = err_cd.pow(2).mean().sqrt().item()
    max_fa3 = err_fa3.abs().max().item()
    max_cd = err_cd.abs().max().item()
    assert rms_fa3 <= max(rms_cd * 1.15, 1e-6)
    assert max_fa3 <= max(max_cd * 1.25, 1e-5)
    assert abs(err_fa3.mean().item()) <= max(rms_fa3 * 0.1, 1e-6)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] != 9,
    reason="NVIDIA Hopper SM90 required",
)
def test_hopper_fa3_nan_inf_parity():
    torch.manual_seed(7)
    qkv = torch.randn(4, 512, 32, 3 * 64, device="cuda", dtype=torch.float16) * 0.5
    qkv[0, 3, 2, 5] = float("nan")
    qkv[1, 7, 4, 64 + 1] = float("inf")
    q, k, v = torch.chunk(qkv, 3, dim=-1)
    attn = _make_fake_attn()

    with torch.no_grad():
        out_fa3 = opt._fast_attention(attn, q, k, v)
        out_cudnn = opt._cudnn_attention(attn, q, k, v)

    assert torch.equal(torch.isnan(out_fa3), torch.isnan(out_cudnn))
    assert torch.equal(torch.isinf(out_fa3), torch.isinf(out_cudnn))
