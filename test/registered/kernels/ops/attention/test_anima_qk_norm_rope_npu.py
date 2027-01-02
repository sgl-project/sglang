# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU numerical and guard tests for Anima QK RMSNorm + split-half RoPE."""

from __future__ import annotations

import sys
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.attention import anima_qk_norm_rope_npu_triton as qk_npu
from sglang.kernels.ops.attention.anima_qk_norm_rope_npu_triton import (
    anima_qk_rmsnorm_rope_npu,
    can_use_anima_qk_rmsnorm_rope_npu,
)
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=45, suite="extra-b-test-1-npu-a3")


def _make_anima_rope(seq_len: int, device: torch.device):
    angles = torch.randn(seq_len, 64, device=device, dtype=torch.float32)
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos().contiguous(), angles.sin().contiguous()


def _eager_rms_norm(
    x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    xf = x.float()
    return (
        xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()
    ).to(x.dtype)


def _eager_anima_rope(q, k, cos, sin):
    c = cos[None, :, None, :]
    s = sin[None, :, None, :]
    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)
    return (
        (q.float() * c + torch.cat((-q2, q1), -1).float() * s).to(q.dtype),
        (k.float() * c + torch.cat((-k2, k1), -1).float() * s).to(k.dtype),
    )


def test_anima_qk_rmsnorm_rope_non_npu_guard():
    q = torch.randn(1, 32, 4, 128, dtype=torch.bfloat16)
    w = torch.randn(128, dtype=torch.bfloat16)
    cos, sin = _make_anima_rope(32, torch.device("cpu"))
    assert not can_use_anima_qk_rmsnorm_rope_npu(q, q, w, w, cos, sin)


@pytest.mark.skipif(not is_npu(), reason="NPU is required")
@pytest.mark.parametrize(
    "b,s,h,dtype",
    [
        (1, 1, 16, torch.bfloat16),
        (1, 32, 1, torch.bfloat16),
        (1, 64, 4, torch.float16),
        (1, 128, 8, torch.bfloat16),
        (1, 256, 16, torch.bfloat16),
        (1, 256, 16, torch.float16),
        (2, 128, 16, torch.bfloat16),
        (1, 96, 12, torch.bfloat16),
    ],
)
@torch.inference_mode()
def test_anima_qk_rmsnorm_rope_npu_parity(b, s, h, dtype):
    torch.manual_seed(42)
    device = torch.device("npu")
    q = torch.randn(b, s, h, 128, device=device, dtype=dtype)
    k = torch.randn(b, s, h, 128, device=device, dtype=dtype)
    wq = torch.randn(128, device=device, dtype=dtype)
    wk = torch.randn(128, device=device, dtype=dtype)
    cos, sin = _make_anima_rope(s, device)

    ref_q, ref_k = _eager_anima_rope(
        _eager_rms_norm(q, wq, 1e-6), _eager_rms_norm(k, wk, 1e-6), cos, sin
    )
    out_q, out_k = anima_qk_rmsnorm_rope_npu(q, k, wq, wk, cos, sin, eps=1e-6)
    assert out_q.shape == ref_q.shape and out_q.dtype == ref_q.dtype
    assert out_k.shape == ref_k.shape and out_k.dtype == ref_k.dtype
    atol = 3e-2 if dtype == torch.bfloat16 else 5e-3
    rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out_q.cpu(), ref_q.cpu(), atol=atol, rtol=rtol)
    torch.testing.assert_close(out_k.cpu(), ref_k.cpu(), atol=atol, rtol=rtol)


@pytest.mark.skipif(not is_npu(), reason="NPU is required")
def test_anima_qk_rmsnorm_rope_npu_guards_and_capture_isolation():
    device = torch.device("npu")
    q = torch.randn(1, 32, 4, 128, device=device, dtype=torch.bfloat16)
    w = torch.randn(128, device=device, dtype=torch.bfloat16)
    cos, sin = _make_anima_rope(32, device)

    assert not can_use_anima_qk_rmsnorm_rope_npu(torch._neg_view(q), q, w, w, cos, sin)
    with torch.enable_grad():
        qg = q.detach().clone().requires_grad_(True)
        assert not can_use_anima_qk_rmsnorm_rope_npu(qg, q, w, w, cos, sin)
    with patch.object(qk_npu.torch_npu, "get_npu_format", return_value=29):
        assert not can_use_anima_qk_rmsnorm_rope_npu(q, q, w, w, cos, sin)

    saved_specs = set(qk_npu._WARMED_SPECS)
    try:
        with torch.inference_mode():
            qk_npu._WARMED_SPECS.clear()
            anima_qk_rmsnorm_rope_npu(q, q, w, w, cos, sin, eps=1e-6)
            dev_idx = qk_npu._npu_device_index(q.device)
            warmed = list(qk_npu._WARMED_SPECS)
            assert len(warmed) == 1
            qk_npu._WARMED_SPECS.clear()
            for spec_key in warmed:
                qk_npu._WARMED_SPECS.add((spec_key[0], dev_idx + 1, *spec_key[2:]))
            with patch.object(
                torch.npu, "is_current_stream_capturing", return_value=True
            ):
                assert not can_use_anima_qk_rmsnorm_rope_npu(q, q, w, w, cos, sin)
    finally:
        qk_npu._WARMED_SPECS.clear()
        qk_npu._WARMED_SPECS.update(saved_specs)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
