# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU numerical and guard tests for Anima gated residual + LayerNorm."""

from __future__ import annotations

import sys
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.layernorm import anima_gated_resnorm_npu_triton as gres_npu
from sglang.kernels.ops.layernorm.anima_gated_resnorm_npu_triton import (
    anima_gated_resnorm_npu,
    can_use_anima_gated_resnorm_npu,
)
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=45, suite="extra-b-test-1-npu-a3")


def _eager_anima_gresln(res, upd, gate, scale, shift, eps: float = 1e-6):
    res_out = res + gate * upd
    norm_x = F.layer_norm(res_out, (res.shape[-1],), None, None, eps)
    out = norm_x * (1 + scale) + shift
    return out, res_out


def test_anima_gated_resnorm_non_npu_guard():
    r = torch.randn(1, 32, 2048, dtype=torch.bfloat16)
    m = torch.randn(1, 1, 2048, dtype=torch.bfloat16)
    assert not can_use_anima_gated_resnorm_npu(r, r, m, m, m, min_rows=1)


@pytest.mark.skipif(not is_npu(), reason="NPU is required")
@pytest.mark.parametrize(
    "b,s,dtype,mod_shape",
    [
        (1, 1, torch.bfloat16, (1, 1, 2048)),
        (1, 64, torch.bfloat16, (1, 1, 2048)),
        (1, 128, torch.float16, (1, 1, 2048)),
        (2, 64, torch.bfloat16, (2, 1, 2048)),
        (2, 96, torch.float16, (2, 2048)),
        (1, 33, torch.bfloat16, (2048,)),
    ],
)
@torch.inference_mode()
def test_anima_gated_resnorm_npu_parity(b, s, dtype, mod_shape):
    torch.manual_seed(43)
    device = torch.device("npu")
    res = torch.randn(b, s, 2048, device=device, dtype=dtype)
    upd = torch.randn(b, s, 2048, device=device, dtype=dtype)
    mod3 = torch.randn(mod_shape[:-1] + (3 * 2048,), device=device, dtype=dtype) * 0.1
    shift, scale, gate = mod3.chunk(3, dim=-1)

    g_b = gate.view(b if gate.shape[0] == b else 1, 1, 2048) if gate.ndim != 1 else gate
    sc_b = (
        scale.view(b if scale.shape[0] == b else 1, 1, 2048)
        if scale.ndim != 1
        else scale
    )
    sh_b = (
        shift.view(b if shift.shape[0] == b else 1, 1, 2048)
        if shift.ndim != 1
        else shift
    )
    ref_out, ref_res = _eager_anima_gresln(res, upd, g_b, sc_b, sh_b, eps=1e-6)
    out, res_out = anima_gated_resnorm_npu(
        res, upd, gate, scale, shift, eps=1e-6, min_rows=1
    )

    assert torch.equal(res_out.cpu(), ref_res.cpu())
    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    rtol = atol
    torch.testing.assert_close(out.cpu(), ref_out.cpu(), atol=atol, rtol=rtol)


@pytest.mark.skipif(not is_npu(), reason="NPU is required")
@torch.inference_mode()
def test_anima_gated_resnorm_large_mean_fp64_stability():
    torch.manual_seed(99)
    device = torch.device("npu")
    res = (
        1000.0 + 0.01 * torch.randn(1, 32, 2048, device=device, dtype=torch.float32)
    ).to(torch.bfloat16)
    upd = torch.zeros_like(res)
    gate = torch.zeros(1, 1, 2048, device=device, dtype=torch.bfloat16)
    scale = torch.randn(1, 1, 2048, device=device, dtype=torch.bfloat16) * 0.1
    shift = torch.randn(1, 1, 2048, device=device, dtype=torch.bfloat16) * 0.1

    r64 = res.cpu().double()
    m64 = r64.mean(dim=-1, keepdim=True)
    v64 = ((r64 - m64) ** 2).mean(dim=-1, keepdim=True)
    n64 = ((r64 - m64) * torch.rsqrt(v64 + 1e-6)).to(torch.bfloat16).double()
    ref = (n64 * (1.0 + scale.cpu().double()) + shift.cpu().double()).to(torch.bfloat16)
    out, res_out = anima_gated_resnorm_npu(
        res, upd, gate, scale, shift, eps=1e-6, min_rows=1
    )
    assert torch.isfinite(out).all()
    assert torch.equal(res_out.cpu(), res.cpu())
    torch.testing.assert_close(out.cpu(), ref, atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(not is_npu(), reason="NPU is required")
def test_anima_gated_resnorm_npu_guards_and_capture_isolation():
    device = torch.device("npu")
    r = torch.randn(1, 32, 2048, device=device, dtype=torch.bfloat16)
    m = torch.randn(1, 1, 2048, device=device, dtype=torch.bfloat16)

    assert not can_use_anima_gated_resnorm_npu(
        torch._neg_view(r), r, m, m, m, min_rows=1
    )
    with torch.enable_grad():
        rg = r.detach().clone().requires_grad_(True)
        assert not can_use_anima_gated_resnorm_npu(rg, r, m, m, m, min_rows=1)
    with patch.object(gres_npu.torch_npu, "get_npu_format", return_value=29):
        assert not can_use_anima_gated_resnorm_npu(r, r, m, m, m, min_rows=1)

    saved_specs = set(gres_npu._WARMED_SPECS)
    try:
        with torch.inference_mode():
            gres_npu._WARMED_SPECS.clear()
            anima_gated_resnorm_npu(r, r, m, m, m, eps=1e-6, min_rows=1)
            dev_idx = gres_npu._npu_device_index(r.device)
            warmed = list(gres_npu._WARMED_SPECS)
            assert len(warmed) == 1
            gres_npu._WARMED_SPECS.clear()
            for spec_key in warmed:
                gres_npu._WARMED_SPECS.add((spec_key[0], dev_idx + 1, *spec_key[2:]))
            with patch.object(
                torch.npu, "is_current_stream_capturing", return_value=True
            ):
                assert not can_use_anima_gated_resnorm_npu(r, r, m, m, m, min_rows=1)
    finally:
        gres_npu._WARMED_SPECS.clear()
        gres_npu._WARMED_SPECS.update(saved_specs)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
