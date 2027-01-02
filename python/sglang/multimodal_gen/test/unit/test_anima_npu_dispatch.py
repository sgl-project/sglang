# SPDX-License-Identifier: Apache-2.0
"""Runtime dispatch tests for Anima DiT Ascend NPU kernel integration."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.attention import anima_qk_norm_rope_npu_triton as qk_npu
from sglang.kernels.ops.layernorm import anima_gated_resnorm_npu_triton as gres_npu
from sglang.srt.utils import is_npu


def _make_anima_rope(seq_len: int, device: torch.device):
    angles = torch.randn(seq_len, 64, device=device, dtype=torch.float32)
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos().contiguous(), angles.sin().contiguous()


@pytest.mark.skipif(not is_npu(), reason="NPU is required")
@torch.inference_mode()
def test_anima_model_dispatch_gates_and_hooks():
    from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )
    from sglang.multimodal_gen.runtime.models.dits import anima as anima_dit

    torch.manual_seed(7)
    device = torch.device("npu")
    dtype = torch.bfloat16

    exact_batch = SimpleNamespace(sampling_params=SimpleNamespace(quality="exact"))
    lossless_batch = SimpleNamespace(
        sampling_params=SimpleNamespace(quality="lossless")
    )

    q = torch.randn(1, 64, 4, 128, device=device, dtype=dtype)
    k = torch.randn(1, 64, 4, 128, device=device, dtype=dtype)
    cos, sin = _make_anima_rope(64, device)
    attn_obj = SimpleNamespace(
        norm_q=RMSNorm(128, eps=1e-6).to(device=device, dtype=dtype),
        norm_k=RMSNorm(128, eps=1e-6).to(device=device, dtype=dtype),
    )

    hits = {"qk": 0, "gres": 0}
    orig_qk = qk_npu.anima_qk_rmsnorm_rope_npu
    orig_gres = gres_npu.anima_gated_resnorm_npu

    def _spy_qk(*a, **kw):
        hits["qk"] += 1
        return orig_qk(*a, **kw)

    def _spy_gres(*a, **kw):
        hits["gres"] += 1
        return orig_gres(*a, **kw)

    with (
        patch.object(qk_npu, "anima_qk_rmsnorm_rope_npu", side_effect=_spy_qk),
        patch.object(gres_npu, "anima_gated_resnorm_npu", side_effect=_spy_gres),
        patch.object(gres_npu, "_A5_MIN_GRES_ROWS", 64),
        patch.object(gres_npu, "_A2_MIN_GRES_ROWS", 64),
    ):
        with set_forward_context(0, None, forward_batch=exact_batch):
            assert not anima_dit._anima_npu_lossless_fusions_enabled()
            ref_q, ref_k = anima_dit.AnimaAttention._norm_rope(attn_obj, q, k, cos, sin)
            assert hits["qk"] == 0

        with (
            patch.dict(os.environ, {"SGLANG_ENABLE_DETERMINISTIC_INFERENCE": "1"}),
            set_forward_context(0, None, forward_batch=lossless_batch),
        ):
            assert not anima_dit._anima_npu_lossless_fusions_enabled()
            anima_dit.AnimaAttention._norm_rope(attn_obj, q, k, cos, sin)
            assert hits["qk"] == 0

        with set_forward_context(0, None, forward_batch=lossless_batch):
            assert anima_dit._anima_npu_lossless_fusions_enabled()
            out_q, out_k = anima_dit.AnimaAttention._norm_rope(attn_obj, q, k, cos, sin)
            assert hits["qk"] == 1
            torch.testing.assert_close(out_q.cpu(), ref_q.cpu(), atol=3e-2, rtol=2e-2)
            torch.testing.assert_close(out_k.cpu(), ref_k.cpu(), atol=3e-2, rtol=2e-2)

        handle = torch.nn.modules.module.register_module_forward_hook(
            lambda m, i, o: None
        )
        try:
            with set_forward_context(0, None, forward_batch=lossless_batch):
                anima_dit.AnimaAttention._norm_rope(attn_obj, q, k, cos, sin)
                assert hits["qk"] == 1
        finally:
            handle.remove()

        norm_mod = anima_dit.AnimaAdaLayerNorm(2048, 256, gated=True).to(
            device=device, dtype=dtype
        )
        norm_mod.eval()
        res = torch.randn(1, 64, 2048, device=device, dtype=dtype)
        upd = torch.randn(1, 64, 2048, device=device, dtype=dtype)
        gate = torch.randn(1, 1, 2048, device=device, dtype=dtype) * 0.1
        vals = (
            torch.randn(1, 1, 2048, device=device, dtype=dtype) * 0.1,
            torch.randn(1, 1, 2048, device=device, dtype=dtype) * 0.1,
            torch.randn(1, 1, 2048, device=device, dtype=dtype) * 0.1,
        )

        with set_forward_context(0, None, forward_batch=exact_batch):
            ref_x, ref_res, ref_ng = anima_dit._residual_then_norm(
                norm_mod, res, upd, gate, None, None, vals
            )
            assert hits["gres"] == 0

        with set_forward_context(0, None, forward_batch=lossless_batch):
            out_x, out_res, out_ng = anima_dit._residual_then_norm(
                norm_mod, res, upd, gate, None, None, vals
            )
            assert hits["gres"] == 1
            assert torch.equal(out_res.cpu(), ref_res.cpu())
            assert out_ng is ref_ng
            torch.testing.assert_close(out_x.cpu(), ref_x.cpu(), atol=2e-2, rtol=2e-2)

            norm_out_mod = anima_dit.AnimaAdaLayerNorm(2048, 256, gated=False).to(
                device=device, dtype=dtype
            )
            norm_out_mod.eval()
            out_x2, out_res2, out_ng2 = anima_dit._residual_then_norm(
                norm_out_mod, res, upd, gate, None, None, vals[:2]
            )
            assert hits["gres"] == 2
            assert out_ng2 is None
            assert torch.equal(out_res2.cpu(), ref_res.cpu())
            torch.testing.assert_close(out_x2.cpu(), ref_x.cpu(), atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
