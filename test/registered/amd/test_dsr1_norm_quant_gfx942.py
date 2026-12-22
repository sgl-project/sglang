import os
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.layernorm import dsr1_norm_quant_gfx942 as D
from sglang.srt.layers.quantization import fp8_utils
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")

MS = (1, 2, 3, 7, 16, 17, 64, 100, 128, 255, 256)
EPS = 1e-6
OFF = {"SGLANG_ROCM_DSR1_NORM_QUANT_GFX942": "0"}


def _x(m, n, kind):
    x = torch.randn(m, n, device="cuda")
    if kind == "spiky":
        x[:, ::97] *= 300
        x[0, :128] = 0
    return x.bfloat16()


def _w(n, k):
    from aiter.ops.shuffle import shuffle_weight

    wq = (torch.randn(n, k, device="cuda") * 0.5).to(torch.float8_e4m3fnuz)
    ws = torch.rand(n // 128, k // 128, device="cuda") * 1e-2 + 1e-3
    return shuffle_weight(wq, (16, 16)), ws


def _linear(x, w, scale=None):
    return fp8_utils.aiter_w8a8_block_fp8_linear(
        x, w[0], [128, 128], w[1], input_scale=scale, bpreshuffled=True
    )


@unittest.skipUnless(
    torch.version.hip
    and fp8_utils._use_aiter_gfx942
    and torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx942"),
    "gfx942 (MI300X / MI325X) with AITER only",
)
class TestDsr1NormQuantGfx942(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_add_rmsnorm_quant(self):
        import aiter

        w_qkv_a = _w(2112, D.HIDDEN)
        norm_w = torch.rand(D.HIDDEN, device="cuda").bfloat16() + 0.5
        for m in MS:
            for kind in ("randn", "spiky"):
                x, res = _x(m, D.HIDDEN, kind), _x(m, D.HIDDEN, "randn")
                out, res_out = torch.empty_like(x), torch.empty_like(x)
                aiter.rmsnorm2d_fwd_with_add(out, x, res, res_out, norm_w, EPS)
                got = D.try_add_rmsnorm_quant(x, res, norm_w, EPS)
                self.assertIsNotNone(got, f"{m=}")
                (q, scale), r = got
                self.assertTrue(torch.equal(r, res_out), f"{m=} {kind}")
                ref = _linear(out, w_qkv_a)
                self.assertTrue(torch.equal(_linear(q, w_qkv_a, scale), ref), f"{m=}")

    def test_small_m_keeps_bf16_norm(self):
        from sglang.srt.layers.layer_boundary.residual import add_norm
        from sglang.srt.layers.layernorm import RMSNorm

        norm = RMSNorm(D.HIDDEN, EPS).to("cuda", torch.bfloat16)
        for m, smallm, quantized in ((1, 1, 0), (8, 1, 0), (9, 1, 1), (1, 0, 1)):
            x = _x(m, D.HIDDEN, "randn")
            env = {"SGLANG_ROCM_SMALLM_FP8_BS": str(smallm)}
            with torch.no_grad(), mock.patch.dict(os.environ, env):
                out, _ = add_norm._update_and_read_residual_dsr1_gfx942(
                    norm, x, x, None
                )
            self.assertEqual(isinstance(out, tuple), bool(quantized), f"{m=} {env}")

    def test_qk_rmsnorm_quant(self):
        from aiter.ops.enum import QuantType
        from aiter.ops.fused_qk_rmsnorm_group_quant import fused_qk_rmsnorm

        w_q_b = _w(3072, D.Q_LORA)
        wq = torch.rand(D.Q_LORA, device="cuda").bfloat16() + 0.5
        wk = torch.rand(D.KV_LORA, device="cuda").bfloat16() + 0.5
        for m in MS:
            for kind in ("randn", "spiky"):
                qkv = _x(m, D.QKV_LD, kind)
                q, k = qkv[:, : D.Q_LORA], qkv[:, D.Q_LORA : D.Q_LORA + D.KV_LORA]
                q_ref, k_ref = torch.empty_like(q), torch.empty_like(k)
                fused_qk_rmsnorm(
                    q_out_quantized=q_ref,
                    k_out=k_ref,
                    q=q,
                    q_weight=wq,
                    q_epsilon=EPS,
                    k=k,
                    k_weight=wk,
                    k_epsilon=EPS,
                    quant_type=QuantType.No,
                )
                got = D.try_qk_rmsnorm_quant(q, wq, k, wk, EPS)
                self.assertIsNotNone(got, f"{m=}")
                (q8, scale), k_out = got
                self.assertTrue(torch.equal(k_out, k_ref), f"{m=} {kind}")
                ref = _linear(q_ref, w_q_b)
                self.assertTrue(torch.equal(_linear(q8, w_q_b, scale), ref), f"{m=}")

    def test_dsa_keeps_aiter_path(self):
        proj = mock.Mock(aiter_bpreshuffled=True)
        proj.weight = _w(3072, D.Q_LORA)[0]
        proj.quant_method.weight_block_size = [128, 128]
        self.assertTrue(D.takes_quantized_input(proj, False))
        self.assertFalse(D.takes_quantized_input(proj, True))

    def test_attention_dp_reads_bf16(self):
        from sglang.srt.layers.layer_boundary.prepare import _no_quantized_read
        from sglang.srt.models.deepseek_v2 import DeepseekV2DecoderLayer

        for reads_quantized, want in ((True, "fp8_dsr1_gfx942"), (False, "")):
            layer = mock.Mock(_resolve_gfx95_quant_format=lambda: "fp8_dsr1_gfx942")
            layer.attn_boundary.reads_quantized.return_value = reads_quantized
            fmt = DeepseekV2DecoderLayer._attn_quant_format(layer, None)
            self.assertEqual(fmt, want)
            if not reads_quantized:
                _no_quantized_read(fmt, "_reduce_update_read_dp_gather")

    def test_fallback(self):
        w = torch.ones(D.HIDDEN, device="cuda").bfloat16()
        x = _x(4, D.HIDDEN, "randn")
        for bad_x, bad_r in (
            (_x(257, D.HIDDEN, "randn"), _x(257, D.HIDDEN, "randn")),
            (x.half(), x.half()),
            (_x(4, 4096, "randn"), _x(4, 4096, "randn")),
            (_x(4, 2 * D.HIDDEN, "randn")[:, ::2], x),
        ):
            self.assertIsNone(D.try_add_rmsnorm_quant(bad_x, bad_r, w, EPS))
        qkv = _x(4, D.QKV_LD, "randn")
        wq = torch.ones(D.Q_LORA, device="cuda").bfloat16()
        wk = torch.ones(D.KV_LORA, device="cuda").bfloat16()
        q, k = qkv[:, : D.Q_LORA], qkv[:, D.Q_LORA : D.Q_LORA + D.KV_LORA]
        self.assertIsNone(D.try_qk_rmsnorm_quant(q.contiguous(), wq, k, wk, EPS))
        with mock.patch.dict(os.environ, OFF):
            self.assertIsNone(D.try_add_rmsnorm_quant(x, x, w, EPS))
            self.assertIsNone(D.try_qk_rmsnorm_quant(q, wq, k, wk, EPS))


if __name__ == "__main__":
    unittest.main()
