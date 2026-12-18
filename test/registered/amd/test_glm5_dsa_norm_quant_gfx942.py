import os
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.layernorm import glm5_dsa_norm_quant_gfx942 as G
from sglang.srt.layers.quantization import fp8_utils
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd")

MS = (1, 2, 3, 7, 16, 17, 64, 100, 128, 255, 256)
EPS = 1e-5
OFF = {"SGLANG_ROCM_GLM5_DSA_NORM_QUANT_GFX942": "0"}


def _x(m, n, kind):
    x = torch.randn(m, n, device="cuda")
    if kind == "spiky":
        x[:, ::61] *= 300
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


def _qk(m, kind):
    qkv = _x(m, G.QKV_LD, kind)
    return qkv[:, : G.Q_LORA], qkv[:, G.Q_LORA :]


@unittest.skipUnless(
    torch.version.hip
    and fp8_utils._use_aiter_gfx942
    and torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx942"),
    "gfx942 (MI300X / MI325X) with AITER only",
)
class TestGlm5DsaNormQuantGfx942(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_qk_rmsnorm_quant(self):
        from aiter.ops.enum import QuantType
        from aiter.ops.fused_qk_rmsnorm_group_quant import fused_qk_rmsnorm

        w_q_b = _w(4096, G.Q_LORA)
        wq = torch.rand(G.Q_LORA, device="cuda").bfloat16() + 0.5
        wk = torch.rand(G.KV_LORA, device="cuda").bfloat16() + 0.5
        for m in MS:
            for kind in ("randn", "spiky"):
                q, k = _qk(m, kind)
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
                got = G.try_qk_rmsnorm_quant(q, wq, k, wk, EPS)
                self.assertIsNotNone(got, f"{m=}")
                (q8, scale), q_out, k_out = got
                self.assertTrue(torch.equal(q_out, q_ref), f"{m=} {kind}")
                self.assertTrue(torch.equal(k_out, k_ref), f"{m=} {kind}")
                ref = _linear(q_ref, w_q_b)
                self.assertTrue(torch.equal(_linear(q8, w_q_b, scale), ref), f"{m=}")

    def test_fallback(self):
        wq = torch.ones(G.Q_LORA, device="cuda").bfloat16()
        wk = torch.ones(G.KV_LORA, device="cuda").bfloat16()
        q, k = _qk(4, "randn")
        self.assertIsNone(G.try_qk_rmsnorm_quant(q.contiguous(), wq, k, wk, EPS))
        q257, k257 = _qk(257, "randn")
        self.assertIsNone(G.try_qk_rmsnorm_quant(q257, wq, k257, wk, EPS))
        qkv = _x(4, 2112, "randn")
        q2, k2 = qkv[:, : G.Q_LORA], qkv[:, G.Q_LORA : G.QKV_LD]
        self.assertIsNone(G.try_qk_rmsnorm_quant(q2, wq, k2, wk, EPS))
        with mock.patch.dict(os.environ, OFF):
            self.assertIsNone(G.try_qk_rmsnorm_quant(q, wq, k, wk, EPS))


if __name__ == "__main__":
    unittest.main()
