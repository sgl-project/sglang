"""GPU attention tests against dense and token-by-token Torch oracles."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.pplx_isolated import (
    build_layout,
    full_attention,
    gated_delta,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=40, stage="extra-a", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class IsolatedAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.layout = build_layout([1, 9, 2, 8, 3, 8, 9, 8], [6, 2], 9, 8, 1, "cuda")

    def test_full_attention_matches_dense_mask(self):
        q = torch.randn(8, 2, 64, device="cuda", dtype=torch.bfloat16)
        k, v = [
            torch.randn(8, 1, 64, device="cuda", dtype=torch.bfloat16) for _ in range(2)
        ]
        allowed = torch.zeros(8, 8, dtype=torch.bool, device="cuda")
        allowed[0:2, 0:6] = True
        allowed[2:4, 0:4] = True
        allowed[4:6, 0:2] = True
        allowed[4:6, 4:6] = True
        allowed[6:8, 6:8] = True
        expected = (
            F.scaled_dot_product_attention(
                q.permute(1, 0, 2).unsqueeze(0),
                k.permute(1, 0, 2).unsqueeze(0),
                v.permute(1, 0, 2).unsqueeze(0),
                attn_mask=allowed,
                enable_gqa=True,
                scale=64**-0.5,
            )[0]
            .permute(1, 0, 2)
            .reshape(8, -1)
        )
        actual = full_attention(q, k, v, self.layout, 2, 1, 64, 64**-0.5)
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)

    def test_gated_delta_matches_branched_recurrence(self):
        dtype = torch.bfloat16
        projection = torch.randn(8, 256, device="cuda", dtype=dtype) * 0.2
        ba = torch.randn(8, 2, device="cuda", dtype=dtype)
        weight = torch.ones(192, 1, 1, device="cuda", dtype=dtype)
        module = SimpleNamespace(
            fix_query_key_value_ordering=lambda x, gates: (
                *x.split(64, dim=-1),
                *gates.split(1, dim=-1),
            ),
            activation="silu",
            conv1d=SimpleNamespace(weight=weight, bias=None),
            key_dim=64,
            value_dim=64,
            attn_tp_size=1,
            head_k_dim=64,
            head_v_dim=64,
            A_log=torch.zeros(1, device="cuda"),
            dt_bias=torch.zeros(1, device="cuda", dtype=dtype),
            norm=lambda x, z: x,
            out_proj=lambda x: (x, None),
        )
        q, k, v = F.silu(projection[:, :192]).float().split(64, dim=-1)
        q = q * (q.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        k = k * (k.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        beta = ba[:, 0].sigmoid().float()
        decay = (-F.softplus(ba[:, 1].float())).exp()
        expected = torch.empty(8, 64, device="cuda")

        def sequence(begin, end, initial):
            state = initial.clone()
            for t in range(begin, end):
                state = state * decay[t]
                delta = (v[t] - state @ k[t]) * beta[t]
                state = state + delta[:, None] * k[t][None, :]
                expected[t] = (state @ q[t]) * (64**-0.5)
            return state

        zero = torch.zeros(64, 64, device="cuda")
        report = sequence(0, 2, zero)
        sequence(2, 4, report)
        sequence(4, 6, report)
        report2 = sequence(6, 7, zero)
        sequence(7, 8, report2)
        with torch.inference_mode():
            actual = gated_delta(module, projection, ba, self.layout)
        torch.testing.assert_close(actual.float(), expected, atol=0.005, rtol=0.03)


if __name__ == "__main__":
    unittest.main()
