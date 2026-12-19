import unittest
from types import SimpleNamespace

import torch

from sglang.srt.models.glm5_next import Glm5NextLinearAttention
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestGlm5NextOnormHandoff(CustomTestCase):
    def _run_forward(self, *, is_decode, is_verify, tokens, consume, max_tokens=128):
        layer = Glm5NextLinearAttention.__new__(Glm5NextLinearAttention)
        torch.nn.Module.__init__(layer)
        layer.head_dim = 4
        layer.do_fuse_qkvbfg = True
        layer._kda_fused_decode_max_tokens = max_tokens
        gate = torch.randn(tokens, 8)
        layer.forward_qkvbfg_fused = lambda h, fb: (
            torch.randn(tokens, 8),
            torch.randn(tokens, 2),
            torch.randn(tokens, 8),
            gate,
        )
        seen = {}
        onorm_calls = []

        def fake_attn(fb, *, mixed_qkv, a, b):
            seen["gate"] = getattr(layer.attn, "_k3_onorm_gate", None)
            if consume and seen["gate"] is not None:
                layer.attn._k3_onorm_consumed = True
            return torch.ones(1, tokens, 2, 4)

        layer.attn = fake_attn
        layer.o_norm = lambda out, g: (onorm_calls.append(g), out * 2.0)[1]
        layer.o_proj = lambda x: (x, None)

        mode = SimpleNamespace(
            is_idle=lambda: False,
            is_decode=lambda: is_decode,
            is_target_verify=lambda: is_verify,
            is_context_parallel_extend=lambda: False,
        )
        fb = SimpleNamespace(
            forward_mode=mode, logical_forward_mode=mode, attn_cp_metadata=None
        )
        out = layer.forward(torch.randn(tokens, 8), fb)
        self.assertIsNone(getattr(layer.attn, "_k3_onorm_gate", None))
        return seen["gate"], len(onorm_calls), out

    def test_target_verify_offers_gate_and_respects_consumed_flag(self):
        gate, calls, out = self._run_forward(
            is_decode=False, is_verify=True, tokens=256, consume=True
        )
        self.assertIsNotNone(gate)
        self.assertEqual(calls, 0)
        self.assertTrue(torch.all(out == 1.0))

        gate, calls, out = self._run_forward(
            is_decode=False, is_verify=True, tokens=256, consume=False
        )
        self.assertIsNotNone(gate)
        self.assertEqual(calls, 1)
        self.assertTrue(torch.all(out == 2.0))

    def test_decode_and_disabled_verify_keep_cap(self):
        gate, calls, _ = self._run_forward(
            is_decode=True, is_verify=False, tokens=127, consume=True
        )
        self.assertIsNotNone(gate)
        self.assertEqual(calls, 0)

        gate, calls, _ = self._run_forward(
            is_decode=True, is_verify=False, tokens=128, consume=True
        )
        self.assertIsNone(gate)
        self.assertEqual(calls, 1)

        gate, calls, _ = self._run_forward(
            is_decode=False, is_verify=True, tokens=256, consume=True, max_tokens=0
        )
        self.assertIsNone(gate)
        self.assertEqual(calls, 1)


if __name__ == "__main__":
    unittest.main()
