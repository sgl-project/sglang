"""CPU unit tests for the optional Ascend Engram TileLang integration."""

import unittest
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.hardware_backend.npu.dsv4 import model_ops
from sglang.srt.layers import engram
from sglang.srt.layers.engram import Engram
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeEngramOps:
    def __init__(self):
        self.fused_calls = 0
        self.gate_calls = []

    def try_engram_fused_weight(self, q_weight, k_weight):
        self.fused_calls += 1
        return q_weight.float() * k_weight.float()

    @staticmethod
    def engram_signed_root(magnitude, dot):
        return torch.where(dot < 0, -magnitude, magnitude)

    def try_engram_gate_fwd(
        self,
        x,
        kv,
        weight_fused,
        eps,
        clamp_value,
        input_ids,
        image_token_id,
        gate_basis,
    ):
        self.gate_calls.append(
            (
                x,
                kv,
                weight_fused,
                eps,
                clamp_value,
                input_ids,
                image_token_id,
                gate_basis,
            )
        )
        return torch.zeros_like(x)


class TestNpuEngramTileLang(CustomTestCase):
    def test_model_ops_skip_non_npu(self):
        x = torch.randn(2, 4, 5120, dtype=torch.bfloat16)
        kv = torch.randn(2, 5 * 5120, dtype=torch.bfloat16)
        weight = torch.randn(4, 5120, dtype=torch.float32)
        self.assertIsNone(
            model_ops.try_engram_gate_fwd(
                x,
                kv,
                weight,
                1e-6,
                1e-6,
                None,
                None,
                None,
            )
        )
        self.assertIsNone(model_ops.try_engram_fused_weight(weight, weight.clone()))

    def test_tilelang_switch_disables_optional_ops(self):
        with patch.object(
            model_ops.envs.SGLANG_NPU_ENGRAM_TILELANG, "get", return_value=False
        ):
            self.assertIsNone(model_ops._engram_tilelang_op("engram_gate_fwd"))
            self.assertIsNone(model_ops._engram_tilelang_op("fused_weight"))

    def test_gate_dispatch_uses_cached_weight(self):
        ops = _FakeEngramOps()
        x = torch.randn(3, 4, 5120, dtype=torch.bfloat16)
        kv = torch.randn(3, 5 * 5120, dtype=torch.bfloat16)
        q_weight = torch.ones(4, 5120, dtype=torch.bfloat16)
        k_weight = torch.ones(4, 5120, dtype=torch.bfloat16)
        weight_fused = torch.ones(4, 5120, dtype=torch.float32)
        with patch.object(engram, "_get_model_ops", return_value=ops):
            result = engram.engram_gate(
                x,
                kv,
                q_weight,
                k_weight,
                1e-6,
                2e-6,
                torch.arange(3, dtype=torch.int32),
                129264,
                None,
                weight_fused=weight_fused,
            )
        self.assertEqual(tuple(result.shape), tuple(x.shape))
        self.assertEqual(len(ops.gate_calls), 1)
        args = ops.gate_calls[0]
        self.assertIs(args[2], weight_fused)
        self.assertEqual(args[5].tolist(), [0, 1, 2])
        self.assertEqual(args[6], 129264)

    def test_gate_fallback_keeps_image_bypass(self):
        ops = _FakeEngramOps()
        ops.try_engram_gate_fwd = lambda *args: None
        x = torch.randn(3, 4, 5120, dtype=torch.bfloat16)
        kv = torch.randn(3, 5 * 5120, dtype=torch.bfloat16)
        q_weight = torch.ones(4, 5120, dtype=torch.float32)
        k_weight = torch.ones(4, 5120, dtype=torch.float32)
        ids = torch.tensor([0, 1, 0], dtype=torch.int32)
        with patch.object(engram, "_get_model_ops", return_value=ops):
            out = engram.engram_gate(
                x, kv, q_weight, k_weight, 1e-6, 1e-6, ids, 1, None
            )
        torch.testing.assert_close(out[1], x[1], rtol=0, atol=0)

    def test_engram_weight_cache_and_refresh(self):
        ops = _FakeEngramOps()
        layer = Engram.__new__(Engram)
        nn.Module.__init__(layer)
        layer.q_weight = nn.Parameter(
            torch.ones(4, 5120, dtype=torch.bfloat16), requires_grad=False
        )
        layer.k_weight = nn.Parameter(
            torch.full((4, 5120), 2.0, dtype=torch.bfloat16), requires_grad=False
        )
        layer._weight_fused = None
        with patch.object(engram, "_get_model_ops", return_value=ops):
            first = layer.fused_gate_weight()
            second = layer.fused_gate_weight()
            self.assertIs(first, second)
            self.assertEqual(ops.fused_calls, 1)
            layer.k_weight.data.fill_(3.0)
            layer.refresh_fused_gate_weight()
            # Captured graphs keep the cached tensor: refresh rewrites in place.
            self.assertIs(layer._weight_fused, first)
            self.assertEqual(ops.fused_calls, 2)
            layer.k_weight.data.fill_(4.0)
            layer._refresh_after_direct_weight_update()
            self.assertIs(layer._weight_fused, first)
            self.assertEqual(ops.fused_calls, 3)
        self.assertEqual(first.dtype, torch.float32)
        torch.testing.assert_close(first, torch.full_like(first, 4.0))

    def test_engram_refresh_noop_before_cache_built(self):
        layer = Engram.__new__(Engram)
        nn.Module.__init__(layer)
        layer.q_weight = nn.Parameter(torch.ones(4, 128), requires_grad=False)
        layer.k_weight = nn.Parameter(torch.ones(4, 128), requires_grad=False)
        layer._weight_fused = None
        layer.refresh_fused_gate_weight()
        self.assertIsNone(layer._weight_fused)


if __name__ == "__main__":
    unittest.main()
