"""Guards fallback safety, image-token bypass, and in-place cache refresh."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.dsv4 import model_ops
from sglang.srt.layers import engram
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")


class _FakeEngramOps:
    def __init__(self, *, enabled=True):
        self.enabled = enabled
        self.fused_calls = 0
        self.gate_calls = []

    def is_engram_tilelang_enabled(self):
        return self.enabled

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
            self.assertFalse(model_ops.is_engram_tilelang_enabled())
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

    def test_try_engram_gate_fwd_allows_none_input_ids_with_image_token_id(self):
        recorded = []

        def fake_op(
            x,
            kv_view,
            weight_fused,
            weight_value,
            eps,
            clamp_value,
            *,
            save_for_backward=True,
            image_token_mask=None,
            inplace=False,
        ):
            recorded.append((tuple(kv_view.shape), image_token_mask))
            return (x, None, None, None, None)

        fake_npu_device = SimpleNamespace(type="npu")

        class _DummyTensor:
            ndim = 3
            shape = (2, 4, 128)
            dtype = torch.bfloat16
            device = fake_npu_device
            requires_grad = False

            @staticmethod
            def is_contiguous():
                return True

        class _DummyKV:
            shape = (2, 5 * 128)
            dtype = torch.bfloat16
            device = fake_npu_device
            requires_grad = False

            @staticmethod
            def is_contiguous():
                return True

            @staticmethod
            def view(*shape):
                return torch.empty(shape, dtype=torch.bfloat16)

        class _DummyWeight:
            shape = (4, 128)
            dtype = torch.float32
            device = fake_npu_device
            requires_grad = False

            @staticmethod
            def is_contiguous():
                return True

        with patch.object(model_ops, "_engram_tilelang_op", return_value=fake_op):
            out = model_ops.try_engram_gate_fwd(
                _DummyTensor(),
                _DummyKV(),
                _DummyWeight(),
                1e-6,
                1e-6,
                None,
                129264,
                None,
            )
        self.assertIsNotNone(out)
        self.assertEqual(recorded, [((2, 5, 128), None)])

    def test_engram_tilelang_enabled_helper(self):
        disabled_ops = _FakeEngramOps(enabled=False)
        self.assertFalse(engram._engram_tilelang_enabled(None))
        self.assertFalse(engram._engram_tilelang_enabled(disabled_ops))
        self.assertTrue(engram._engram_tilelang_enabled(_FakeEngramOps(enabled=True)))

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

    def test_fused_gate_weight_cache_and_inplace_refresh(self):
        ops = _FakeEngramOps()
        cache = engram._FusedGateWeightCache()
        q_weight = torch.ones(4, 5120, dtype=torch.bfloat16)
        k_weight = torch.full((4, 5120), 2.0, dtype=torch.bfloat16)
        with patch.object(engram, "_get_model_ops", return_value=ops):
            first = cache.get(q_weight, k_weight)
            second = cache.get(q_weight, k_weight)
            self.assertIs(first, second)
            self.assertEqual(ops.fused_calls, 1)
            k_weight.fill_(3.0)
            cache.refresh(q_weight, k_weight)
            # Captured graphs keep the cached tensor: refresh rewrites in place.
            self.assertIs(cache.weight, first)
            self.assertEqual(ops.fused_calls, 2)
            # Shape change replaces the cached tensor instead of mutating old storage.
            q_small = torch.ones(4, 256, dtype=torch.bfloat16)
            k_small = torch.full((4, 256), 4.0, dtype=torch.bfloat16)
            cache.refresh(q_small, k_small)
            self.assertIsNot(cache.weight, first)
            self.assertEqual(tuple(cache.weight.shape), (4, 256))
        self.assertEqual(first.dtype, torch.float32)
        torch.testing.assert_close(first, torch.full_like(first, 3.0))
        torch.testing.assert_close(
            cache.weight, torch.full((4, 256), 4.0, dtype=torch.float32)
        )

    def test_fused_gate_weight_cache_refresh_noop_before_build(self):
        cache = engram._FusedGateWeightCache()
        q_weight = torch.ones(4, 128, dtype=torch.bfloat16)
        k_weight = torch.ones(4, 128, dtype=torch.bfloat16)
        cache.refresh(q_weight, k_weight)
        self.assertIsNone(cache.weight)


if __name__ == "__main__":
    unittest.main()
