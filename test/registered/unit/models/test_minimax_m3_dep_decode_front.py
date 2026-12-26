"""Host-side decisions of the MiniMax-M3 decode-front switches: every batch the
opt-in kernels do not take must reach the stock path unchanged."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import minimax_m3
from sglang.srt.models.minimax_common.nvidia import (
    norm_mxfp8,
    qknorm_store,
    qkv_fused,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HIDDEN = 16


def _rows(rows=3):
    g = torch.Generator().manual_seed(0)
    return (
        torch.randn(rows, HIDDEN, generator=g),
        torch.randn(rows, HIDDEN, generator=g),
    )


class TestDepNorms(CustomTestCase):
    def _pair(self, cls):
        norm, stock = cls(HIDDEN), GemmaRMSNorm(HIDDEN)
        weight = torch.randn(HIDDEN, generator=torch.Generator().manual_seed(1))
        for m in (norm, stock):
            m.weight.data.copy_(weight)
        return norm, stock

    def _assert_stock(self, norm, stock):
        x, residual = _rows()
        want = stock.forward_native(x.clone(), residual.clone())
        got = norm(x.clone(), residual.clone())
        self.assertIsInstance(got, tuple)
        for a, b in zip(got, want):
            self.assertTrue(torch.equal(a, b))

    def test_arm_does_not_register_the_layer(self):
        norm, _ = self._pair(norm_mxfp8.DepInputNorm)
        layer = torch.nn.Linear(2, 2)
        norm.arm(layer)
        self.assertIs(norm.armed_for, layer)
        self.assertEqual(list(norm.children()), [])
        norm.arm(None)
        self.assertIsNone(norm.armed_for)

    def test_unarmed_input_norm_is_the_stock_norm(self):
        self._assert_stock(*self._pair(norm_mxfp8.DepInputNorm))

    def test_armed_input_norm_declines_without_a_kernel(self):
        norm, stock = self._pair(norm_mxfp8.DepInputNorm)
        norm.arm(SimpleNamespace(layer_id=0))
        with patch.object(norm_mxfp8, "_kernel", return_value=None):
            self._assert_stock(norm, stock)

    def test_armed_input_norm_declines_a_gemm_without_the_mxfp8_contract(self):
        norm, stock = self._pair(norm_mxfp8.DepInputNorm)
        layer = SimpleNamespace(
            layer_id=0, self_attn=SimpleNamespace(_fused_qkv_index=None)
        )
        norm.arm(layer)
        kernel = SimpleNamespace(MAX_ROWS=128)
        with patch.object(norm_mxfp8, "_kernel", return_value=kernel):
            self._assert_stock(norm, stock)
        self.assertIs(norm._usable, False)

    def test_wide_norm_declines_without_a_kernel(self):
        norm, stock = self._pair(norm_mxfp8.DepWideNorm)
        with patch.object(norm_mxfp8, "_kernel", return_value=None):
            self._assert_stock(norm, stock)

    def test_mxfp8_output_reports_the_row_shape(self):
        out = norm_mxfp8.NormMxfp8Output(torch.zeros(3, HIDDEN), torch.zeros(4))
        self.assertEqual(tuple(out.shape), (3, HIDDEN))
        self.assertTrue(out.is_norm_mxfp8_output)


class TestFrontSwitches(CustomTestCase):
    def test_fused_epilogue_mode(self):
        flag = envs.SGLANG_MINIMAX_M3_QKV_FUSED_EPILOGUE
        self.assertIsNone(qkv_fused.fused_mode())
        self.assertFalse(qkv_fused.enabled())
        for value, want in (("off", None), ("exact", "exact"), ("F32", "f32")):
            with flag.override(value):
                self.assertEqual(qkv_fused.fused_mode(), want)
        with flag.override("bf16"), self.assertRaises(ValueError):
            qkv_fused.fused_mode()

    def test_prefill_batches_keep_the_stock_front(self):
        batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        x = SimpleNamespace(data=torch.zeros(4, HIDDEN))
        self.assertIsNone(qkv_fused.try_run(None, x, None, batch))
        self.assertFalse(
            qknorm_store.try_run(None, torch.zeros(4, HIDDEN), None, None, batch, 0, 0)
        )

    def test_backend_store_is_skipped_for_layers_stored_by_the_front(self):
        # The fused QKV epilogue hands placeholders for K, V and index-K: the
        # attention backend must not store them over the kernel's cache writes.
        seen = {}

        def attn(q, k, v, forward_batch, **kwargs):
            seen.update(kwargs)
            return None, torch.zeros(2, 4)

        layer = SimpleNamespace(
            is_sparse_attention_layer=True,
            num_heads=2,
            num_kv_heads=1,
            num_idx_heads=1,
            head_dim=2,
            idx_head_dim=2,
            disable_index_value=True,
            attn=attn,
            o_proj=lambda x: (x, None),
        )
        attn.layer_id = 3
        rows = torch.zeros(2, 4), torch.zeros(2, 2), torch.zeros(2, 2)
        idx = torch.zeros(2, 2), torch.zeros(2, 2)
        forward_core = minimax_m3.MiniMaxM3Attention.forward_core
        with patch.object(minimax_m3, "_is_cuda", True):
            for precached, skipped in ((None, False), ({1}, False), ({3}, True)):
                seen.clear()
                batch = SimpleNamespace(minimax_m3_precached_sparse_layers=precached)
                forward_core(layer, (None, batch, (*rows, *idx, None, batch)))
                self.assertEqual(seen.get("save_kv_cache") is False, skipped)

    def test_larger_batches_keep_the_stock_front(self):
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        x = SimpleNamespace(data=torch.zeros(129, HIDDEN))
        self.assertIsNone(qkv_fused.try_run(None, x, None, batch))
        rows = torch.zeros(qknorm_store.MAX_ROWS + 1, HIDDEN)
        self.assertFalse(qknorm_store.try_run(None, rows, None, None, batch, 0, 0))

    def test_shared_addend_is_never_dropped(self):
        norm, stock = norm_mxfp8.DepInputNorm(HIDDEN), GemmaRMSNorm(HIDDEN)
        g = torch.Generator().manual_seed(2)
        routed, shared, residual = (
            torch.randn(3, HIDDEN, generator=g) for _ in range(3)
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        # The kernel takes the rows, the norm call then does not: stock math
        # on routed + shared.
        kernel = SimpleNamespace(supports=lambda a, b: True)
        with patch.object(norm_mxfp8, "_kernel", return_value=kernel):
            self.assertTrue(norm.defer_shared(routed, shared, batch))
        want = stock(routed + shared, residual.clone())
        got = norm(routed, residual.clone())
        for a, b in zip(got, want):
            self.assertTrue(torch.equal(a, b))
        self.assertIsNone(norm._deferred)
        # Prefill batches, and a missing kernel, leave the add to the MoE block.
        with patch.object(norm_mxfp8, "_kernel", return_value=kernel):
            prefill = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
            self.assertFalse(norm.defer_shared(routed, shared, prefill))
        with patch.object(norm_mxfp8, "_kernel", return_value=None):
            self.assertFalse(norm.defer_shared(routed, shared, batch))
        # Any tensor but the MoE output itself is refused, not silently normed.
        with patch.object(norm_mxfp8, "_kernel", return_value=kernel):
            self.assertTrue(norm.defer_shared(routed, shared, batch))
        with self.assertRaises(RuntimeError):
            norm(routed.clone(), residual.clone())


if __name__ == "__main__":
    unittest.main()
