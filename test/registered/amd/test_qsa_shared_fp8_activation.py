"""Shared dynamic FP8 activation parity for QSA projection sizes on gfx950."""

import os
import unittest

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd-mi35x")


@unittest.skipUnless(is_gfx95_supported(), "gfx950 (MI35x) only")
class TestQSASharedFp8Activation(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("SGLANG_USE_AITER", "1")
        from sglang.srt.layers.quantization import fp8_utils
        from sglang.srt.layers.quantization.quark.quark import QuarkLinearMethod
        from sglang.srt.layers.quantization.quark.schemes.quark_w8a8_fp8 import (
            QuarkW8A8Fp8,
        )

        cls.fp8 = fp8_utils
        cls.layers = []
        torch.manual_seed(7)
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            for width in (13312, 640):
                layer = torch.nn.Module()
                scheme = QuarkW8A8Fp8(
                    {"qscheme": "per_channel"},
                    {"qscheme": "per_channel", "is_dynamic": True},
                )
                layer.weight = torch.nn.Parameter(
                    torch.randn((width, 2560), device="cuda", dtype=torch.bfloat16).to(
                        torch.float8_e4m3fn
                    ),
                    requires_grad=False,
                )
                layer.weight_scale = torch.nn.Parameter(
                    torch.full((width,), 0.01, device="cuda", dtype=torch.float32),
                    requires_grad=False,
                )
                layer.input_scale = None
                layer.logical_widths = [width]
                scheme.process_weights_after_loading(layer)
                layer.scheme = scheme
                layer.quant_method = QuarkLinearMethod(None)
                cls.layers.append((layer, scheme))
        finally:
            torch.set_default_dtype(previous_dtype)

    def test_projection_parity(self):
        from sglang.srt.models.qwen3_5 import _select_fused_ar_input_for_linear

        for rows in (1, 3, 4, 8, 32, 128, 512, 2048, 8192, 16384):
            x = torch.randn((rows, 2560), device="cuda", dtype=torch.bfloat16)
            original = x.clone()
            shared = self.fp8.quantize_per_token_fp8_activation(x)
            data, scale = self.fp8.per_token_group_quant_fp8(x, group_size=2560)
            self.assertTrue(
                torch.equal(shared[0].view(torch.uint8), data.view(torch.uint8))
            )
            self.assertTrue(torch.equal(shared[1], scale))
            for layer, scheme in self.layers:
                with self.subTest(rows=rows, width=layer.weight.shape[1]):
                    expected = scheme.apply_weights(layer, x)
                    actual = scheme.apply_weights(
                        layer, _select_fused_ar_input_for_linear(shared, layer)
                    )
                    self.assertEqual(actual.dtype, torch.bfloat16)
                    self.assertTrue(torch.equal(expected, actual))
            self.assertTrue(torch.equal(x, original))

    def test_narrow_tokens_preserves_views(self):
        for rows in (3, 128, 2048):
            x = torch.randn((rows, 2560), device="cuda", dtype=torch.bfloat16)
            shared = self.fp8.quantize_per_token_fp8_activation(x)
            trimmed = self.fp8.narrow_linear_input(shared, max(1, rows // 2))
            self.assertEqual(trimmed[0].data_ptr(), shared[0].data_ptr())
            self.assertEqual(trimmed[1].data_ptr(), shared[1].data_ptr())
            for layer, scheme in self.layers:
                with self.subTest(rows=rows, width=layer.weight.shape[1]):
                    self.assertTrue(
                        torch.equal(
                            scheme.apply_weights(layer, trimmed),
                            scheme.apply_weights(
                                layer, x[: self.fp8.linear_input_num_rows(trimmed)]
                            ),
                        )
                    )
            for invalid in (-1, rows + 1):
                with self.assertRaises(ValueError):
                    self.fp8.narrow_linear_input(shared, invalid)

    def test_graph_replay_with_changed_input(self):
        for rows in (1, 128):
            for layer, scheme in self.layers:
                with self.subTest(rows=rows, width=layer.weight.shape[1]):
                    x = torch.randn((rows, 2560), device="cuda", dtype=torch.bfloat16)
                    for _ in range(3):
                        scheme.apply_weights(
                            layer, self.fp8.quantize_per_token_fp8_activation(x)
                        )
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        output = scheme.apply_weights(
                            layer, self.fp8.quantize_per_token_fp8_activation(x)
                        )
                    for _ in range(2):
                        x.copy_(torch.randn_like(x))
                        graph.replay()
                        torch.cuda.synchronize()
                        self.assertTrue(
                            torch.equal(output, scheme.apply_weights(layer, x))
                        )

    def test_capability_uses_loaded_weights(self):
        from sglang.srt.layers.quantization.quark.quark import (
            accepts_prequantized_per_token_input,
        )

        for layer, scheme in self.layers:
            self.assertTrue(accepts_prequantized_per_token_input(layer))
            self.assertTrue(scheme.accepts_per_token_fp8(layer))

    def test_break_arguments_do_not_own_fp8_storage(self):
        import gc

        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
            _weak_ref_if_tensor,
        )

        warm = (
            torch.empty((1, 16), device="cuda", dtype=torch.float8_e4m3fn),
            torch.empty((1, 1), device="cuda", dtype=torch.float32),
        )
        warm_retained = _weak_ref_if_tensor(warm)
        del warm, warm_retained
        gc.collect()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        shared = (
            torch.empty((16384, 2560), device="cuda", dtype=torch.float8_e4m3fn),
            torch.empty((16384, 1), device="cuda", dtype=torch.float32),
        )
        with_owner = torch.cuda.memory_allocated()
        retained = _weak_ref_if_tensor(shared)
        self.assertEqual(retained[0].shape, shared[0].shape)
        self.assertEqual(retained[1].shape, shared[1].shape)
        del shared
        gc.collect()
        torch.cuda.synchronize()
        # The retained replay arguments carry metadata, without owning storage.
        after = torch.cuda.memory_allocated()
        self.assertLessEqual(after, before)
        type(self).graph_retention_memory = {
            "before_bytes": before,
            "with_owner_bytes": with_owner,
            "after_release_bytes": after,
        }

    def test_indexer_projection_and_alternate_stream_parity(self):
        from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

        layer, scheme = self.layers[1]

        class Projection(torch.nn.Module):
            def forward(self, x):
                return scheme.apply_weights(layer, x), None

        indexer = QSAIndexer.__new__(QSAIndexer)
        torch.nn.Module.__init__(indexer)
        indexer.index_n_heads = 8
        indexer.index_kv_heads = 2
        indexer.index_head_dim = 64
        indexer.index_qk_proj = Projection()
        indexer.q_layernorm = torch.nn.Identity()
        indexer.apply_rope = lambda positions, q: q
        alt_stream = torch.cuda.Stream()
        for rows in (1, 128, 2048):
            with self.subTest(rows=rows):
                x = torch.randn((rows, 2560), device="cuda", dtype=torch.bfloat16)
                positions = torch.arange(rows, device="cuda")
                expected_q, expected_k, _ = indexer.project_qk(x, positions)
                shared = self.fp8.quantize_per_token_fp8_activation(x)
                current = torch.cuda.current_stream()
                alt_stream.wait_stream(current)
                with torch.cuda.stream(alt_stream):
                    actual_q, actual_k, _ = indexer.project_qk(shared, positions)
                current.wait_stream(alt_stream)
                actual_q.record_stream(current)
                actual_k.record_stream(current)
                self.assertTrue(torch.equal(actual_q, expected_q))
                self.assertTrue(torch.equal(actual_k, expected_k))

    def test_empty_activation(self):
        x = torch.empty((0, 2560), device="cuda", dtype=torch.bfloat16)
        shared = self.fp8.quantize_per_token_fp8_activation(x)
        self.assertEqual(shared[0].shape, (0, 2560))
        self.assertEqual(shared[1].shape, (0, 1))

    def test_qkv_selector_preserves_grouped_input_fallback(self):
        from sglang.srt.models.qwen3_5 import _select_fused_ar_input_for_linear

        layer, _ = self.layers[0]
        x = torch.randn((3, 2560), device="cuda", dtype=torch.bfloat16)
        data, scale = self.fp8.quantize_per_token_fp8_activation(x)
        selected = _select_fused_ar_input_for_linear((x, data, scale), layer)
        self.assertIs(selected[0], data)
        self.assertIs(selected[1], scale)
        grouped = torch.ones((3, 20), device="cuda", dtype=torch.float32)
        self.assertIs(_select_fused_ar_input_for_linear((x, data, grouped), layer), x)


if __name__ == "__main__":
    unittest.main()
