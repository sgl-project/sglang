import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend
from sglang.srt.layers.quantization.kv_cache import BaseKVCacheMethod
from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_amd_ci(est_time=15, suite="base-b-test-1-gpu-small-amd-mi35x")


def load_scale(method, layer, scale):
    with torch.no_grad():
        layer.k_scale.fill_(scale)
        layer.v_scale.fill_(scale)
    method.process_weights_after_loading(layer)


class TestAiterMLAKVScaleReload(unittest.TestCase):
    def test_kv_scale_tracks_weight_loader(self):
        layer = torch.nn.Module()
        other = torch.nn.Module()
        method = BaseKVCacheMethod(quant_config=None)
        method.create_weights(layer)
        method.create_weights(other)
        backend = SimpleNamespace(k_scale=torch.ones(1))
        resolve = AiterAttnBackend._resolve_fp8_kv_scale_float
        conversion = 2 if is_fp8_fnuz() else 1

        method.process_weights_after_loading(layer)
        self.assertEqual(resolve(backend, layer, layer.k_scale), 1.0)
        load_scale(method, other, 0.125)
        for scale in (0.25, 0.625):
            load_scale(method, layer, scale)
            self.assertEqual(resolve(backend, layer, layer.k_scale), scale * conversion)
            self.assertEqual(resolve(backend, other, other.k_scale), 0.125 * conversion)
        self.assertEqual(resolve(backend, layer, backend.k_scale), 1.0)
        self.assertEqual(resolve(backend, layer, None), 1.0)
        self.assertEqual(resolve(backend, layer, 0.375), 0.375)
        self.assertEqual(resolve(backend, layer, torch.tensor(0.5)), 0.5)

    @unittest.skipUnless(torch.version.hip is not None, "requires ROCm")
    def test_cuda_graph_uses_host_scale(self):
        layer = torch.nn.Module()
        method = BaseKVCacheMethod(quant_config=None)
        with torch.device("cuda"):
            method.create_weights(layer)
            backend = SimpleNamespace(k_scale=torch.ones(1))
        layer.k_scale_float = None
        resolve = AiterAttnBackend._resolve_fp8_kv_scale_float
        result = torch.empty((), device="cuda", dtype=torch.float32)
        graph = torch.cuda.CUDAGraph()

        with torch.cuda.graph(graph):
            result.fill_(0.0)
            with self.assertRaisesRegex(RuntimeError, "needs a host FP8 KV scale"):
                resolve(backend, layer, layer.k_scale)
        graph.replay()

        def capture():
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result.fill_(resolve(backend, layer, layer.k_scale))
            return graph

        self.assertEqual(
            resolve(backend, layer, torch.tensor(0.375, device="cuda")), 0.375
        )
        load_scale(method, layer, 0.25)
        first_scale = layer.k_scale_float
        original = capture()
        original.replay()
        self.assertEqual(result.item(), first_scale)

        load_scale(method, layer, 0.625)
        self.assertNotEqual(layer.k_scale_float, first_scale)
        original.replay()
        self.assertEqual(result.item(), first_scale)

        refreshed = capture()
        refreshed.replay()
        self.assertEqual(result.item(), layer.k_scale_float)

    @unittest.skipUnless(torch.version.hip is not None, "requires ROCm")
    def test_gluon_decode_after_reload_matches_fresh_scale(self):
        from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
        from sglang.srt.layers.attention.aiter_mla_gluon import (
            mla_gluon_decode,
            prefer_mla_gluon_decode,
        )

        if not prefer_mla_gluon_decode(
            head_pad_mode="zero", num_head=12, kv_cache_dtype=fp8_dtype
        ):
            self.skipTest("AITER Gluon MLA is unavailable")

        generator = torch.Generator(device="cuda").manual_seed(45)
        q = torch.randn(
            (1, 12, 576), device="cuda", dtype=torch.bfloat16, generator=generator
        )
        k = torch.randn(
            (256, 576), device="cuda", dtype=torch.bfloat16, generator=generator
        ).to(fp8_dtype)
        indices = torch.arange(256, device="cuda", dtype=torch.int32)
        indptr = torch.tensor([0, 256], device="cuda", dtype=torch.int32)
        method = BaseKVCacheMethod(quant_config=None)

        def make_layer():
            layer = torch.nn.Module()
            layer.tp_q_head_num = 12
            layer.v_head_dim = 512
            layer.qk_head_dim = 576
            with torch.device("cuda"):
                method.create_weights(layer)
            return layer

        layer, fresh = make_layer(), make_layer()
        backend = SimpleNamespace(k_scale=torch.ones(1, device="cuda"))
        resolve = AiterAttnBackend._resolve_fp8_kv_scale_float

        def decode(current):
            return mla_gluon_decode(
                q=q,
                k_buffer=k,
                layer=current,
                kv_indices=indices,
                kv_indptr=indptr,
                sm_scale=576**-0.5,
                min_kv_seq_len=256,
                kv_scale=resolve(backend, current, current.k_scale),
            )

        def capture(current):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = decode(current)
            return graph, output

        load_scale(method, layer, 0.25)
        initial = decode(layer)
        original_graph, original_output = capture(layer)
        original_graph.replay()
        torch.testing.assert_close(original_output, initial, rtol=0, atol=0)

        load_scale(method, layer, 0.625)
        load_scale(method, fresh, 0.625)
        reloaded = decode(layer)
        expected = decode(fresh)
        self.assertTrue(torch.isfinite(reloaded).all().item())
        self.assertFalse(torch.equal(initial, expected))
        torch.testing.assert_close(reloaded, expected, rtol=0, atol=0)

        original_graph.replay()
        torch.testing.assert_close(original_output, initial, rtol=0, atol=0)
        refreshed_graph, refreshed_output = capture(layer)
        refreshed_graph.replay()
        torch.testing.assert_close(refreshed_output, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
