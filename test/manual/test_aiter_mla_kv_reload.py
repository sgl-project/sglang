import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend
from sglang.srt.layers.quantization.kv_cache import BaseKVCacheMethod


class TestAiterMLAKVScaleReload(unittest.TestCase):
    def test_kv_scale_tracks_weight_loader(self):
        layer = torch.nn.Module()
        method = BaseKVCacheMethod(quant_config=None)
        method.create_weights(layer)
        backend = SimpleNamespace(k_scale=torch.ones(1))
        resolve = AiterAttnBackend._resolve_fp8_kv_scale_float
        for scale in (0.25, 0.625):
            with torch.no_grad():
                layer.k_scale.fill_(scale)
                layer.v_scale.fill_(scale)
                method.process_weights_after_loading(layer)
            self.assertEqual(
                resolve(backend, layer, layer.k_scale), layer.k_scale_float
            )
        self.assertEqual(resolve(backend, layer, backend.k_scale), 1.0)
        self.assertEqual(resolve(backend, layer, None), 1.0)
        self.assertEqual(resolve(backend, layer, 0.375), 0.375)


if __name__ == "__main__":
    unittest.main()
