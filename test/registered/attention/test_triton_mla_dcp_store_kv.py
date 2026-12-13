# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Regression tests for TritonAttnBackend MLA KV store under DCP (#57567)."""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.mem_cache.memory_pool import KVWriteLoc


class _FakeLayerRouter:
    def __init__(self):
        self.store_calls = []
        self.store_mla_calls = []

    def store(self, layer, loc_info, cache_k, cache_v, *args, **kwargs):
        self.store_calls.append((layer, loc_info, cache_k, cache_v, args, kwargs))

    def store_mla(self, layer, loc_info, cache_k_nope, cache_k_rope):
        self.store_mla_calls.append((layer, loc_info, cache_k_nope, cache_k_rope))


class TestTritonMlaDcpStoreKv(unittest.TestCase):
    def _make_backend(self, dcp_size: int):
        backend = TritonAttnBackend.__new__(TritonAttnBackend)
        backend.dcp_size = dcp_size
        router = _FakeLayerRouter()
        backend.kv_layers = MagicMock()
        backend.kv_layers.layer.return_value = router
        return backend, router

    def test_store_mla_kv_buffer_non_dcp_uses_store(self):
        backend, router = self._make_backend(dcp_size=1)
        layer = SimpleNamespace(layer_id=0, v_head_dim=512)
        loc = KVWriteLoc(torch.tensor([0, 1], dtype=torch.int64))
        k = torch.randn(2, 1, 576, dtype=torch.bfloat16)
        v = k[..., :512]

        backend._store_mla_kv_buffer(layer, loc, k, v)

        self.assertEqual(len(router.store_calls), 1)
        self.assertEqual(len(router.store_mla_calls), 0)
        self.assertIs(router.store_calls[0][2], k)
        self.assertIs(router.store_calls[0][3], v)

    def test_store_mla_kv_buffer_dcp_routes_through_store_mla(self):
        backend, router = self._make_backend(dcp_size=2)
        layer = SimpleNamespace(layer_id=3, v_head_dim=512)
        loc = KVWriteLoc(torch.tensor([4, 5, 6, 7], dtype=torch.int64))
        k = torch.randn(4, 1, 576, dtype=torch.bfloat16)
        v = k[..., :512]

        backend._store_mla_kv_buffer(layer, loc, k, v)

        self.assertEqual(len(router.store_calls), 0)
        self.assertEqual(len(router.store_mla_calls), 1)
        _, got_loc, got_nope, got_rope = router.store_mla_calls[0]
        self.assertIs(got_loc, loc)
        self.assertEqual(got_nope.shape, (4, 1, 512))
        self.assertEqual(got_rope.shape, (4, 1, 64))
        self.assertTrue(torch.equal(got_nope, k[..., :512]))
        self.assertTrue(torch.equal(got_rope, k[..., 512:]))

    def test_store_mla_kv_buffer_dcp_cuda_values(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required")
        backend, router = self._make_backend(dcp_size=4)
        layer = SimpleNamespace(layer_id=1, v_head_dim=512)
        loc = KVWriteLoc(torch.arange(8, dtype=torch.int64, device="cuda"))
        k = torch.randn(8, 1, 576, dtype=torch.bfloat16, device="cuda")
        v = k[..., :512]

        backend._store_mla_kv_buffer(layer, loc, k, v)

        self.assertEqual(len(router.store_calls), 0)
        self.assertEqual(len(router.store_mla_calls), 1)
        _, _, got_nope, got_rope = router.store_mla_calls[0]
        self.assertTrue(torch.equal(torch.cat([got_nope, got_rope], dim=-1), k))


if __name__ == "__main__":
    unittest.main()
