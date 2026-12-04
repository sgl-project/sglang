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
"""Regression tests for metadata-only `get_v_head_dim()` and Triton `_value_widths()`.

Verifies that querying `v_head_dim` on FP4-quantized, composite, MLA, and zero-layer
KV pools never calls `get_value_buffer()` or `quant_method.dequantize_kv_tensor()`,
which would otherwise materialize a full-pool dequantized tensor on GPU and OOM.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    FP4MXBlock16KVCacheMethod,
)
from sglang.srt.mem_cache.kv.layout.mla import MLAView
from sglang.srt.mem_cache.kv.routed_cache import RoutedKVCache
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    MHATokenToKVPool,
    MiniMaxSparseKVPool,
    MLATokenToKVPool,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_triton_backend(
    *,
    window_sub_pools=(),
    use_mla=False,
    sliding_window_size=None,
):
    backend = TritonAttnBackend.__new__(TritonAttnBackend)
    backend.runner_ids = SimpleNamespace(window_sub_pools=window_sub_pools)
    backend.use_mla = use_mla
    backend.sliding_window_size = sliding_window_size
    backend.window_lengths = {}
    return backend


def _make_model_runner(pool, *, v_head_dim=256, swa_v_head_dim=None):
    model_config = SimpleNamespace(
        v_head_dim=v_head_dim,
        swa_v_head_dim=v_head_dim if swa_v_head_dim is None else swa_v_head_dim,
    )
    return SimpleNamespace(model_config=model_config, token_to_kv_pool=pool)


class TestKVPoolVHeadDimNoDequant(CustomTestCase):
    def test_hybrid_linear_fp4_pool_get_v_head_dim_skips_dequant(self):
        quant_method = FP4MXBlock16KVCacheMethod()
        pool = HybridLinearKVPool(
            size=16,
            dtype=torch.bfloat16,
            page_size=1,
            head_num=2,
            head_dim=256,
            full_attention_layer_ids=[3, 7],
            device="cpu",
            mamba_pool=None,
            enable_memory_saver=False,
            quant_method=quant_method,
        )
        backend = _make_triton_backend()
        runner = _make_model_runner(pool, v_head_dim=256)

        with (
            patch.object(
                quant_method,
                "dequantize_kv_tensor",
                side_effect=AssertionError("must not dequantize KV pool"),
            ),
            patch(
                "sglang.srt.layers.attention.triton_backend.mambaish_config",
                return_value=SimpleNamespace(full_attention_layer_ids=[3, 7]),
            ),
        ):
            self.assertEqual(pool.get_v_head_dim(), 256)
            self.assertEqual(backend._value_widths(runner), (256, ()))

    def test_triton_value_widths_plain_mha_fp4_pool_skips_dequant(self):
        quant_method = FP4MXBlock16KVCacheMethod()
        pool = MHATokenToKVPool(
            size=16,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=128,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
            quant_method=quant_method,
        )
        backend = _make_triton_backend()
        runner = _make_model_runner(pool, v_head_dim=128)

        with (
            patch.object(
                quant_method,
                "dequantize_kv_tensor",
                side_effect=AssertionError("must not dequantize KV pool"),
            ),
            patch(
                "sglang.srt.layers.attention.triton_backend.mambaish_config",
                return_value=None,
            ),
        ):
            self.assertEqual(backend._value_widths(runner), (128, ()))

    def test_composite_and_mla_pools_skip_get_value_buffer(self):
        mla_hybrid = HybridLinearKVPool(
            size=16,
            dtype=torch.bfloat16,
            page_size=1,
            head_num=1,
            head_dim=576,
            full_attention_layer_ids=[3],
            device="cpu",
            mamba_pool=None,
            enable_memory_saver=False,
            use_mla=True,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
        )
        with patch.object(
            mla_hybrid.full_kv_pool,
            "get_value_buffer",
            side_effect=AssertionError("must not call get_value_buffer"),
        ):
            self.assertEqual(mla_hybrid.get_v_head_dim(), 512)

        swa_pool = SWAKVPool(
            size=16,
            size_swa=16,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=128,
            swa_attention_layer_ids=[0],
            full_attention_layer_ids=[1],
            device="cpu",
            enable_memory_saver=False,
        )
        with patch.object(
            swa_pool.full_kv_pool,
            "get_value_buffer",
            side_effect=AssertionError("must not call get_value_buffer"),
        ):
            self.assertEqual(swa_pool.get_v_head_dim(), 128)

        minimax_pool = MiniMaxSparseKVPool(
            size=16,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=128,
            idx_head_dim=64,
            dense_layer_ids=[0],
            sparse_layer_ids=[1],
            device="cpu",
            enable_memory_saver=False,
            start_layer=0,
            end_layer=2,
        )
        with patch.object(
            minimax_pool.main_pool,
            "get_value_buffer",
            side_effect=AssertionError("must not call get_value_buffer"),
        ):
            self.assertEqual(minimax_pool.get_v_head_dim(), 128)

        mla_view = MLAView.__new__(MLAView)
        mla_view.kv_lora_rank = 512
        mla_view.start_layer = 0
        routed = RoutedKVCache.__new__(RoutedKVCache)
        routed._owner_view = mla_view
        with patch.object(
            mla_view,
            "get_value_buffer",
            side_effect=AssertionError("must not call get_value_buffer"),
        ):
            self.assertEqual(mla_view.get_v_head_dim(), 512)
            self.assertEqual(routed.get_v_head_dim(), 512)

    def test_zero_layer_pools_return_v_head_dim_without_buffer_read(self):
        zero_mha = MHATokenToKVPool(
            size=16,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=128,
            layer_num=0,
            device="cpu",
            enable_memory_saver=False,
        )
        zero_mla = MLATokenToKVPool(
            size=16,
            page_size=1,
            dtype=torch.bfloat16,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            layer_num=0,
            device="cpu",
            enable_memory_saver=False,
        )
        backend = _make_triton_backend()
        with patch(
            "sglang.srt.layers.attention.triton_backend.mambaish_config",
            return_value=None,
        ):
            self.assertEqual(zero_mha.get_v_head_dim(), 128)
            self.assertEqual(
                backend._value_widths(_make_model_runner(zero_mha, v_head_dim=128)),
                (128, ()),
            )
            self.assertEqual(zero_mla.get_v_head_dim(), 512)
            self.assertEqual(
                backend._value_widths(_make_model_runner(zero_mla, v_head_dim=512)),
                (512, ()),
            )

    def test_triton_value_widths_preserves_swa_first_mla_pool_without_buffer_read(self):
        swa_mla_pool = SWAKVPool(
            size=16,
            size_swa=16,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=576,
            swa_attention_layer_ids=[0],
            full_attention_layer_ids=[1],
            device="cpu",
            full_kv_pool_class=MLATokenToKVPool,
            swa_kv_pool_class=MLATokenToKVPool,
            full_kv_pool_kwargs={
                "page_size": 1,
                "kv_lora_rank": 512,
                "qk_rope_head_dim": 64,
                "device": "cpu",
                "enable_memory_saver": False,
            },
            swa_kv_pool_kwargs={
                "page_size": 1,
                "kv_lora_rank": 256,
                "qk_rope_head_dim": 64,
                "device": "cpu",
                "enable_memory_saver": False,
            },
            enable_memory_saver=False,
        )
        backend = _make_triton_backend(use_mla=True, sliding_window_size=128)
        runner = _make_model_runner(swa_mla_pool, v_head_dim=128, swa_v_head_dim=128)
        with (
            patch.object(
                swa_mla_pool.swa_kv_pool,
                "get_value_buffer",
                side_effect=AssertionError("must not call get_value_buffer"),
            ),
            patch(
                "sglang.srt.layers.attention.triton_backend.mambaish_config",
                return_value=None,
            ),
        ):
            self.assertEqual(swa_mla_pool.get_v_head_dim(), 512)
            self.assertEqual(backend._value_widths(runner), (256, ()))


if __name__ == "__main__":
    unittest.main()
