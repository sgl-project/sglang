# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0

import unittest

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _nvfp4_mha_pool(linear: bool, native: bool, quant_method=None):
    """A pool stub carrying only what the NVFP4 scale accessor reads."""
    from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
        NVFP4KVCacheMethod,
    )
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    pool = object.__new__(MHATokenToKVPool)
    pool.page_size = 64
    pool.quant_method = quant_method or object.__new__(NVFP4KVCacheMethod)
    # Linear scales are slot-major; native TRT-LLM scales are page-major.
    linear_shape, native_shape = (4 * 64, 2, 8), (4, 2, 64, 8)
    for name, on, shape in (
        ("k_scale_buffer", linear, linear_shape),
        ("v_scale_buffer", linear, linear_shape),
        ("native_k_scale_buffer", native, native_shape),
        ("native_v_scale_buffer", native, native_shape),
    ):
        bufs = [torch.zeros(shape, dtype=torch.uint8) for _ in range(2)]
        setattr(pool, name, bufs if on else None)
    return pool


class TestQuantizedKVPool(unittest.TestCase):
    def test_mla_fp4_move_kv_cache_moves_block_scales_with_data(self):
        """move_kv_cache carries each slot's block scales with its FP4 data;
        stale target scales would dequantize the moved data wrong."""
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPoolFP4

        pool = MLATokenToKVPoolFP4(
            size=6,
            page_size=1,
            dtype=torch.bfloat16,
            kv_lora_rank=16,
            qk_rope_head_dim=16,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        for layer_id, (data, scale) in enumerate(
            zip(pool.kv_buffer, pool.kv_scale_buffer)
        ):
            data.copy_(torch.arange(data.numel()).reshape(data.shape) + 50 * layer_id)
            scale.copy_(
                torch.arange(scale.numel()).reshape(scale.shape) + 200 + 20 * layer_id
            )
        src_loc = torch.tensor([5, 6], dtype=torch.int64)
        tgt_loc = torch.tensor([1, 2], dtype=torch.int64)
        expected = [
            (data[src_loc].clone(), scale[src_loc].clone())
            for data, scale in zip(pool.kv_buffer, pool.kv_scale_buffer)
        ]

        pool.move_kv_cache(tgt_loc, src_loc)

        for (data, scale), (want_data, want_scale) in zip(
            zip(pool.kv_buffer, pool.kv_scale_buffer), expected
        ):
            self.assertTrue(torch.equal(data[tgt_loc], want_data))
            self.assertTrue(torch.equal(scale[tgt_loc], want_scale))

    def test_nvfp4_mha_ships_both_scale_layouts_one_page_per_item(self):
        """PD ships linear (FP8 prefill) and native (decode) NVFP4 scales; each
        item must be one page, or decode reads another page's scales."""
        ptrs, lens, item_lens = _nvfp4_mha_pool(
            linear=True, native=True
        ).get_kv_scale_buf_infos()

        self.assertEqual(len(ptrs), 4 * 2)
        for length, item_len in zip(lens, item_lens):
            self.assertEqual(item_len, 2 * 64 * 8)
            self.assertEqual(length // item_len, 4)

    def test_only_the_nvfp4_quant_method_ships_mha_block_scales(self):
        """Scale buffers alone must not ship: NPU ModelSlim MXFP8 registers its
        scales elsewhere and would ship them twice."""
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            UnquantizedKVCacheMethod,
        )

        unquantized = _nvfp4_mha_pool(
            linear=True, native=False, quant_method=UnquantizedKVCacheMethod()
        )
        self.assertFalse(unquantized.has_nvfp4_block_scales())
        self.assertTrue(
            _nvfp4_mha_pool(linear=True, native=True).has_nvfp4_block_scales()
        )


if __name__ == "__main__":
    unittest.main()
