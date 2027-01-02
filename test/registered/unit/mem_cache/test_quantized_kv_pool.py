# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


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

    def test_mla_mxfp4_packed_rows_reject_raw_access(self):
        """Packed 400-byte rows cannot be written as combined rows or gathered
        raw; both entry points must fail loudly."""
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

        pool = MLATokenToKVPool(
            size=4,
            page_size=1,
            dtype=torch.uint8,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
            use_dsa=True,
            override_kv_cache_dim=400,
        )
        layer = SimpleNamespace(layer_id=0)
        loc = torch.tensor([1])
        row = torch.zeros((1, 1, 400), dtype=torch.uint8)
        with self.assertRaisesRegex(NotImplementedError, "combined-row KV writes"):
            pool.set_kv_buffer(layer, loc, row, None)
        with self.assertRaisesRegex(NotImplementedError, "raw MLA KV gathers"):
            pool.get_mla_kv_buffer(layer, loc)


if __name__ == "__main__":
    unittest.main()
