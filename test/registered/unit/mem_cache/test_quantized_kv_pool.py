# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0

import unittest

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

    def test_mla_move_skips_empty_layers(self):
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

        pool = MLATokenToKVPool(8, 1, torch.bfloat16, 16, 16, 2, "cpu", False)
        pool.kv_buffer[0] = pool.kv_buffer[0][:0]
        pool.kv_buffer[1][1].fill_(7)
        pool.move_kv_cache(torch.tensor([2]), torch.tensor([1]))
        self.assertEqual(pool.kv_buffer[0].shape[0], 0)
        self.assertTrue(torch.equal(pool.kv_buffer[1][2], pool.kv_buffer[1][1]))
        empty = MLATokenToKVPool(8, 1, torch.bfloat16, 16, 16, 0, "cpu", False)
        empty.move_kv_cache(torch.tensor([2]), torch.tensor([1]))
        self.assertEqual(empty.data_ptrs.numel(), 0)

    def test_mla_move_broadcast_and_mismatch(self):
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPoolFP4

        pool = MLATokenToKVPoolFP4(8, 1, torch.bfloat16, 16, 16, 1, "cpu", False)
        tgt = torch.arange(1, 5)
        buffers = pool.kv_buffer + pool.kv_scale_buffer
        for buf in buffers:
            buf[7].fill_(3)
        pool.move_kv_cache(tgt, torch.tensor([7]))
        for buf in buffers:
            self.assertTrue(torch.equal(buf[tgt], buf[7].expand_as(buf[tgt])))
        with self.assertRaises(RuntimeError):
            pool.move_kv_cache(tgt, torch.tensor([5, 6]))

    def test_mla_move_rejects_short_indices(self):
        from sglang.kernels.ops.kvcache.cache_move import copy_all_layer_kv_cache_func

        full = torch.arange(4)
        ptrs = torch.empty(0, dtype=torch.uint64)
        for dst, src in ((full[:2], full), (full, full[:2])):
            with self.assertRaisesRegex(ValueError, "at least num_locs"):
                copy_all_layer_kv_cache_func(ptrs, full[:0], dst, src, 4, 4, {})


if __name__ == "__main__":
    unittest.main()
