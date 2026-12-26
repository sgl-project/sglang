# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.utils import (
    get_kv_transfer_buf_infos,
    setup_state_kv_args,
)
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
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

    def test_mha_fp4_pool_registers_kv_and_block_scales_for_pd(self):
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPoolFP4

        pool = MHATokenToKVPoolFP4(
            size=32,
            page_size=16,
            dtype=torch.bfloat16,
            head_num=4,
            head_dim=64,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
            enable_alt_stream=False,
        )
        allocator = SimpleNamespace(storage=None, state=None, get_kvcache=lambda: pool)
        storage = StaticKVStorage(None, allocator, num_hidden_layers=2)

        kv_ptrs, kv_lens, kv_items = get_kv_transfer_buf_infos(storage)
        expected_kv = pool.k_buffer + pool.v_buffer
        self.assertEqual(kv_ptrs, [t.data_ptr() for t in expected_kv])
        self.assertEqual(kv_lens, [t.nbytes for t in expected_kv])
        self.assertEqual(kv_items, [t[0].nbytes * 16 for t in expected_kv])

        kv_args = KVArgs()
        setup_state_kv_args(kv_args, storage, total_kv_layers=2)
        self.assertEqual(kv_args.state_types, [StateType.BLOCK_SCALE])
        expected_scales = pool.k_scale_buffer + pool.v_scale_buffer
        self.assertEqual(
            kv_args.state_data_ptrs[0], [t.data_ptr() for t in expected_scales]
        )
        self.assertEqual(
            kv_args.state_data_lens[0], [t.nbytes for t in expected_scales]
        )
        self.assertEqual(
            kv_args.state_item_lens[0], [t[0].nbytes * 16 for t in expected_scales]
        )

    def test_mla_fp4_pool_registers_kv_and_block_scales_for_pd(self):
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPoolFP4

        pool = MLATokenToKVPoolFP4(
            size=32,
            page_size=16,
            dtype=torch.bfloat16,
            kv_lora_rank=64,
            qk_rope_head_dim=16,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        allocator = SimpleNamespace(storage=None, state=None, get_kvcache=lambda: pool)
        storage = StaticKVStorage(None, allocator, num_hidden_layers=2)

        kv_ptrs, kv_lens, kv_items = get_kv_transfer_buf_infos(storage)
        self.assertEqual(kv_ptrs, [t.data_ptr() for t in pool.kv_buffer])
        self.assertEqual(kv_lens, [t.nbytes for t in pool.kv_buffer])
        self.assertEqual(kv_items, [t[0].nbytes * 16 for t in pool.kv_buffer])

        kv_args = KVArgs()
        setup_state_kv_args(kv_args, storage, total_kv_layers=2)
        self.assertEqual(kv_args.state_types, [StateType.BLOCK_SCALE])
        self.assertEqual(
            kv_args.state_data_ptrs[0], [t.data_ptr() for t in pool.kv_scale_buffer]
        )
        self.assertEqual(
            kv_args.state_data_lens[0], [t.nbytes for t in pool.kv_scale_buffer]
        )
        self.assertEqual(
            kv_args.state_item_lens[0],
            [t[0].nbytes * 16 for t in pool.kv_scale_buffer],
        )

    def test_mla_fp4_nonzero_page_pd_byte_copy_roundtrip_parity(self):
        """Copying a non-zero page using registered KV and BLOCK_SCALE item_lens
        must stay in-bounds and dequantize identically on decode."""
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPoolFP4

        page_size = 16
        pool_kwargs = dict(
            size=64,
            page_size=page_size,
            dtype=torch.bfloat16,
            kv_lora_rank=64,
            qk_rope_head_dim=16,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        prefill_pool = MLATokenToKVPoolFP4(**pool_kwargs)
        decode_pool = MLATokenToKVPoolFP4(**pool_kwargs)

        page_id = 2
        row_start, row_end = page_id * page_size, (page_id + 1) * page_size
        for layer in range(2):
            prefill_pool.kv_buffer[layer][row_start:row_end].fill_(0x35 + layer)
            prefill_pool.kv_scale_buffer[layer][row_start:row_end].fill_(0x7F + layer)

        storage = StaticKVStorage(
            None,
            SimpleNamespace(storage=None, state=None, get_kvcache=lambda: prefill_pool),
            num_hidden_layers=2,
        )
        _, kv_lens, kv_items = get_kv_transfer_buf_infos(storage)
        kv_args = KVArgs()
        setup_state_kv_args(kv_args, storage, total_kv_layers=2)
        scale_lens = kv_args.state_data_lens[0]
        scale_items = kv_args.state_item_lens[0]

        for layer in range(2):
            kv_lo = page_id * kv_items[layer]
            kv_hi = kv_lo + kv_items[layer]
            self.assertLessEqual(kv_hi, prefill_pool.kv_buffer[layer].nbytes)
            self.assertEqual(kv_lens[layer], prefill_pool.kv_buffer[layer].nbytes)
            src_kv = prefill_pool.kv_buffer[layer].reshape(-1).view(torch.uint8)
            dst_kv = decode_pool.kv_buffer[layer].reshape(-1).view(torch.uint8)
            dst_kv[kv_lo:kv_hi].copy_(src_kv[kv_lo:kv_hi])

            sc_lo = page_id * scale_items[layer]
            sc_hi = sc_lo + scale_items[layer]
            self.assertLessEqual(sc_hi, prefill_pool.kv_scale_buffer[layer].nbytes)
            self.assertEqual(
                scale_lens[layer], prefill_pool.kv_scale_buffer[layer].nbytes
            )
            src_sc = prefill_pool.kv_scale_buffer[layer].reshape(-1).view(torch.uint8)
            dst_sc = decode_pool.kv_scale_buffer[layer].reshape(-1).view(torch.uint8)
            dst_sc[sc_lo:sc_hi].copy_(src_sc[sc_lo:sc_hi])

            self.assertTrue(
                torch.equal(
                    decode_pool.get_key_buffer(layer)[row_start:row_end],
                    prefill_pool.get_key_buffer(layer)[row_start:row_end],
                )
            )

    def test_mla_fp4_draft_pool_rejected_by_untransferred_scale_guard(self):
        from sglang.srt.mem_cache.memory_pool import (
            MLATokenToKVPool,
            MLATokenToKVPoolFP4,
        )

        target = MLATokenToKVPool(
            size=32,
            page_size=16,
            dtype=torch.bfloat16,
            kv_lora_rank=64,
            qk_rope_head_dim=16,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        draft = MLATokenToKVPoolFP4(
            size=32,
            page_size=16,
            dtype=torch.bfloat16,
            kv_lora_rank=64,
            qk_rope_head_dim=16,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        allocator = SimpleNamespace(
            storage=None, state=None, get_kvcache=lambda: target
        )
        storage = StaticKVStorage(
            None, allocator, draft_token_to_kv_pool=draft, num_hidden_layers=2
        )
        with self.assertRaisesRegex(
            ValueError, "KV scales of a speculative draft pool"
        ):
            setup_state_kv_args(
                KVArgs(), storage, draft_token_to_kv_pool=draft, total_kv_layers=2
            )


if __name__ == "__main__":
    unittest.main()
