"""Post-capture KV sizing under decode context parallelism (CPU)."""

import dataclasses
import types
import unittest

import torch

from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
from sglang.srt.model_executor.model_runner_components.kv_pool_runtime import (
    scale_pool_config,
)
from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")


class _Allocator(BaseTokenToKVPoolAllocator):
    def __init__(self, size, page_size, pool_page_size):
        self.size, self.page_size = size, page_size
        self._kvcache = types.SimpleNamespace(page_size=pool_page_size)
        self.cleared = False

    def clear(self):
        self.cleared = True

    def alloc(self, need_size):
        raise NotImplementedError

    def free(self, free_index):
        raise NotImplementedError


def _config(**kw):
    fields = {f.name for f in dataclasses.fields(MemoryPoolConfig)}
    base = {name: None for name in fields}
    base.update(max_total_num_tokens=0, max_running_requests=1)
    base.update(kw)
    return MemoryPoolConfig(**{k: v for k, v in base.items() if k in fields})


class TestDCPResize(unittest.TestCase):
    def test_allocator_resize_keeps_the_dcp_widened_id_space(self):
        # Built as the configurator does under DCP 8: rows * 8 ids, page 64 * 8.
        alloc = _Allocator(size=8000 * 8, page_size=64 * 8, pool_page_size=64)
        alloc.resize(_config(max_total_num_tokens=6400))
        self.assertEqual(alloc.size, 6400 * 8)
        self.assertEqual(alloc.num_pages, 6400 // 64)
        self.assertTrue(alloc.cleared)

    def test_allocator_resize_without_dcp_is_unchanged(self):
        alloc = _Allocator(size=8000, page_size=64, pool_page_size=64)
        alloc.resize(_config(max_total_num_tokens=6400))
        self.assertEqual((alloc.size, alloc.num_pages), (6400, 100))

    def test_draft_config_scales_by_loc_space_scale(self):
        cfg = _config(max_total_num_tokens=6400, full_max_total_num_tokens=6400)
        scaled = scale_pool_config(cfg, 8)
        self.assertEqual(scaled.max_total_num_tokens, 51200)
        self.assertEqual(scaled.full_max_total_num_tokens, 51200)
        self.assertIsNone(scaled.swa_max_total_num_tokens)
        self.assertIs(scale_pool_config(cfg, 1), cfg)

    def test_mla_owners_scale_tokens_across_backing_hooks(self):
        class _Owner:
            def __init__(self):
                self.prefixed = []
                self.finalized = []

            def ensure_prefix(self, n):
                self.prefixed.append(n)

            def finalize(self, n):
                self.finalized.append(n)

        latent, index = _Owner(), _Owner()

        class _MLAPool(MLATokenToKVPool):
            def _create_buffers(self):
                self.kv_buffer = [
                    torch.empty((0,), dtype=self.store_dtype, device=self.device)
                ]
                self._post_capture_owners = [
                    (latent, lambda r: r),
                    (index, lambda r: r * 8),
                ]

        pool = _MLAPool(
            size=1024,
            page_size=64,
            dtype=torch.bfloat16,
            kv_lora_rank=8,
            qk_rope_head_dim=4,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
            use_dsa=True,
            post_capture_active=True,
        )

        pool.ensure_backed_tokens(128)
        with pool.backed_prefix_view(200):
            self.assertEqual(pool._backed_view_rows, 256)
        pool._finalize_backing_tokens(512)

        self.assertEqual(latent.prefixed, [128, 256])
        self.assertEqual(index.prefixed, [128 * 8, 256 * 8])
        self.assertEqual(latent.finalized, [512])
        self.assertEqual(index.finalized, [512 * 8])
        self.assertEqual(pool.size, 512)


if __name__ == "__main__":
    unittest.main()
