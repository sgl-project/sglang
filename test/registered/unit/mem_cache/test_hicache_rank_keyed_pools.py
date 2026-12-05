"""Legacy L3 keys and writers follow whether a pool's bytes differ across TP ranks."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import shutil
import tempfile
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.storage.fast_file.fast_file_store import HiCacheFastFile
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.test.test_utils import CustomTestCase


def _config(tp_rank, *, rank_replicated=None, extra_config=None):
    return HiCacheStorageConfig(
        tp_rank=tp_rank,
        tp_size=2,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=True,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name="m",
        extra_config=extra_config,
        rank_replicated=rank_replicated,
    )


def _mooncake_kv_keys(config):
    store = MooncakeStore.__new__(MooncakeStore)
    store.storage_config = config
    store.is_mla_backend = True
    store.dcp_size = 1
    store.unified_suffixes = None
    store.should_split_heads = False
    store.mla_suffix = ""
    store.mha_suffix = str(config.tp_rank)
    store.mem_pool_host = SimpleNamespace(
        page_size=1, get_page_buffer_meta=lambda indices: ([64], [8])
    )
    keys, _, _ = store._batch_preprocess(["page"], torch.arange(1))
    return keys


class TestHiCacheRankKeyedPools(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.tmpdir = tempfile.mkdtemp(prefix="hicache_rank_keyed_")
        self.addCleanup(shutil.rmtree, self.tmpdir, True)

    def test_mooncake_fused_mha_draft_kv_keys_carry_the_rank(self):
        """An MLA page carrying a fused MHA draft's rank-local heads must not
        share one Mooncake key across TP ranks; plain MLA keys stay shared."""
        fused = [_mooncake_kv_keys(_config(r, rank_replicated=False)) for r in (0, 1)]
        self.assertNotEqual(fused[0], fused[1])
        plain = [_mooncake_kv_keys(_config(r)) for r in (0, 1)]
        self.assertEqual(plain, [["page__k"], ["page__k"]])

    def test_fast_file_fused_mha_draft_writes_on_every_rank(self):
        """With eviction configured, a non-zero TP rank of an MLA target with a
        fused MHA draft must still write its own rank-local pages."""
        config = _config(
            1,
            rank_replicated=False,
            extra_config={"max_size": "1M", "evict_high_watermark": 1.0},
        )
        backend = HiCacheFastFile(config, file_path=self.tmpdir)
        self.addCleanup(backend.close)
        self.assertTrue(backend.set("page", torch.ones(8, dtype=torch.uint8)))

    def test_file_mha_draft_under_mla_is_rank_keyed_and_backed_up(self):
        """Under a replicated MLA target, each TP rank must write and read its
        own MHA draft heads in the file backend, not TP0's copy."""
        draft = MHATokenToKVPoolHost.__new__(MHATokenToKVPoolHost)
        keys = []
        for rank in (0, 1):
            config = _config(rank, extra_config={"file_storage_path": self.tmpdir})
            backend = HiCacheFile(config)
            backend.register_mem_host_pool_v2(draft, PoolName.DRAFT)
            keys.append(backend._get_component_key("page", PoolName.DRAFT))
            controller = HybridCacheController.__new__(HybridCacheController)
            controller.storage_config = config
            controller.storage_backend = backend
            controller.storage_backend_type = "file"
            controller.mem_pool_host = SimpleNamespace(
                entry_map={PoolName.DRAFT: SimpleNamespace(host_pool=draft)}
            )
            self.assertTrue(controller.should_backup(PoolTransfer(PoolName.DRAFT)))
        self.assertNotEqual(keys[0], keys[1])


if __name__ == "__main__":
    unittest.main()
