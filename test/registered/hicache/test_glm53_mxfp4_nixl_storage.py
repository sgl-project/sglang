"""400-byte ``mxfp4_ds_mla`` host pages through the NIXL file backend (HiCache L3).

The host pool is the standard page-first MLA mirror with 400-byte uint8 rows. An L3
write followed by a read into another host page must reproduce every byte, both
zero-copy and through the bounce buffers O_DIRECT falls back to (a 2-layer page is
51200 bytes, not 4 KiB aligned).
"""

import shutil
import tempfile
import unittest

import torch

from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig
from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# NIXL ships in the ROCm image, not in the CPU lane's python[dev] install.
register_amd_ci(est_time=10, stage="base-b", runner_config="1-gpu-small-amd")


def _host(pages=4, layers=2):
    device_pool = MLATokenToKVPool(
        size=pages * 64,
        page_size=64,
        dtype=torch.uint8,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        layer_num=layers,
        device="cpu",
        enable_memory_saver=False,
        use_dsa=True,
        override_kv_cache_dim=400,
    )
    return MLATokenToKVPoolHost(
        device_pool.get_device_pool_infos()[0].buffer_info,
        host_to_device_ratio=2,
        host_size=0,
        page_size=64,
        layout="page_first",
        pin_memory=False,
        device="cpu",
        override_kv_cache_dim=400,
        device_capacity_tokens=device_pool.size,
        start_layer=device_pool.start_layer,
        end_layer=device_pool.end_layer,
        target_layer_num=device_pool.layer_num,
    )


class TestGLM53MXFP4NixlStorage(CustomTestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="glm53_mxfp4_nixl_")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def _nixl(self, use_direct_io=False):
        try:
            from sglang.srt.mem_cache.storage.nixl.hicache_nixl import HiCacheNixl
        except ImportError:
            self.skipTest("NIXL not available")
        cfg = HiCacheStorageConfig(
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=True,
            is_page_first_layout=True,
            model_name="glm53-mxfp4-test",
            enable_storage_metrics=False,
            extra_config={
                "plugin": {"posix": {"active": True}},
                "use_direct_io": use_direct_io,
            },
        )
        try:
            return HiCacheNixl(storage_config=cfg, file_path=self.dir)
        except ImportError:
            self.skipTest("NIXL not available")

    def _roundtrip(self, nixl, *, zero_copy):
        host = _host()
        self.addCleanup(host.destroy)
        self.addCleanup(nixl.close)
        self.assertEqual(host.kv_cache_dim, 400)
        host.kv_buffer.copy_(
            torch.randint(
                0,
                256,
                host.kv_buffer.shape,
                generator=torch.Generator().manual_seed(0),
                dtype=torch.uint8,
            )
        )
        nixl.register_mem_pool_host(host)
        self.assertEqual(nixl.is_zero_copy, zero_copy)
        src = torch.arange(64, 128)  # host page 1
        dst = torch.arange(192, 256)  # host page 3
        expected = host.get_data_page(64).clone()
        self.assertFalse(torch.equal(host.get_data_page(192), expected))
        self.assertTrue(all(nixl.batch_set_v1(["page-a"], src)))
        self.assertTrue(all(nixl.batch_get_v1(["page-a"], dst)))
        self.assertTrue(torch.equal(host.get_data_page(192), expected))

    def test_zero_copy_roundtrip_is_byte_exact(self):
        self._roundtrip(self._nixl(), zero_copy=True)

    def test_direct_io_bounce_roundtrip_is_byte_exact(self):
        nixl = self._nixl(use_direct_io=True)
        if not nixl.needs_page_alignment:
            self.skipTest("NIXL file backend without O_DIRECT")
        self._roundtrip(nixl, zero_copy=False)


if __name__ == "__main__":
    unittest.main()
