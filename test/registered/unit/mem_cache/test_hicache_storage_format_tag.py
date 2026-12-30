"""Page format and resolved logical KV dtype namespace storage keys.

The unified pool's host mirror stores whole page envelopes, whose bytes are
token-major entries. A page persisted under another format has the same size,
so only the key can keep it from being read back as a unified page: the
storage model name carries the pool's format tag, and an untagged page misses.

CPU-only.

    python -m pytest test/registered/unit/mem_cache/test_hicache_storage_format_tag.py -v
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers import cache_controller
from sglang.srt.managers.cache_controller import storage_model_name
from sglang.srt.mem_cache.device_pool_info import MambaStateBufferInfo
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.mamba_checkpoint_pool import MambaCheckpointPool
from sglang.srt.mem_cache.memory_pool_host import LogicalHostPool
from sglang.srt.mem_cache.pool_host import HostPoolGroup, PoolEntry
from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.pool_host.unified import UnifiedPageEnvelopeHostPool
from sglang.srt.mem_cache.storage.fast_file.fast_file_store import HiCacheFastFile
from sglang.test.test_utils import CustomTestCase


def _config(model_name):
    return HiCacheStorageConfig(
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=False,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name=model_name,
    )


class TestStorageModelName(CustomTestCase):
    def test_logical_anchor_pool_uses_the_server_dtype(self):
        """A logical anchor has no physical dtype but still needs isolated keys."""
        pool = LogicalHostPool(size=4, page_size=2)
        self.assertEqual(
            storage_model_name("org/model", pool, torch.bfloat16),
            "org/model-dtype_bfloat16",
        )

    def test_unified_pool_tags_the_model_name(self):
        tag = UnifiedPageEnvelopeHostPool.storage_format_tag
        self.assertIsNotNone(tag)
        self.assertEqual(
            storage_model_name(
                "org/model", UnifiedPageEnvelopeHostPool, torch.bfloat16
            ),
            f"org/model-{tag}-dtype_bfloat16",
        )
        self.assertEqual(
            storage_model_name(None, UnifiedPageEnvelopeHostPool, torch.bfloat16),
            f"{tag}-dtype_bfloat16",
        )

    def test_untagged_page_misses_under_the_unified_name(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        untagged = HiCacheFile(
            _config(storage_model_name("org/model", HostKVCache, torch.bfloat16)),
            file_path=root,
        )
        tagged = HiCacheFile(
            _config(
                storage_model_name(
                    "org/model", UnifiedPageEnvelopeHostPool, torch.bfloat16
                )
            ),
            file_path=root,
        )
        self.assertTrue(untagged.set("page-0", torch.zeros(64, dtype=torch.uint8)))
        self.assertTrue(untagged.exists("page-0"))
        self.assertFalse(tagged.exists("page-0"))

    def test_file_pages_are_isolated_by_logical_dtype(self):
        """Same-sized BF16/FP16 and raw FP8 pages must never alias on disk."""
        for host_pool in (HostKVCache, UnifiedPageEnvelopeHostPool):
            with (
                self.subTest(host_pool=host_pool),
                tempfile.TemporaryDirectory() as root,
            ):
                readers = []
                legacy = HiCacheFile(_config("org/model"), file_path=root)
                legacy.set("page-0", torch.zeros(64, dtype=torch.uint8))
                for index, dtype in enumerate(
                    (
                        torch.bfloat16,
                        torch.float16,
                        torch.float8_e4m3fn,
                        torch.float8_e5m2,
                    ),
                    start=1,
                ):
                    model_name = storage_model_name("org/model", host_pool, dtype)
                    store = HiCacheFile(_config(model_name), file_path=root)
                    self.assertFalse(store.exists("page-0"))
                    payload = torch.full((64,), index, dtype=torch.uint8)
                    self.assertTrue(store.set("page-0", payload))
                    readers.append((dtype, payload))
                # Fresh readers recompute the name and restore persisted bytes.
                for dtype, payload in readers:
                    reader = HiCacheFile(
                        _config(storage_model_name("org/model", host_pool, dtype)),
                        file_path=root,
                    )
                    self.assertTrue(reader.exists("page-0"))
                    result = reader.get("page-0", torch.empty_like(payload))
                    self.assertIsNotNone(result)
                    torch.testing.assert_close(result, payload)

    def test_controller_uses_resolved_device_dtype(self):
        """Host/FP8 backing bytes must not replace the logical dtype in keys."""
        controller = SimpleNamespace(
            enable_storage_metrics=False,
            mem_pool_host=SimpleNamespace(layout="page_first"),
            storage_host_pool=LogicalHostPool(size=4, page_size=2),
            get_attn_cp_rank_and_size=lambda: (0, 1),
            _build_unified_plan=lambda *_: None,
        )
        parallel = SimpleNamespace(
            tp_rank=0, tp_size=1, pp_rank=0, pp_size=1, attn_dcp_size=1, attn_dcp_rank=0
        )
        with (
            patch.object(cache_controller, "get_parallel", return_value=parallel),
            patch.object(
                cache_controller, "is_dp_attention_enabled", return_value=False
            ),
        ):
            for routed in (False, True):
                for dtype in (
                    torch.bfloat16,
                    torch.float16,
                    torch.float8_e4m3fn,
                    torch.float8_e5m2,
                    None,
                    "auto",
                ):
                    with self.subTest(routed=routed, dtype=dtype):
                        view = SimpleNamespace(store_dtype=torch.uint8)
                        if dtype is not None:
                            view.dtype = dtype
                        controller.mem_pool_device = (
                            SimpleNamespace(
                                layer_router=SimpleNamespace(
                                    sub_pools=lambda: [SimpleNamespace(name="kv")],
                                    view=lambda _: view,
                                )
                            )
                            if routed
                            else view
                        )
                        if dtype is None or dtype == "auto":
                            with self.assertRaisesRegex(ValueError, "resolved logical"):
                                cache_controller.HiCacheController._generate_storage_config(
                                    controller, "org/model"
                                )
                        else:
                            config = cache_controller.HiCacheController._generate_storage_config(
                                controller, "org/model"
                            )
                            self.assertEqual(
                                config.model_name,
                                storage_model_name("org/model", HostKVCache, dtype),
                            )

    def test_mamba_effective_format_isolates_raw_and_shares_packed_int8_keys(self):
        """Raw and packed-INT8 Mamba states use distinct L3 keys in the same
        storage root while both packed-INT8 modes share identical keys."""
        info = MambaStateBufferInfo(
            conv=(torch.zeros((2, 4, 3, 16), dtype=torch.bfloat16),),
            temporal=torch.zeros((2, 4, 4, 16, 16), dtype=torch.float32),
        )
        ckpt_pool = MambaCheckpointPool(
            num_layers=2,
            num_slots=4,
            num_heads=4,
            head_v_dim=16,
            head_k_dim=16,
            conv_shapes=[(3, 16)],
            conv_dtype=torch.bfloat16,
            temporal_dtype=torch.float32,
            device="cpu",
        )
        raw_mamba = MambaPoolHost(
            info,
            host_to_device_ratio=2.0,
            host_size=0,
            device_capacity=4,
            pin_memory=False,
            layout="page_first_direct",
            temporal_quant=None,
        )
        int8_mamba = MambaPoolHost(
            info,
            host_to_device_ratio=2.0,
            host_size=0,
            device_capacity=4,
            pin_memory=False,
            layout="page_first_direct",
            temporal_quant="int8",
        )
        ckpt_mamba = MambaPoolHost(
            info,
            host_to_device_ratio=2.0,
            host_size=0,
            device_capacity=ckpt_pool.num_slots,
            pin_memory=False,
            layout="page_first_direct",
            temporal_quant="int8",
            checkpoint_pool=ckpt_pool,
        )
        dv1_info = MambaStateBufferInfo(
            conv=(torch.zeros((2, 4, 3, 16), dtype=torch.bfloat16),),
            temporal=torch.zeros((2, 4, 4, 1, 16), dtype=torch.float32),
        )
        dv1_mamba = MambaPoolHost(
            dv1_info,
            host_to_device_ratio=2.0,
            host_size=0,
            device_capacity=4,
            pin_memory=False,
            layout="page_first_direct",
            temporal_quant="int8",
        )
        for pool in (raw_mamba, int8_mamba, ckpt_mamba, dv1_mamba):
            self.addCleanup(pool.destroy)

        self.assertEqual(raw_mamba.storage_format_tag, "mamba-float32")
        self.assertEqual(int8_mamba.storage_format_tag, "mamba-int8-float32")
        self.assertEqual(ckpt_mamba.storage_format_tag, "mamba-int8-float32")
        self.assertEqual(dv1_mamba.storage_format_tag, "mamba-float32")

        parallel = SimpleNamespace(
            tp_rank=0, tp_size=1, pp_rank=0, pp_size=1, attn_dcp_size=1, attn_dcp_rank=0
        )

        def make_storage_config(mamba_host):
            anchor = LogicalHostPool(size=4, page_size=1)
            group = HostPoolGroup(
                [
                    PoolEntry(
                        name=PoolName.KV,
                        host_pool=anchor,
                        device_pool=None,
                        layer_mapper=lambda lid: lid,
                        is_primary_index_anchor=True,
                    ),
                    PoolEntry(
                        name=PoolName.MAMBA,
                        host_pool=mamba_host,
                        device_pool=None,
                        layer_mapper=lambda lid: lid,
                    ),
                ]
            )
            controller = SimpleNamespace(
                enable_storage_metrics=False,
                mem_pool_host=group,
                storage_host_pool=anchor,
                mem_pool_device=SimpleNamespace(dtype=torch.bfloat16),
                get_attn_cp_rank_and_size=lambda: (0, 1),
                _build_unified_plan=lambda *_: None,
            )
            with (
                patch.object(cache_controller, "get_parallel", return_value=parallel),
                patch.object(
                    cache_controller, "is_dp_attention_enabled", return_value=False
                ),
            ):
                return cache_controller.HiCacheController._generate_storage_config(
                    controller, "org/model"
                )

        raw_cfg = make_storage_config(raw_mamba)
        int8_cfg = make_storage_config(int8_mamba)
        ckpt_cfg = make_storage_config(ckpt_mamba)
        self.assertNotEqual(raw_cfg.model_name, ckpt_cfg.model_name)
        self.assertEqual(int8_cfg.model_name, ckpt_cfg.model_name)
        self.assertEqual(
            ckpt_cfg.model_name, "org/model-mamba-int8-float32-dtype_bfloat16"
        )

        raw_mamba.temporal_buffer[0].fill_(1.25)
        raw_mamba.conv_buffer[0][0].fill_(2.0)
        int8_mamba.temporal_buffer[0].fill_(77)
        int8_mamba.conv_buffer[0][0].fill_(3.5)

        transfer = PoolTransfer(
            name=PoolName.MAMBA,
            host_indices=torch.tensor([0]),
            keys=["page-0"],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )

        for backend_kind in ("file", "fast_file"):
            with (
                self.subTest(backend=backend_kind),
                tempfile.TemporaryDirectory() as root,
            ):
                if backend_kind == "file":
                    raw_store = HiCacheFile(raw_cfg, file_path=root)
                    int8_store = HiCacheFile(int8_cfg, file_path=root)
                    ckpt_store = HiCacheFile(ckpt_cfg, file_path=root)
                else:
                    anchor_stub = LogicalHostPool(size=4, page_size=1)
                    anchor_stub.dtype = torch.bfloat16
                    anchor_stub.size_per_token = 64
                    raw_store = HiCacheFastFile(raw_cfg, anchor_stub, file_path=root)
                    int8_store = HiCacheFastFile(int8_cfg, anchor_stub, file_path=root)
                    ckpt_store = HiCacheFastFile(ckpt_cfg, anchor_stub, file_path=root)
                    for store in (raw_store, int8_store, ckpt_store):
                        self.addCleanup(store.close)

                for store, mamba_pool in (
                    (raw_store, raw_mamba),
                    (int8_store, int8_mamba),
                    (ckpt_store, ckpt_mamba),
                ):
                    store.register_mem_host_pool_v2(mamba_pool, PoolName.MAMBA)
                    self.assertTrue(
                        store.set("page-0", torch.full((64,), 9, dtype=torch.uint8))
                    )

                self.assertEqual(
                    raw_store.batch_set_v2([transfer]), {PoolName.MAMBA: [True]}
                )
                # Enabling INT8 checkpoints against the existing L3 directory
                # misses the raw .mamba page cleanly and writes its own page.
                self.assertEqual(
                    ckpt_store.batch_exists_v2(["page-0"], [transfer]).kv_hit_pages,
                    0,
                )
                self.assertEqual(
                    int8_store.batch_set_v2([transfer]), {PoolName.MAMBA: [True]}
                )
                # Both packed INT8 modes hit and restore each other's .mamba page.
                self.assertEqual(
                    ckpt_store.batch_exists_v2(["page-0"], [transfer]).kv_hit_pages,
                    1,
                )
                ckpt_mamba.temporal_buffer[0].zero_()
                ckpt_mamba.conv_buffer[0][0].zero_()
                self.assertEqual(
                    ckpt_store.batch_get_v2([transfer]), {PoolName.MAMBA: [True]}
                )
                self.assertTrue(
                    torch.equal(
                        ckpt_mamba.get_data_page(0, flat=True),
                        int8_mamba.get_data_page(0, flat=True),
                    )
                )
                # Raw .mamba page remains intact (not deleted as corrupt).
                expected_raw = raw_mamba.get_data_page(0, flat=True).clone()
                raw_mamba.temporal_buffer[0].zero_()
                self.assertEqual(
                    raw_store.batch_get_v2([transfer]), {PoolName.MAMBA: [True]}
                )
                self.assertTrue(
                    torch.equal(raw_mamba.get_data_page(0, flat=True), expected_raw)
                )


if __name__ == "__main__":
    unittest.main()
