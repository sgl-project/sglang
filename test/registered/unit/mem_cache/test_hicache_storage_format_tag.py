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

import hashlib
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers import cache_controller
from sglang.srt.managers.cache_controller import storage_model_name
from sglang.srt.mem_cache.device_pool_info import MLABufferInfo, MLASplitBuffers
from sglang.srt.mem_cache.hicache_storage import HiCacheFile, HiCacheStorageConfig
from sglang.srt.mem_cache.memory_pool_host import LogicalHostPool
from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.srt.mem_cache.pool_host.mla import (
    MLAHostAllocation,
    MLATokenToKVPoolHost,
    _mla_record_format_tag,
)
from sglang.srt.mem_cache.pool_host.unified import UnifiedPageEnvelopeHostPool
from sglang.srt.mem_cache.storage.fast_file.fast_file_store import HiCacheFastFile
from sglang.srt.mem_cache.storage.fast_file.lru_file_evictor import temp_suffix_alias
from sglang.test.test_utils import CustomTestCase


def _config(model_name, *, is_mla_model=False, tp_size=1):
    return HiCacheStorageConfig(
        tp_rank=0,
        tp_size=tp_size,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=is_mla_model,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name=model_name,
    )


def _dummy_mla_host(
    kv_cache_dim: int,
    packed_fp8: bool,
    dtype: torch.dtype = torch.float8_e4m3fn,
) -> MLATokenToKVPoolHost:
    return MLATokenToKVPoolHost(
        MLAHostAllocation(
            dtype=dtype,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            kv_cache_dim=kv_cache_dim,
            size_per_token=kv_cache_dim * dtype.itemsize,
            packed_fp8=packed_fp8,
        ),
        device_capacity_tokens=16,
        start_layer=0,
        end_layer=1,
        target_layer_num=1,
        host_to_device_ratio=2,
        host_size=0,
        page_size=1,
        layout="page_first",
        pin_memory=False,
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

    def test_mla_record_format_separates_raw_and_scaled_fp8(self):
        raw = _dummy_mla_host(576, packed_fp8=False)
        raw_same = _dummy_mla_host(576, packed_fp8=False)
        scaled = _dummy_mla_host(656, packed_fp8=True)
        scaled_same = _dummy_mla_host(656, packed_fp8=True)
        for host in (raw, raw_same, scaled, scaled_same):
            self.addCleanup(host.destroy)
        raw_name = storage_model_name("org/model", raw, torch.float8_e4m3fn)
        scaled_name = storage_model_name("org/model", scaled, torch.float8_e4m3fn)
        self.assertNotEqual(raw_name, scaled_name)
        self.assertEqual(
            raw_name, storage_model_name("org/model", raw_same, torch.float8_e4m3fn)
        )
        self.assertEqual(
            scaled_name,
            storage_model_name("org/model", scaled_same, torch.float8_e4m3fn),
        )
        self.assertIn("dtype_float8_e4m3fn", raw_name)
        self.assertIn("dtype_float8_e4m3fn", scaled_name)

    def test_non_fp8_mla_keys_keep_existing_names(self):
        for dtype, suffix in (
            (torch.bfloat16, "bfloat16"),
            (torch.float16, "float16"),
        ):
            with self.subTest(dtype=dtype):
                host = _dummy_mla_host(576, packed_fp8=False, dtype=dtype)
                self.addCleanup(host.destroy)
                self.assertEqual(
                    storage_model_name("org/model", host, dtype),
                    f"org/model-dtype_{suffix}",
                )

    def test_non_dummy_mla_buffer_uses_same_record_tag(self):
        for kv_cache_dim, packed_fp8 in ((576, False), (656, True)):
            with self.subTest(kv_cache_dim=kv_cache_dim, packed_fp8=packed_fp8):
                host = _dummy_mla_host(
                    kv_cache_dim, packed_fp8=packed_fp8, dtype=torch.uint8
                )
                self.addCleanup(host.destroy)
                buffer = torch.zeros((16, 1, kv_cache_dim), dtype=torch.uint8)
                info = MLABufferInfo(
                    buffers=(buffer,),
                    data_ptrs=None,
                    layer_indices=(0,),
                    device_layer_num=1,
                    page_size=1,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    kv_cache_dim=kv_cache_dim,
                    dtype=torch.uint8,
                    device=buffer.device,
                    packed_fp8=packed_fp8,
                    scales=None,
                )
                self.assertEqual(
                    host.record_format_tag,
                    _mla_record_format_tag(info, kv_cache_dim),
                )

    def test_native_split_records_keep_legacy_key_behavior(self):
        buffer = torch.zeros((16, 1, 576), dtype=torch.uint8)
        split = MLASplitBuffers(
            k=buffer,
            v=None,
            index_k=None,
            index_scales=None,
            index_layer_indices=(),
            k_width=576,
            v_width=0,
            index_width=0,
        )
        info = MLABufferInfo(
            buffers=split,
            data_ptrs=None,
            layer_indices=(0,),
            device_layer_num=1,
            page_size=1,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            kv_cache_dim=576,
            dtype=torch.uint8,
            device=buffer.device,
            packed_fp8=False,
            scales=None,
        )
        self.assertIsNone(_mla_record_format_tag(info, 576))

    def test_mla_record_format_isolates_file_pages_in_both_directions(self):
        raw = _dummy_mla_host(576, packed_fp8=False)
        scaled = _dummy_mla_host(656, packed_fp8=True)
        self.addCleanup(raw.destroy)
        self.addCleanup(scaled.destroy)
        raw_name = storage_model_name("org/model", raw, torch.float8_e4m3fn)
        scaled_name = storage_model_name("org/model", scaled, torch.float8_e4m3fn)
        with tempfile.TemporaryDirectory() as root:
            raw_payload = torch.arange(64, dtype=torch.uint8)
            scaled_payload = 255 - raw_payload
            self.assertTrue(
                HiCacheFile(_config(raw_name), file_path=root).set(
                    "raw-page", raw_payload
                )
            )
            self.assertTrue(
                HiCacheFile(_config(scaled_name), file_path=root).set(
                    "scaled-page", scaled_payload
                )
            )
            self.assertFalse(
                HiCacheFile(_config(scaled_name), file_path=root).exists("raw-page")
            )
            self.assertFalse(
                HiCacheFile(_config(raw_name), file_path=root).exists("scaled-page")
            )
            raw_result = HiCacheFile(_config(raw_name), file_path=root).get(
                "raw-page", torch.empty_like(raw_payload)
            )
            scaled_result = HiCacheFile(_config(scaled_name), file_path=root).get(
                "scaled-page", torch.empty_like(scaled_payload)
            )
            torch.testing.assert_close(raw_result, raw_payload)
            torch.testing.assert_close(scaled_result, scaled_payload)

    def test_long_fp8_model_name_uses_bounded_file_suffix(self):
        raw = _dummy_mla_host(576, packed_fp8=False)
        self.addCleanup(raw.destroy)
        model_name = storage_model_name("org/" + "x" * 220, raw, torch.float8_e4m3fn)
        key = "a" * 64
        payload = torch.arange(64, dtype=torch.uint8)
        with tempfile.TemporaryDirectory() as root:
            store = HiCacheFile(_config(model_name), file_path=root)
            self.assertLessEqual(
                len((key + store.config_suffix + ".bin").encode()), 255
            )
            self.assertTrue(store.set(key, payload))
            reader = HiCacheFile(_config(model_name), file_path=root)
            self.assertTrue(reader.exists(key))
            result = reader.get(key, torch.empty_like(payload))
            torch.testing.assert_close(result, payload)

    def test_sidecar_and_fast_temp_names_stay_within_component_limit(self):
        raw = _dummy_mla_host(576, packed_fp8=False)
        self.addCleanup(raw.destroy)
        model_name = storage_model_name("org/" + "x" * 108, raw, torch.float8_e4m3fn)
        key = "a" * 64
        sidecar_key = key + ".indexer"
        payload = torch.arange(64, dtype=torch.uint8)
        with tempfile.TemporaryDirectory() as root:
            store = HiCacheFile(_config(model_name), file_path=root)
            self.assertLessEqual(
                len((key + store.config_suffix + ".bin").encode()), 255
            )
            self.assertGreater(
                len((sidecar_key + store.config_suffix + ".bin").encode()), 255
            )
            suffixed = store._get_suffixed_key(sidecar_key)
            self.assertLessEqual(len((suffixed + ".bin").encode()), 255)
            self.assertTrue(store.set(sidecar_key, payload))
            result = store.get(sidecar_key, torch.empty_like(payload))
            torch.testing.assert_close(result, payload)

            fast = HiCacheFastFile(_config(model_name), file_path=root)
            fast_suffixed = fast._get_suffixed_key(sidecar_key)
            self.assertLessEqual(
                len(os.path.basename(fast._page_path(fast_suffixed)).encode()), 255
            )
            self.assertTrue(fast.set(sidecar_key, payload))
            fast_result = fast.get(sidecar_key, torch.empty_like(payload))
            torch.testing.assert_close(fast_result, payload)
            alias = temp_suffix_alias(fast.config_suffix)
            self.assertTrue(
                fast._evictor._is_matching_temp(f"{'a' * 64}{alias}.bin.tmp.1.2.abcdef")
            )

    def test_mamba_temp_aliases_are_cleaned_on_startup_and_clear(self):
        raw = _dummy_mla_host(576, packed_fp8=False)
        self.addCleanup(raw.destroy)
        model_name = storage_model_name("org/" + "x" * 108, raw, torch.float8_e4m3fn)
        config = _config(model_name, is_mla_model=True)
        with tempfile.TemporaryDirectory() as root:
            fast = HiCacheFastFile(config, file_path=root)
            self.addCleanup(fast.close)
            self.assertNotEqual(fast.config_suffix, fast.tp_config_suffix)
            stem = hashlib.sha256(b"mamba").hexdigest() + temp_suffix_alias(
                fast.tp_config_suffix
            )
            stale = os.path.join(fast.file_path, f"{stem}.bin.tmp.1.2.abcdef")
            with open(stale, "wb") as file:
                file.write(b"stale")
            os.utime(stale, (1, 1))

            restarted = HiCacheFastFile(config, file_path=root)
            self.addCleanup(restarted.close)
            self.assertFalse(os.path.exists(stale))

            mamba_key = "b" * 64 + ".mamba"
            page = os.path.join(
                restarted.file_path, restarted._get_suffixed_key(mamba_key) + ".bin"
            )
            with open(page, "wb") as file:
                file.write(b"page")
            with open(stale, "wb") as file:
                file.write(b"temp")
            unrelated = os.path.join(restarted.file_path, "unrelated.bin")
            with open(unrelated, "wb") as file:
                file.write(b"keep")
            self.assertTrue(restarted.clear())
            self.assertFalse(os.path.exists(page))
            self.assertFalse(os.path.exists(stale))
            self.assertTrue(os.path.exists(unrelated))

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


if __name__ == "__main__":
    unittest.main()
