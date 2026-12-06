"""Page format and resolved logical KV dtype namespace storage keys.

The unified pool's host mirror stores whole page envelopes, whose bytes are
token-major entries. A page persisted under another format has the same size,
so only the key can keep it from being read back as a unified page: the
storage model name carries the pool's format tag, and an untagged page misses.

CPU-only.

    python -m pytest test/registered/unit/mem_cache/test_hicache_storage_format_tag.py -v
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers import cache_controller
from sglang.srt.managers.cache_controller import storage_model_name
from sglang.srt.mem_cache.cache_representation import (
    native_linear_state_descriptor,
    representation_fingerprint,
)
from sglang.srt.mem_cache.hicache_storage import HiCacheFile, HiCacheStorageConfig
from sglang.srt.mem_cache.memory_pool_host import LogicalHostPool
from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.srt.mem_cache.pool_host.unified import UnifiedPageEnvelopeHostPool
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
    def test_linear_representation_isolates_file_readers(self):
        """Equal-sized BF16/FP16 state rows must not share persisted objects."""

        def descriptor(dtype):
            host = SimpleNamespace(
                layout="page_first",
                page_size=1,
                temporal_buffer=torch.empty((2, 1, 1, 2, 4, 4), dtype=dtype),
                conv_buffer=[torch.empty((2, 1, 1, 8, 3), dtype=torch.bfloat16)],
                slot_state_buffers=[],
            )
            return native_linear_state_descriptor(
                host, pool_name="mamba", layer_ids=(3,)
            )

        a = representation_fingerprint(None, [descriptor(torch.bfloat16)])
        b = representation_fingerprint(None, [descriptor(torch.float16)])
        self.assertNotEqual(a, b)
        with tempfile.TemporaryDirectory() as root:

            def reader(fingerprint):
                name = storage_model_name(
                    "org/model",
                    HostKVCache,
                    torch.bfloat16,
                    cache_representation_fingerprint=fingerprint,
                )
                return HiCacheFile(_config(name), file_path=root)

            payload = torch.arange(64, dtype=torch.uint8)
            self.assertTrue(reader(a).set("same-prefix", payload))
            fresh = reader(a)
            self.assertTrue(fresh.exists("same-prefix"))
            restored = fresh.get("same-prefix", torch.empty_like(payload))
            torch.testing.assert_close(restored, payload)
            self.assertFalse(reader(b).exists("same-prefix"))
            self.assertFalse(reader(None).exists("same-prefix"))

    def test_collector_uses_effective_scales_not_file_names(self):
        from sglang.srt.layers.radix_attention import RadixAttention
        from sglang.srt.model_executor.model_runner_components.load_model_utils import (
            _kv_cache_scales_to_tensors,
            get_kv_cache_scale_fingerprint,
        )

        def model(scale):
            result = torch.nn.Module()
            # Avoid backend initialization: the collector needs only layer metadata.
            layer = RadixAttention.__new__(RadixAttention)
            torch.nn.Module.__init__(layer)
            layer.layer_id = 0
            layer.k_scale = scale
            layer.v_scale = scale
            layer.k_scale_float = None
            layer.v_scale_float = None
            result.add_module("attention", layer)
            _kv_cache_scales_to_tensors(result, "cpu")
            return result

        def fingerprint(instance):
            return get_kv_cache_scale_fingerprint(instance, kv_cache_dtype="fp8_e4m3")

        a = model(0.25)
        self.assertEqual(fingerprint(a), fingerprint(model(0.25)))
        self.assertNotEqual(fingerprint(a), fingerprint(model(0.5)))
        a.attention.k_scale_float = 0.5
        self.assertNotEqual(fingerprint(a), fingerprint(model(0.25)))
        self.assertIsNone(get_kv_cache_scale_fingerprint(a, kv_cache_dtype="bfloat16"))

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


if __name__ == "__main__":
    unittest.main()
