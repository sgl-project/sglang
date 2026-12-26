import os
import tempfile
import types
import unittest
from unittest.mock import patch

from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _fake_store_class():
    class FakeMooncakeDistributedStore:
        instances = []

        def __init__(self):
            self.setup_kwargs = None
            self.objects = {}
            type(self).instances.append(self)

        def setup(self, *args, **kwargs):
            self.setup_kwargs = kwargs
            return 0

        def register_buffer(self, *args, **kwargs):
            return 0

        def put(self, key, value, *args):
            self.objects[key] = value
            return 0

        def get(self, key):
            return self.objects.get(key)

        def is_exist(self, key):
            return 1 if key in self.objects else 0

        def batch_is_exist(self, keys):
            return [1 if key in self.objects else 0 for key in keys]

        def remove(self, key):
            self.objects.pop(key, None)
            return 0

    return FakeMooncakeDistributedStore


def _fake_mooncake_modules(fake_store_cls, *, with_exist_options=False):
    mooncake = types.ModuleType("mooncake")
    mooncake_store = types.ModuleType("mooncake.store")
    mooncake_store.MooncakeDistributedStore = fake_store_cls
    if with_exist_options:

        class FakeExistOptions:
            def __init__(self):
                self.prefetch_to_memory = False

        mooncake_store.ExistOptions = FakeExistOptions
    return {
        "mooncake": mooncake,
        "mooncake.store": mooncake_store,
    }


def _fake_host_pool_modules():
    pool_host = types.ModuleType("sglang.srt.mem_cache.pool_host")

    class HostKVCache:
        pass

    class HostTensorAllocator:
        pass

    pool_host.HostKVCache = HostKVCache
    pool_host.HostTensorAllocator = HostTensorAllocator

    pool_host_mla = types.ModuleType("sglang.srt.mem_cache.pool_host.mla")

    class MLATokenToKVPoolHost:
        pass

    pool_host_mla.MLATokenToKVPoolHost = MLATokenToKVPoolHost
    return {
        "sglang.srt.mem_cache.pool_host": pool_host,
        "sglang.srt.mem_cache.pool_host.mla": pool_host_mla,
    }


def _make_config(
    *,
    tp_rank,
    pp_rank,
    ssd_offload_path,
    dp_rank=0,
    tp_size=8,
    attn_cp_rank=0,
    attn_cp_size=1,
):
    return HiCacheStorageConfig(
        tp_rank=tp_rank,
        tp_size=tp_size,
        pp_rank=pp_rank,
        pp_size=1,
        dp_rank=dp_rank,
        attn_cp_rank=attn_cp_rank,
        attn_cp_size=attn_cp_size,
        is_mla_model=False,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name="test",
        extra_config={
            "master_server_address": "127.0.0.1:50051",
            "check_server": False,
            "global_segment_size": 1024 * 1024,
            "enable_ssd_offload": True,
            "ssd_offload_path": ssd_offload_path,
        },
    )


def _make_store(
    *,
    tp_rank,
    pp_rank,
    ssd_offload_path,
    dp_rank=0,
    tp_size=8,
    attn_cp_rank=0,
    attn_cp_size=1,
):
    fake_store_cls = _fake_store_class()
    cfg = _make_config(
        tp_rank=tp_rank,
        pp_rank=pp_rank,
        ssd_offload_path=ssd_offload_path,
        dp_rank=dp_rank,
        tp_size=tp_size,
        attn_cp_rank=attn_cp_rank,
        attn_cp_size=attn_cp_size,
    )
    with patch.dict(
        "sys.modules",
        {
            **_fake_mooncake_modules(fake_store_cls),
            **_fake_host_pool_modules(),
        },
    ):
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
            MooncakeStore,
        )

        MooncakeStore(cfg)
    return fake_store_cls.instances[-1]


class TestMooncakeSsdOffloadPath(CustomTestCase):
    def test_dp_ranks_are_distinct_when_attn_tp_rank_is_zero(self):
        # dp-attention with attn_tp_size 1: every DP rank reports tp_rank 0
        with tempfile.TemporaryDirectory() as base:
            paths = {
                _make_store(
                    tp_rank=0, pp_rank=0, ssd_offload_path=base, dp_rank=dp_rank
                ).setup_kwargs["ssd_offload_path"]
                for dp_rank in range(8)
            }
            self.assertEqual(len(paths), 8)
            self.assertIn(os.path.join(base, "rank_5_0_0_0"), paths)

    def test_cp_ranks_are_distinct_with_dp_attention(self):
        """CP peers with identical DP/TP/PP ranks must not share SSD files."""
        with tempfile.TemporaryDirectory() as base:
            paths = {
                _make_store(
                    tp_rank=0,
                    pp_rank=0,
                    ssd_offload_path=base,
                    dp_rank=dp_rank,
                    tp_size=1,
                    attn_cp_rank=cp_rank,
                    attn_cp_size=4,
                ).setup_kwargs["ssd_offload_path"]
                for dp_rank in range(2)
                for cp_rank in range(4)
            }
            self.assertEqual(len(paths), 8)

    def test_enable_ssd_prefetch_passes_dict_setup_with_private_rank_offload_path(self):
        fake_store_cls = _fake_store_class()
        with tempfile.TemporaryDirectory() as base:
            cfg = _make_config(tp_rank=2, pp_rank=0, ssd_offload_path=base, dp_rank=1)
            cfg.extra_config["enable_ssd_prefetch"] = True
            cfg.extra_config["local_buffer_size"] = 0
            cfg.extra_config["ssd_prefetch_cooldown_sec"] = 3
            cfg.extra_config["ssd_prefetch_dedup_ttl_sec"] = 15
            captured = []
            orig_setup = fake_store_cls.setup

            def record_setup(store_self, *args, **kwargs):
                captured.append((args, kwargs))
                return orig_setup(store_self, *args, **kwargs)

            fake_store_cls.setup = record_setup
            with patch.dict(
                "sys.modules",
                {
                    **_fake_mooncake_modules(fake_store_cls, with_exist_options=True),
                    **_fake_host_pool_modules(),
                },
            ):
                from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
                    MooncakeStore,
                )

                enabled_store = MooncakeStore(cfg)
                self.assertIsNotNone(enabled_store._prefetch_exist_options)
                self.assertTrue(
                    enabled_store._prefetch_exist_options.prefetch_to_memory
                )

                disabled_cfg = _make_config(
                    tp_rank=2, pp_rank=0, ssd_offload_path=base, dp_rank=2
                )
                disabled_store = MooncakeStore(disabled_cfg)
                self.assertIsNone(disabled_store._prefetch_exist_options)

            self.assertEqual(len(captured), 2)
            (setup_dict,), kwargs = captured[0]
            self.assertEqual(kwargs, {})
            self.assertTrue(setup_dict["enable_ssd_prefetch"])
            self.assertEqual(setup_dict["local_buffer_size"], 0)
            self.assertEqual(setup_dict["ssd_prefetch_cooldown_sec"], 3)
            self.assertEqual(setup_dict["ssd_prefetch_dedup_ttl_sec"], 15)
            self.assertEqual(
                setup_dict["ssd_offload_path"],
                os.path.join(base, "rank_1_2_0_0"),
            )

            # Fallback to positional setup() must also clear _prefetch_exist_options.
            fallback_cls = _fake_store_class()
            orig_fb_setup = fallback_cls.setup

            def reject_dict_setup(store_self, *args, **kwargs):
                if len(args) == 1 and isinstance(args[0], dict):
                    raise TypeError("dict setup unsupported")
                return orig_fb_setup(store_self, *args, **kwargs)

            fallback_cls.setup = reject_dict_setup
            with patch.dict(
                "sys.modules",
                {
                    **_fake_mooncake_modules(fallback_cls, with_exist_options=True),
                    **_fake_host_pool_modules(),
                },
            ):
                from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
                    MooncakeStore,
                )

                fb_cfg = _make_config(
                    tp_rank=2, pp_rank=0, ssd_offload_path=base, dp_rank=3
                )
                fb_cfg.extra_config["enable_ssd_prefetch"] = True
                fb_store = MooncakeStore(fb_cfg)
                self.assertIsNone(fb_store._prefetch_exist_options)


if __name__ == "__main__":
    unittest.main()
