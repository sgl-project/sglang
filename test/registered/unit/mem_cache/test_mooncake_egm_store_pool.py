"""Unit tests for the segments a rank adds to the Mooncake Store pool."""

import json
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    load_mooncake_store_config,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


class _FakeStore:
    instances = []

    def __init__(self):
        self.setup_calls = []
        self.objects = {}
        type(self).instances.append(self)

    def setup(self, *args, **kwargs):
        self.setup_calls.append((args, kwargs))
        return 0

    def register_buffer(self, *args, **kwargs):
        return 0

    def put(self, key, value, *args):
        self.objects[key] = value
        return 0

    def is_exist(self, key):
        return 1 if key in self.objects else 0

    def get(self, key):
        return self.objects.get(key)


class _EgmMooncakeStore(_FakeStore):
    instances = []

    def setup(self, *args, **kwargs):
        """setup(self, config: dict) -> int

        enable_egm_store_pool: Use EGM DRAM for the global Store pool.
        """
        return super().setup(*args, **kwargs)


class _PreEgmMooncakeStore(_FakeStore):
    instances = []

    def setup(self, *args, **kwargs):
        """setup(self, config: dict) -> int"""
        return super().setup(*args, **kwargs)


def _fake_mooncake_modules(store_cls):
    mooncake = types.ModuleType("mooncake")
    mooncake_store = types.ModuleType("mooncake.store")
    mooncake_store.MooncakeDistributedStore = store_cls
    mooncake_store.ReplicateConfig = type("ReplicateConfig", (), {})
    return {"mooncake": mooncake, "mooncake.store": mooncake_store}


def _make_storage_config(**extra):
    return SimpleNamespace(
        tp_rank=0,
        tp_size=2,
        dcp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=False,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name="test",
        tp_lcm_size=None,
        should_split_heads=False,
        unified_suffixes=None,
        unified_chunk_spans=None,
        extra_config={
            "master_server_address": "127.0.0.1:50051",
            "metadata_server": "http://127.0.0.1:8080/metadata",
            "check_server": False,
            "global_segment_size": "4gb",
            "protocol": "nvlink",
            "enable_egm_store_pool": True,
            **extra,
        },
    )


def _build_store(store_cls, storage_config):
    store_cls.instances = []
    with patch.dict("sys.modules", _fake_mooncake_modules(store_cls)):
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
            MooncakeStore,
        )

        with envs.MOONCAKE_LOCAL_HOSTNAME.override("127.0.0.2:12345"):
            MooncakeStore(storage_config)
    return store_cls.instances[-1]


class TestMooncakeEgmStorePoolSetup(CustomTestCase):
    def test_egm_pool_requires_mooncake_support(self):
        """A Mooncake without EGM support ignores unknown setup keys, so SGLang
        must refuse instead of silently building an ordinary pool."""
        with self.assertRaisesRegex(RuntimeError, "enable_egm_store_pool"):
            _build_store(_PreEgmMooncakeStore, _make_storage_config())
        self.assertEqual(_PreEgmMooncakeStore.instances[-1].setup_calls, [])


class TestMooncakeEmbeddingStoreRejectsEgm(CustomTestCase):
    def test_embedding_store_refuses_egm_before_mounting_a_segment(self):
        """The embedding store mounts its segment through the positional setup(),
        which builds an ordinary pool that NVLink peers cannot read."""
        _EgmMooncakeStore.instances = []
        with (
            patch.dict("sys.modules", _fake_mooncake_modules(_EgmMooncakeStore)),
            envs.MOONCAKE_MASTER.override("127.0.0.1:50051"),
            envs.MOONCAKE_PROTOCOL.override("nvlink"),
            envs.MOONCAKE_ENABLE_EGM_STORE_POOL.override(True),
        ):
            from sglang.srt.mem_cache.storage.mooncake_store.mooncake_embedding_store import (
                MooncakeEmbeddingStore,
            )

            with self.assertRaisesRegex(ValueError, "enable_egm_store_pool"):
                MooncakeEmbeddingStore()
        self.assertEqual(_EgmMooncakeStore.instances[-1].setup_calls, [])


class TestMooncakeStoreSegmentKeysOverrideEnvEndpoint(CustomTestCase):
    def test_hbm_segment_size_applies_when_endpoint_comes_from_env(self):
        """The endpoint can come from the env while extra_config only sets this
        rank's segments; dropping the key there would silently lend no HBM."""
        with envs.MOONCAKE_MASTER.override("127.0.0.1:50051"):
            self.assertEqual(load_mooncake_store_config(None).hbm_segment_size, 0)
            cfg = load_mooncake_store_config({"hbm_segment_size": "1.5gb"})
        self.assertEqual(cfg.hbm_segment_size, 3 << 29)

    def test_file_hbm_size_survives_unrelated_extra_config(self):
        """File sizing was ignored, and unrelated extra keys reset it to zero."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as config_file:
            json.dump(
                {
                    "master_server_address": "127.0.0.1:50051",
                    "hbm_segment_size": "1.5gb",
                },
                config_file,
            )
            config_file.flush()
            with envs.SGLANG_HICACHE_MOONCAKE_CONFIG_PATH.override(config_file.name):
                for extra, expected in (
                    (None, 3 << 29),
                    ({"load_mode": "prefetch"}, 3 << 29),
                    ({"hbm_segment_size": 0}, 0),
                ):
                    with self.subTest(extra=extra):
                        self.assertEqual(
                            load_mooncake_store_config(extra).hbm_segment_size, expected
                        )


if __name__ == "__main__":
    unittest.main()
