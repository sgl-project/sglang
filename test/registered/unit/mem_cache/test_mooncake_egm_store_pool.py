"""Unit tests for the segments a rank adds to the Mooncake Store pool."""

import json
import tempfile
import types
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.storage.mooncake_store import mooncake_hbm_segment as hbm
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    MooncakeStore,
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


class _HbmStore(_FakeStore):
    def __init__(self):
        super().__init__()
        self.mounted = set()
        self.unmount_error = 0

    def mount_segment(self, ptr, size, protocol, location):
        self.mounted.add(ptr)
        return {"ret": 0, "segment_ids": [ptr]}

    def unmount_segment(self, segment_ids):
        if self.unmount_error:
            return self.unmount_error
        self.mounted.difference_update(segment_ids)
        return 0


@contextmanager
def _fake_hbm_allocator():
    allocations = set()

    def allocate(segment):
        ptr = len(allocations) + 1
        allocations.add(ptr)
        return ptr

    def free(segment):
        if segment.ptr in segment.store.mounted:
            raise AssertionError("freed memory is still mounted")
        allocations.remove(segment.ptr)

    with (
        patch.object(hbm, "_fabric_supported", return_value=False),
        patch.object(hbm.MooncakeHbmSegment, "_allocate", allocate),
        patch.object(hbm.MooncakeHbmSegment, "_free", free),
    ):
        yield allocations


class TestMooncakeHbmLifecycle(CustomTestCase):
    def test_mount_exception_releases_allocation(self):
        """A rejected mount must not strand raw CUDA memory in a live engine."""
        store = _HbmStore()
        with (
            _fake_hbm_allocator() as allocations,
            patch.object(store, "mount_segment", side_effect=TypeError("mount failed")),
        ):
            with self.assertRaisesRegex(TypeError, "mount failed"):
                hbm.MooncakeHbmSegment(
                    store=store, size=4 << 20, protocol="rdma", device=0
                )
            self.assertEqual(allocations, set())

    def test_unmount_failure_retains_ownership_for_retry(self):
        """Failed unmount must retain the segment and allocation until retry succeeds."""
        store = _HbmStore()
        owner = object.__new__(MooncakeStore)
        with _fake_hbm_allocator() as allocations:
            owner.hbm_segment = hbm.MooncakeHbmSegment(
                store=store, size=4 << 20, protocol="rdma", device=0
            )
            store.unmount_error = -1
            with self.assertRaisesRegex(RuntimeError, "unmount"):
                owner.close()
            self.assertIsNotNone(owner.hbm_segment)
            self.assertEqual(allocations, store.mounted)
            self.assertTrue(allocations)
            store.unmount_error = 0
            owner.close()
            owner.close()
            self.assertEqual(allocations, set())
            self.assertEqual(store.mounted, set())

    def test_failed_store_warmup_rolls_back_hbm(self):
        """A failed runtime attach must release HBM mounted before warmup."""
        config = _make_storage_config(
            enable_egm_store_pool=False, hbm_segment_size="4mb"
        )
        module = "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store"
        with (
            _fake_hbm_allocator() as allocations,
            patch.dict("sys.modules", _fake_mooncake_modules(_HbmStore)),
            patch(f"{module}.torch.cuda.current_device", return_value=0),
            patch(
                f"{module}.get_schedule",
                return_value=SimpleNamespace(mem_fraction_static=0.9),
            ),
            patch.object(_HbmStore, "put", return_value=-1),
            patch(f"{module}.time.sleep"),
        ):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "Warmup put failed"):
                    MooncakeStore(config)
                self.assertEqual(allocations, set())
                self.assertEqual(_HbmStore.instances[-1].mounted, set())

    def test_lender_resolves_rank_nics_before_setup(self):
        """The lender must use per-rank NICs rather than send JSON to Mooncake."""
        for rank, expected_device in ((0, "ib0,ib1"), (1, "ib2,ib3")):

            class RankStore(_HbmStore):
                def setup(self, *args, **kwargs):
                    if args[5] != expected_device:
                        return -1
                    return super().setup(*args, **kwargs)

            with (
                self.subTest(rank=rank),
                _fake_hbm_allocator() as allocations,
                patch.dict("sys.modules", _fake_mooncake_modules(RankStore)),
                envs.MOONCAKE_MASTER.override("127.0.0.1:50051"),
                envs.MOONCAKE_DEVICE.override('{"0":"ib0,ib1","1":"ib2,ib3"}'),
            ):
                rank_args = {"tp_rank": rank} if rank else {}
                lender = hbm.MooncakeHbmLender(
                    size=4 << 20, device=0, mem_fraction_static=0.9, **rank_args
                )
                self.assertEqual(allocations, lender.store.mounted)
                self.assertTrue(allocations)
                lender.close()
                self.assertEqual(allocations, set())
                self.assertEqual(lender.store.mounted, set())


class TestMooncakeHbmFileConfig(CustomTestCase):
    def test_file_segment_survives_unrelated_extra_config(self):
        """File HBM sizing must survive unrelated extra keys; explicit zero disables it."""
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
                    ({"hbm_segment_size": "2gb"}, 2 << 30),
                    ({"hbm_segment_size": 0}, 0),
                ):
                    with self.subTest(extra=extra):
                        self.assertEqual(
                            load_mooncake_store_config(extra).hbm_segment_size, expected
                        )


if __name__ == "__main__":
    unittest.main()
