import json
import os
import sys
import tempfile
import types
import unittest
import unittest.mock
from types import SimpleNamespace

import torch

from sglang.srt.managers import cache_controller as cache_controller_module
from sglang.srt.mem_cache import hicache_auto_size as sizing
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.page_interleave import (
    PageInterleavePlacement,
    PageShardSpec,
)
from sglang.srt.mem_cache.pool_host import HostPoolGroup, PoolEntry, base, common
from sglang.srt.mem_cache.pool_host.common import HostTensorAllocator
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.pool_host.page_interleave import PageInterleaveHostPool
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context, get_memory
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_MODULE = "sglang_test_external_host_allocator"


class RecordingAllocator(HostTensorAllocator):
    """External allocator that records every hook HostKVCache calls."""

    external_backing = True
    registers_host_memory = True

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.calls = []
        self.accept = True
        self.fail_release = False

    def reserve_host_indices(self, pool, indices):
        self.calls.append(("reserve", indices.tolist()))
        return self.accept

    def release_host_indices(self, pool, indices):
        if self.fail_release:
            raise RuntimeError("release failed")
        self.calls.append(("release", indices.tolist()))

    def reset_host_indices(self, pool):
        self.calls.append(("reset", None))

    def translate_host_indices(self, pool, host_indices):
        return host_indices + 1000


class ArenaAllocator(HostTensorAllocator):
    """Backing with room for fewer tokens than the pool's logical slots."""

    def __init__(self, capacity_tokens):
        super().__init__()
        self.capacity = capacity_tokens
        self.used = 0

    def reserve_host_indices(self, pool, indices):
        if self.used + len(indices) > self.capacity:
            return False
        self.used += len(indices)
        return True

    def release_host_indices(self, pool, indices):
        self.used -= len(indices)

    def reset_host_indices(self, pool):
        self.used = 0


class TranslateOnlyAllocator(HostTensorAllocator):
    def translate_host_indices(self, pool, host_indices):
        return host_indices


class AnchorMappedAllocator(HostTensorAllocator):
    """Side-pool allocator that maps indices with the anchor's allocator."""

    def __init__(self, anchor):
        super().__init__()
        self.anchor = anchor

    def translate_host_indices(self, pool, host_indices):
        return self.anchor.translate_host_indices(pool, host_indices)


class NotAnAllocator:
    def __init__(self, config):
        pass


class _Backend:
    def __init__(self, translates):
        self._translates = translates

    def translates_host_indices(self):
        return self._translates


class TestExternalHostAllocator(CustomTestCase):
    PAGE = 2

    def setUp(self):
        module = types.ModuleType(_MODULE)
        module.HostArenaAllocator = RecordingAllocator
        module.NotAnAllocator = NotAnAllocator
        sys.modules[_MODULE] = module
        self.addCleanup(sys.modules.pop, _MODULE, None)

    @staticmethod
    def _published(extra_config):
        if not isinstance(extra_config, str):
            extra_config = json.dumps(extra_config)
        return get_context().override_server_args(
            hicache_storage_backend="dynamic",
            hicache_storage_backend_extra_config=extra_config,
        )

    def _host_pool(self, extra_config=None, host_to_device_ratio=2.0):
        if extra_config is None:
            extra_config = {"allocator": "external", "allocator_module": _MODULE}
        device = MHATokenToKVPool(
            size=self.PAGE * 2,
            page_size=self.PAGE,
            dtype=torch.float16,
            head_num=2,
            head_dim=4,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        with self._published(extra_config):
            host = MHATokenToKVPoolHost(
                buffer_info=device.get_device_pool_infos()[0].buffer_info,
                host_to_device_ratio=host_to_device_ratio,
                host_size=0,
                page_size=self.PAGE,
                layout="layer_first",
                pin_memory=True,
                device="cpu",
                allocator_type="external",
                device_capacity_tokens=device.size,
                start_layer=device.start_layer,
                end_layer=device.end_layer,
            )
        self.addCleanup(host.destroy)
        return host

    # Loader and extra config.

    def test_allocator_type_is_read_from_extra_config(self):
        with self._published({"allocator": "external", "allocator_module": _MODULE}):
            self.assertEqual(common.get_allocator_type(), "external")

    def test_loader_builds_configured_class_with_extra_config(self):
        config = {"allocator": "external", "allocator_module": _MODULE, "x": 1}
        with self._published(config):
            allocator = common.get_allocator_from_storage("external")
        self.assertIsInstance(allocator, RecordingAllocator)
        self.assertEqual(allocator.config, config)

    def test_loader_rejects_missing_module_and_non_allocator_class(self):
        with self._published({"allocator": "external"}):
            with self.assertRaises(ValueError):
                common.get_allocator_from_storage("external")
        bad = {
            "allocator": "external",
            "allocator_module": _MODULE,
            "allocator_class": "NotAnAllocator",
        }
        with self._published(bad):
            with self.assertRaises(TypeError):
                common.get_allocator_from_storage("external")

    def test_extra_config_from_file_selects_external_allocator(self):
        config = {"allocator": "external", "allocator_module": _MODULE}
        for ext, text in (
            (".json", json.dumps(config)),
            (".yaml", f"allocator: external\nallocator_module: {_MODULE}\n"),
            (".toml", f'allocator = "external"\nallocator_module = "{_MODULE}"\n'),
        ):
            with self.subTest(ext=ext):
                with tempfile.NamedTemporaryFile("w", suffix=ext, delete=False) as f:
                    f.write(text)
                self.addCleanup(os.unlink, f.name)
                with self._published("@" + f.name):
                    self.assertEqual(common.get_allocator_type(), "external")
                    allocator = common.get_allocator_from_storage("external")
                self.assertIsInstance(allocator, RecordingAllocator)

    def test_invalid_extra_config_raises_instead_of_falling_back(self):
        with self._published("{not json"):
            with self.assertRaises(ValueError):
                common.get_allocator_type()

    def test_hybrid_parser_uses_the_same_loader(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"prefetch_threshold": 64, "allocator": "external"}, f)
        self.addCleanup(os.unlink, f.name)
        extra, threshold, *_ = HybridCacheController.parse_storage_backend_extra_config(
            "@" + f.name
        )
        self.assertEqual(threshold, 64)
        self.assertEqual(extra["allocator"], "external")

    # Host memory sizing.

    def test_external_backing_skips_host_memory_budget(self):
        allocator = RecordingAllocator({})
        preflight = base.host_memory_preflight([1 << 50], allocator, "cuda")
        self.assertEqual(tuple(preflight), (1 << 50, 1 << 50))

    def test_auto_sizing_keeps_the_ratio_for_an_external_backing_allocator(self):
        """No host RAM is left, yet the default ratio stands: the arena backs it."""
        device = MHATokenToKVPool(
            size=128,
            page_size=self.PAGE,
            dtype=torch.float16,
            head_num=2,
            head_dim=4,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=SimpleNamespace(holds_state_slots=False),
            token_to_kv_pool_allocator=unittest.mock.Mock(
                get_kvcache=unittest.mock.Mock(return_value=device), storage=None
            ),
            page_size=self.PAGE,
        )
        extra_config = {"allocator": "external", "allocator_module": _MODULE}
        with (
            get_context().override_server_args(
                enable_hierarchical_cache=True,
                hicache_storage_backend="dynamic",
                hicache_storage_backend_extra_config=json.dumps(extra_config),
            ),
            unittest.mock.patch.object(
                base, "available_host_memory_bytes", return_value=0
            ),
            sizing.auto_size_hicache(params, None, enabled=True),
        ):
            self.assertEqual(get_memory().hicache_ratio, 2.0)

    def test_allocator_registered_memory_is_not_host_registered_again(self):
        with unittest.mock.patch.object(common, "_cuda_host_register") as register:
            buffer = common.alloc_with_host_register(
                (4, 8),
                dtype=torch.float16,
                device="cpu",
                pin_memory=True,
                allocator=RecordingAllocator({}),
            )
        register.assert_not_called()
        self.assertEqual(buffer._sglang_cuda_host_registered_ranges, [])

    # Pool hooks.

    def test_pool_calls_reserve_release_reset_and_translate(self):
        host = self._host_pool()
        allocator = host.allocator
        self.assertIsInstance(allocator, RecordingAllocator)
        self.assertIn(("reset", None), allocator.calls)

        allocator.calls.clear()
        indices = host.alloc(self.PAGE)
        self.assertIsNotNone(indices)
        self.assertEqual(allocator.calls, [("reserve", indices.tolist())])

        host_idx, dev_idx = host.prepare_transfer_indices(
            indices, torch.arange(self.PAGE), "kernel"
        )
        self.assertEqual(host_idx.tolist(), (indices + 1000).tolist())
        self.assertEqual(dev_idx.tolist(), list(range(self.PAGE)))

        allocator.calls.clear()
        host.free(indices)
        self.assertEqual(allocator.calls, [("release", indices.tolist())])

        allocator.calls.clear()
        host.clear()
        self.assertEqual(allocator.calls, [("reset", None)])

    def test_failed_reserve_makes_alloc_return_none_without_taking_slots(self):
        host = self._host_pool()
        available = host.available_size()
        host.allocator.accept = False
        self.assertIsNone(host.alloc(self.PAGE))
        self.assertEqual(host.available_size(), available)
        host.allocator.accept = True
        self.assertIsNotNone(host.alloc(self.PAGE))

    def test_failed_release_leaves_pool_unchanged_and_free_can_be_retried(self):
        host = self._host_pool()
        indices = host.alloc(self.PAGE)
        available = host.available_size()
        host.allocator.fail_release = True
        with self.assertRaises(RuntimeError):
            host.free(indices)
        self.assertTrue(host.slot_used[indices].all())
        self.assertEqual(host.available_size(), available)
        host.allocator.fail_release = False
        self.assertEqual(host.free(indices), self.PAGE)
        self.assertEqual(host.available_size(), available + self.PAGE)

    # KV backup when the allocator refuses.

    def test_host_alloc_evicts_and_retries_when_allocator_refuses(self):
        backups, total = 10, 2
        host = self._host_pool(host_to_device_ratio=8.0)
        self.assertGreater(host.available_size(), backups * total)
        host.allocator = ArenaAllocator(capacity_tokens=8)
        host.clear()
        group = HostPoolGroup([PoolEntry("kv", host, None, lambda layer: layer, True)])
        held = []
        evicted = []

        def evict_host(num_tokens):
            freed = 0
            while held and freed < num_tokens:
                freed += host.free(held.pop(0))
            evicted.append(freed)
            return freed

        for _ in range(backups):
            indices = group.alloc(total, pool="kv", reclaim=evict_host)
            self.assertIsNotNone(indices)
            held.append(indices)
        # The arena holds 4 backups; each later one evicted the oldest.
        self.assertEqual(evicted, [total] * (backups - 4))
        self.assertEqual(host.allocator.used, 8)

    def test_kv_backup_passes_eviction_for_a_reserving_allocator(self):
        host = self._host_pool()
        writes = []
        controller = SimpleNamespace(
            mem_pool_host=HostPoolGroup(
                [PoolEntry("kv", host, None, lambda layer: layer, True)]
            ),
            write=lambda device_indices, node_id, extra_pools, flush=True, reclaim=None: (
                writes.append(reclaim)
            ),
        )
        cache = SimpleNamespace(
            cache_controller=controller,
            evict_host=lambda num_tokens: 0,
            tree_core=SimpleNamespace(rotation_phase_of=lambda node_id: None),
        )
        UnifiedRadixCache._execute_kv_backup(cache, 0, torch.arange(2), {}, [])
        self.assertEqual(writes, [cache.evict_host])

    def test_kv_backup_keeps_the_controller_api_for_a_plain_allocator(self):
        host = self._host_pool()
        host.allocator = TranslateOnlyAllocator()
        calls = []
        controller = SimpleNamespace(
            mem_pool_host=HostPoolGroup(
                [PoolEntry("kv", host, None, lambda layer: layer, True)]
            ),
            # Controllers outside this repo may not accept reclaim.
            write=lambda device_indices, node_id, extra_pools, flush=True: calls.append(
                node_id
            ),
        )
        cache = SimpleNamespace(
            cache_controller=controller,
            evict_host=unittest.mock.Mock(return_value=0),
            tree_core=SimpleNamespace(rotation_phase_of=lambda node_id: None),
        )
        UnifiedRadixCache._execute_kv_backup(cache, 7, torch.arange(2), {}, [])
        self.assertEqual(calls, [7])

    # Unsupported combinations are rejected at startup.

    def test_pool_that_overrides_index_methods_rejects_hooked_allocator(self):
        host = self._host_pool()
        host.__class__ = type(
            "OverridingPool", (MHATokenToKVPoolHost,), {"alloc": lambda self, n: None}
        )
        with self.assertRaisesRegex(ValueError, "overrides alloc"):
            _validate(host, shares_host_tree=False)

    def test_default_allocator_is_accepted_by_any_pool(self):
        host = self._host_pool()
        host.allocator = HostTensorAllocator()
        host.__class__ = type(
            "OverridingPool", (MHATokenToKVPoolHost,), {"alloc": lambda self, n: None}
        )
        _validate(host, shares_host_tree=True)

    def test_reserving_allocator_rejected_when_ranks_share_the_host_tree(self):
        host = self._host_pool()
        _validate(host, shares_host_tree=False)
        with self.assertRaisesRegex(ValueError, "diverge"):
            _validate(host, shares_host_tree=True)
        host.allocator = TranslateOnlyAllocator()
        _validate(host, shares_host_tree=True)

    def test_decode_host_receive_rejects_hooked_allocator(self):
        host = self._host_pool()
        with self.assertRaisesRegex(ValueError, "Decode host receive"):
            _validate(host, receives_from_peers=True)
        host.allocator = TranslateOnlyAllocator()
        with self.assertRaisesRegex(ValueError, "Decode host receive"):
            _validate(host, receives_from_peers=True)
        host.allocator = HostTensorAllocator()
        _validate(host, receives_from_peers=True)

    def test_dcp_rejects_hooked_allocator(self):
        host = self._host_pool()
        host.dcp_size = 2
        for allocator in (RecordingAllocator({}), TranslateOnlyAllocator()):
            host.allocator = allocator
            with self.assertRaisesRegex(ValueError, "--dcp-size 2"):
                _validate(host)
        host.allocator = HostTensorAllocator()
        _validate(host)

    def test_storage_backend_must_translate_for_remapping_allocator(self):
        host = self._host_pool()
        with self.assertRaisesRegex(ValueError, "remaps host indices"):
            _check_storage(host, translates=False)
        _check_storage(host, translates=True)
        host.allocator = ArenaAllocator(capacity_tokens=8)
        _check_storage(host, translates=False)

    def test_each_overridden_hook_counts_as_using_hooks(self):
        for name in (
            "reserve_host_indices",
            "release_host_indices",
            "reset_host_indices",
            "translate_host_indices",
        ):
            cls = type("OneHook", (HostTensorAllocator,), {name: lambda *a: None})
            self.assertTrue(cls().uses_host_index_hooks, name)
        self.assertFalse(HostTensorAllocator().uses_host_index_hooks)

    def test_kv_sharding_wrapper_rejects_hooked_allocator(self):
        host = self._host_pool(host_to_device_ratio=4.0)
        spec = PageShardSpec(
            shard_rank=0,
            shard_size=2,
            page_size=self.PAGE,
            max_prefix_tokens=0,
            chunk_tokens=0,
        )
        wrapper = PageInterleaveHostPool(host, PageInterleavePlacement(spec))
        for mem_pool_host in (
            wrapper,
            HostPoolGroup([PoolEntry("kv", wrapper, None, lambda layer: layer, True)]),
        ):
            self.assertEqual(cache_controller_module.host_pools(mem_pool_host), [host])
            with self.assertRaisesRegex(ValueError, "PageInterleaveHostPool"):
                _validate_all(mem_pool_host)
            # The storage check sees the wrapped pool's remapping allocator.
            with self.assertRaisesRegex(ValueError, "remaps host indices"):
                _check_storage(mem_pool_host, translates=False)
            host.allocator, allocator = HostTensorAllocator(), host.allocator
            _validate_all(mem_pool_host)
            host.allocator = allocator

    def test_side_pool_on_anchor_indices_gets_no_reserve_or_release(self):
        kv = self._host_pool()
        side = self._host_pool()
        side.allocator.calls.clear()
        group = HostPoolGroup(
            [
                PoolEntry("kv", kv, None, lambda layer: layer, True),
                PoolEntry("indexer", side, None, lambda layer: layer),
            ]
        )
        kv.allocator.calls.clear()
        kv_indices = group.alloc(self.PAGE, pool="kv")
        self.assertEqual(kv.allocator.calls, [("reserve", kv_indices.tolist())])
        transfers = [PoolTransfer(name="indexer", indices_from_pool="kv")]
        group.resolve_host_transfers(
            transfers,
            primary_device_indices=torch.arange(self.PAGE),
            primary_host_indices=kv_indices,
        )
        self.assertEqual(transfers[0].host_indices.tolist(), kv_indices.tolist())
        self.assertEqual(group.release_transfers(transfers), 0)
        self.assertEqual(side.allocator.calls, [])

        # The documented contract: the side pool's allocator maps the anchor's
        # indices with the anchor's state, so both transfers reach the same rows.
        side.allocator = AnchorMappedAllocator(kv.allocator)
        side_rows, _ = side.prepare_transfer_indices(
            transfers[0].host_indices, transfers[0].device_indices, "kernel"
        )
        kv_rows, _ = kv.prepare_transfer_indices(
            kv_indices, torch.arange(self.PAGE), "kernel"
        )
        self.assertEqual(side_rows.tolist(), kv_rows.tolist())


def _validate(host, *, shares_host_tree=False, receives_from_peers=False):
    base.validate_host_allocator(
        host,
        shares_host_tree=lambda: shares_host_tree,
        receives_from_peers=lambda: receives_from_peers,
    )


def _validate_all(mem_pool_host):
    cache_controller_module.validate_host_allocators(
        mem_pool_host,
        shares_host_tree=lambda: False,
        receives_from_peers=lambda: False,
    )


def _check_storage(mem_pool_host, *, translates):
    cache_controller_module.check_storage_translates_host_indices(
        mem_pool_host, _Backend(translates), "file"
    )


if __name__ == "__main__":
    unittest.main()
