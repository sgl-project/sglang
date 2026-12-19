# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""The storage backend's view of the initial host-pool registration burst.

``on_host_pools_registered`` fires exactly once per attach, immediately after
the last call of the initial burst: the anchor pool on the base controller
(its whole burst), after the per-pool v2 loop on the hybrid controller (which
continues the burst after super() returns). Pools registered later (dynamic
sidecars) arrive through v2 alone and do not re-fire the hook.

    python3 -m pytest test/registered/unit/mem_cache/test_hicache_storage_registration_hook.py -v
"""

import contextlib
import threading
import unittest
import weakref
from types import SimpleNamespace
from typing import Any, List, Optional
from unittest import mock

import torch

from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.cpp_utils.native_hash import _load_native_hash_module
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.pool_host import HostPoolGroup, PoolEntry
from sglang.srt.mem_cache.storage import StorageBackendFactory
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    MooncakeBaseStore,
    MooncakeStore,
)
from sglang.srt.mem_cache.unified_cache.storage_attachment import StorageAttachment
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

PAGE = 16


class RecordingBackend:
    """A backend that records the registration calls it receives."""

    def __init__(
        self,
        order: List[str],
        fail_on_complete: bool = False,
        consumes_kv_hints: bool = False,
    ):
        self.order = order
        self.fail_on_complete = fail_on_complete
        self.closed = False
        self._consumes_kv_hints = consumes_kv_hints

    def register_mem_pool_host(self, mem_pool_host: Any) -> None:
        self.order.append("v1")

    def register_mem_host_pool_v2(self, host_pool: Any, host_pool_name: Any) -> None:
        self.order.append(f"v2:{host_pool_name}")

    def on_host_pools_registered(self) -> None:
        self.order.append("complete")
        if self.fail_on_complete:
            raise RuntimeError("registration failed in the backend")

    def close(self) -> None:
        self.closed = True

    def consumes_kv_hints(self) -> bool:
        return self._consumes_kv_hints


def _fake_pool(name: str) -> SimpleNamespace:
    """The HostPoolGroup surface, without CUDA."""
    return SimpleNamespace(
        name=name,
        layout="page_first",
        page_size=PAGE,
        device="cpu",
        size=128,
        logical_size=128,
        can_use_write_back_jit=True,
    )


def _entry(name: PoolName, pool: Any, is_anchor: bool = False) -> PoolEntry:
    return PoolEntry(
        name=name,
        host_pool=pool,
        device_pool=SimpleNamespace(),
        layer_mapper=lambda layer: layer,
        is_primary_index_anchor=is_anchor,
    )


def _group() -> HostPoolGroup:
    return HostPoolGroup(
        [
            _entry(PoolName.KV, _fake_pool("kv"), is_anchor=True),
            _entry(PoolName.MAMBA, _fake_pool("mamba")),
        ]
    )


def _controller(cls: type, storage_host_pool: Any, mem_pool_host: Any) -> Any:
    """Only the attributes ``attach_storage_backend`` reads."""
    controller = object.__new__(cls)
    controller.enable_storage = False
    controller.storage_stop_event = threading.Event()
    controller.prefetch_thread = controller.prefetch_io_aux_thread = None
    controller._storage_worker_failures = {}
    controller.prefetch_sync_thread = controller.backup_thread = None
    controller.storage_host_pool = storage_host_pool
    controller.mem_pool_host = mem_pool_host
    controller.page_size = PAGE
    controller.host_memory_mode = "cache"
    controller.tp_group = None
    controller.attn_cp_group = None
    controller.attn_tp_group = None
    controller.pp_group = None
    controller.prefetch_hit_queue = None
    controller.prefetch_hits_sync_groups = []
    controller.prefetch_completion_sync_groups = []
    if cls is HybridCacheController:
        controller.pp_prefetch_state_lock = threading.Lock()
        controller.pp_prefetch_states = {}
        controller.pp_prefetch_decisions = {}
        controller.pp_prefetch_command_thread = None
        controller.pp_prefetch_command_group = None
        controller.extra_host_mem_release_queues = {}
    return controller


@contextlib.contextmanager
def _native_hash(build_error: Optional[Exception]):
    if build_error is None:
        # Skip the JIT C++ build; TestNativeHashPrecondition drives the real load path.
        with mock.patch("sglang.srt.managers.cache_controller.ensure_native_hash"):
            yield
        return
    _load_native_hash_module.cache_clear()
    try:
        with mock.patch(
            "sglang.srt.utils.cpp_extension_loader.load_extension_with_recovery",
            side_effect=build_error,
        ):
            yield
    finally:
        _load_native_hash_module.cache_clear()


def _attach(
    controller: Any,
    backend: RecordingBackend,
    order: List[str],
    host_pools: Optional[List[PoolEntry]] = None,
    extra_config: Optional[dict] = None,
    native_hash_build_error: Optional[Exception] = None,
) -> None:
    """Run ``attach_storage_backend`` with the heavy pieces stubbed out."""
    storage_config = SimpleNamespace(
        is_mla_model=False, extra_config=extra_config or {}, unified_suffixes=None
    )
    # Only the hybrid attach accepts host_pools; the base attach's burst is
    # the anchor pool alone.
    kwargs = {"host_pools": host_pools} if host_pools is not None else {}
    with (
        mock.patch(
            "sglang.srt.managers.cache_controller.get_memory",
            return_value=SimpleNamespace(hicache_storage_key_scheme="rank-suffix"),
        ),
        mock.patch(
            "sglang.srt.managers.cache_controller.get_parallel",
            return_value=SimpleNamespace(attn_dcp_size=1),
        ),
        mock.patch.object(
            StorageBackendFactory, "create_backend", return_value=backend
        ),
        mock.patch.object(
            controller, "_generate_storage_config", return_value=storage_config
        ),
        mock.patch.object(
            controller,
            "_start_storage_threads",
            side_effect=lambda: order.append("threads"),
        ),
        _native_hash(native_hash_build_error),
    ):
        controller.attach_storage_backend(storage_backend="dynamic", **kwargs)


class TestRegistrationBurstOrder(CustomTestCase):
    def test_hybrid_hook_fires_after_its_v2_burst(self):
        # super() completes (threads included, as before), then the hybrid
        # burst continues and the hook fires at its end -- once.
        order: List[str] = []
        group = _group()
        controller = _controller(
            HybridCacheController, group.anchor_entry.host_pool, group
        )

        _attach(controller, RecordingBackend(order), order, host_pools=group.entries)

        self.assertEqual(order, ["v1", "threads", "v2:kv", "v2:mamba", "complete"])

    def test_base_hook_fires_right_after_the_anchor_pool(self):
        # Without a host pool group the burst is the anchor pool alone, so
        # the hook fires inside the base attach.
        order: List[str] = []
        pool = _fake_pool("kv")
        controller = _controller(HiCacheController, pool, pool)

        _attach(controller, RecordingBackend(order), order)

        self.assertEqual(order, ["v1", "complete", "threads"])

    def test_base_hook_failure_rolls_the_attach_back(self):
        # On the base path the hook runs inside the attach's guarded section,
        # so a backend failure rolls the backend back through the existing
        # error path.
        order: List[str] = []
        pool = _fake_pool("kv")
        controller = _controller(HiCacheController, pool, pool)
        backend = RecordingBackend(order, fail_on_complete=True)

        with self.assertRaisesRegex(RuntimeError, "registration failed in the backend"):
            _attach(controller, backend, order)

        self.assertEqual(order, ["v1", "complete"])
        self.assertTrue(backend.closed)
        self.assertFalse(controller.enable_storage)
        self.assertIsNone(controller.storage_backend)

    def test_hybrid_hook_failure_rolls_the_attach_back(self):
        # The hybrid hook runs after the base registration started the workers.
        order: List[str] = []
        group = _group()
        controller = _controller(
            HybridCacheController, group.anchor_entry.host_pool, group
        )
        backend = RecordingBackend(order, fail_on_complete=True)

        with self.assertRaisesRegex(RuntimeError, "registration failed in the backend"):
            _attach(controller, backend, order, host_pools=group.entries)

        self.assertEqual(order, ["v1", "threads", "v2:kv", "v2:mamba", "complete"])
        self.assertTrue(backend.closed)
        self.assertFalse(controller.enable_storage)
        self.assertIsNone(controller.storage_backend)

    def test_attach_rollback_failure_blocks_reattach_until_detach_succeeds(self):
        order = []
        pool = _fake_pool("kv")
        controller = _controller(HiCacheController, pool, pool)
        backend = RecordingBackend(order, fail_on_complete=True)
        with (
            mock.patch.object(backend, "close", side_effect=RuntimeError("busy")),
            self.assertRaisesRegex(RuntimeError, "registration failed in the backend"),
        ):
            _attach(controller, backend, order)

        self.assertIs(controller.storage_backend, backend)
        self.assertFalse(controller.enable_storage)
        with self.assertRaisesRegex(RuntimeError, "Detach first"):
            _attach(controller, RecordingBackend(order), order)
        controller.detach_storage_backend()
        self.assertTrue(backend.closed)
        self.assertIsNone(controller.storage_backend)

    def test_dynamic_sidecar_does_not_re_fire_the_hook(self):
        order: List[str] = []
        group = _group()
        controller = _controller(
            HybridCacheController, group.anchor_entry.host_pool, group
        )
        backend = RecordingBackend(order)

        _attach(controller, backend, order, host_pools=group.entries)
        controller.register_host_pool_entry(_entry(PoolName.SWA, _fake_pool("swa")))

        self.assertEqual(
            order,
            ["v1", "threads", "v2:kv", "v2:mamba", "complete", "v2:swa"],
        )


class _LocalStore(MooncakeStore):
    """Exercise Mooncake registration and teardown without a running master."""

    def __init__(self, *, standalone=False):
        MooncakeBaseStore.__init__(self)
        self.config = SimpleNamespace(standalone_storage=standalone)
        self.store = mock.Mock()
        self.store.register_buffer.return_value = 0
        self.store.unregister_buffer.return_value = 0
        self.store.close.return_value = 0


class TestMooncakeShutdown(CustomTestCase):
    def test_unregister_failure_retains_only_live_registrations(self):
        store = _LocalStore()
        native = store.store
        segment = store.hbm_segment = mock.Mock()
        first, second = torch.empty(4), torch.empty(8)
        ptr1, ptr2 = first.data_ptr(), second.data_ptr()
        ref1, ref2 = weakref.ref(first), weakref.ref(second)
        store.register_buffer(first)
        store.register_buffer(second)
        del first, second
        self.assertIsNotNone(ref1())
        native.unregister_buffer.side_effect = [0, -1, 0]

        with self.assertRaisesRegex(RuntimeError, "unregister"):
            store.close()
        self.assertIsNone(ref1())
        self.assertIsNotNone(ref2())
        native.close.assert_not_called()
        store.close()
        store.close()

        self.assertIsNone(ref2())
        self.assertEqual(
            native.unregister_buffer.call_args_list,
            [mock.call(ptr1), mock.call(ptr2), mock.call(ptr2)],
        )
        segment.close.assert_called_once_with()
        native.close.assert_called_once_with()

    def test_standalone_close_retains_the_mapping_until_success(self):
        store = _LocalStore(standalone=True)
        native = store.store
        native.close.side_effect = [-1, None]
        buffer = torch.empty(4)
        ref = weakref.ref(buffer)
        store.register_buffer(buffer)
        del buffer

        with self.assertRaisesRegex(RuntimeError, "close"):
            store.close()
        self.assertIsNotNone(ref())
        store.close()
        self.assertIsNone(ref())
        native.unregister_buffer.assert_not_called()

    def test_shutdown_defers_pool_destruction_until_backend_close_succeeds(self):
        pool = _fake_pool("kv")
        controller = _controller(HiCacheController, pool, pool)
        store = _LocalStore()
        native = store.store
        store.register_buffer(torch.empty(4))
        event = mock.Mock()

        def unregister(ptr):
            event.synchronize.assert_called_once_with()
            self.assertTrue(controller.storage_stop_event.is_set())
            return 0

        native.unregister_buffer.side_effect = unregister
        native.close.side_effect = [-1, 0]
        controller.storage_backend = store
        controller.enable_storage = True
        cache = SimpleNamespace(
            cache_controller=controller,
            host_pool_group=mock.Mock(),
            linker=None,
            _pending_restore_backups=[],
            _backup_copy_events=[event],
            enable_storage=True,
            enable_storage_metrics=False,
            ongoing_prefetch={},
            ongoing_backup={},
            _backup_requested_tokens={},
            _storage_prefetch_hit_remaining_by_reqid={},
            prefetch_loaded_tokens_by_reqid={},
            prefetch_loaded_storage_start_by_reqid={},
            storage_prefetch_retries={},
            _storage_prefetch_wait={},
            _heals_storage_swa_gap=False,
            drain_storage_control_queues_local=mock.Mock(),
        )
        cache._storage_attachment = StorageAttachment(cache)
        with self.assertRaisesRegex(RuntimeError, "close"):
            UnifiedRadixCache.release_host_resources(cache)
        cache.host_pool_group.destroy.assert_not_called()
        self.assertIs(controller.storage_backend, store)
        self.assertFalse(cache.enable_storage)

        UnifiedRadixCache.release_host_resources(cache)
        self.assertIsNone(controller.storage_backend)
        native.unregister_buffer.assert_called_once()
        cache.host_pool_group.destroy.assert_called_once_with()


class TestNativeHashPrecondition(CustomTestCase):
    def test_attach_fails_before_the_backend_when_native_hash_cannot_build(self):
        """Without the native hash extension, every storage lookup fails while backups
        keep writing pages, so attach must fail before a backend exists."""
        order: List[str] = []
        pool = _fake_pool("kv")
        controller = _controller(HiCacheController, pool, pool)

        with self.assertRaisesRegex(RuntimeError, "libssl-dev"):
            _attach(
                controller,
                RecordingBackend(order),
                order,
                native_hash_build_error=OSError("openssl/sha.h: No such file"),
            )

        self.assertEqual(order, [])
        self.assertFalse(controller.enable_storage)


if __name__ == "__main__":
    unittest.main()
