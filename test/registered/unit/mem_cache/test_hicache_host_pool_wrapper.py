"""Contract tests for the host-mirror wrapper hook.

``build_kv_host_pool`` asks a device pool that mixes in ``HostPoolWrapperMixin``
how to compose its HiCache host mirror, and uses what the hook returns in place
of the pool it built. Three failure modes are silent without these cases:

* a wrapper that is returned but then dropped leaves the vendor's tier dead
  while everything still "works", because the native pool answers every call on
  its own;
* a wrapper that does not answer the host-pool contract fails much later, in
  ``HostPoolGroup`` construction or the first transfer, as an ``AttributeError``
  far from the hook that produced it;
* the page-interleave facade may stop being applied at all, which only shows up
  as wrong host slots under a sharded run.

The hook must also receive the pool that was actually built, must be able to opt
out per instance (``None``), and must be a declaration rather than a duck-typed
attribute, so an unrelated same-named method cannot change host assembly.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.mem_cache.device_pool_info import MLABufferInfo
from sglang.srt.mem_cache.host_pool_wrapper import HostPoolWrapperMixin
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler
from sglang.srt.mem_cache.page_interleave_pool import PageInterleaveKVPoolMixin
from sglang.srt.mem_cache.pool_host import page_interleave as host_page_interleave
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class _NativePool:
    """Stands in for the host pool build_kv_host_pool constructs.

    Carries the attributes ``HostPoolGroup`` reads off its anchor and the calls
    the controller makes, so a delegating wrapper here answers the same surface
    a real one has to.
    """

    def __init__(self):
        self.layout = "page_first"
        self.page_size = 64
        self.device = torch.device("cpu")
        self.size = 8 * 64
        self.logical_size = self.size
        self.pin_memory = False
        self.size_per_token = 576
        self.can_use_write_back_jit = False
        self.freed = []

    def alloc(self, need_size, **_kwargs):
        return torch.arange(need_size)

    def free(self, indices):
        self.freed.append(indices)
        return len(indices)

    def available_size(self):
        return self.size

    def clear(self):
        pass

    def destroy(self):
        pass

    def init_kv_buffer(self):
        return None

    def get_data_page(self, index, flat=True):
        return torch.empty(0)

    def get_dummy_flat_data_page(self):
        return torch.empty(0)

    def set_from_flat_data_page(self, index, data_page):
        pass

    def backup_from_device_all_layer(self, *args, **kwargs):
        pass

    def load_to_device_per_layer(self, *args, **kwargs):
        pass


class _DelegatingWrapper:
    """The composition the hook exists for: native pool inside, tier in front.

    Buffers, kernels and lifecycle stay with the native pool, as
    ``PageInterleaveHostPool`` already does for page-interleaved pools.
    """

    def __init__(self, native_pool):
        self.host_pool = native_pool
        self.tier_pages = 0

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "host_pool"), name)


class _DevicePool:
    """The minimum build_kv_host_pool reads off a device pool on the MLA path."""

    def __init__(self):
        self.kv_cache_dim = 576
        self.start_layer = 0
        self.end_layer = 0
        self.size = 8
        self.host_capacity_tokens = None
        self.layer_shard_enabled = False
        self.hicache_write_back_staging = False
        self._buffer_info = MLABufferInfo(
            buffers=(),
            data_ptrs=None,
            layer_indices=(0,),
            device_layer_num=1,
            page_size=64,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            kv_cache_dim=576,
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
        )

    def get_device_pool_infos(self):
        return (SimpleNamespace(buffer_info=self._buffer_info),)


class TestHostPoolWrapperHook(CustomTestCase):
    def _build(self, device_pool):
        """Run build_kv_host_pool with the allocation path stubbed out."""
        native = _NativePool()
        # A MagicMock with the fields the constructor reads today: main keeps
        # adding kwargs to that call (io_backend is one), and a bare
        # SimpleNamespace turns every such addition into an AttributeError here.
        memory = MagicMock()
        memory.hicache_ratio = 2
        memory.hicache_size = 0
        memory.hicache_mem_layout = "page_first"
        with (
            patch.object(
                hybrid_pool_assembler, "MLATokenToKVPoolHost", return_value=native
            ),
            patch.object(
                hybrid_pool_assembler,
                "get_parallel",
                return_value=SimpleNamespace(
                    dcp_enabled=False, attn_dcp_size=1, attn_dcp_rank=0
                ),
            ),
            patch.object(hybrid_pool_assembler, "get_memory", return_value=memory),
            patch.object(
                hybrid_pool_assembler, "_get_allocator_type", return_value="default"
            ),
            patch.object(
                hybrid_pool_assembler,
                "resolve_kv_host_geometry",
                return_value=SimpleNamespace(
                    page_unified_layout=None, target_layer_num=1
                ),
            ),
        ):
            return hybrid_pool_assembler.build_kv_host_pool(
                kv_pool=device_pool, page_size=64
            ), native

    def test_pool_without_the_hook_gets_the_native_pool(self):
        """The default path must stay exactly what it was."""
        built, native = self._build(_DevicePool())
        self.assertIs(built, native)

    def test_returned_wrapper_replaces_the_native_pool(self):
        """The wrapper comes back, wraps the built pool, and answers for it."""
        seen = {}

        class _WrappingPool(_DevicePool, HostPoolWrapperMixin):
            def get_host_pool_wrapper(inner, native_pool):
                seen["native"] = native_pool
                return _DelegatingWrapper(native_pool)

        built, native = self._build(_WrappingPool())
        # The hook composes over the pool that was just built, not over the
        # device pool and not over a placeholder.
        self.assertIs(seen["native"], native)
        self.assertIs(built.host_pool, native)
        # The wrapper takes the native pool's place, so the surface
        # HostPoolGroup and the controller read has to be the same.
        self.assertEqual(built.layout, native.layout)
        self.assertEqual(built.size, native.size)
        self.assertEqual(built.logical_size, native.logical_size)
        built.free(torch.arange(64))
        self.assertEqual(len(native.freed), 1)

    def test_none_keeps_the_native_pool(self):
        """Returning None is how a mixin opts out for one instance."""

        class _OptOutPool(_DevicePool, HostPoolWrapperMixin):
            def get_host_pool_wrapper(inner, native_pool):
                return None

        built, native = self._build(_OptOutPool())
        self.assertIs(built, native)

    def test_a_wrapper_that_does_not_answer_the_contract_is_rejected(self):
        """A wrapper taking the native pool's place must expose its surface."""

        class _BrokenPool(_DevicePool, HostPoolWrapperMixin):
            def get_host_pool_wrapper(inner, native_pool):
                return object()

        with self.assertRaisesRegex(
            TypeError, "does not answer the host-pool contract"
        ):
            self._build(_BrokenPool())

    def test_a_same_named_method_without_the_mixin_is_not_called(self):
        """The hook is a declaration: a duck-typed attribute must not compose."""
        calls = []

        class _LookalikePool(_DevicePool):
            def get_host_pool_wrapper(self, native_pool):
                calls.append(native_pool)
                return object()

        built, native = self._build(_LookalikePool())
        self.assertIs(built, native)
        self.assertEqual(calls, [])


class TestPageInterleaveDeclaresTheHook(CustomTestCase):
    """The sharded facade is the in-tree implementation of the hook, not a
    special case branch in the assembler."""

    def test_page_interleave_pools_mix_in_the_hook(self):
        self.assertTrue(issubclass(PageInterleaveKVPoolMixin, HostPoolWrapperMixin))

    def test_the_hook_composes_the_sharded_facade(self):
        sentinel = object()
        placement = object()
        device_pool = SimpleNamespace(placement=placement)
        native = _NativePool()
        with patch.object(
            host_page_interleave, "PageInterleaveHostPool", return_value=sentinel
        ) as facade:
            built = PageInterleaveKVPoolMixin.get_host_pool_wrapper(device_pool, native)
        self.assertIs(built, sentinel)
        facade.assert_called_once_with(native, placement)


if __name__ == "__main__":
    unittest.main()
