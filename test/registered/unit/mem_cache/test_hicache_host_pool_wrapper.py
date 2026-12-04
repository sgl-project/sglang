"""Contract tests for the host-mirror wrapper hook.

``build_kv_host_pool`` wraps the native host pool it built when the device pool
mixes in ``HostPoolWrapperMixin``. Two failure modes are silent without these
cases:

* a pool that mixes in the mixin but forgets the method would lose its wrapper
  without a word -- the mixin raises instead, and this pins that;
* a wrapper that is returned but then dropped would leave the vendor's tier
  dead while everything still "works", because the native pool answers every
  call on its own.

The hook must also receive the pool that was actually built, and must be able to
opt out per instance (``None``), otherwise a mixin cannot gate on configuration.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.device_pool_info import MLABufferInfo
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler
from sglang.srt.mem_cache.page_interleave_pool import HostPoolWrapperMixin
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class _NativePool:
    """Stands in for the host pool build_kv_host_pool constructs."""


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


class _UnimplementedPool(_DevicePool, HostPoolWrapperMixin):
    """Declares the hook by mixing in, but never implements it."""


class TestHostPoolWrapperHook(CustomTestCase):
    def _build(self, device_pool):
        """Run build_kv_host_pool with the allocation path stubbed out."""
        native = _NativePool()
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
            patch.object(
                hybrid_pool_assembler,
                "get_memory",
                return_value=SimpleNamespace(
                    hicache_ratio=2, hicache_size=0, hicache_mem_layout="page_first"
                ),
            ),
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

    def test_mixin_without_the_method_raises(self):
        """Opting in but forgetting the method must fail, not silently drop."""
        with self.assertRaises(NotImplementedError):
            self._build(_UnimplementedPool())

    def test_returned_wrapper_replaces_the_native_pool(self):
        """A wrapper the pool returns must be what the assembler hands back."""
        sentinel = object()
        seen = {}

        class _WrappingPool(_DevicePool, HostPoolWrapperMixin):
            def get_host_pool_wrapper(inner, native_pool):
                seen["native"] = native_pool
                return sentinel

        built, native = self._build(_WrappingPool())
        self.assertIs(built, sentinel)
        # The hook composes over the pool that was just built, not over the
        # device pool and not over a placeholder.
        self.assertIs(seen["native"], native)

    def test_none_keeps_the_native_pool(self):
        """Returning None is how a mixin opts out for one instance."""
        class _OptOutPool(_DevicePool, HostPoolWrapperMixin):
            def get_host_pool_wrapper(inner, native_pool):
                return None

        built, native = self._build(_OptOutPool())
        self.assertIs(built, native)


if __name__ == "__main__":
    unittest.main()
