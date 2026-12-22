import json
import sys
import types
import unittest
import unittest.mock

import torch

from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host import base, common
from sglang.srt.mem_cache.pool_host.common import HostTensorAllocator
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.runtime_context import get_context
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

    def reserve_host_indices(self, pool, indices):
        self.calls.append(("reserve", indices.tolist()))
        return self.accept

    def release_host_indices(self, pool, indices):
        self.calls.append(("release", indices.tolist()))

    def reset_host_indices(self, pool):
        self.calls.append(("reset", None))

    def translate_host_indices(self, pool, host_indices):
        return host_indices + 1000


class NotAnAllocator:
    def __init__(self, config):
        pass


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
        return get_context().override_server_args(
            hicache_storage_backend="dynamic",
            hicache_storage_backend_extra_config=json.dumps(extra_config),
        )

    def _host_pool(self, extra_config=None):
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
                host_to_device_ratio=2.0,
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

    def test_external_backing_skips_host_memory_budget(self):
        allocator = RecordingAllocator({})
        preflight = base.host_memory_preflight([1 << 50], allocator, "cuda")
        self.assertEqual(tuple(preflight), (1 << 50, 1 << 50))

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
        self.assertEqual(
            getattr(buffer, common._CUDA_HOST_REGISTERED_RANGES_ATTR, None), []
        )


if __name__ == "__main__":
    unittest.main()
