"""HiCache host pools build the JIT transfer kernels only for the kernel IO backend."""

import inspect
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.kvcache import hicache
from sglang.srt.mem_cache.device_pool_info import IndexKeyBufferInfo, IndexKeyLayout
from sglang.srt.mem_cache.kv import HostPoolOptions
from sglang.srt.mem_cache.memory_pool import (
    MHATokenToKOnlyPool,
    MHATokenToKVPool,
    MLATokenToKVPool,
)
from sglang.srt.mem_cache.pool_host import dsa as dsa_host
from sglang.srt.mem_cache.pool_host import mha as mha_host
from sglang.srt.mem_cache.pool_host import mla as mla_host
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 64
LAYERS = 2
# Direct IO accepts these layouts; neither uses the staged write-back.
DIRECT_LAYOUTS = ("layer_first", "page_first_direct")


class TestHostPoolJitProbeFollowsIoBackend(CustomTestCase):
    def setUp(self):
        # Act as a CUDA build so that only io_backend can skip the probe.
        self.probe = mock.Mock(return_value=True)
        self.load_jit = mock.Mock()
        patches = [mock.patch.object(hicache, "load_jit", self.load_jit)]
        for module in (mla_host, mha_host, dsa_host):
            patches += [
                mock.patch.object(module, "_is_cuda", True),
                mock.patch.object(module, "can_use_hicache_jit_kernel", self.probe),
            ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def _mha_device(self):
        return MHATokenToKVPool(
            size=PAGE * 2,
            page_size=PAGE,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=64,
            layer_num=LAYERS,
            device="cpu",
            enable_memory_saver=False,
        )

    def _mha(self, layout, **kwargs):
        device = self._mha_device()
        host = mha_host.MHATokenToKVPoolHost(
            buffer_info=device.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=PAGE,
            layout=layout,
            pin_memory=False,
            device_capacity_tokens=device.size,
            start_layer=device.start_layer,
            end_layer=device.end_layer,
            **kwargs,
        )
        self.addCleanup(host.destroy)
        return host

    def _k_only(self, layout, **kwargs):
        anchor = self._mha(layout)
        self.probe.reset_mock()
        index = MHATokenToKOnlyPool(
            size=PAGE * 2,
            page_size=PAGE,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=128,
            layer_num=LAYERS,
            device="cpu",
            enable_memory_saver=False,
        )
        host = mha_host.MHATokenToKOnlyPoolHost(
            buffer_info=index.get_device_pool_infos()[0].buffer_info,
            anchor_host=anchor,
            layout=layout,
            pin_memory=False,
            **kwargs,
        )
        self.addCleanup(host.destroy)
        return host

    def _mla(self, layout, **kwargs):
        device = MLATokenToKVPool(
            size=PAGE * 2,
            page_size=PAGE,
            dtype=torch.bfloat16,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            layer_num=LAYERS,
            device="cpu",
            enable_memory_saver=False,
        )
        host = mla_host.MLATokenToKVPoolHost(
            device.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=2,
            host_size=0,
            page_size=PAGE,
            layout=layout,
            pin_memory=False,
            device_capacity_tokens=device.size,
            start_layer=device.start_layer,
            end_layer=device.end_layer,
            target_layer_num=LAYERS,
            **kwargs,
        )
        self.addCleanup(host.destroy)
        return host

    def _dsa_indexer(self, layout, **kwargs):
        host = dsa_host.DSAIndexerPoolHost(
            IndexKeyBufferInfo(
                page_size=PAGE,
                compress_ratio=1,
                key_layout=IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES,
                buffers=tuple(
                    torch.empty((4, PAGE * 132), dtype=torch.uint8)
                    for _ in range(LAYERS)
                ),
            ),
            layer_mapping={i: i for i in range(LAYERS)},
            target_device_layer_num=LAYERS,
            num_host_pages=4,
            transfer_page_size=PAGE,
            layout=layout,
            buffer_device="cpu",
            dtype=torch.bfloat16,
            pin_memory=False,
            **kwargs,
        )
        self.addCleanup(host.destroy)
        return host

    def _builders(self):
        return {
            "mla": self._mla,
            "mha": self._mha,
            "mha_k_only": self._k_only,
            "dsa_indexer": self._dsa_indexer,
        }

    def test_direct_io_does_not_probe_or_build(self):
        for name, build in self._builders().items():
            for layout in DIRECT_LAYOUTS:
                with self.subTest(pool=name, layout=layout):
                    self.probe.reset_mock()
                    host = build(layout, io_backend="direct")
                    self.assertEqual(host.io_backend, "direct")
                    self.assertFalse(host.can_use_jit)
                    self.probe.assert_not_called()
                    self.load_jit.assert_not_called()

    def test_kernel_io_probes_as_before(self):
        for name, build in self._builders().items():
            for io_kwargs in ({}, {"io_backend": "kernel"}):
                with self.subTest(pool=name, io_kwargs=io_kwargs):
                    self.probe.reset_mock()
                    host = build("layer_first", **io_kwargs)
                    self.assertEqual(host.io_backend, "kernel")
                    self.assertTrue(host.can_use_jit)
                    self.probe.assert_called_once()

    def test_hisparse_pools_keep_the_kernel_backend(self):
        # HiSparse transfers always pass io_backend="kernel", so its pools
        # must keep the default and probe the JIT kernels.
        for cls in (mla_host.MLATokenToKVPoolHost, mha_host.MHATokenToKVPoolHost):
            with self.subTest(pool=cls.__name__):
                default = inspect.signature(cls).parameters["io_backend"].default
                self.assertEqual(default, "kernel")
        device = self._mha_device()
        with mock.patch.object(
            mha_host.MHATokenToKVPoolHost, "__init__", return_value=None
        ) as base_init:
            mha_host.HiSparseMHATokenToKVPoolHost(
                buffer_info=device.get_device_pool_infos()[0].buffer_info,
                host_to_device_ratio=2.0,
                page_size=PAGE,
                device_capacity_tokens=device.size,
                start_layer=device.start_layer,
                end_layer=device.end_layer,
            )
        self.assertNotIn("io_backend", base_init.call_args.kwargs)

    def test_host_layout_passes_io_backend_to_the_pool(self):
        from sglang.srt.mem_cache.kv.layout.mha import MHAHostLayout

        device = self._mha_device()
        layout = MHAHostLayout(
            buffer_info=device.get_device_pool_infos()[0].buffer_info,
            capacity=device.size,
            start_layer=device.start_layer,
            end_layer=device.end_layer,
        )
        for io_backend, probes in (("direct", 0), ("kernel", 1)):
            with self.subTest(io_backend=io_backend):
                self.probe.reset_mock()
                host = layout.build(
                    HostPoolOptions(
                        ratio=2.0,
                        size=0,
                        page_size=PAGE,
                        layout="layer_first",
                        allocator_type="default",
                        pool_label="kv",
                        pin_memory=False,
                        io_backend=io_backend,
                    )
                )
                self.addCleanup(host.destroy)
                self.assertEqual(host.io_backend, io_backend)
                self.assertEqual(self.probe.call_count, probes)


if __name__ == "__main__":
    unittest.main()
