"""HiCache round trip of the SM100 native NVFP4 KV pool."""

import unittest

import torch

from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    NVFP4KVCacheMethod,
)
from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.device_pool_info import KVScaleLayout
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host.mha import get_mha_host_pool_cls
from sglang.srt.mem_cache.pool_host.mha_mxfp8 import MHATokenToKVPoolMXFP8Host
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="4-gpu-b200")

DEVICE = "cuda"
PAGE_SIZE = 16
LAYER_NUM = 2
HEAD_NUM = 2
HEAD_DIM = 128


def _page_tokens(pages):
    return torch.cat(
        [torch.arange(p * PAGE_SIZE, (p + 1) * PAGE_SIZE) for p in pages]
    ).to(device=DEVICE, dtype=torch.int64)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10,
    "native NVFP4 KV requires SM100",
)
class TestNVFP4MHAPoolHost(CustomTestCase):
    def test_native_scales_round_trip_device_host_device(self):
        """Backing up pages to host and loading them back must restore the packed
        FP4 rows and their native block scales byte for byte."""
        method = NVFP4KVCacheMethod(
            num_layers=LAYER_NUM,
            device=DEVICE,
            page_size=PAGE_SIZE,
            native_scale_layout=True,
        )
        method.configure_attention_backends("trtllm_mha", "trtllm_mha")
        pool = MHATokenToKVPool(
            size=4 * PAGE_SIZE,
            page_size=PAGE_SIZE,
            dtype=torch.float4_e2m1fn_x2,
            head_num=HEAD_NUM,
            head_dim=HEAD_DIM,
            layer_num=LAYER_NUM,
            device=DEVICE,
            enable_memory_saver=False,
            enable_alt_stream=False,
            quant_method=method,
        )
        info = pool.get_device_pool_infos()[0].buffer_info
        self.assertEqual(info.scales.layout, KVScaleLayout.NVFP4_NATIVE)
        self.assertEqual(info.head_dim, HEAD_DIM // 2)
        host_cls = get_mha_host_pool_cls(info)
        self.assertIs(host_cls, MHATokenToKVPoolMXFP8Host)
        host = host_cls(
            buffer_info=info,
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=PAGE_SIZE,
            layout="page_first",
            device_capacity_tokens=pool.size,
            start_layer=pool.start_layer,
            end_layer=pool.end_layer,
        )
        self.addCleanup(host.destroy)

        # Payload rows are slot-major; native scales hold one page per row.
        buffers = [
            (buf.view(torch.uint8), rows_per_page)
            for bufs, rows_per_page in (
                (pool.k_buffer, PAGE_SIZE),
                (pool.v_buffer, PAGE_SIZE),
                (pool.native_k_scale_buffer, 1),
                (pool.native_v_scale_buffer, 1),
            )
            for buf in bufs
        ]
        torch.manual_seed(0)
        for buf, _ in buffers:
            buf.copy_(torch.randint(0, 256, buf.shape, dtype=torch.uint8))
        expected = [buf.clone() for buf, _ in buffers]

        device_pages, host_pages = [1, 3], [2, 0]
        device_indices = _page_tokens(device_pages)
        host_indices = _page_tokens(host_pages)
        # The cache controller keeps host indices on CPU for staged write-back.
        host.backup_from_device_all_layer(
            pool, host_indices.cpu(), device_indices, io_backend="kernel"
        )
        torch.cuda.synchronize()
        for buf, _ in buffers:
            buf.zero_()
        for layer_id in range(LAYER_NUM):
            host.load_to_device_per_layer(
                pool, host_indices, device_indices, layer_id, io_backend="kernel"
            )
        torch.cuda.synchronize()

        for i, ((buf, rows), want) in enumerate(zip(buffers, expected)):
            with self.subTest(buffer=i):
                for page in range(buf.shape[0] // rows):
                    got = buf[page * rows : (page + 1) * rows]
                    if page in device_pages:
                        ref = want[page * rows : (page + 1) * rows]
                        self.assertTrue(torch.equal(got, ref), f"page {page}")
                    else:
                        self.assertFalse(got.any(), f"page {page} was written")

    def test_runtime_storage_attach_is_rejected(self):
        """The host pool has no flat storage pages for native scales, so a
        storage backend attached at runtime would fail on its first backup."""
        controller = object.__new__(HiCacheController)
        controller.enable_storage = False
        controller.storage_host_pool = object.__new__(MHATokenToKVPoolMXFP8Host)
        controller.storage_host_pool.scale_layout = KVScaleLayout.NVFP4_NATIVE
        with self.assertRaisesRegex(NotImplementedError, "storage backend"):
            controller.attach_storage_backend(storage_backend="file")


if __name__ == "__main__":
    unittest.main()
