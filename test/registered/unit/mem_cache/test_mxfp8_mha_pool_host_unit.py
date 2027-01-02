"""Unit tests for the MXFP8 MHA host pool: UE8M0 scales must round-trip
through L2 alongside the fp8 payload."""

import ctypes
import unittest

import torch

from sglang.srt.mem_cache.pool_host.mha_mxfp8 import MHATokenToKVPoolMXFP8Host
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")

MXFP8_MODULE = "sglang.srt.mem_cache.pool_host.mha_mxfp8"
MHA_MODULE = "sglang.srt.mem_cache.pool_host.mha"

PAGE_SIZE = 4
LAYER_NUM = 2
HEAD_NUM = 1
HEAD_DIM = 8
SF_DIM = HEAD_DIM // 32 or 1
SF_PAGE_BYTES = HEAD_NUM * PAGE_SIZE * SF_DIM


def _make_host(k_rows, v_rows):
    """A page_first MXFP8 host pool over CPU tensors, built without the base
    constructor so no pinned memory or device pool is needed."""
    host = MHATokenToKVPoolMXFP8Host.__new__(MHATokenToKVPoolMXFP8Host)
    host.layout = "page_first"
    host.page_size = PAGE_SIZE
    host.layer_num = LAYER_NUM
    host.page_num = 4
    host.k_sf_page_bytes = SF_PAGE_BYTES
    host.v_sf_page_bytes = SF_PAGE_BYTES
    host.target_layer_num = LAYER_NUM
    host.k_scale_host = torch.zeros(
        host.page_num, LAYER_NUM, SF_PAGE_BYTES, dtype=torch.uint8
    )
    host.v_scale_host = torch.zeros(
        host.page_num, LAYER_NUM, SF_PAGE_BYTES, dtype=torch.uint8
    )
    host.k_scale_host_layers = list(host.k_scale_host.transpose(0, 1))
    host.v_scale_host_layers = list(host.v_scale_host.transpose(0, 1))
    host.k_scale_device_rows = k_rows
    host.v_scale_device_rows = v_rows
    host.k_scale_device_ptrs = torch.tensor(
        [r.data_ptr() for r in k_rows], dtype=torch.uint64
    )
    host.v_scale_device_ptrs = torch.tensor(
        [r.data_ptr() for r in v_rows], dtype=torch.uint64
    )
    host.k_scale_staging = torch.empty(2, LAYER_NUM, SF_PAGE_BYTES, dtype=torch.uint8)
    host.v_scale_staging = torch.empty(2, LAYER_NUM, SF_PAGE_BYTES, dtype=torch.uint8)
    return host


class TestMXFP8MHATokenToKVPoolHost(CustomTestCase):
    def test_storage_objects_round_trip_payload_and_scales(self):
        """A page's K and V objects hold its payload then its scales: storing
        them by pointer and loading them into another pool restores both."""

        def make(seed):
            host = _make_host([], [])
            host.size = host.page_num * PAGE_SIZE
            host.head_num, host.head_dim = HEAD_NUM, HEAD_DIM
            host.dtype = torch.uint8
            generator = torch.Generator().manual_seed(seed)
            host.kv_buffer = torch.randint(
                0,
                256,
                (2 * host.size * LAYER_NUM * HEAD_NUM * HEAD_DIM,),
                dtype=torch.uint8,
                generator=generator,
            )
            for scales in (host.k_scale_host, host.v_scale_host):
                scales.copy_(
                    torch.randint(
                        0, 256, scales.shape, dtype=torch.uint8, generator=generator
                    )
                )
            return host

        def read(ptrs, sizes):
            return b"".join(ctypes.string_at(p, s) for p, s in zip(ptrs, sizes))

        def to_indices(pages):
            return torch.cat(
                [torch.arange(p * PAGE_SIZE, (p + 1) * PAGE_SIZE) for p in pages]
            )

        src, dst = make(0), make(1)
        src_pages, dst_pages = [2, 0], [1, 3]
        src_ptrs, src_sizes = src.get_page_buffer_meta(to_indices(src_pages))
        objects = [read(p, s) for p, s in zip(src_ptrs, src_sizes)]
        self.assertEqual(len(objects), 2 * len(src_pages))

        payload_bytes = LAYER_NUM * PAGE_SIZE * HEAD_NUM * HEAD_DIM
        v_offset = src.size * LAYER_NUM * HEAD_NUM * HEAD_DIM
        for i, page in enumerate(src_pages):
            k_start = page * payload_bytes
            v_start = v_offset + k_start
            self.assertEqual(
                objects[2 * i],
                bytes(src.kv_buffer[k_start : k_start + payload_bytes])
                + bytes(src.k_scale_host[page].flatten()),
            )
            self.assertEqual(
                objects[2 * i + 1],
                bytes(src.kv_buffer[v_start : v_start + payload_bytes])
                + bytes(src.v_scale_host[page].flatten()),
            )

        dst_ptrs, dst_sizes = dst.get_page_buffer_meta(to_indices(dst_pages))
        for obj, ptrs, sizes in zip(objects, dst_ptrs, dst_sizes):
            offset = 0
            for ptr, size in zip(ptrs, sizes):
                ctypes.memmove(ptr, obj[offset : offset + size], size)
                offset += size
        for src_page, dst_page in zip(src_pages, dst_pages):
            self.assertTrue(
                torch.equal(dst.k_scale_host[dst_page], src.k_scale_host[src_page])
            )
            self.assertTrue(
                torch.equal(dst.v_scale_host[dst_page], src.v_scale_host[src_page])
            )
        self.assertEqual(
            [
                read(p, s)
                for p, s in zip(*dst.get_page_buffer_meta(to_indices(dst_pages)))
            ],
            objects,
        )


if __name__ == "__main__":
    unittest.main()
