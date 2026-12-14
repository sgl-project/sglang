"""CUDA regression tests for DSATokenToKVPool._mla_buffer_info with uint64 data_ptrs."""

import unittest

import torch

from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")


def _make_cuda_dsa_pool(skip_kv_layers: list[bool]) -> DSATokenToKVPool:
    pool = DSATokenToKVPool.__new__(DSATokenToKVPool)
    pool.layer_shard_enabled = False
    pool.layer_num = len(skip_kv_layers)
    pool.page_size = 64
    pool.kv_lora_rank = 512
    pool.qk_rope_head_dim = 64
    pool.kv_cache_dim = 576
    pool.store_dtype = torch.bfloat16
    pool.dsa_kv_cache_store_fp8 = False
    pool.kv_scale_buffer = None
    pool.skip_kv_layers = skip_kv_layers
    pool.kv_buffer = [
        torch.empty(
            (0 if skip else 128, 1, pool.kv_cache_dim),
            dtype=pool.store_dtype,
            device="cuda",
        )
        for skip in skip_kv_layers
    ]
    pool.data_ptrs = torch.tensor(
        [buf.data_ptr() for buf in pool.kv_buffer],
        dtype=torch.uint64,
        device="cuda",
    )
    return pool


class TestDSAElidedBufferInfoCUDA(CustomTestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")

    def test_elided_mla_buffer_info_gathers_cuda_uint64_data_ptrs(self):
        pool = _make_cuda_dsa_pool([False, False, True, False, True])

        info = pool._mla_buffer_info()

        self.assertEqual(info.layer_indices, (0, 1, 3))
        self.assertEqual(info.device_layer_num, 5)
        self.assertEqual(len(info.buffers), 3)
        self.assertIsNotNone(info.data_ptrs)
        self.assertEqual(info.data_ptrs.device.type, "cuda")
        self.assertEqual(info.data_ptrs.dtype, torch.uint64)
        self.assertEqual(
            info.data_ptrs.cpu().tolist(),
            [pool.kv_buffer[i].data_ptr() for i in (0, 1, 3)],
        )

    def test_elided_mla_buffer_info_preserves_high_bit_uint64_ptrs(self):
        pool = _make_cuda_dsa_pool([False, True, False])
        raw_ptrs = [0x8000_0000_0000_1000, 0, 0xFFFF_FFFF_FFFF_F000]
        pool.data_ptrs = torch.tensor(raw_ptrs, dtype=torch.uint64, device="cuda")

        info = pool._mla_buffer_info()

        self.assertEqual(info.layer_indices, (0, 2))
        self.assertEqual(info.data_ptrs.dtype, torch.uint64)
        self.assertEqual(info.data_ptrs.cpu().tolist(), [raw_ptrs[0], raw_ptrs[2]])


if __name__ == "__main__":
    unittest.main()
