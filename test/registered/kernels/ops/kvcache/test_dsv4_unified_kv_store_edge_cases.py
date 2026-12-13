import unittest

import torch
from sglang.kernels.ops.kvcache.dsv4_unified_kv_store import (
    scatter_bf16_into_unified,
    store_swa_into_unified,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
class TestDsv4UnifiedKvStoreEdgeCases(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.device = torch.device("cuda")

    def tearDown(self):
        torch.cuda.empty_cache()
        super().tearDown()

    def test_negative_state_slot_and_pos_skipped_without_oob(self):
        backing = torch.full((128, 64), -99.0, dtype=torch.bfloat16, device=self.device)
        pool = backing[64:]
        kv = torch.full((4, 64), 5.0, dtype=torch.bfloat16, device=self.device)
        state_slot = torch.tensor([-1, 0, 1, 10], dtype=torch.int32, device=self.device)
        positions = torch.tensor([0, -3, 2, 0], dtype=torch.int32, device=self.device)
        store_swa_into_unified(
            kv=kv,
            state_slot=state_slot,
            positions=positions,
            unified_kv=pool,
            win=8,
            ring_stride=16,
        )
        torch.cuda.synchronize()
        # Guard region before pool untouched; only row 2 (slot=1, pos=2 -> loc=18) written
        self.assertTrue((backing[:64] == -99.0).all())
        self.assertTrue((pool[18] == 5.0).all())
        self.assertTrue((pool[:18] == -99.0).all())
        self.assertTrue((pool[19:] == -99.0).all())

    def test_strided_bf16_pool_and_kv_views(self):
        backing = torch.full((64, 128), -7.0, dtype=torch.bfloat16, device=self.device)
        pool = backing[:, :64]
        kv_backing = torch.arange(
            3 * 96, dtype=torch.bfloat16, device=self.device
        ).view(3, 96)
        kv = kv_backing[:, :64] + 1.0
        state_slot = torch.tensor([0, 1, 2], dtype=torch.int32, device=self.device)
        positions = torch.tensor([1, 2, 3], dtype=torch.int32, device=self.device)
        store_swa_into_unified(
            kv=kv,
            state_slot=state_slot,
            positions=positions,
            unified_kv=pool,
            win=8,
            ring_stride=16,
        )
        torch.cuda.synchronize()
        self.assertTrue((backing[:, 64:] == -7.0).all())
        torch.testing.assert_close(pool[1], kv[0], rtol=0, atol=0)
        torch.testing.assert_close(pool[18], kv[1], rtol=0, atol=0)
        torch.testing.assert_close(pool[35], kv[2], rtol=0, atol=0)

        # scatter_bf16_into_unified with strided views & OOB/negative loc
        backing2 = torch.full((32, 128), -5.0, dtype=torch.bfloat16, device=self.device)
        pool2 = backing2[:, :64]
        loc = torch.tensor([-1, 5, 99], dtype=torch.int32, device=self.device)
        scatter_bf16_into_unified(kv=kv, loc=loc, unified_kv=pool2)
        torch.cuda.synchronize()
        self.assertTrue((backing2[:, 64:] == -5.0).all())
        torch.testing.assert_close(pool2[5], kv[1], rtol=0, atol=0)
        self.assertTrue((pool2[:5] == -5.0).all())
        self.assertTrue((pool2[6:] == -5.0).all())

    def test_validation_guards(self):
        kv = torch.ones((2, 64), dtype=torch.bfloat16, device=self.device)
        pool = torch.zeros((32, 64), dtype=torch.bfloat16, device=self.device)
        s = torch.tensor([0, 1], dtype=torch.int32, device=self.device)
        p = torch.tensor([0, 1], dtype=torch.int32, device=self.device)
        with self.assertRaises(AssertionError):
            store_swa_into_unified(
                kv=kv, state_slot=s, positions=p, unified_kv=pool, win=8, ring_stride=0
            )
        with self.assertRaises(AssertionError):
            scatter_bf16_into_unified(
                kv=kv,
                loc=s,
                unified_kv=torch.zeros(
                    (32, 128), dtype=torch.bfloat16, device=self.device
                ),
            )

    def test_int64_offsets_above_2pow31_pool_elements(self):
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < 6 * 1024**3:
            self.skipTest("Requires >= 6 GiB free GPU memory")
        n_pages, d = 4_194_305, 512  # 4_194_304 * 512 == 2^31
        pool = torch.zeros((n_pages, d), dtype=torch.float8_e4m3fn, device=self.device)
        kv = torch.full((1, d), 1.5, dtype=torch.bfloat16, device=self.device).to(
            torch.float8_e4m3fn
        )
        state_slot = torch.tensor([262144], dtype=torch.int32, device=self.device)
        positions = torch.tensor([0], dtype=torch.int32, device=self.device)
        store_swa_into_unified(
            kv=kv,
            state_slot=state_slot,
            positions=positions,
            unified_kv=pool,
            win=8,
            ring_stride=16,
        )
        torch.cuda.synchronize()
        self.assertTrue(
            torch.equal(pool[4_194_304].view(torch.uint8), kv[0].view(torch.uint8))
        )


if __name__ == "__main__":
    unittest.main()
