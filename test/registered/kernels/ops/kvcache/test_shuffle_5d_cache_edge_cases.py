"""Edge-case regression tests for SHUFFLE 5D KV cache scatter & gather kernels."""

import unittest

import torch

from sglang.kernels.ops.kvcache.shuffle_5d_cache import (
    launch_gather_shuffle_5d_to_linear,
    launch_reshape_and_cache_shuffle_5d,
)
from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestShuffle5dCacheEdgeCases(CustomTestCase):
    def test_swa_negative_slot_skipped_before_remap_load(self):
        t, h, d, bs, nb, x = 4, 4, 64, 16, 4, 8
        k = torch.randn((t, h, d), dtype=torch.bfloat16, device="cuda")
        v = torch.randn((t, h, d), dtype=torch.bfloat16, device="cuda")
        kc = torch.full(
            (nb, h, d // x, bs, x), -99.0, dtype=torch.bfloat16, device="cuda"
        )
        vc = torch.full(
            (nb, h, bs // x, d, x), -99.0, dtype=torch.bfloat16, device="cuda"
        )

        # Place valid slot id 7 right before swa_map base so reading swa_map[-1]
        # would corrupt slot 7. Also map slot 2 -> -1 to verify post-remap guard.
        swa_backing = torch.full((66,), 7, dtype=torch.int32, device="cuda")
        swa_backing[2:] = torch.arange(64, dtype=torch.int32, device="cuda")
        swa_backing[2 + 2] = -1
        swa_map = swa_backing[2:]
        slot_mapping = torch.tensor([-1, 1, 2, 3], dtype=torch.int32, device="cuda")

        launch_reshape_and_cache_shuffle_5d(
            k, v, kc, vc, slot_mapping, swa_slot_mapping=swa_map
        )
        torch.cuda.synchronize()

        self.assertTrue(torch.all(kc[0, :, :, 7, :] == -99.0).item())
        self.assertTrue(torch.all(vc[0, :, 0, :, 7] == -99.0).item())
        ko, vo = launch_gather_shuffle_5d_to_linear(
            kc, vc, torch.tensor([1, 3], dtype=torch.int32, device="cuda")
        )
        self.assertTrue(torch.equal(ko[0], k[1]))
        self.assertTrue(torch.equal(vo[0], v[1]))
        self.assertTrue(torch.equal(ko[1], k[3]))
        self.assertTrue(torch.equal(vo[1], v[3]))

    def test_gather_negative_slot_zeros_output_without_oob(self):
        h, d, bs, nb, x = 4, 64, 16, 4, 8
        k_backing = torch.full(
            (nb + 2, h, d // x, bs, x), 42.0, dtype=torch.bfloat16, device="cuda"
        )
        v_backing = torch.full(
            (nb + 2, h, bs // x, d, x), 42.0, dtype=torch.bfloat16, device="cuda"
        )
        kc = k_backing[1 : 1 + nb].zero_()
        vc = v_backing[1 : 1 + nb].zero_()

        k_val = torch.randn((1, h, d), dtype=torch.bfloat16, device="cuda")
        v_val = torch.randn((1, h, d), dtype=torch.bfloat16, device="cuda")
        launch_reshape_and_cache_shuffle_5d(
            k_val, v_val, kc, vc, torch.tensor([3], dtype=torch.int32, device="cuda")
        )

        ko, vo = launch_gather_shuffle_5d_to_linear(
            kc, vc, torch.tensor([-1, 3, -5], dtype=torch.int32, device="cuda")
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.all(ko[0] == 0.0).item())
        self.assertTrue(torch.all(vo[0] == 0.0).item())
        self.assertTrue(torch.all(ko[2] == 0.0).item())
        self.assertTrue(torch.all(vo[2] == 0.0).item())
        self.assertTrue(torch.equal(ko[1], k_val[0]))
        self.assertTrue(torch.equal(vo[1], v_val[0]))

    def test_strided_kv_heads_and_strided_slot_mappings(self):
        t, h, d, bs, nb, x = 12, 8, 64, 16, 4, 8
        k = torch.randn((h, t, d), dtype=torch.bfloat16, device="cuda").transpose(0, 1)
        v = torch.randn((h, t, d), dtype=torch.bfloat16, device="cuda").transpose(0, 1)
        self.assertNotEqual(k.stride(1), d)
        kc = torch.zeros((nb, h, d // x, bs, x), dtype=torch.bfloat16, device="cuda")
        vc = torch.zeros((nb, h, bs // x, d, x), dtype=torch.bfloat16, device="cuda")

        loc_backing = torch.arange(t * 2, dtype=torch.int32, device="cuda")
        loc = loc_backing[::2]
        swa_backing = torch.arange(nb * bs * 2, dtype=torch.int32, device="cuda")
        swa = swa_backing[::2] % (nb * bs)

        launch_reshape_and_cache_shuffle_5d(k, v, kc, vc, loc, swa_slot_mapping=swa)
        mapped = swa[loc.long()].contiguous()
        ko, vo = launch_gather_shuffle_5d_to_linear(kc, vc, mapped)
        ko_strided, vo_strided = launch_gather_shuffle_5d_to_linear(
            kc, vc, swa[loc.long()]
        )
        torch.cuda.synchronize()

        self.assertTrue(torch.equal(ko, k.contiguous()))
        self.assertTrue(torch.equal(vo, v.contiguous()))
        self.assertTrue(torch.equal(ko_strided, k.contiguous()))
        self.assertTrue(torch.equal(vo_strided, v.contiguous()))

    def test_empty_batch_is_noop(self):
        h, d, bs, nb, x = 4, 64, 16, 2, 8
        k = torch.empty((0, h, d), dtype=torch.bfloat16, device="cuda")
        v = torch.empty((0, h, d), dtype=torch.bfloat16, device="cuda")
        kc = torch.full(
            (nb, h, d // x, bs, x), 7.0, dtype=torch.bfloat16, device="cuda"
        )
        vc = torch.full(
            (nb, h, bs // x, d, x), 7.0, dtype=torch.bfloat16, device="cuda"
        )
        loc = torch.empty((0,), dtype=torch.int32, device="cuda")

        launch_reshape_and_cache_shuffle_5d(k, v, kc, vc, loc)
        ko, vo = launch_gather_shuffle_5d_to_linear(kc, vc, loc)
        torch.cuda.synchronize()
        self.assertEqual(ko.shape, (0, h, d))
        self.assertEqual(vo.shape, (0, h, d))
        self.assertTrue(torch.all(kc == 7.0).item())
        self.assertTrue(torch.all(vc == 7.0).item())

    def test_int64_offsets_above_int32_max(self):
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < 6 * 1024**3:
            self.skipTest("Requires >= 6 GiB free GPU memory")

        # 135000 * 8 * 128 * 16 = 2,211,840,000 elements (> 2^31)
        nb, h, d, bs, x = 135000, 8, 128, 16, 16
        kc = torch.zeros((nb, h, d // x, bs, x), dtype=torch.uint8, device="cuda").view(
            fp8_dtype
        )
        vc = torch.zeros((nb, h, bs // x, d, x), dtype=torch.uint8, device="cuda").view(
            fp8_dtype
        )
        k = torch.full((2, h, d), 1.5, dtype=torch.bfloat16, device="cuda").to(
            fp8_dtype
        )
        v = torch.full((2, h, d), -2.0, dtype=torch.bfloat16, device="cuda").to(
            fp8_dtype
        )
        loc = torch.tensor(
            [133000 * bs + 3, 134999 * bs + 11], dtype=torch.int32, device="cuda"
        )

        launch_reshape_and_cache_shuffle_5d(k, v, kc, vc, loc)
        ko, vo = launch_gather_shuffle_5d_to_linear(kc, vc, loc)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(ko.view(torch.uint8), k.view(torch.uint8)))
        self.assertTrue(torch.equal(vo.view(torch.uint8), v.view(torch.uint8)))


if __name__ == "__main__":
    unittest.main()
