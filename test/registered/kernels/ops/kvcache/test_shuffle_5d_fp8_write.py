"""The SHUFFLE 5D KV writer's fused fp8 quantization: from bf16 K/V and
per-tensor scales it writes what an fp32 divide, a saturation to the fp8 range
and a cast would, for each way a scale can be given, and a cache of the
source's dtype is written as before."""

import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=12, stage="base-a-jit-kernel-unit", runner_config="amd")

_HAS_GPU = torch.cuda.is_available()
NUM_TOKENS, NUM_HEADS, HEAD_SIZE, BLOCK_SIZE, NUM_BLOCKS = 37, 8, 128, 16, 8


def _caches(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    x = 16 // torch.empty((), dtype=dtype).element_size()
    shape_k = (NUM_BLOCKS, NUM_HEADS, HEAD_SIZE // x, BLOCK_SIZE, x)
    shape_v = (NUM_BLOCKS, NUM_HEADS, BLOCK_SIZE // x, HEAD_SIZE, x)
    return (
        torch.zeros(shape_k, dtype=dtype, device="cuda"),
        torch.zeros(shape_v, dtype=dtype, device="cuda"),
    )


@unittest.skipUnless(_HAS_GPU, "Triton kernels require a GPU")
class TestShuffle5dFp8Write(unittest.TestCase):
    def setUp(self):
        from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype

        torch.manual_seed(0)
        self.fp8 = fp8_dtype
        self.fp8_max = torch.finfo(fp8_dtype).max
        shape = (NUM_TOKENS, NUM_HEADS, HEAD_SIZE)
        self.k = 4 * torch.randn(shape, dtype=torch.bfloat16, device="cuda")
        self.v = 4 * torch.randn(shape, dtype=torch.bfloat16, device="cuda")
        slots = torch.randperm(NUM_BLOCKS * BLOCK_SIZE, device="cuda")
        self.loc = slots[:NUM_TOKENS].to(torch.int64)

    def _written(self, k_scale, v_scale) -> tuple[torch.Tensor, torch.Tensor]:
        """K and V read back from an fp8 cache the fused path wrote."""
        from sglang.kernels.ops.kvcache.shuffle_5d_cache import (
            launch_gather_shuffle_5d_to_linear,
            launch_reshape_and_cache_shuffle_5d,
        )

        k_cache, v_cache = _caches(torch.uint8)
        k_cache, v_cache = k_cache.view(self.fp8), v_cache.view(self.fp8)
        launch_reshape_and_cache_shuffle_5d(
            self.k, self.v, k_cache, v_cache, self.loc, k_scale=k_scale, v_scale=v_scale
        )
        return launch_gather_shuffle_5d_to_linear(k_cache, v_cache, self.loc)

    def _expected(self, scale: float, x: torch.Tensor) -> torch.Tensor:
        # A one-element divisor, not a Python float: dividing by a Python float
        # multiplies by its fp32 reciprocal, which differs from the kernel's
        # fp32 divide in the last bit for a scale such as 0.03.
        divisor = torch.tensor(scale, dtype=torch.float32, device=x.device)
        return (x.float() / divisor).clamp(-self.fp8_max, self.fp8_max).to(self.fp8)

    def _assert_matches(self, got: torch.Tensor, want: torch.Tensor) -> None:
        self.assertFalse(torch.isnan(got.float()).any())
        self.assertTrue(torch.equal(got.view(torch.uint8), want.view(torch.uint8)))

    def test_each_way_of_giving_the_scales_writes_the_fp32_divided_values(self):
        k_want, v_want = self._expected(0.05, self.k), self._expected(0.03, self.v)
        ways = (
            (0.05, 0.03),
            (torch.tensor([0.05], device="cuda"), torch.tensor([0.03], device="cuda")),
            (torch.tensor([0.05]), 0.03),
        )
        for k_scale, v_scale in ways:
            with self.subTest(k_scale=k_scale, v_scale=v_scale):
                k_got, v_got = self._written(k_scale, v_scale)
                self._assert_matches(k_got, k_want)
                self._assert_matches(v_got, v_want)

    def test_values_past_the_fp8_range_saturate(self):
        k_got, v_got = self._written(1e-4, 1e-4)

        self._assert_matches(k_got, self._expected(1e-4, self.k))
        self._assert_matches(v_got, self._expected(1e-4, self.v))
        self.assertEqual(k_got.float().abs().max().item(), self.fp8_max)

    def test_a_cache_of_the_source_dtype_is_written_as_given(self):
        from sglang.kernels.ops.kvcache.shuffle_5d_cache import (
            launch_gather_shuffle_5d_to_linear,
            launch_reshape_and_cache_shuffle_5d,
        )

        k_cache, v_cache = _caches(torch.bfloat16)
        launch_reshape_and_cache_shuffle_5d(self.k, self.v, k_cache, v_cache, self.loc)
        k_got, v_got = launch_gather_shuffle_5d_to_linear(k_cache, v_cache, self.loc)

        self.assertTrue(torch.equal(k_got, self.k) and torch.equal(v_got, self.v))

    def test_single_kv_head_roundtrip(self):
        from sglang.kernels.ops.kvcache.shuffle_5d_cache import (
            launch_gather_shuffle_5d_to_linear,
            launch_reshape_and_cache_shuffle_5d,
        )

        # Single KV head per rank (e.g. 8 KV heads at TP 8) causes Triton JIT
        # to specialize num_heads == 1 as a constexpr.
        num_heads = 1
        k = 4 * torch.randn(
            (NUM_TOKENS, num_heads, HEAD_SIZE), dtype=torch.bfloat16, device="cuda"
        )
        v = 4 * torch.randn_like(k)

        x_bf16 = 16 // torch.empty((), dtype=torch.bfloat16).element_size()
        k_cache = torch.zeros(
            (NUM_BLOCKS, num_heads, HEAD_SIZE // x_bf16, BLOCK_SIZE, x_bf16),
            dtype=torch.bfloat16,
            device="cuda",
        )
        v_cache = torch.zeros(
            (NUM_BLOCKS, num_heads, BLOCK_SIZE // x_bf16, HEAD_SIZE, x_bf16),
            dtype=torch.bfloat16,
            device="cuda",
        )
        launch_reshape_and_cache_shuffle_5d(k, v, k_cache, v_cache, self.loc)
        k_got, v_got = launch_gather_shuffle_5d_to_linear(k_cache, v_cache, self.loc)
        self.assertTrue(torch.equal(k_got, k) and torch.equal(v_got, v))

        x_fp8 = 16 // torch.empty((), dtype=torch.uint8).element_size()
        k_fp8 = torch.zeros(
            (NUM_BLOCKS, num_heads, HEAD_SIZE // x_fp8, BLOCK_SIZE, x_fp8),
            dtype=torch.uint8,
            device="cuda",
        ).view(self.fp8)
        v_fp8 = torch.zeros(
            (NUM_BLOCKS, num_heads, BLOCK_SIZE // x_fp8, HEAD_SIZE, x_fp8),
            dtype=torch.uint8,
            device="cuda",
        ).view(self.fp8)
        launch_reshape_and_cache_shuffle_5d(
            k, v, k_fp8, v_fp8, self.loc, k_scale=0.05, v_scale=0.03
        )
        k_fp8_got, v_fp8_got = launch_gather_shuffle_5d_to_linear(
            k_fp8, v_fp8, self.loc
        )
        self._assert_matches(k_fp8_got, self._expected(0.05, k))
        self._assert_matches(v_fp8_got, self._expected(0.03, v))

    def test_negative_slot_mapping_with_swa_is_ignored(self):
        from sglang.kernels.ops.kvcache.shuffle_5d_cache import (
            launch_gather_shuffle_5d_to_linear,
            launch_reshape_and_cache_shuffle_5d,
        )

        k_cache, v_cache = _caches(torch.bfloat16)
        k_cache.zero_()
        v_cache.zero_()

        swa_slot_mapping = torch.full(
            (NUM_BLOCKS * BLOCK_SIZE,), -1, dtype=torch.int32, device="cuda"
        )
        # Put valid indices at the tail so negative indexing swa_slot_mapping[-1]
        # would corrupt slot 7 unless slot_idx < 0 is checked first.
        swa_slot_mapping[-1] = 7
        swa_slot_mapping[2] = 5
        swa_slot_mapping[4] = -1

        k = torch.randn((3, NUM_HEADS, HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        v = torch.randn_like(k)
        slot_mapping = torch.tensor([-1, 2, 4], dtype=torch.int32, device="cuda")

        launch_reshape_and_cache_shuffle_5d(
            k, v, k_cache, v_cache, slot_mapping, swa_slot_mapping=swa_slot_mapping
        )

        k_slot7, v_slot7 = launch_gather_shuffle_5d_to_linear(
            k_cache, v_cache, torch.tensor([7], dtype=torch.int32, device="cuda")
        )
        self.assertEqual(k_slot7.abs().sum().item(), 0.0)
        self.assertEqual(v_slot7.abs().sum().item(), 0.0)

        k_slot5, v_slot5 = launch_gather_shuffle_5d_to_linear(
            k_cache, v_cache, torch.tensor([5], dtype=torch.int32, device="cuda")
        )
        self.assertTrue(torch.equal(k_slot5[0], k[1]) and torch.equal(v_slot5[0], v[1]))

    def test_gather_negative_slot_mapping_zero_fills(self):
        from sglang.kernels.ops.kvcache.shuffle_5d_cache import (
            launch_gather_shuffle_5d_to_linear,
            launch_reshape_and_cache_shuffle_5d,
        )

        k_cache, v_cache = _caches(torch.bfloat16)
        launch_reshape_and_cache_shuffle_5d(self.k, self.v, k_cache, v_cache, self.loc)

        gather_slots = torch.tensor(
            [-1, int(self.loc[0].item()), -5], dtype=torch.int32, device="cuda"
        )
        k_got, v_got = launch_gather_shuffle_5d_to_linear(
            k_cache, v_cache, gather_slots
        )
        self.assertEqual(k_got[0].abs().sum().item(), 0.0)
        self.assertEqual(v_got[0].abs().sum().item(), 0.0)
        self.assertEqual(k_got[2].abs().sum().item(), 0.0)
        self.assertEqual(v_got[2].abs().sum().item(), 0.0)
        self.assertTrue(
            torch.equal(k_got[1], self.k[0]) and torch.equal(v_got[1], self.v[0])
        )

    def test_strided_kv_and_slot_mapping(self):
        from sglang.kernels.ops.kvcache.shuffle_5d_cache import (
            launch_gather_shuffle_5d_to_linear,
            launch_reshape_and_cache_shuffle_5d,
        )

        k_cache, v_cache = _caches(torch.bfloat16)
        # Non-contiguous head stride (transposed from (H, T, D))
        k_src = torch.randn(
            (NUM_HEADS, self.loc.numel(), HEAD_SIZE),
            dtype=torch.bfloat16,
            device="cuda",
        ).transpose(0, 1)
        v_src = torch.randn(
            (NUM_HEADS, self.loc.numel(), HEAD_SIZE),
            dtype=torch.bfloat16,
            device="cuda",
        ).transpose(0, 1)
        self.assertFalse(k_src.is_contiguous())

        # Strided 1D slot_mapping and swa_slot_mapping (stride != 1)
        strided_slots = torch.arange(
            self.loc.numel() * 2, dtype=torch.int32, device="cuda"
        )[::2]
        self.assertGreater(strided_slots.stride(0), 1)
        swa_backing = torch.arange(
            NUM_BLOCKS * BLOCK_SIZE * 2, dtype=torch.int32, device="cuda"
        )
        swa_strided = swa_backing[::2]
        swa_strided.copy_(torch.arange(NUM_BLOCKS * BLOCK_SIZE, device="cuda"))

        launch_reshape_and_cache_shuffle_5d(
            k_src,
            v_src,
            k_cache,
            v_cache,
            strided_slots,
            swa_slot_mapping=swa_strided,
        )
        k_got, v_got = launch_gather_shuffle_5d_to_linear(
            k_cache, v_cache, strided_slots
        )
        self.assertTrue(torch.equal(k_got, k_src) and torch.equal(v_got, v_src))

    def test_empty_batch_is_noop(self):
        from sglang.kernels.ops.kvcache.shuffle_5d_cache import (
            launch_gather_shuffle_5d_to_linear,
            launch_reshape_and_cache_shuffle_5d,
        )

        k_cache, v_cache = _caches(torch.bfloat16)
        k_empty = torch.empty(
            (0, NUM_HEADS, HEAD_SIZE), dtype=torch.bfloat16, device="cuda"
        )
        v_empty = torch.empty_like(k_empty)
        empty_slots = torch.empty((0,), dtype=torch.int32, device="cuda")

        launch_reshape_and_cache_shuffle_5d(
            k_empty, v_empty, k_cache, v_cache, empty_slots
        )
        k_got, v_got = launch_gather_shuffle_5d_to_linear(k_cache, v_cache, empty_slots)
        self.assertEqual(k_got.shape, (0, NUM_HEADS, HEAD_SIZE))
        self.assertEqual(v_got.shape, (0, NUM_HEADS, HEAD_SIZE))

    def test_large_cache_int64_indexing(self):
        from sglang.kernels.ops.kvcache.shuffle_5d_cache import (
            launch_gather_shuffle_5d_to_linear,
            launch_reshape_and_cache_shuffle_5d,
        )

        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info()
        # Allocate one 2.06 GiB (>2^31 uint8 elements) shared backing tensor.
        num_blocks = 16896
        num_heads = 16
        head_size = 128
        block_size = 64
        x = 16
        needed_bytes = num_blocks * num_heads * (head_size // x) * block_size * x
        if free_bytes < needed_bytes + 128 * 1024 * 1024:
            self.skipTest("Insufficient free GPU memory for >2^31-element cache test")

        key_cache = None
        value_cache = None
        separate_caches = free_bytes >= 2 * needed_bytes + 128 * 1024 * 1024
        try:
            key_cache = torch.empty(
                (num_blocks, num_heads, head_size // x, block_size, x),
                dtype=torch.uint8,
                device="cuda",
            )
            if separate_caches:
                value_cache = torch.empty(
                    (num_blocks, num_heads, block_size // x, head_size, x),
                    dtype=torch.uint8,
                    device="cuda",
                )
            else:
                value_cache = key_cache.view(
                    num_blocks, num_heads, block_size // x, head_size, x
                )
            k = torch.randint(
                0, 255, (2, num_heads, head_size), dtype=torch.uint8, device="cuda"
            )
            v = torch.randint(
                0, 255, (2, num_heads, head_size), dtype=torch.uint8, device="cuda"
            )
            slots = torch.tensor(
                [(num_blocks - 1) * block_size + 5, (num_blocks - 2) * block_size + 11],
                dtype=torch.int32,
                device="cuda",
            )
            launch_reshape_and_cache_shuffle_5d(k, v, key_cache, value_cache, slots)
            k_got, v_got = launch_gather_shuffle_5d_to_linear(
                key_cache, value_cache, slots
            )
            self.assertTrue(torch.equal(v_got, v))
            if separate_caches:
                self.assertTrue(torch.equal(k_got, k))
            else:
                # For slot_in_page < 16 (page_outer=0), value_cache writes
                # only [0, 2048) per head, so d >= 32 (offset >= 2048) is disjoint.
                self.assertTrue(torch.equal(k_got[:, :, 32:], k[:, :, 32:]))
        finally:
            del key_cache, value_cache
            torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
