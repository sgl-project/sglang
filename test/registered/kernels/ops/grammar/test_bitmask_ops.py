import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.grammar.bitmask_ops import apply_token_bitmask_inplace_triton
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")


def _reference_apply_bitmask(
    logits: torch.Tensor,
    bitmask: torch.Tensor,
    indices=None,
) -> torch.Tensor:
    out = logits.clone()
    logits_2d = out.unsqueeze(0) if out.ndim == 1 else out
    bitmask_2d = bitmask.unsqueeze(0) if bitmask.ndim == 1 else bitmask
    vocab_size = min(logits_2d.shape[1], bitmask_2d.shape[1] * 32)
    rows = range(logits_2d.shape[0]) if indices is None else list(indices)
    shifts = torch.arange(32, dtype=torch.int32, device=bitmask.device)
    for row in rows:
        unpacked = ((bitmask_2d[row, :, None] >> shifts[None, :]) & 1).reshape(-1)
        masked = unpacked[:vocab_size] == 0
        logits_2d[row, :vocab_size] = logits_2d[row, :vocab_size].masked_fill(
            masked, float("-inf")
        )
    return out


def _random_bitmask(rows: int, width: int, device: str, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(
        -(2**31),
        2**31 - 1,
        (rows, width),
        dtype=torch.int32,
        generator=gen,
    ).to(device)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA or HIP")
class TestApplyTokenBitmaskInplaceTriton(CustomTestCase):
    def test_contiguous_1d_and_2d_dtypes(self):
        dev = "cuda"
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            for shape, bm_width in (
                ((4117,), (4117 + 31) // 32),
                ((5, 4117), (4117 + 31) // 32),
                ((3, 5000), 128),  # bitmask narrower than logits
            ):
                with self.subTest(dtype=dtype, shape=shape, bm_width=bm_width):
                    gen = torch.Generator(device=dev).manual_seed(0)
                    logits = torch.randn(shape, dtype=dtype, device=dev, generator=gen)
                    bm_rows = 1 if len(shape) == 1 else shape[0]
                    bitmask = _random_bitmask(bm_rows, bm_width, dev, seed=1)
                    if len(shape) == 1:
                        bitmask = bitmask[0]
                    expected = _reference_apply_bitmask(logits, bitmask)
                    apply_token_bitmask_inplace_triton(logits, bitmask)
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(logits, expected))

    def test_strided_padded_logits_and_bitmask_views(self):
        """Non-contiguous sliced/strided logits and bitmask respect real row strides."""
        dev = "cuda"
        vocab_size = 5003
        padded_vocab = 5120
        bitmask_width = (vocab_size + 31) // 32
        padded_bm_width = bitmask_width + 7

        gen = torch.Generator(device=dev).manual_seed(2)
        full_logits = torch.randn(
            (8, padded_vocab), dtype=torch.float32, device=dev, generator=gen
        )
        tail_before = full_logits[:, vocab_size:].clone()
        logits_view = full_logits[:, :vocab_size]
        self.assertFalse(logits_view.is_contiguous())

        full_bm = _random_bitmask(8, padded_bm_width, dev, seed=3)
        bm_view = full_bm[:, :bitmask_width]
        self.assertFalse(bm_view.is_contiguous())

        expected = _reference_apply_bitmask(logits_view, bm_view)
        apply_token_bitmask_inplace_triton(logits_view, bm_view)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(logits_view, expected))
        self.assertTrue(torch.equal(full_logits[:, vocab_size:], tail_before))

        # Row-strided + column-offset views and broadcast (stride-0) bitmask.
        full_logits2 = torch.randn(
            (10, padded_vocab), dtype=torch.bfloat16, device=dev, generator=gen
        )
        odd_before = full_logits2[1::2].clone()
        strided_logits = full_logits2[::2, 64 : 64 + vocab_size]
        broadcast_bm = full_bm[:1, :bitmask_width].expand(5, bitmask_width)
        self.assertEqual(broadcast_bm.stride(0), 0)

        expected2 = _reference_apply_bitmask(strided_logits, broadcast_bm)
        apply_token_bitmask_inplace_triton(strided_logits, broadcast_bm)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(strided_logits, expected2))
        self.assertTrue(torch.equal(full_logits2[1::2], odd_before))

    def test_indices_list_tensor_and_non_contiguous_tensor(self):
        dev = "cuda"
        vocab_size = 4200
        padded_vocab = 4352
        bm_width = (vocab_size + 31) // 32
        gen = torch.Generator(device=dev).manual_seed(4)
        base = torch.randn(
            (12, padded_vocab), dtype=torch.float32, device=dev, generator=gen
        )
        bitmask = _random_bitmask(12, bm_width, dev, seed=5)

        idx_variants = [
            [9, 1, 4],
            torch.tensor([11, 3, 0, 7], dtype=torch.int32, device=dev),
            torch.tensor([10, 2, 8, 6, 5, 0], dtype=torch.int64, device=dev)[::2],
            torch.tensor([2, 7], dtype=torch.int32, device="cpu"),
        ]
        for idx in idx_variants:
            with self.subTest(indices=idx):
                buf = base.clone()
                view = buf[:, :vocab_size]
                expected = _reference_apply_bitmask(view, bitmask, indices=idx)
                apply_token_bitmask_inplace_triton(view, bitmask, indices=idx)
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(view, expected))

    def test_empty_inputs_and_zero_sm_fallback(self):
        dev = "cuda"
        logits = torch.ones((4, 64), dtype=torch.float32, device=dev)
        bitmask = torch.zeros((4, 2), dtype=torch.int32, device=dev)

        # Empty indices and zero-row / zero-width tensors are safe no-ops.
        apply_token_bitmask_inplace_triton(logits, bitmask, indices=[])
        apply_token_bitmask_inplace_triton(
            logits, bitmask, indices=torch.empty(0, dtype=torch.int32, device=dev)
        )
        apply_token_bitmask_inplace_triton(logits[:0], bitmask[:0])
        apply_token_bitmask_inplace_triton(logits[:, :0], bitmask[:, :0])
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(logits, torch.ones_like(logits)))

        # NUM_SMS == 0 fallback path must still mask accurately.
        expected = _reference_apply_bitmask(logits, bitmask)
        with patch(
            "sglang.kernels.ops.grammar.bitmask_ops.get_device_core_count",
            return_value=0,
        ):
            apply_token_bitmask_inplace_triton(logits, bitmask)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(logits, expected))

    def test_rejects_non_contiguous_last_dim(self):
        dev = "cuda"
        logits_t = torch.ones((64, 4), dtype=torch.float32, device=dev).t()
        bitmask = torch.full((4, 2), -1, dtype=torch.int32, device=dev)
        with self.assertRaises(AssertionError):
            apply_token_bitmask_inplace_triton(logits_t, bitmask)

        logits_1d_strided = torch.ones((128,), dtype=torch.float32, device=dev)[::2]
        with self.assertRaises(AssertionError):
            apply_token_bitmask_inplace_triton(logits_1d_strided, bitmask[0])

    def test_int64_row_indexing_past_int32_offset_limit(self):
        """Element offset batch_id * logits_stride >= 2**31 must not overflow int32."""
        dev = "cuda"
        # Row 8192 starts at element 8192 * 262144 = 2**31 (signed int32 overflow).
        num_rows = 8193
        vocab_size = 262144
        bm_width = vocab_size // 32

        logits = torch.ones((num_rows, vocab_size), dtype=torch.bfloat16, device=dev)
        bitmask = torch.full((num_rows, bm_width), -1, dtype=torch.int32, device=dev)
        bitmask[0, 0] &= ~(1 << 3)
        bitmask[num_rows - 1, 0] &= ~(1 << 5)
        bitmask[num_rows - 1, bm_width - 1] &= 0x7FFFFFFF

        # Path 1: indices=None (row_id -> int64).
        apply_token_bitmask_inplace_triton(logits, bitmask)
        torch.cuda.synchronize()
        self.assertEqual(logits[0, 3].item(), float("-inf"))
        self.assertEqual(logits[0, 4].item(), 1.0)
        self.assertEqual(logits[num_rows - 1, 5].item(), float("-inf"))
        self.assertEqual(logits[num_rows - 1, vocab_size - 1].item(), float("-inf"))
        self.assertEqual(logits[num_rows - 1, 0].item(), 1.0)

        # Path 2: explicit indices tensor (tl.load(indices_ptr + row_id) -> int64).
        logits[num_rows - 1].fill_(1.0)
        bitmask[num_rows - 1].fill_(-1)
        bitmask[num_rows - 1, 1] &= ~(1 << 7)
        idx = torch.tensor([num_rows - 1], dtype=torch.int32, device=dev)
        apply_token_bitmask_inplace_triton(logits, bitmask, indices=idx)
        torch.cuda.synchronize()
        self.assertEqual(logits[num_rows - 1, 39].item(), float("-inf"))
        self.assertEqual(logits[num_rows - 1, 38].item(), 1.0)
        del logits, bitmask


if __name__ == "__main__":
    unittest.main()
