"""
Unit tests for the fused Triton kernel in normal_decode_set_metadata.

This test suite verifies:
1. Correctness against reference PyTorch implementation
2. Different page sizes (1, 16, 64)
3. With and without Sliding Window Attention (SWA)
4. Various batch sizes and sequence lengths
5. Edge cases
"""

import unittest

import torch

from sglang.kernels.ops.attention.metadata import normal_decode_set_metadata
from sglang.srt.utils import get_device
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_xpu_ci,
)
from sglang.test.test_utils import CustomTestCase

# Register this test for CUDA CI in base-b (fast attention/kernel tests)
register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=17, suite="base-b-test-1-gpu-large-amd")
# The XPU attention backend calls the same fused kernel (Triton XPU backend).
register_xpu_ci(est_time=15, suite="extra-test-1-gpu-xpu")


def reference_normal_decode_set_metadata(
    cache_seqlens_int32: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    page_table: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    max_seq_pages: int,
    seq_lens: torch.Tensor,
    seq_len_delta: int,
    page_size: int,
    swa_page_table: torch.Tensor = None,
    full_to_swa_index_mapping=None,
):
    """
    Reference implementation using original PyTorch operations.
    This is the pre-Triton version for correctness comparison.
    """
    cache_seqlens_int32.copy_(seq_lens + seq_len_delta)
    cu_seqlens_k[1:].copy_(torch.cumsum(cache_seqlens_int32, dim=0, dtype=torch.int32))
    # Page-start columns, derived internally (the wrapper's dead
    # strided_indices parameter was removed alongside its v2p args).
    strided_indices = torch.arange(
        0, req_to_token.shape[1], page_size, device=req_to_token.device
    )
    page_indices = req_to_token[
        req_pool_indices[:, None],
        strided_indices[:max_seq_pages][None, :],
    ]
    page_table[:, :max_seq_pages].copy_(page_indices // page_size)

    if swa_page_table is not None and full_to_swa_index_mapping is not None:
        swa_page_indices = full_to_swa_index_mapping[page_indices]
        swa_page_table[:, :max_seq_pages].copy_(swa_page_indices // page_size)


def page_table_live_mask(
    seq_lens: torch.Tensor,
    seq_len_delta: int,
    page_size: int,
    max_seq_pages: int,
    width: int,
) -> torch.Tensor:
    """Per-row live region of the page table: the fused kernel self-guards on
    seq_len and leaves columns past pages(seq_len + delta) untouched."""
    live_pages = torch.clamp(
        (seq_lens + seq_len_delta + page_size - 1) // page_size, max=max_seq_pages
    )
    cols = torch.arange(width, device=seq_lens.device)
    return cols.view(1, -1) < live_pages.view(-1, 1)


@unittest.skipIf(
    not (torch.cuda.is_available() or torch.xpu.is_available()),
    "Test requires CUDA or XPU",
)
class TestNormalDecodeSetMetadata(CustomTestCase):
    """Test fused Triton kernel in normal_decode_set_metadata."""

    def setUp(self):
        self.device = get_device()
        self.dtype = torch.int32

    def _create_test_data(
        self,
        batch_size: int,
        max_seq_len: int,
        page_size: int,
        has_swa: bool = False,
        seq_len_delta: int = 0,
    ):
        """Create test data for normal_decode_set_metadata."""
        # Random sequence lengths for each batch
        seq_lens = torch.randint(
            max_seq_len // 2,
            max_seq_len + 1,
            (batch_size,),
            dtype=torch.int64,
            device=self.device,
        )

        # Calculate max_seq_pages
        max_len = seq_lens.max().item()
        max_seq_pages = (max_len + seq_len_delta + page_size - 1) // page_size

        # Create req_pool_indices (maps batch index to pool index)
        req_pool_indices = torch.arange(
            batch_size, dtype=torch.int32, device=self.device
        )

        # Create strided_indices for page table indexing
        if page_size == 1:
            strided_indices = torch.arange(
                max_seq_len * 2, dtype=torch.int32, device=self.device
            )
        else:
            strided_indices = torch.arange(
                0, max_seq_len * 2, page_size, dtype=torch.int32, device=self.device
            )

        # Create req_to_token pool (simulates token locations in KV cache)
        pool_size = batch_size
        max_tokens = max_seq_len * 2
        req_to_token = torch.randint(
            0, 10000, (pool_size, max_tokens), dtype=torch.int32, device=self.device
        )

        # Output tensors (to be filled by the function)
        cache_seqlens_int32 = torch.zeros(
            batch_size, dtype=torch.int32, device=self.device
        )
        cu_seqlens_k = torch.zeros(
            batch_size + 1, dtype=torch.int32, device=self.device
        )
        page_table = torch.zeros(
            (batch_size, max_seq_pages + 10), dtype=torch.int32, device=self.device
        )

        # SWA setup if needed
        swa_page_table = None
        full_to_swa_index_mapping = None
        if has_swa:
            swa_page_table = torch.zeros(
                (batch_size, max_seq_pages + 10), dtype=torch.int32, device=self.device
            )
            full_to_swa_index_mapping = torch.randperm(10000, device=self.device).int()

        return {
            "cache_seqlens_int32": cache_seqlens_int32,
            "cu_seqlens_k": cu_seqlens_k,
            "page_table": page_table,
            "req_to_token": req_to_token,
            "req_pool_indices": req_pool_indices,
            "strided_indices": strided_indices,
            "max_seq_pages": max_seq_pages,
            "seq_lens": seq_lens,
            "seq_len_delta": seq_len_delta,
            "page_size": page_size,
            "swa_page_table": swa_page_table,
            "full_to_swa_index_mapping": full_to_swa_index_mapping,
        }

    def _run_test(
        self,
        batch_size: int,
        max_seq_len: int,
        page_size: int,
        has_swa: bool = False,
        seq_len_delta: int = 0,
    ):
        """Run a single test configuration."""
        # Create test data
        test_data = self._create_test_data(
            batch_size, max_seq_len, page_size, has_swa, seq_len_delta
        )

        # Clone data for reference implementation
        ref_data = {
            "cache_seqlens_int32": test_data["cache_seqlens_int32"].clone(),
            "cu_seqlens_k": test_data["cu_seqlens_k"].clone(),
            "page_table": test_data["page_table"].clone(),
            "swa_page_table": test_data["swa_page_table"].clone() if has_swa else None,
        }

        # Run reference implementation
        reference_normal_decode_set_metadata(
            ref_data["cache_seqlens_int32"],
            ref_data["cu_seqlens_k"],
            ref_data["page_table"],
            test_data["req_to_token"],
            test_data["req_pool_indices"],
            test_data["max_seq_pages"],
            test_data["seq_lens"],
            test_data["seq_len_delta"],
            test_data["page_size"],
            ref_data["swa_page_table"],
            test_data["full_to_swa_index_mapping"],
        )

        # Run fused Triton implementation
        normal_decode_set_metadata(
            test_data["cache_seqlens_int32"],
            test_data["cu_seqlens_k"],
            test_data["page_table"],
            test_data["req_to_token"],
            test_data["req_pool_indices"],
            test_data["max_seq_pages"],
            test_data["seq_lens"],
            test_data["seq_len_delta"],
            test_data["page_size"],
            test_data["swa_page_table"],
            test_data["full_to_swa_index_mapping"],
        )

        # Compare results
        self.assertTrue(
            torch.equal(
                test_data["cache_seqlens_int32"], ref_data["cache_seqlens_int32"]
            ),
            f"cache_seqlens_int32 mismatch. Expected:\n{ref_data['cache_seqlens_int32']}\nGot:\n{test_data['cache_seqlens_int32']}",
        )

        self.assertTrue(
            torch.equal(test_data["cu_seqlens_k"], ref_data["cu_seqlens_k"]),
            f"cu_seqlens_k mismatch. Expected:\n{ref_data['cu_seqlens_k']}\nGot:\n{test_data['cu_seqlens_k']}",
        )

        live_mask = page_table_live_mask(
            test_data["seq_lens"],
            test_data["seq_len_delta"],
            page_size,
            test_data["max_seq_pages"],
            test_data["page_table"].shape[1],
        )
        self.assertTrue(
            torch.equal(
                test_data["page_table"][live_mask], ref_data["page_table"][live_mask]
            ),
            f"page_table mismatch at bs={batch_size}, page_size={page_size}",
        )

        if has_swa:
            self.assertTrue(
                torch.equal(
                    test_data["swa_page_table"][live_mask],
                    ref_data["swa_page_table"][live_mask],
                ),
                f"swa_page_table mismatch at bs={batch_size}, page_size={page_size}",
            )

    # Test cases for page_size=1
    def test_page_size_1_small_batch(self):
        """Test with page_size=1, small batch."""
        self._run_test(batch_size=2, max_seq_len=128, page_size=1, has_swa=False)

    def test_page_size_1_medium_batch(self):
        """Test with page_size=1, medium batch."""
        self._run_test(batch_size=16, max_seq_len=256, page_size=1, has_swa=False)

    def test_page_size_1_large_batch(self):
        """Test with page_size=1, large batch."""
        self._run_test(batch_size=64, max_seq_len=512, page_size=1, has_swa=False)

    def test_page_size_1_with_seq_len_delta(self):
        """Test with page_size=1 and seq_len_delta > 0."""
        self._run_test(
            batch_size=8, max_seq_len=200, page_size=1, has_swa=False, seq_len_delta=5
        )

    # Test cases for page_size > 1
    def test_page_size_16_small_batch(self):
        """Test with page_size=16, small batch."""
        self._run_test(batch_size=4, max_seq_len=256, page_size=16, has_swa=False)

    def test_page_size_16_medium_batch(self):
        """Test with page_size=16, medium batch."""
        self._run_test(batch_size=16, max_seq_len=512, page_size=16, has_swa=False)

    def test_page_size_64_small_batch(self):
        """Test with page_size=64, small batch."""
        self._run_test(batch_size=4, max_seq_len=512, page_size=64, has_swa=False)

    def test_page_size_64_medium_batch(self):
        """Test with page_size=64, medium batch."""
        self._run_test(batch_size=32, max_seq_len=1024, page_size=64, has_swa=False)

    def test_page_size_64_with_seq_len_delta(self):
        """Test with page_size=64 and seq_len_delta > 0."""
        self._run_test(
            batch_size=8, max_seq_len=512, page_size=64, has_swa=False, seq_len_delta=3
        )

    # Test cases with Sliding Window Attention (SWA)
    def test_page_size_16_with_swa(self):
        """Test with page_size=16 and SWA enabled."""
        self._run_test(batch_size=8, max_seq_len=256, page_size=16, has_swa=True)

    def test_page_size_64_with_swa(self):
        """Test with page_size=64 and SWA enabled."""
        self._run_test(batch_size=16, max_seq_len=512, page_size=64, has_swa=True)

    def test_page_size_64_with_swa_and_delta(self):
        """Test with page_size=64, SWA, and seq_len_delta."""
        self._run_test(
            batch_size=8, max_seq_len=400, page_size=64, has_swa=True, seq_len_delta=2
        )

    # Edge cases
    def test_batch_size_1(self):
        """Test with single batch."""
        self._run_test(batch_size=1, max_seq_len=128, page_size=1, has_swa=False)
        self._run_test(batch_size=1, max_seq_len=256, page_size=64, has_swa=False)

    def test_max_seq_pages_small(self):
        """Test edge case where max_seq_pages could be very small."""
        # This tests when sequences are very short
        test_data = self._create_test_data(
            batch_size=2, max_seq_len=10, page_size=64, has_swa=False
        )

        # Run fused implementation (should handle gracefully)
        normal_decode_set_metadata(
            test_data["cache_seqlens_int32"],
            test_data["cu_seqlens_k"],
            test_data["page_table"],
            test_data["req_to_token"],
            test_data["req_pool_indices"],
            test_data["max_seq_pages"],
            test_data["seq_lens"],
            test_data["seq_len_delta"],
            test_data["page_size"],
            test_data["swa_page_table"],
            test_data["full_to_swa_index_mapping"],
        )

        # Verify no crashes and basic properties
        self.assertEqual(
            test_data["cache_seqlens_int32"].sum().item(),
            test_data["seq_lens"].sum().item(),
        )

    def test_power_of_two_page_sizes(self):
        """Test various power-of-2 page sizes."""
        page_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
        for page_size in page_sizes:
            with self.subTest(page_size=page_size):
                self._run_test(
                    batch_size=4, max_seq_len=256, page_size=page_size, has_swa=False
                )

    def test_varied_sequence_lengths(self):
        """Test with highly varied sequence lengths in the same batch."""
        batch_size = 8
        max_seq_len = 512
        page_size = 64

        test_data = self._create_test_data(
            batch_size, max_seq_len, page_size, has_swa=False
        )

        # Manually set varied sequence lengths
        test_data["seq_lens"] = torch.tensor(
            [10, 50, 100, 200, 300, 450, 500, 512],
            dtype=torch.int64,
            device=self.device,
        )
        test_data["max_seq_pages"] = (
            test_data["seq_lens"].max().item() + page_size - 1
        ) // page_size

        # Run both implementations
        ref_data = {
            "cache_seqlens_int32": test_data["cache_seqlens_int32"].clone(),
            "cu_seqlens_k": test_data["cu_seqlens_k"].clone(),
            "page_table": test_data["page_table"].clone(),
        }

        reference_normal_decode_set_metadata(
            ref_data["cache_seqlens_int32"],
            ref_data["cu_seqlens_k"],
            ref_data["page_table"],
            test_data["req_to_token"],
            test_data["req_pool_indices"],
            test_data["max_seq_pages"],
            test_data["seq_lens"],
            0,
            page_size,
            None,
            None,
        )

        normal_decode_set_metadata(
            test_data["cache_seqlens_int32"],
            test_data["cu_seqlens_k"],
            test_data["page_table"],
            test_data["req_to_token"],
            test_data["req_pool_indices"],
            test_data["max_seq_pages"],
            test_data["seq_lens"],
            0,
            page_size,
            None,
            None,
        )

        self.assertTrue(
            torch.equal(
                test_data["cache_seqlens_int32"], ref_data["cache_seqlens_int32"]
            )
        )
        self.assertTrue(
            torch.equal(test_data["cu_seqlens_k"], ref_data["cu_seqlens_k"])
        )
        live_mask = page_table_live_mask(
            test_data["seq_lens"],
            0,
            page_size,
            test_data["max_seq_pages"],
            test_data["page_table"].shape[1],
        )
        self.assertTrue(
            torch.equal(
                test_data["page_table"][live_mask], ref_data["page_table"][live_mask]
            )
        )

    def test_batch_size_zero_early_return(self):
        """Test B=0 early return without launching the kernel."""
        cache_seqlens_int32 = torch.zeros(0, dtype=torch.int32, device=self.device)
        cu_seqlens_k = torch.zeros(1, dtype=torch.int32, device=self.device)
        page_table = torch.zeros((0, 8), dtype=torch.int32, device=self.device)
        req_to_token = torch.zeros((0, 8), dtype=torch.int32, device=self.device)
        req_pool_indices = torch.zeros(0, dtype=torch.int32, device=self.device)
        seq_lens = torch.zeros(0, dtype=torch.int64, device=self.device)

        normal_decode_set_metadata(
            cache_seqlens_int32,
            cu_seqlens_k,
            page_table,
            req_to_token,
            req_pool_indices,
            8,
            seq_lens,
            0,
            16,
        )

        self.assertEqual(page_table.numel(), 0)
        self.assertEqual(cu_seqlens_k.sum().item(), 0)

    def test_batch_size_300_vectorized_cumsum(self):
        """Test 256-chunk vectorized cumsum with B=300 (multi-chunk)."""
        test_data = self._create_test_data(
            batch_size=300, max_seq_len=257, page_size=16, has_swa=False
        )
        expected_cache = test_data["seq_lens"].to(torch.int32)
        ref_cu = torch.zeros(301, dtype=torch.int32, device=self.device)
        ref_cu[1:] = torch.cumsum(expected_cache, dim=0, dtype=torch.int32)

        normal_decode_set_metadata(
            test_data["cache_seqlens_int32"],
            test_data["cu_seqlens_k"],
            test_data["page_table"],
            test_data["req_to_token"],
            test_data["req_pool_indices"],
            test_data["max_seq_pages"],
            test_data["seq_lens"],
            0,
            16,
        )

        self.assertTrue(
            torch.equal(test_data["cache_seqlens_int32"], expected_cache),
            f"cache_seqlens_int32 mismatch. Got:\n{test_data['cache_seqlens_int32']}",
        )
        self.assertTrue(
            torch.equal(test_data["cu_seqlens_k"], ref_cu),
            f"cu_seqlens_k mismatch. Got:\n{test_data['cu_seqlens_k']}",
        )

    def test_zero_tail_exact_zeroing(self):
        """Test zero_tail=True zeroes slots up to max_seq_pages exactly."""
        page_size = 16
        test_data = self._create_test_data(
            batch_size=4, max_seq_len=256, page_size=page_size, has_swa=False
        )
        test_data["seq_lens"] = torch.tensor(
            [1, 33, 65, 129], dtype=torch.int64, device=self.device
        )
        max_seq_pages = test_data["max_seq_pages"]
        test_data["page_table"].fill_(1)

        normal_decode_set_metadata(
            test_data["cache_seqlens_int32"],
            test_data["cu_seqlens_k"],
            test_data["page_table"],
            test_data["req_to_token"],
            test_data["req_pool_indices"],
            max_seq_pages,
            test_data["seq_lens"],
            0,
            page_size,
            zero_tail=True,
        )

        live_pages = (
            test_data["seq_lens"].to(torch.int32) + page_size - 1
        ) // page_size
        for row in range(4):
            tail = test_data["page_table"][row, live_pages[row].item() : max_seq_pages]
            self.assertTrue(
                torch.equal(tail, torch.zeros_like(tail)),
                f"tail not zeroed at row={row}: {tail}",
            )
            self.assertTrue(
                torch.all(
                    test_data["page_table"][row, max_seq_pages:]
                    == 1
                ),
                f"headroom overwritten at row={row}",
            )

    def test_bounded_grid_max_seq_pages_32768(self):
        """Test bounded grid-stride over column tiles at max_seq_pages=32768."""
        test_data = self._create_test_data(
            batch_size=128, max_seq_len=32768, page_size=1, has_swa=False
        )
        max_seq_pages = test_data["page_table"].shape[1]
        ref_page_table = test_data["page_table"].clone()
        page_indices = test_data["req_to_token"][
            test_data["req_pool_indices"][:, None],
            torch.arange(0, max_seq_pages, device=self.device)[None, :],
        ]
        ref_page_table[:, :max_seq_pages].copy_(page_indices)

        normal_decode_set_metadata(
            test_data["cache_seqlens_int32"],
            test_data["cu_seqlens_k"],
            test_data["page_table"],
            test_data["req_to_token"],
            test_data["req_pool_indices"],
            max_seq_pages,
            test_data["seq_lens"],
            0,
            1,
        )

        live_mask = page_table_live_mask(
            test_data["seq_lens"], 0, 1, max_seq_pages, max_seq_pages
        )
        self.assertTrue(
            torch.equal(
                test_data["page_table"][:, :max_seq_pages][live_mask],
                ref_page_table[:, :max_seq_pages][live_mask],
            )
        )

    def test_v2p_translation(self):
        """Test virtual-to-physical page mapping on the fused kernel."""
        page_size = 16
        test_data = self._create_test_data(
            batch_size=8, max_seq_len=256, page_size=page_size, has_swa=False
        )
        max_seq_pages = test_data["max_seq_pages"]
        v2p = torch.randperm(2000, device=self.device).int()
        tokens = test_data["req_to_token"][
            :, : max_seq_pages * page_size : page_size
        ]
        expected = v2p[tokens // page_size]

        normal_decode_set_metadata(
            test_data["cache_seqlens_int32"],
            test_data["cu_seqlens_k"],
            test_data["page_table"],
            test_data["req_to_token"],
            test_data["req_pool_indices"],
            max_seq_pages,
            test_data["seq_lens"],
            0,
            page_size,
            full_v2p=v2p,
        )

        live_mask = page_table_live_mask(
            test_data["seq_lens"],
            0,
            page_size,
            max_seq_pages,
            max_seq_pages,
        )
        self.assertTrue(
            torch.equal(
                test_data["page_table"][:, :max_seq_pages][live_mask],
                expected[live_mask],
            )
        )

    def test_as_strided_int64_offset(self):
        """Test int64 row-offset arithmetic on a >2 GiB as_strided pool."""
        page_size = 1
        num_live = 16
        stride = 2**31 - 8
        storage = torch.empty(2**31 + 4096, dtype=torch.int8, device=self.device)
        try:
            req_to_token = torch.as_strided(storage, (2, 8), (stride, 1))
            storage[stride : stride + num_live] = torch.arange(
                1, num_live + 1, dtype=torch.int8, device=self.device
            )
            seq_lens = torch.tensor([num_live], dtype=torch.int64, device=self.device)
            cache_seqlens_int32 = torch.zeros(1, dtype=torch.int32, device=self.device)
            cu_seqlens_k = torch.zeros(2, dtype=torch.int32, device=self.device)
            page_table = torch.zeros((1, 32), dtype=torch.int32, device=self.device)
            req_pool_indices = torch.tensor(
                [1], dtype=torch.int32, device=self.device
            )

            normal_decode_set_metadata(
                cache_seqlens_int32,
                cu_seqlens_k,
                page_table,
                req_to_token,
                req_pool_indices,
                num_live,
                seq_lens,
                0,
                page_size,
                skip_page_table=False,
            )

            expected = torch.arange(
                1, num_live + 1, dtype=torch.int32, device=self.device
            )
            self.assertTrue(torch.equal(page_table[0, :num_live], expected))
            expected_cu = torch.tensor(
                [0, num_live], dtype=torch.int32, device=self.device
            )
            self.assertTrue(torch.equal(cu_seqlens_k, expected_cu))
        finally:
            del storage
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
