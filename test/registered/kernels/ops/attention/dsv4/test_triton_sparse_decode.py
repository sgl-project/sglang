"""Sparse DSV4 decode on fully masked rows and independently sized KV scopes."""

import math
import unittest

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsv4.triton_sparse_decode.triton_mla_kernels_decode_fused import (
    _load_kv_locations,
    fused_gather_attn_decode_dsv4,
    fused_gather_attn_decode_dsv4_dual_scope,
    fused_gather_attn_decode_dsv4_dual_scope_low_overhead,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@triton.jit
def _check_locations(Ids, Valid, Block, Slot, num_blocks, block_size):
    # Validate address calculation without a KV allocation or a KV load.
    lanes = tl.arange(0, 8)
    valid, block, slot = _load_kv_locations(
        Ids, lanes, 1, lanes < 7, num_blocks, block_size
    )
    tl.store(Valid + lanes, valid)
    tl.store(Block + lanes, block)
    tl.store(Slot + lanes, slot)


class TestTritonSparseDecode(CustomTestCase):
    def setUp(self):
        self.q = torch.zeros(2, 16, 512, dtype=torch.bfloat16, device="cuda")
        self.page = 16
        self.kv = torch.zeros(1, self.page * 584, dtype=torch.uint8, device="cuda")
        self.kv[:, self.page * 576 :] = 127
        # The last 64 BF16 features of token i contain i + 1. Zero queries
        # give uniform weights, so both the mean and log(count) are known.
        data = self.kv[:, : self.page * 576].view(self.page, 576)
        data[:, 448:].view(torch.bfloat16).copy_(
            torch.arange(1, self.page + 1, device="cuda")[:, None]
        )

    def assert_rows(self, result, attended_values):
        output, lse = result
        expected = torch.zeros_like(self.q)
        expected_lse = torch.full(self.q.shape[:2], math.inf, device="cuda")
        for i, values in enumerate(attended_values):
            if values:
                expected[i, :, 448:] = sum(values) / len(values)
                expected_lse[i] = math.log(len(values))
        torch.testing.assert_close(output, expected)
        torch.testing.assert_close(lse, expected_lse)

    def test_kv_locations(self):
        for blocks in (2, 2**27):
            capacity = blocks * self.page
            indices = torch.tensor(
                [-2, -1, 0, 16, capacity - 1, capacity, capacity + 1, 0],
                device="cuda",
                dtype=torch.int64,
            )
            valid = torch.empty_like(indices, dtype=torch.bool)
            block = torch.empty_like(indices)
            slot = torch.empty_like(indices)
            _check_locations[(1,)](indices, valid, block, slot, blocks, self.page)
            self.assertEqual(
                valid.tolist(), [False, False, True, True, True, False, False, False]
            )
            self.assertEqual(block.tolist(), [0, 0, 0, 1, blocks - 1, 0, 0, 0])
            self.assertEqual(slot.tolist(), [0, 0, 0, 0, self.page - 1, 0, 0, 0])

    def test_optional_single_scope_length(self):
        # The larger width selects split-K, with valid tokens in separate splits.
        for width in (2, 8192):
            idx = torch.full((2, width), -1, dtype=torch.int32, device="cuda")
            idx[0, 0], idx[0, -1] = 0, 3
            full_length = torch.full((2,), width, dtype=torch.int32, device="cuda")
            for length in (None, full_length):
                with self.subTest(width=width, omitted=length is None):
                    result = fused_gather_attn_decode_dsv4(
                        self.q, self.kv, idx, self.page, 1.0, topk_length=length
                    )
                    self.assert_rows(result, [[1, 4], []])

    def test_independent_dual_scope_lengths(self):
        main = torch.tensor([[0, 3], [1, 2]], dtype=torch.int32, device="cuda")
        main_length = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
        extra_length = torch.tensor([1, 0], dtype=torch.int32, device="cuda")
        for decode, extra_width in (
            (fused_gather_attn_decode_dsv4_dual_scope, 2),
            (fused_gather_attn_decode_dsv4_dual_scope_low_overhead, 1022),
        ):
            extra = torch.full((2, extra_width), -1, dtype=torch.int32, device="cuda")
            extra[:, 0] = torch.tensor([5, 4], device="cuda")
            extra[:, -1] = torch.tensor([7, 6], device="cuda")
            for ml, el, expected in (
                (main_length, None, [[1, 6, 8], [2, 3, 5, 7]]),
                (None, extra_length, [[1, 4, 6], [2, 3]]),
            ):
                with self.subTest(decode=decode.__name__, main_omitted=ml is None):
                    result = decode(
                        self.q,
                        self.kv,
                        main,
                        self.page,
                        self.kv,
                        extra,
                        self.page,
                        1.0,
                        topk_length_main=ml,
                        topk_length_extra=el,
                    )
                    self.assert_rows(result, expected)

    def test_empty_inputs(self):
        idx = torch.tensor([[0], [3]], dtype=torch.int32, device="cuda")
        empty_idx = torch.full_like(idx, -1)

        def single(q, kv, ids):
            return fused_gather_attn_decode_dsv4(q, kv, ids, self.page, 1.0)

        idle_results = [single(self.q[:0], self.kv, idx[:0])]
        self.assert_rows(single(self.q, self.kv, idx[:, :0]), [[], []])
        self.assert_rows(single(self.q, self.kv[:0], empty_idx), [[], []])
        for decode in (
            fused_gather_attn_decode_dsv4_dual_scope,
            fused_gather_attn_decode_dsv4_dual_scope_low_overhead,
        ):
            idle_results.append(
                decode(
                    self.q[:0],
                    self.kv,
                    idx[:0],
                    self.page,
                    self.kv,
                    idx[:0],
                    self.page,
                    1.0,
                )
            )
            for main, extra in (
                ((self.kv[:0], empty_idx), (self.kv, idx)),
                ((self.kv, idx), (self.kv[:0], empty_idx)),
            ):
                with self.subTest(decode=decode.__name__, main_empty=not len(main[0])):
                    result = decode(self.q, *main, self.page, *extra, self.page, 1.0)
                    self.assert_rows(result, [[1], [4]])
        for output, lse in idle_results:
            self.assertEqual(output.shape, (0, 16, 512))
            self.assertEqual(lse.shape, (0, 16))
            self.assertEqual(output.dtype, torch.bfloat16)
            self.assertEqual(lse.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
