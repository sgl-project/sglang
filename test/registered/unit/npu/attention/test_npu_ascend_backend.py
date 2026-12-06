"""
Unit tests for the Ascend attention backends.
"""

import math
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch.nn import functional as F

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")

maybe_stub_npu()  # must precede any import that pulls in torch_npu

from sglang.srt.hardware_backend.npu.attention import ascend_backend, ascend_dsa_backend
from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
    AscendAttnBackend,
    AscendAttnMaskBuilder,
    ForwardMetadata,
    _expand_dsa_sparse_indices,
    _reshape_kv_for_fia_nz,
)
from sglang.srt.layers.cp import base as cp_base
from sglang.srt.layers.cp.interleave import InterleaveCPStrategy
from sglang.srt.layers.cp.padding import pad_logical_token_to_physical
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache import memory_pool as memory_pool_module
from sglang.srt.mem_cache.memory_pool import NoOpMHATokenToKVPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel


class TestSparseKVGraphCapacity(CustomTestCase):
    def test_graph_batch_is_checked_before_graph_state_allocation(self):
        from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_budget import (
            BudgetPlan,
        )

        plan = BudgetPlan.__new__(BudgetPlan)
        plan.resident_rows = 3
        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.use_fused_sparse_kv = True
        backend.sparse_kv_manager = SimpleNamespace(budget=plan)
        with self.assertRaisesRegex(ValueError, "graph.*exceeds.*resident_rows=3"):
            backend.init_cuda_graph_state(8, 8)


class TestExpandDsaSparseIndices(CustomTestCase):
    def test_2d_input_adds_unsqueeze(self):
        """A [T, K] tensor becomes [T, 1, K]."""
        topk = torch.tensor([[1, 2, 3], [4, 5, 6]])
        result = _expand_dsa_sparse_indices(topk)
        self.assertEqual(result.shape, (2, 1, 3))
        self.assertTrue(torch.equal(result.squeeze(1), topk))

    def test_3d_input_passthrough(self):
        topk = torch.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
        result = _expand_dsa_sparse_indices(topk)
        self.assertEqual(result.shape, (2, 2, 2))
        self.assertTrue(torch.equal(result, topk))


class TestReshapeKvForFiaNz(CustomTestCase):
    def test_output_shape(self):
        """Output shape is (-1, 1, num_heads*head_dim//16, page_size, 16)."""
        num_heads = 2
        head_dim = 64
        page_size = 16
        total = 1 * 1 * (num_heads * head_dim // 16) * page_size * 16
        tensor = torch.arange(total, dtype=torch.float32)
        result = _reshape_kv_for_fia_nz(tensor, num_heads, head_dim, page_size)
        self.assertEqual(
            result.shape, (1, 1, num_heads * head_dim // 16, page_size, 16)
        )

    def test_element_preservation(self):
        num_heads = 2
        head_dim = 64
        page_size = 16
        total = 2 * 1 * (num_heads * head_dim // 16) * page_size * 16
        tensor = torch.arange(total, dtype=torch.float32)
        result = _reshape_kv_for_fia_nz(tensor, num_heads, head_dim, page_size)
        self.assertEqual(result.numel(), tensor.numel())
        self.assertTrue(torch.equal(result.flatten(), tensor))

    def test_different_parameters(self):
        num_heads = 4
        head_dim = 128
        page_size = 32
        total = 3 * 1 * (num_heads * head_dim // 16) * page_size * 16
        tensor = torch.randn(total)
        result = _reshape_kv_for_fia_nz(tensor, num_heads, head_dim, page_size)
        self.assertEqual(
            result.shape, (3, 1, num_heads * head_dim // 16, page_size, 16)
        )

    def test_view_relationship(self):
        num_heads = 2
        head_dim = 64
        page_size = 16
        total = 1 * 1 * (num_heads * head_dim // 16) * page_size * 16
        tensor = torch.arange(total, dtype=torch.float32)
        result = _reshape_kv_for_fia_nz(tensor, num_heads, head_dim, page_size)
        self.assertEqual(result.data_ptr(), tensor.data_ptr())

    def test_float8_uses_32_element_tile(self):
        """float8_e4m3fn is tiled at 32 elements, not 16."""
        num_heads = 2
        head_dim = 64
        page_size = 16
        tile = 32
        blocks = 2
        total = blocks * 1 * (num_heads * head_dim // tile) * page_size * tile
        tensor = torch.arange(total).to(torch.float8_e4m3fn)
        result = _reshape_kv_for_fia_nz(tensor, num_heads, head_dim, page_size)
        self.assertEqual(
            result.shape, (blocks, 1, num_heads * head_dim // tile, page_size, tile)
        )
        self.assertEqual(result.dtype, torch.float8_e4m3fn)
        # ``torch.equal`` is not implemented for fp8 on CPU; compare raw bytes.
        self.assertTrue(
            torch.equal(result.flatten().view(torch.uint8), tensor.view(torch.uint8))
        )


class TestGenerateMaskFlag(CustomTestCase):
    def test_shape(self):
        mask = AscendAttnMaskBuilder.generate_mask_flag(8)
        self.assertEqual(mask.shape, (8, 8))

    def test_dtype_bool(self):
        mask = AscendAttnMaskBuilder.generate_mask_flag(4)
        self.assertEqual(mask.dtype, torch.bool)

    def test_upper_triangular_pattern(self):
        """generate_mask_flag returns ~tril, i.e. True above the diagonal."""
        mask = AscendAttnMaskBuilder.generate_mask_flag(4)
        self.assertTrue(mask[0, 1].item())
        self.assertTrue(mask[0, 3].item())
        self.assertTrue(mask[2, 3].item())
        self.assertFalse(mask[0, 0].item())
        self.assertFalse(mask[1, 0].item())
        self.assertFalse(mask[3, 3].item())

    def test_diagonal_is_false(self):
        mask = AscendAttnMaskBuilder.generate_mask_flag(5)
        for i in range(5):
            self.assertFalse(mask[i, i].item())

    def test_1x1(self):
        mask = AscendAttnMaskBuilder.generate_mask_flag(1)
        self.assertEqual(mask.shape, (1, 1))
        self.assertFalse(mask[0, 0].item())

    def test_symmetric_upper(self):
        n = 6
        mask = AscendAttnMaskBuilder.generate_mask_flag(n)
        for i in range(n):
            for j in range(i + 1, n):
                self.assertTrue(mask[i, j].item())
                self.assertFalse(mask[j, i].item())


class TestGenerateAttnMask(CustomTestCase):
    def test_shape(self):
        mask = AscendAttnMaskBuilder.generate_attn_mask(8, "norm", torch.float16)
        self.assertEqual(mask.shape, (8, 8))

    def test_dtype(self):
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "norm", torch.bfloat16)
        self.assertEqual(mask.dtype, torch.bfloat16)

    def test_default_dtype_float16(self):
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "norm")
        self.assertEqual(mask.dtype, torch.float16)

    def test_mix_mode_float16(self):
        """mix + float16 -> upper triangle is -inf, lower is 0."""
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "mix", torch.float16)
        self.assertEqual(mask.dtype, torch.float16)
        self.assertTrue(torch.isinf(mask[0, 1]))
        self.assertTrue(mask[0, 1] < 0)
        self.assertEqual(mask[0, 0].item(), 0.0)
        self.assertEqual(mask[1, 0].item(), 0.0)

    def test_mix_mode_bfloat16(self):
        """mix + bfloat16 -> upper triangle is -inf, lower is 0."""
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "mix", torch.bfloat16)
        self.assertEqual(mask.dtype, torch.bfloat16)
        self.assertTrue(torch.isinf(mask[0, 1]))
        self.assertTrue(mask[0, 1] < 0)
        self.assertEqual(mask[1, 1].item(), 0.0)

    def test_norm_mode_float16(self):
        """norm + float16 -> upper triangle is -inf (overflow), lower is 0."""
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "norm", torch.float16)
        self.assertEqual(mask.dtype, torch.float16)
        self.assertTrue(torch.isinf(mask[0, 1]))
        self.assertTrue(mask[0, 1] < 0)
        self.assertEqual(mask[0, 0].item(), 0.0)

    def test_norm_mode_bfloat16(self):
        """norm + bfloat16 -> upper triangle is 1, lower is 0."""
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "norm", torch.bfloat16)
        self.assertEqual(mask.dtype, torch.bfloat16)
        self.assertEqual(mask[0, 1].item(), 1.0)
        self.assertEqual(mask[0, 0].item(), 0.0)

    def test_norm_mode_float32(self):
        """norm + float32 -> upper triangle is 1, lower is 0."""
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "norm", torch.float32)
        self.assertEqual(mask.dtype, torch.float32)
        self.assertEqual(mask[0, 1].item(), 1.0)
        self.assertEqual(mask[0, 0].item(), 0.0)

    def test_mix_mode_float32(self):
        """mix + float32 -> upper triangle is 1, lower is 0."""
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "mix", torch.float32)
        self.assertEqual(mask.dtype, torch.float32)
        self.assertEqual(mask[0, 1].item(), 1.0)
        self.assertEqual(mask[0, 0].item(), 0.0)

    def test_lower_triangle_all_zero(self):
        """The lower triangle (including diagonal) is always zero."""
        n = 6
        mask = AscendAttnMaskBuilder.generate_attn_mask(n, "norm", torch.float32)
        for i in range(n):
            for j in range(i + 1):
                self.assertEqual(mask[i, j].item(), 0.0)

    def test_upper_triangle_all_masked(self):
        n = 6
        mask = AscendAttnMaskBuilder.generate_attn_mask(n, "norm", torch.float32)
        for i in range(n):
            for j in range(i + 1, n):
                self.assertEqual(mask[i, j].item(), 1.0)

    def test_diagonal_is_zero(self):
        """Diagonal is always zero regardless of mode/dtype."""
        for mode in ("mix", "norm"):
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                mask = AscendAttnMaskBuilder.generate_attn_mask(4, mode, dtype)
                for i in range(4):
                    self.assertEqual(mask[i, i].item(), 0.0)


class TestGetAttentionMaskId(CustomTestCase):
    def test_flat_tensor(self):
        """Produces a flat tensor of arange ranges concatenated."""
        seq_lens = torch.tensor([10, 20])
        extend_lens = torch.tensor([3, 5])
        result = AscendAttnMaskBuilder.get_attention_mask_id(seq_lens, extend_lens)
        expected = torch.tensor([7, 8, 9, 15, 16, 17, 18, 19])
        self.assertEqual(result.dim(), 1)
        self.assertTrue(torch.equal(result, expected))

    def test_single_sequence(self):
        seq_lens = torch.tensor([5])
        extend_lens = torch.tensor([2])
        result = AscendAttnMaskBuilder.get_attention_mask_id(seq_lens, extend_lens)
        expected = torch.tensor([3, 4])
        self.assertTrue(torch.equal(result, expected))

    def test_multiple_sequences(self):
        seq_lens = torch.tensor([3, 6, 10])
        extend_lens = torch.tensor([1, 2, 4])
        result = AscendAttnMaskBuilder.get_attention_mask_id(seq_lens, extend_lens)
        expected = torch.tensor([2, 4, 5, 6, 7, 8, 9])
        self.assertTrue(torch.equal(result, expected))

    def test_values_correct(self):
        seq_lens = torch.tensor([4, 8])
        extend_lens = torch.tensor([2, 3])
        result = AscendAttnMaskBuilder.get_attention_mask_id(seq_lens, extend_lens)
        self.assertEqual(result[0].item(), 2)
        self.assertEqual(result[1].item(), 3)
        self.assertEqual(result[2].item(), 5)
        self.assertEqual(result[4].item(), 7)


class TestUpdateAttnCache(CustomTestCase):
    def setUp(self):
        self.builder = object.__new__(AscendAttnMaskBuilder)
        self.builder.device = "cpu"

    def test_seqlen_greater_than_cached(self):
        """When seqlen > cached, the mask is regenerated and cache updated."""
        old_mask = torch.zeros(4, 4)
        result_mask, result_len = self.builder.update_attn_cache(
            seqlen=8,
            mask_cache=old_mask,
            seq_len_cached=4,
            dtype=torch.float16,
            mode="norm",
        )
        self.assertEqual(result_len, 8)
        self.assertEqual(result_mask.shape, (8, 8))
        self.assertEqual(result_mask.dtype, torch.float16)

    def test_seqlen_less_equal_cached(self):
        """When seqlen <= cached, the existing mask is kept."""
        old_mask = torch.ones(8, 8, dtype=torch.float16)
        result_mask, result_len = self.builder.update_attn_cache(
            seqlen=4,
            mask_cache=old_mask,
            seq_len_cached=8,
            dtype=torch.float16,
            mode="norm",
        )
        self.assertEqual(result_len, 8)
        self.assertIs(result_mask, old_mask)

    def test_dtype_change(self):
        """When dtype differs, the mask is converted but not regenerated."""
        old_mask = torch.ones(8, 8, dtype=torch.float16)
        result_mask, result_len = self.builder.update_attn_cache(
            seqlen=4,
            mask_cache=old_mask,
            seq_len_cached=8,
            dtype=torch.float32,
            mode="norm",
        )
        self.assertEqual(result_len, 8)
        self.assertEqual(result_mask.dtype, torch.float32)
        self.assertIsNot(result_mask, old_mask)

    def test_regenerating_with_a_larger_seqlen_applies_the_requested_mode(self):
        """Regeneration must forward ``mode`` to ``generate_attn_mask``.

        bfloat16 distinguishes the modes: "norm" masks with 1 while "mix"
        masks with -inf. (float16 cannot: the float32-min "norm" mask
        overflows to -inf, so both modes look alike.)
        """
        for mode, expected_upper in (("norm", 1.0), ("mix", float("-inf"))):
            with self.subTest(mode=mode):
                old_mask = torch.zeros(4, 4, dtype=torch.bfloat16)
                result_mask, result_len = self.builder.update_attn_cache(
                    seqlen=8,
                    mask_cache=old_mask,
                    seq_len_cached=4,
                    dtype=torch.bfloat16,
                    mode=mode,
                )
                self.assertEqual(result_len, 8)
                self.assertEqual(result_mask.shape, (8, 8))
                self.assertEqual(result_mask.dtype, torch.bfloat16)
                self.assertEqual(result_mask[0, 1].item(), expected_upper)
                self.assertEqual(result_mask[1, 0].item(), 0.0)

    def test_seqlen_greater_and_dtype_change(self):
        """Both regeneration and dtype conversion happen."""
        old_mask = torch.zeros(4, 4, dtype=torch.float16)
        result_mask, result_len = self.builder.update_attn_cache(
            seqlen=16,
            mask_cache=old_mask,
            seq_len_cached=4,
            dtype=torch.float32,
            mode="norm",
        )
        self.assertEqual(result_len, 16)
        self.assertEqual(result_mask.shape, (16, 16))
        self.assertEqual(result_mask.dtype, torch.float32)

    def test_seqlen_equal_cached_no_regen(self):
        """seqlen == cached should not trigger regeneration."""
        old_mask = torch.ones(8, 8, dtype=torch.float32)
        result_mask, result_len = self.builder.update_attn_cache(
            seqlen=8,
            mask_cache=old_mask,
            seq_len_cached=8,
            dtype=torch.float32,
            mode="mix",
        )
        self.assertEqual(result_len, 8)
        self.assertIs(result_mask, old_mask)


class TestGetSplitfuseAttnMask(CustomTestCase):
    def setUp(self):
        self.builder = object.__new__(AscendAttnMaskBuilder)
        self.builder.device = "cpu"

    def test_output_shape(self):
        mask = self.builder.get_splitfuse_attn_mask(8)
        self.assertEqual(mask.shape, (8, 8))

    def test_dtype_int8(self):
        mask = self.builder.get_splitfuse_attn_mask(4)
        self.assertEqual(mask.dtype, torch.int8)

    def test_upper_triangular(self):
        """Upper triangle (excluding diagonal) is 1, rest is 0."""
        mask = self.builder.get_splitfuse_attn_mask(4)
        self.assertEqual(mask[0, 1].item(), 1)
        self.assertEqual(mask[0, 3].item(), 1)
        self.assertEqual(mask[0, 0].item(), 0)
        self.assertEqual(mask[1, 0].item(), 0)
        self.assertEqual(mask[1, 1].item(), 0)

    def test_lower_triangle_zero(self):
        n = 5
        mask = self.builder.get_splitfuse_attn_mask(n)
        for i in range(n):
            for j in range(i + 1):
                self.assertEqual(mask[i, j].item(), 0)

    def test_upper_triangle_one(self):
        n = 5
        mask = self.builder.get_splitfuse_attn_mask(n)
        for i in range(n):
            for j in range(i + 1, n):
                self.assertEqual(mask[i, j].item(), 1)


class TestGetSwaMask(CustomTestCase):
    def setUp(self):
        self.builder = object.__new__(AscendAttnMaskBuilder)
        self.builder.device = "cpu"

    def test_output_shape(self):
        """Output shape is (batch, 1, s2)."""
        seq_lens = torch.tensor([5, 10])
        mask = self.builder.get_swa_mask(seq_lens, s2=15, left_context=512)
        self.assertEqual(mask.shape, (2, 1, 15))

    def test_1d_input_unsqueezed(self):
        """1-D input of shape (B,) is handled; output still (B, 1, s2)."""
        seq_lens = torch.tensor([3, 6, 9])
        mask = self.builder.get_swa_mask(seq_lens, s2=12, left_context=512)
        self.assertEqual(mask.shape, (3, 1, 12))

    def test_2d_input(self):
        """2-D input of shape (B, 1) is also accepted."""
        seq_lens = torch.tensor([[5], [10]])
        mask = self.builder.get_swa_mask(seq_lens, s2=15, left_context=512)
        self.assertEqual(mask.shape, (2, 1, 15))

    def test_mask_values_large_left_context(self):
        """With left_context >= max seq_len, only indices >= seq_lens are True."""
        seq_lens = torch.tensor([3, 5])
        mask = self.builder.get_swa_mask(seq_lens, s2=8, left_context=512)
        row0 = mask[0, 0]
        self.assertFalse(row0[0].item())
        self.assertFalse(row0[2].item())
        self.assertTrue(row0[3].item())
        self.assertTrue(row0[7].item())
        row1 = mask[1, 0]
        self.assertFalse(row1[4].item())
        self.assertTrue(row1[5].item())
        self.assertTrue(row1[7].item())

    def test_mask_values_small_left_context(self):
        """With a small left_context, earlier positions are also masked."""
        seq_lens = torch.tensor([10, 20])
        mask = self.builder.get_swa_mask(seq_lens, s2=30, left_context=5)
        row0 = mask[0, 0]
        self.assertTrue(row0[0].item())
        self.assertTrue(row0[4].item())
        self.assertFalse(row0[5].item())
        self.assertFalse(row0[9].item())
        self.assertTrue(row0[10].item())
        self.assertTrue(row0[29].item())
        row1 = mask[1, 0]
        self.assertTrue(row1[0].item())
        self.assertTrue(row1[14].item())
        self.assertFalse(row1[15].item())
        self.assertFalse(row1[19].item())
        self.assertTrue(row1[20].item())

    def test_clamp_to_zero(self):
        """When seq_len < left_context, start is clamped to 0."""
        seq_lens = torch.tensor([2])
        mask = self.builder.get_swa_mask(seq_lens, s2=5, left_context=10)
        row = mask[0, 0]
        self.assertFalse(row[0].item())
        self.assertFalse(row[1].item())
        self.assertTrue(row[2].item())
        self.assertTrue(row[4].item())

    def test_default_left_context(self):
        """Default left_context is 512."""
        seq_lens = torch.tensor([10])
        mask = self.builder.get_swa_mask(seq_lens, s2=15)
        self.assertEqual(mask.shape, (1, 1, 15))
        row = mask[0, 0]
        self.assertFalse(row[9].item())
        self.assertTrue(row[10].item())

    def test_dtype_bool(self):
        seq_lens = torch.tensor([5, 10])
        mask = self.builder.get_swa_mask(seq_lens, s2=15, left_context=512)
        self.assertEqual(mask.dtype, torch.bool)


class TestGenerateAlibiBias(CustomTestCase):
    def setUp(self):
        self.backend = object.__new__(AscendAttnBackend)

    def test_shape(self):
        """Output shape is (num_heads, 1, seq_len)."""
        slopes = torch.tensor([0.1, 0.2, 0.3, 0.4])
        result = self.backend._generate_alibi_bias(
            seq_len=8,
            slopes=slopes,
            num_heads=4,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.assertEqual(result.shape, (4, 1, 8))

    def test_values(self):
        """Each element is slopes[h] * position."""
        slopes = torch.tensor([1.0, 2.0, 3.0, 4.0])
        seq_len = 5
        result = self.backend._generate_alibi_bias(
            seq_len=seq_len,
            slopes=slopes,
            num_heads=4,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        for h in range(4):
            for p in range(seq_len):
                expected = slopes[h].item() * p
                self.assertAlmostEqual(result[h, 0, p].item(), expected, places=5)

    def test_dtype(self):
        slopes = torch.tensor([0.5, 1.0])
        result = self.backend._generate_alibi_bias(
            seq_len=4,
            slopes=slopes,
            num_heads=2,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
        )
        self.assertEqual(result.dtype, torch.bfloat16)

    def test_single_head(self):
        slopes = torch.tensor([1.5])
        result = self.backend._generate_alibi_bias(
            seq_len=3,
            slopes=slopes,
            num_heads=1,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.assertEqual(result.shape, (1, 1, 3))
        self.assertAlmostEqual(result[0, 0, 0].item(), 0.0)
        self.assertAlmostEqual(result[0, 0, 1].item(), 1.5)
        self.assertAlmostEqual(result[0, 0, 2].item(), 3.0)

    def test_zero_position_is_zero(self):
        """Position 0 always yields 0 regardless of slopes."""
        slopes = torch.tensor([1.0, 2.0, 3.0])
        result = self.backend._generate_alibi_bias(
            seq_len=4,
            slopes=slopes,
            num_heads=3,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        for h in range(3):
            self.assertAlmostEqual(result[h, 0, 0].item(), 0.0)

    def test_default_dtype_bfloat16(self):
        slopes = torch.tensor([0.5, 1.0])
        result = self.backend._generate_alibi_bias(
            seq_len=4,
            slopes=slopes,
            num_heads=2,
            device=torch.device("cpu"),
        )
        self.assertEqual(result.dtype, torch.bfloat16)


class TestMlaPrefixCacheDcp(CustomTestCase):
    def test_fp8_prefix_dequantized_before_projection_or_dcp_gather(self):
        from sglang.srt.hardware_backend.npu.attention.mla_cache import (
            build_mla_prefix_token_indices,
        )

        module = "sglang.srt.hardware_backend.npu.attention.ascend_backend"
        page = 4
        for local_lens in ([5, 3], [4, 4]):
            counts = [(length + page - 1) // page for length in local_lens]
            blocks = sum(counts)
            ids = torch.arange(blocks - 1, -1, -1)
            latent = (
                (torch.arange(blocks * page * 32).remainder(97) - 48)
                .reshape(blocks, page, 1, 32)
                .to(torch.float8_e4m3fn)
            )
            rope = (
                torch.arange(blocks * page * 32).reshape(blocks, page, 1, 32).bfloat16()
            )
            expected_k, expected_pe, offset = [], [], 0
            for length, count in zip(local_lens, counts):
                request_ids = ids[offset : offset + count]
                expected_k.append(latent.float()[request_ids].flatten(0, 1)[:length])
                expected_pe.append(rope[request_ids].flatten(0, 1)[:length])
                offset += count
            expected_k = torch.cat(expected_k)
            expected_pe = torch.cat(expected_pe)
            expected_dequantized = (expected_k * 0.25).bfloat16()

            for is_nz in (False, True):

                def encode(data):
                    if not is_nz:
                        return data
                    tile = 32 if data.dtype == torch.float8_e4m3fn else 16
                    backing = data.view(torch.uint8) if tile == 32 else data
                    return (
                        backing.reshape(blocks, page, 32 // tile, tile)
                        .permute(0, 2, 1, 3)
                        .contiguous()
                        .reshape_as(backing)
                        .view(data.dtype)
                    )

                for size in (1, 2):
                    with self.subTest(lengths=local_lens, nz=is_nz, dcp_size=size):
                        backend = AscendAttnBackend.__new__(AscendAttnBackend)
                        backend.dcp_size, backend.page_size = size, page
                        backend.kv_lora_rank = backend.qk_rope_head_dim = 32
                        global_lens = (
                            local_lens
                            if size == 1
                            else ([9, 3] if local_lens == [5, 3] else [8, 8])
                        )
                        backend.forward_metadata = ForwardMetadata(
                            prefix_lens=torch.tensor(global_lens),
                            flatten_prefix_block_tables=ids,
                            prefix_token_indices=(
                                build_mla_prefix_token_indices(
                                    local_lens, page, device=torch.device("cpu")
                                )
                                if any(length % page for length in local_lens)
                                else None
                            ),
                        )
                        k_buffer, pe_buffer = encode(latent), encode(rope)
                        backend.token_to_kv_pool = SimpleNamespace(
                            get_key_buffer=lambda _: k_buffer,
                            get_value_buffer=lambda _: pe_buffer,
                        )
                        dequantize = MagicMock(
                            side_effect=lambda value: (
                                (value.float() * 0.25).bfloat16(),
                                None,
                            )
                        )
                        full_prefix = torch.randn(sum(global_lens), 1, 64).bfloat16()
                        with (
                            patch(f"{module}.is_fia_nz", return_value=is_nz),
                            patch(
                                f"{module}.all_gather_kv_cache_for_dcp",
                                return_value=full_prefix,
                            ) as gather,
                        ):
                            result_k, result_pe = backend._load_mla_prefix_cache(
                                SimpleNamespace(
                                    layer_id=0,
                                    scheme=SimpleNamespace(dequantize_cache=dequantize),
                                )
                            )
                        dequantize.assert_called_once()
                        encoded = dequantize.call_args.args[0]
                        self.assertEqual(encoded.dtype, torch.float8_e4m3fn)
                        torch.testing.assert_close(
                            encoded.float(), expected_k, atol=0, rtol=0
                        )
                        if size == 1:
                            gather.assert_not_called()
                            torch.testing.assert_close(
                                result_k, expected_dequantized, atol=0, rtol=0
                            )
                            torch.testing.assert_close(
                                result_pe, expected_pe, atol=0, rtol=0
                            )
                        else:
                            gather.assert_called_once()
                            torch.testing.assert_close(
                                gather.call_args.args[0],
                                expected_dequantized,
                                atol=0,
                                rtol=0,
                            )
                            torch.testing.assert_close(
                                gather.call_args.args[1], expected_pe, atol=0, rtol=0
                            )
                            self.assertIs(
                                gather.call_args.args[2],
                                backend.forward_metadata.prefix_lens,
                            )
                            self.assertEqual(
                                gather.call_args.kwargs, {"interleave_size": page}
                            )
                            torch.testing.assert_close(
                                torch.cat((result_k, result_pe), -1),
                                full_prefix,
                                atol=0,
                                rtol=0,
                            )

    def _check_prefix_cache(self, lengths, page_size, size, rank, is_nz, mode):
        module = "sglang.srt.hardware_backend.npu.attention.ascend_backend"
        queries = torch.tensor([3, 1, 1], dtype=torch.int32)
        prefix_lens = torch.tensor(lengths, dtype=torch.int32)
        seq_lens = prefix_lens + queries
        stride = page_size * size
        cycles = (int(seq_lens.max()) + stride - 1) // stride
        mapping = torch.arange(3 * cycles * stride).reshape(3, -1)
        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.use_quant_flash_attn = False
        backend.device = torch.device("cpu")
        backend.use_mla = True
        backend.use_dsa = False
        backend.dcp_size, backend.dcp_rank = size, rank
        backend.use_flash_mla = backend.use_paged_mtp = False
        backend.dense_mla_dcp_target = size > 1
        backend.dsa_dcp_target = False
        backend.is_hybrid_swa = False
        backend.use_sliding_window_kv_pool = False
        backend.page_size = page_size
        backend.kv_lora_rank, backend.qk_rope_head_dim = 32, 16
        backend.req_to_token = mapping
        backend.req_to_token_pool = SimpleNamespace(req_to_token=mapping)
        batch = SimpleNamespace(
            forward_mode=mode,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens,
            extend_seq_lens=queries,
            extend_seq_lens_cpu=queries.tolist(),
            extend_prefix_lens=prefix_lens,
            extend_prefix_lens_cpu=lengths,
            req_pool_indices=torch.tensor([2, 0, 1]),
            spec_info=None,
            out_cache_loc=None,
        )
        parallel = SimpleNamespace(attn_dcp_size=size, attn_dcp_rank=rank)
        with (
            patch(f"{module}.get_parallel", return_value=parallel),
            patch(
                f"{module}.build_mla_prefix_token_indices",
                wraps=sys.modules[module].build_mla_prefix_token_indices,
            ) as build_indices,
        ):
            backend.init_forward_metadata(batch)
        metadata = backend.forward_metadata
        self.assertEqual(metadata.prefix_lens.tolist(), lengths)

        full, local = [], []
        for request, length in enumerate(lengths):
            values = torch.arange(length * 48, dtype=torch.float32).reshape(
                length, 1, 48
            )
            values = values + request * 10000
            full.append(values)
            positions = torch.arange(length)
            local.append(values[(positions // page_size) % size == rank])
        expected_local = torch.cat(local)
        expected_full = torch.cat(full)
        needs_compaction = any(len(values) % page_size for values in local)
        if needs_compaction:
            self.assertEqual(
                metadata.prefix_token_indices.numel(), expected_local.shape[0]
            )
        else:
            self.assertIsNone(metadata.prefix_token_indices)
        self.assertEqual(build_indices.call_count, int(needs_compaction))

        blocks = metadata.flatten_prefix_block_tables.tolist()
        pages = torch.full((max(blocks, default=0) + 1, page_size, 1, 48), -999.0)
        offset = 0
        for values in local:
            count = (len(values) + page_size - 1) // page_size
            if count:
                request_pages = pages.new_full((count * page_size, 1, 48), -999)
                request_pages[: len(values)] = values
                pages[blocks[offset : offset + count]] = request_pages.reshape(
                    count, page_size, 1, 48
                )
            offset += count

        def encode(cache):
            if not is_nz:
                return cache
            return (
                cache.reshape(cache.shape[0], page_size, -1, 16)
                .permute(0, 2, 1, 3)
                .contiguous()
                .reshape_as(cache)
            )

        latent, rope = encode(pages[..., :32]), encode(pages[..., 32:])
        backend.token_to_kv_pool = SimpleNamespace(
            get_key_buffer=lambda _: latent,
            get_value_buffer=lambda _: rope,
        )

        def gather(kv, pe, global_lens, *, interleave_size):
            torch.testing.assert_close(kv, expected_local[..., :32], atol=0, rtol=0)
            torch.testing.assert_close(pe, expected_local[..., 32:], atol=0, rtol=0)
            self.assertEqual(global_lens.tolist(), lengths)
            self.assertEqual(interleave_size, page_size)
            return expected_full

        with (
            patch(f"{module}.is_fia_nz", return_value=is_nz),
            patch(
                f"{module}.all_gather_kv_cache_for_dcp", side_effect=gather
            ) as collective,
        ):
            actual_kv, actual_pe = backend._load_mla_prefix_cache(
                SimpleNamespace(layer_id=0)
            )
        torch.testing.assert_close(actual_kv, expected_full[..., :32], atol=0, rtol=0)
        torch.testing.assert_close(actual_pe, expected_full[..., 32:], atol=0, rtol=0)
        self.assertEqual(collective.call_count, int(size > 1))

    def test_rank_local_compaction_and_global_prefix_contract(self):
        for lengths, page in (
            ([5, 3, 0], 4),
            ([0, 9, 2], 4),
            ([128, 255, 129], 128),
            ([4, 8, 0], 4),
            ([128, 256, 0], 128),
        ):
            for size in (1, 2, 4):
                for rank in range(size):
                    for is_nz in (False, True):
                        for mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
                            with self.subTest(
                                lengths=lengths,
                                size=size,
                                rank=rank,
                                nz=is_nz,
                                mode=mode,
                            ):
                                self._check_prefix_cache(
                                    lengths, page, size, rank, is_nz, mode
                                )


class TestMlaPrefixFia(CustomTestCase):
    @staticmethod
    def _fia_reference(**kwargs):
        q, k, v = (kwargs[name] for name in ("query", "key", "value"))
        for name in ("query", "key", "value", "query_rope", "key_rope"):
            assert kwargs[name].is_contiguous(), name
        assert kwargs["input_layout"] == "TND"
        assert kwargs["return_softmax_lse"]
        assert kwargs["num_query_heads"] == q.shape[1]
        assert kwargs["num_key_value_heads"] == k.shape[1]
        q = torch.cat((q, kwargs["query_rope"]), dim=-1).float()
        k = torch.cat((k, kwargs["key_rope"]), dim=-1).float()
        output = v.new_empty(q.shape[0], q.shape[1], v.shape[-1])
        lse = q.new_empty(q.shape[0], q.shape[1], 1)
        q_start = kv_start = 0
        for q_end, kv_end in zip(kwargs["actual_seq_qlen"], kwargs["actual_seq_kvlen"]):
            if kv_start == kv_end:
                output[q_start:q_end] = float("nan")
                lse[q_start:q_end] = float("inf")
            else:
                scores = (
                    torch.einsum("thd,shd->hts", q[q_start:q_end], k[kv_start:kv_end])
                    * kwargs["softmax_scale"]
                )
                if kwargs["sparse_mode"] == 3:
                    assert kwargs["next_tokens"] == 0
                    assert kwargs["atten_mask"].dtype == torch.bool
                    mask = torch.ones_like(scores, dtype=torch.bool).triu(1)
                    scores.masked_fill_(mask, -float("inf"))
                else:
                    assert kwargs["sparse_mode"] == 0
                    assert kwargs.get("atten_mask") is None
                output[q_start:q_end] = torch.einsum(
                    "hts,shd->thd", scores.softmax(-1), v[kv_start:kv_end].float()
                ).to(v.dtype)
                lse[q_start:q_end] = scores.logsumexp(-1).T.unsqueeze(-1)
            q_start, kv_start = q_end, kv_end
        assert q_start == q.shape[0]
        assert kv_start == k.shape[0]
        return output, lse

    @staticmethod
    def _update_reference(lse, outputs, update_type):
        assert update_type == 0
        assert all(x.ndim == 1 and x.dtype == torch.float32 for x in lse)
        assert all(x.ndim == 2 and x.dtype == torch.float32 for x in outputs)
        assert all(x.is_contiguous() for x in (*lse, *outputs))
        weights = torch.stack(lse).softmax(0).unsqueeze(-1)
        return (torch.stack(outputs) * weights).sum(0), None

    def _check_prefix(
        self,
        query_lens,
        prefix_lens,
        dtype,
        padding,
        heads,
        magnitude=1,
        use_fia=False,
        page_size=1,
    ):
        torch.manual_seed(47)
        tokens, prefix_tokens = sum(query_lens), sum(prefix_lens)
        q = torch.randn(tokens + padding, heads, 208, dtype=dtype)[..., :192]
        k = torch.randn(tokens + padding, heads, 208, dtype=dtype)[..., :192]
        v = torch.randn(tokens + padding, heads, 144, dtype=dtype)[..., :128]
        q.mul_(magnitude)
        k.mul_(magnitude)
        cached = torch.randn(prefix_tokens + 3, 1, 1, 32, dtype=dtype)
        cached_rope = torch.randn(prefix_tokens + 3, 1, 1, 64, dtype=dtype)
        indices = torch.randperm(prefix_tokens + 3)[:prefix_tokens]
        row_index = None
        weight = torch.randn(32, heads * 256, dtype=dtype) / 32**0.5

        if page_size > 1:
            # Simulate the real page-granular gather: every request's prefix
            # is rounded up to whole pages, so garbage tails trail each
            # request's rows in the gathered output.
            rounded_lens = [
                -(-prefix_len // page_size) * page_size for prefix_len in prefix_lens
            ]
            num_pages = (
                sum(rounded_len // page_size for rounded_len in rounded_lens) + 1
            )  # one spare page never referenced by the block table
            cached = torch.randn(num_pages, page_size, 1, 32, dtype=dtype)
            cached_rope = torch.randn(num_pages, page_size, 1, 64, dtype=dtype)
            page_parts, row_parts = [], []
            next_page = row_start = 0
            for prefix_len, rounded_len in zip(prefix_lens, rounded_lens):
                page_parts.extend(
                    range(next_page, next_page + rounded_len // page_size)
                )
                row_parts.extend(range(row_start, row_start + prefix_len))
                next_page += rounded_len // page_size
                row_start += rounded_len
            indices = torch.tensor(page_parts, dtype=torch.int32)
            if any(prefix_len % page_size for prefix_len in prefix_lens):
                row_index = torch.tensor(row_parts, dtype=torch.int64)

        def project(x):
            return x @ weight, None

        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.dcp_size = 1
        backend.use_mla = True
        backend.use_fia = use_fia
        backend.is_dllm_model = False
        backend.qk_nope_head_dim = 128
        backend.qk_rope_head_dim = 64
        backend.fia_mask = torch.ones(2048, 2048, dtype=torch.bool).triu(1)
        backend.forward_metadata = ForwardMetadata(
            extend_seq_lens_cpu_int=torch.tensor(query_lens, dtype=torch.int32),
            prefix_lens=torch.tensor(prefix_lens, dtype=torch.int32),
            flatten_prefix_block_tables=indices,
            prefix_token_indices=row_index,
        )
        backend.token_to_kv_pool = SimpleNamespace(
            get_key_buffer=lambda _: cached,
            get_value_buffer=lambda _: cached_rope,
        )
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=heads,
            tp_k_head_num=heads,
            qk_head_dim=192,
            v_head_dim=128,
            kv_b_proj=project,
            scaling=192**-0.5,
        )
        batch = SimpleNamespace(
            global_num_token_non_padded_cpu=tokens,
            extend_prefix_lens_cpu=prefix_lens,
            forward_mode=SimpleNamespace(
                is_target_verify=lambda: False,
                is_draft_extend_v2=lambda: False,
            ),
        )
        module_name = "sglang.srt.hardware_backend.npu.attention.ascend_backend"
        with (
            patch(f"{module_name}.is_mla_preprocess_enabled", return_value=False),
            patch(
                f"{module_name}.fused_infer_attention_score_v2",
                side_effect=self._fia_reference,
            ) as fia,
            patch(
                f"{module_name}.attention_update",
                side_effect=self._update_reference,
            ) as update,
            patch(f"{module_name}.torch_npu.atb", None),
        ):
            actual = backend.forward_extend(q, k, v, layer, batch, save_kv_cache=False)
        self.assertEqual(fia.call_count, 2)
        self.assertEqual(update.call_count, 1)

        if page_size > 1:
            # Exact prefix rows scattered across the page-rounded layout.
            key_rows = cached.view(-1, 32)[row_parts].unsqueeze(1)
            rope_rows = cached_rope.view(-1, 1, 64)[row_parts].unsqueeze(1)
        else:
            key_rows, rope_rows = cached[indices], cached_rope[indices]
        prefix_k, prefix_v = (
            project(key_rows)[0].view(prefix_tokens, heads, 256).split(128, dim=-1)
        )
        prefix_k = torch.cat(
            (prefix_k, rope_rows.flatten(0, 1).expand(-1, heads, -1)),
            dim=-1,
        )
        expected = torch.zeros(tokens + padding, heads, 128, dtype=dtype)
        q_start = prefix_start = 0
        for q_len, prefix_len in zip(query_lens, prefix_lens):
            q_end, prefix_end = q_start + q_len, prefix_start + prefix_len
            full_k = torch.cat((prefix_k[prefix_start:prefix_end], k[q_start:q_end]))
            full_v = torch.cat((prefix_v[prefix_start:prefix_end], v[q_start:q_end]))
            allowed = torch.arange(prefix_len + q_len)[None, :] <= (
                prefix_len + torch.arange(q_len)[:, None]
            )
            expected[q_start:q_end] = (
                torch.nn.functional.scaled_dot_product_attention(
                    q[q_start:q_end].float().transpose(0, 1),
                    full_k.float().transpose(0, 1),
                    full_v.float().transpose(0, 1),
                    attn_mask=allowed,
                    scale=layer.scaling,
                )
                .transpose(0, 1)
                .to(dtype)
            )
            q_start, prefix_start = q_end, prefix_end
        self.assertEqual(actual.dtype, dtype)
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
        self.assertEqual(torch.count_nonzero(actual[tokens:]).item(), 0)

    def test_prefix_matches_dense_attention(self):
        for dtype in (torch.float16, torch.bfloat16):
            for queries, prefixes, padding, heads in (
                ([3, 1, 2], [0, 5, 2], 3, 4),
                ([2, 4, 1], [5, 0, 0], 0, 2),
                ([1, 1], [2, 3], 2, 4),
                ([4], [7], 0, 2),
            ):
                with self.subTest(dtype=dtype, queries=queries, prefixes=prefixes):
                    self._check_prefix(queries, prefixes, dtype, padding, heads)

    def test_large_logits_merge_stably(self):
        self._check_prefix([3, 2], [4, 7], torch.bfloat16, 1, 4, magnitude=8)

    def test_prefix_ignores_fia_flag(self):
        for dtype in (torch.float16, torch.bfloat16):
            for use_fia in (False, True):
                with self.subTest(dtype=dtype, use_fia=use_fia):
                    self._check_prefix(
                        [3, 1, 2], [0, 5, 2], dtype, 3, 4, use_fia=use_fia
                    )

    def test_unaligned_prefix_trimmed_to_exact_rows(self):
        """Page-rounded prefix gathers are trimmed to exact rows (TND tiling
        requires prefix_lens.cumsum == gathered row count). Unaligned prefixes
        arise from mixed batches (--enable-mixed-chunk), where decode rows run
        as 1-token extends with prefix = seq_len - 1; without the trim the
        kernel rejects the batch (error 561002)."""
        for dtype in (torch.float16, torch.bfloat16):
            for queries, prefixes in (
                ([3, 1, 2], [5, 2, 7]),
                ([1, 4], [0, 9]),
                ([2], [17]),
                ([4, 1, 2], [16, 3, 8]),
            ):
                with self.subTest(dtype=dtype, queries=queries, prefixes=prefixes):
                    self._check_prefix(queries, prefixes, dtype, 0, 4, page_size=16)

    def test_aligned_prefix_skips_trim(self):
        """Page-aligned prefixes leave prefix_token_indices as None and
        keep the un-trimmed gather path."""
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self._check_prefix([3, 1], [16, 32], dtype, 0, 4, page_size=16)


class TestAscendKPoolPrefillCP(CustomTestCase):
    def setUp(self):
        self.strategy = InterleaveCPStrategy(cp_size=2)
        self.enterContext(get_parallel().override(attn_cp_size=2, attn_cp_rank=1))
        self.enterContext(patch.object(cp_base, "_STRATEGY", self.strategy))

        # The requests extend prefixes of 6 and 14 tokens. Rank 1 gets
        # global rows 1, 3, 5, and 7 of this uneven batch.
        extend_lens = [3, 6]
        cp_metadata = self.strategy.build_metadata(9, None, extend_lens)
        pad_logical_token_to_physical(cp_metadata)
        self.batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            extend_seq_lens_cpu=extend_lens,
            extend_seq_lens=torch.tensor(extend_lens, dtype=torch.int32),
            positions=torch.tensor([6, 7, 8, 14, 15, 16, 17, 18, 19]),
            attn_cp_metadata=cp_metadata,
        )

    def test_indexer_reads_each_query_at_its_original_causal_boundary(self):
        """Interleaved queries cross a request boundary and an 8-token pool."""
        backend_cls = ascend_dsa_backend.AscendDSAAttnBackend
        backend = backend_cls.__new__(backend_cls)
        backend.use_dsa = True
        backend.dsa_index_kpool = 8
        page_table = torch.tensor([[11, 12], [21, 22]], dtype=torch.int32)
        backend.forward_metadata = ascend_dsa_backend.AscendDSAForwardMetadata(
            pool_page_table=page_table,
            block_tables=page_table.clone(),
        )
        global_positions = self.batch.positions.clone()

        backend.prepare_dsa_cp_metadata(self.batch)

        metadata = backend.forward_metadata
        torch.testing.assert_close(self.batch.positions, global_positions)
        read = metadata.cp_read_metadata
        self.assertEqual(read.pool_query_ends.tolist(), [1, 2, 3, 4])
        self.assertEqual(read.pool_key_lens.tolist(), [1, 1, 2, 2])
        self.assertEqual(read.pool_tail_lens.tolist(), [0, 7, 1, 3])
        self.assertEqual(
            read.pool_page_table.tolist(), [[11, 12], [21, 22], [21, 22], [21, 22]]
        )
        self.assertEqual(metadata.pool_page_table.tolist(), [[11, 12], [21, 22]])
        self.assertEqual(metadata.actual_seq_lengths_kv.tolist(), [8, 15, 17, 19, 1, 1])

    def test_compression_writer_receives_paired_rows_in_sequence_order(self):
        """KPool groups span ranks and should contain only real key/score pairs."""
        key = torch.arange(1.0, 10.0).unsqueeze(1)
        score = key * -10
        packed = torch.cat((key, score), dim=1)

        def all_gather(output, rank_one):
            # Rank-major collective receives the even rows from rank 0.
            output[:6].copy_(torch.nn.functional.pad(packed[::2], (0, 0, 0, 1)))
            output[6:].copy_(rank_one)

        group = SimpleNamespace(world_size=2, all_gather_into_tensor=all_gather)
        with (
            get_parallel().override(attn_cp_group=group),
            patch.object(ascend_dsa_backend, "_compress_write_extend_npu") as write,
        ):
            ascend_dsa_backend._compress_write_npu(
                key=self.strategy.shard_hidden_states(key, self.batch),
                gate_score=self.strategy.shard_hidden_states(score, self.batch),
                positions=self.strategy.shard_position_ids(
                    self.batch.positions, self.batch
                ),
                forward_batch=self.batch,
                layer_id=0,
                metadata=ascend_dsa_backend.AscendDSAIndexerMetadata(
                    ascend_dsa_backend.AscendDSAForwardMetadata()
                ),
                compress_ape=torch.zeros(8, 1),
                index_kpool=8,
            )

        self.assertIsNotNone(write.call_args)
        torch.testing.assert_close(write.call_args.kwargs["key"], key)
        torch.testing.assert_close(write.call_args.kwargs["gate_score"], score)


_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()


class TestNoKvCachePrefill(CustomTestCase):
    sequence_lengths = [5, 3, 9]
    num_query_heads = 4
    num_kv_heads = 2
    head_dim = 64
    device = "npu" if _HAS_NPU else "cpu"

    def _make_inputs(self):
        token_count = sum(self.sequence_lengths)
        query = torch.randn(
            (token_count + 2, self.num_query_heads, self.head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        key = torch.randn(
            (token_count + 2, self.num_kv_heads, self.head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        value = torch.randn_like(key)
        return query, key, value

    def _make_backend(self):
        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.fia_mask = AscendAttnMaskBuilder.generate_mask_flag(2048).to(
            self.device
        )
        return backend

    def _make_layer(self, attention_type):
        return SimpleNamespace(
            tp_q_head_num=self.num_query_heads,
            tp_k_head_num=self.num_kv_heads,
            tp_v_head_num=self.num_kv_heads,
            qk_head_dim=self.head_dim,
            v_head_dim=self.head_dim,
            scaling=1 / math.sqrt(self.head_dim),
            attn_type=attention_type,
            is_cross_attention=False,
            sliding_window_size=-1,
        )

    def _reference(self, query, key, value, causal):
        outputs = []
        offset = 0
        for sequence_length in self.sequence_lengths:
            query_part = query[offset : offset + sequence_length]
            key_part = key[offset : offset + sequence_length].repeat_interleave(
                2, dim=1
            )
            value_part = value[offset : offset + sequence_length].repeat_interleave(
                2, dim=1
            )
            output = F.scaled_dot_product_attention(
                query_part.permute(1, 0, 2).unsqueeze(0),
                key_part.permute(1, 0, 2).unsqueeze(0),
                value_part.permute(1, 0, 2).unsqueeze(0),
                is_causal=causal,
                scale=1 / math.sqrt(self.head_dim),
            )
            outputs.append(
                output.squeeze(0).permute(1, 0, 2).reshape(sequence_length, -1)
            )
            offset += sequence_length
        return torch.cat(outputs, dim=0)

    def test_raw_tnd_prompt_and_sdpa_paths_match_packed_reference(self):
        if not _HAS_NPU:
            self.skipTest("Ascend NPU device is unavailable")
        prompt_attention = getattr(
            ascend_backend.torch_npu, "npu_prompt_flash_attention", None
        )
        if prompt_attention is None:
            self.skipTest("torch_npu.npu_prompt_flash_attention is unavailable")
        raw_tnd_attention = ascend_backend.fused_infer_attention_score

        query, key, value = self._make_inputs()
        backend = self._make_backend()
        forward_batch = SimpleNamespace(extend_seq_lens_cpu=self.sequence_lengths)
        token_count = sum(self.sequence_lengths)

        for attention_type, causal in (
            (AttentionType.DECODER, True),
            (AttentionType.ENCODER_ONLY, False),
        ):
            layer = self._make_layer(attention_type)
            succeeded = []

            def call_prompt_attention(*args, **kwargs):
                result = prompt_attention(*args, **kwargs)
                succeeded.append(True)
                return result

            reference = self._reference(query, key, value, causal)
            with patch.object(
                ascend_backend,
                "fused_infer_attention_score",
                wraps=raw_tnd_attention,
            ) as raw_tnd_mock:
                raw_tnd_output = backend._forward_extend_no_kv_cache(
                    query, key, value, layer, forward_batch
                )
            self.assertEqual(raw_tnd_mock.call_count, 1)
            torch.testing.assert_close(
                raw_tnd_output[:token_count], reference, atol=1e-2, rtol=1e-2
            )
            self.assertEqual(raw_tnd_output.shape[0], query.shape[0])
            self.assertEqual(raw_tnd_output[-2:].abs().max().item(), 0.0)

            with (
                patch.object(
                    ascend_backend,
                    "fused_infer_attention_score",
                    side_effect=RuntimeError("mock raw TND operator failure"),
                ) as raw_tnd_mock,
                patch.object(
                    ascend_backend.torch_npu,
                    "npu_prompt_flash_attention",
                    side_effect=call_prompt_attention,
                ) as prompt_mock,
            ):
                prompt_output = backend._forward_extend_no_kv_cache(
                    query, key, value, layer, forward_batch
                )
            self.assertEqual(raw_tnd_mock.call_count, 1)
            self.assertEqual(prompt_mock.call_count, 1)
            self.assertTrue(succeeded, "the CANN prompt attention call must succeed")
            torch.testing.assert_close(
                prompt_output[:token_count], reference, atol=1e-2, rtol=1e-2
            )

            with (
                patch.object(
                    ascend_backend,
                    "fused_infer_attention_score",
                    side_effect=RuntimeError("mock raw TND operator failure"),
                ) as raw_tnd_mock,
                patch.object(
                    ascend_backend.torch_npu,
                    "npu_prompt_flash_attention",
                    side_effect=RuntimeError("mock prompt operator failure"),
                ) as prompt_mock,
            ):
                fallback_output = backend._forward_extend_no_kv_cache(
                    query, key, value, layer, forward_batch
                )
            self.assertEqual(raw_tnd_mock.call_count, 1)
            self.assertEqual(prompt_mock.call_count, 1)
            torch.testing.assert_close(
                fallback_output[:token_count], reference, atol=1e-2, rtol=1e-2
            )
            self.assertEqual(fallback_output[-2:].abs().max().item(), 0.0)

    def test_sdpa_fallback_matches_packed_reference_on_current_device(self):
        query, key, value = self._make_inputs()
        backend = self._make_backend()
        forward_batch = SimpleNamespace(extend_seq_lens_cpu=self.sequence_lengths)
        token_count = sum(self.sequence_lengths)

        for attention_type, causal in (
            (AttentionType.DECODER, True),
            (AttentionType.ENCODER_ONLY, False),
        ):
            layer = self._make_layer(attention_type)
            reference = self._reference(query, key, value, causal)
            with (
                patch.object(
                    ascend_backend,
                    "fused_infer_attention_score",
                    side_effect=RuntimeError("force SDPA fallback"),
                ),
                patch.object(
                    ascend_backend.torch_npu,
                    "npu_prompt_flash_attention",
                    side_effect=RuntimeError("force SDPA fallback"),
                    create=True,
                ),
            ):
                output = backend._forward_extend_no_kv_cache(
                    query, key, value, layer, forward_batch
                )
            torch.testing.assert_close(
                output[:token_count], reference, atol=1e-2, rtol=1e-2
            )
            self.assertEqual(output.shape[0], query.shape[0])
            self.assertEqual(output[-2:].abs().max().item(), 0.0)

    def test_noop_pool_allocator_and_forward_dispatch_do_not_write_kv(self):
        pool = NoOpMHATokenToKVPool(
            size=64,
            page_size=16,
            dtype=torch.bfloat16,
            head_num=self.num_kv_heads,
            head_dim=self.head_dim,
            layer_num=1,
            device=self.device,
            enable_memory_saver=False,
            start_layer=0,
            end_layer=1,
        )
        expected_ptr_dtype = (
            torch.int64 if memory_pool_module.current_platform.is_npu else torch.uint64
        )
        self.assertEqual(pool.k_data_ptrs.dtype, expected_ptr_dtype)
        self.assertEqual(pool.v_data_ptrs.dtype, expected_ptr_dtype)
        self.assertEqual(pool.data_ptrs.dtype, expected_ptr_dtype)
        self.assertEqual(pool.get_kv_size_bytes(), (0, 0))
        if _HAS_NPU:
            from sglang.srt.hardware_backend.npu.allocator_npu import (
                NPUPagedTokenToKVPoolAllocator,
            )

            allocator = NPUPagedTokenToKVPoolAllocator(
                64,
                page_size=16,
                dtype=torch.bfloat16,
                device=self.device,
                kvcache=pool,
                need_sort=False,
            )
            self.assertEqual(len(allocator.free_pages), 4)

        backend = self._make_backend()
        backend.token_to_kv_pool = pool
        backend.use_mla = False
        backend.is_hybrid_swa = False
        backend.attn_cp_size = 1
        layer = self._make_layer(AttentionType.ENCODER_ONLY)
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            attn_cp_metadata=None,
            extend_seq_lens_cpu=self.sequence_lengths,
        )
        query, key, value = self._make_inputs()
        output = backend.forward_extend(query, key, value, layer, forward_batch)
        self.assertEqual(
            output.shape, (query.shape[0], self.num_query_heads * self.head_dim)
        )
        self.assertEqual(output[-2:].abs().max().item(), 0.0)

        with self.assertRaisesRegex(RuntimeError, "set_kv_buffer was called"):
            pool.set_kv_buffer(None, None, None, None)

    def test_sdpa_fallback_supports_slopes_and_attention_sinks(self):
        query, key, value = self._make_inputs()
        backend = self._make_backend()
        layer = self._make_layer(AttentionType.DECODER)
        forward_batch = SimpleNamespace(extend_seq_lens_cpu=self.sequence_lengths)
        slopes = torch.randn(self.num_query_heads, device=self.device)
        sinks = torch.randn(self.num_query_heads, device=self.device)
        output = backend._forward_extend_no_kv_cache(
            query, key, value, layer, forward_batch, sinks=sinks, slopes=slopes
        )

        references = []
        offset = 0
        for sequence_length in self.sequence_lengths:
            query_part = (
                query[offset : offset + sequence_length].float().permute(1, 0, 2)
            )
            key_part = (
                key[offset : offset + sequence_length]
                .float()
                .repeat_interleave(2, dim=1)
                .permute(1, 0, 2)
            )
            value_part = (
                value[offset : offset + sequence_length]
                .float()
                .repeat_interleave(2, dim=1)
                .permute(1, 0, 2)
            )
            scores = query_part @ key_part.transpose(-1, -2)
            scores *= layer.scaling
            key_positions = torch.arange(
                sequence_length, dtype=torch.float32, device=self.device
            )
            scores += slopes.float().view(-1, 1, 1) * key_positions.view(1, 1, -1)
            causal_mask = torch.ones(
                (sequence_length, sequence_length),
                dtype=torch.bool,
                device=self.device,
            ).triu_(1)
            scores.masked_fill_(
                causal_mask.view(1, sequence_length, sequence_length), float("-inf")
            )
            scores = torch.cat(
                (scores, sinks.float().view(-1, 1, 1).expand(-1, sequence_length, 1)),
                dim=-1,
            )
            sink_value = value_part.new_zeros((self.num_query_heads, 1, self.head_dim))
            value_part = torch.cat((value_part, sink_value), dim=1)
            result = (torch.softmax(scores, dim=-1) @ value_part).permute(1, 0, 2)
            references.append(result.reshape(sequence_length, -1))
            offset += sequence_length

        reference = torch.cat(references, dim=0)
        torch.testing.assert_close(
            output[: reference.shape[0]],
            reference.to(output.dtype),
            atol=1e-2,
            rtol=1e-2,
        )
        self.assertEqual(output[-2:].abs().max().item(), 0.0)


class TestAscendNoKvCachePoolValidation(CustomTestCase):
    def _validate(self, *, minimax_sparse=False, fp4=False, **overrides):
        from sglang.srt.mem_cache import kv_cache_configurator as configurator_module
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

        values = {
            "is_draft_worker": False,
            "mambaish_config": None,
            "use_mla_backend": False,
            "is_hybrid_swa": False,
            "model_config": SimpleNamespace(hf_config=SimpleNamespace()),
            "kv_cache_dtype": torch.bfloat16,
            "kv_cache_dtype_str": "bfloat16",
        }
        values.update(overrides)
        is_dsa_model = values.pop("is_dsa_model", False)
        config = object.__new__(KVCacheConfigurator)
        for name, value in values.items():
            setattr(config, name, value)

        runtime = SimpleNamespace(kernel=SimpleNamespace(attention_backend="ascend"))
        with (
            patch.object(
                configurator_module,
                "get_schedule",
                return_value=SimpleNamespace(prefill_only_disable_kv_cache=True),
            ),
            patch.object(configurator_module, "get_exec", return_value=runtime),
            patch.object(
                configurator_module,
                "is_minimax_sparse",
                return_value=minimax_sparse,
            ),
            patch.object(
                configurator_module,
                "is_float4_e2m1fn_x2",
                return_value=fp4,
            ),
        ):
            config._validate_prefill_only_disable_kv_cache_pool_family(
                is_dsa_model,
                False,
                SimpleNamespace(is_out_of_tree=lambda: True),
            )

    def test_plain_mha_is_allowed_for_ascend(self):
        self._validate()

    def test_rejects_unsupported_ascend_pool_families(self):
        cases = (
            ({"use_mla_backend": True}, "MLA KV pool"),
            ({"use_mla_backend": True, "is_dsa_model": True}, "DSA/MLA KV pool"),
            (
                {"use_mla_backend": True, "is_hybrid_swa": True},
                "hybrid DSA/MLA-SWA",
            ),
            ({"is_hybrid_swa": True}, "SWA KV pool"),
            ({"mambaish_config": {"kind": "mamba"}}, "hybrid linear/Mamba"),
            ({"minimax_sparse": True}, "MiniMax sparse KV pool"),
            ({"fp4": True}, "FP4 MHA KV pool"),
            ({"kv_cache_dtype_str": "fp8_e4m3"}, "FP8 MHA KV pool on Ascend"),
        )
        for overrides, message in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(RuntimeError, message):
                    self._validate(**overrides)


if __name__ == "__main__":
    unittest.main()
