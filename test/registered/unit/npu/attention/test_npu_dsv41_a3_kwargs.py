"""CPU unit tests for DeepSeek-V4.1 A3 kwargs and draft kernel metadata helpers."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=4, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (  # noqa: E402
    DeepseekV4AscendAttnBackend,
    LowRatioCompressAscendBackendMixin,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402


class _LowRatioStub(LowRatioCompressAscendBackendMixin):
    pass


class TestDSV41A3KwargsHelpers(CustomTestCase):
    def test_a3_kv_lengths_verify_vs_decode(self):
        backend = _LowRatioStub()
        fm = SimpleNamespace(
            actual_seq_lengths_kv=torch.tensor([12, 16], dtype=torch.int64)
        )
        backend.forward_metadata = fm
        batch_verify = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            seq_lens=torch.tensor([9, 10], dtype=torch.int64),
        )
        out_verify = backend._dsv41_a3_kv_lengths(batch_verify)
        self.assertEqual(out_verify.dtype, torch.int32)
        torch.testing.assert_close(
            out_verify, torch.tensor([12, 16], dtype=torch.int32)
        )

        # Explicit metadata override takes precedence over self.forward_metadata
        alt_fm = SimpleNamespace(
            actual_seq_lengths_kv=torch.tensor([20, 24], dtype=torch.int64)
        )
        torch.testing.assert_close(
            backend._dsv41_a3_kv_lengths(batch_verify, metadata=alt_fm),
            torch.tensor([20, 24], dtype=torch.int32),
        )

        # Non-verify and None forward_mode read forward_batch.seq_lens
        for mode in (ForwardMode.DECODE, None):
            batch_other = SimpleNamespace(
                forward_mode=mode,
                seq_lens=torch.tensor([9, 10], dtype=torch.int64),
            )
            out_other = backend._dsv41_a3_kv_lengths(batch_other)
            self.assertEqual(out_other.dtype, torch.int32)
            torch.testing.assert_close(
                out_other, torch.tensor([9, 10], dtype=torch.int32)
            )

    def test_a3_index_and_attention_kwargs(self):
        backend = _LowRatioStub()
        backend._dsv4_sliding_window_size = 512
        q_pa = torch.tensor([1, 2], dtype=torch.int32)
        c4_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int64)
        c1_table = torch.tensor([[4, 5], [6, 7]], dtype=torch.int64)
        backend.forward_metadata = SimpleNamespace(
            actual_seq_lengths_q_pa=q_pa,
            actual_seq_lengths_kv=torch.tensor([10, 8], dtype=torch.int32),
            c4_index_page_table=c4_table,
            c1_index_page_table=c1_table,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            seq_lens=torch.tensor([10, 8], dtype=torch.int64),
        )

        idx_c4 = backend._dsv41_a3_index_kwargs(batch, ratio=4)
        self.assertIs(idx_c4["cu_seqlens_q"], q_pa)
        torch.testing.assert_close(
            idx_c4["seqused_k"], torch.tensor([2, 2], dtype=torch.int32)
        )
        torch.testing.assert_close(
            idx_c4["cmp_residual_k"], torch.tensor([2, 0], dtype=torch.int32)
        )
        self.assertEqual(idx_c4["block_table"].dtype, torch.int32)
        self.assertEqual(idx_c4["mask_mode"], 3)
        self.assertEqual(idx_c4["cmp_ratio"], 4)

        idx_c1 = backend._dsv41_a3_index_kwargs(batch, ratio=1)
        self.assertIsNone(idx_c1["cmp_residual_k"])
        torch.testing.assert_close(
            idx_c1["seqused_k"], torch.tensor([10, 8], dtype=torch.int32)
        )
        torch.testing.assert_close(idx_c1["block_table"], c1_table.to(torch.int32))

        attn_c4 = backend._dsv41_a3_attention_kwargs(batch, ratio=4)
        torch.testing.assert_close(
            attn_c4["seqused_ori_kv"], torch.tensor([10, 8], dtype=torch.int32)
        )
        torch.testing.assert_close(
            attn_c4["seqused_cmp_kv"], torch.tensor([2, 2], dtype=torch.int32)
        )
        torch.testing.assert_close(
            attn_c4["cmp_residual_kv"], torch.tensor([2, 0], dtype=torch.int32)
        )
        self.assertEqual(attn_c4["cmp_ratio"], 4)
        self.assertEqual(attn_c4["ori_mask_mode"], 4)
        self.assertEqual(attn_c4["cmp_mask_mode"], 3)
        self.assertEqual(attn_c4["ori_win_left"], 511)
        self.assertEqual(attn_c4["ori_win_right"], 0)

        attn_none = backend._dsv41_a3_attention_kwargs(batch, ratio=0)
        self.assertIsNone(attn_none["seqused_cmp_kv"])
        self.assertIsNone(attn_none["cmp_residual_kv"])
        self.assertEqual(attn_none["cmp_ratio"], 1)
        self.assertEqual(attn_none["cmp_mask_mode"], 0)

    def test_a3_draft_attention_kwargs_and_kernel_metadata(self):
        backend = object.__new__(DeepseekV4AscendAttnBackend)
        backend._dsv4_sliding_window_size = 512
        backend._dsv4_q_head_num = 64
        backend._dsv4_head_dim = 192

        fm_dense = SimpleNamespace(
            actual_seq_lengths_q_pa=torch.tensor([1, 2], dtype=torch.int32),
            actual_seq_lengths_kv=torch.tensor([10, 20], dtype=torch.int32),
            ori_sparse_indices=None,
        )
        backend.forward_metadata = fm_dense
        dense_kw = backend._dsv41_a3_draft_attention_kwargs()
        self.assertEqual(dense_kw["ori_mask_mode"], 4)
        self.assertEqual(dense_kw["ori_win_left"], 511)
        self.assertNotIn("ori_topk_length", dense_kw)

        topk_len = torch.tensor([8, 12], dtype=torch.int32)
        fm_sparse = SimpleNamespace(
            actual_seq_lengths_q_pa=torch.tensor([1, 2], dtype=torch.int32),
            actual_seq_lengths_kv=torch.tensor([10, 20], dtype=torch.int32),
            ori_sparse_indices=torch.zeros((2, 16), dtype=torch.int32),
            ori_topk_length=topk_len,
            ori_win_left=127,
        )
        sparse_kw = backend._dsv41_a3_draft_attention_kwargs(metadata=fm_sparse)
        self.assertEqual(sparse_kw["ori_mask_mode"], 0)
        self.assertEqual(sparse_kw["ori_win_left"], 127)
        self.assertIs(sparse_kw["ori_topk_length"], topk_len)

        meta_fn = MagicMock(side_effect=["dense-meta", "sparse-meta"])
        with patch(
            "sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend._dsv41_a3_ops",
            return_value=SimpleNamespace(metadata=meta_fn),
        ):
            res_dense = backend._dsv41_a3_draft_kernel_metadata(bs=2)
            res_sparse = backend._dsv41_a3_draft_kernel_metadata(
                bs=2, metadata=fm_sparse
            )

        self.assertEqual(res_dense, "dense-meta")
        self.assertEqual(res_sparse, "sparse-meta")
        self.assertEqual(meta_fn.call_args_list[0].args, (64, 1, 192))
        self.assertEqual(meta_fn.call_args_list[0].kwargs["ori_topk"], 0)
        self.assertFalse(meta_fn.call_args_list[0].kwargs["has_cmp_kv"])
        self.assertEqual(meta_fn.call_args_list[1].kwargs["ori_topk"], 16)
        self.assertIs(meta_fn.call_args_list[1].kwargs["ori_topk_length"], topk_len)


if __name__ == "__main__":
    unittest.main()
