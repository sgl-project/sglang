"""Undersized draft-extend pad/unpad destinations must allocate a full-size
result, and a contiguous CUDA-graph buffer that already fits must be reused.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention import pad as pad_mod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_H, _D = 4, 8


class _FakeKernel:
    def __init__(self, impl):
        self._impl = impl

    def __getitem__(self, grid):
        return self._impl


def _pad_copy(
    q_ptr,
    padded_q_ptr,
    seq_lens_q_ptr,
    cumsum_ptr,
    batch_size,
    max_seq_len,
    **_kwargs,
):
    for batch_id in range(batch_size):
        seq_len = int(seq_lens_q_ptr[batch_id].item())
        start = int(cumsum_ptr[batch_id].item())
        for seq_pos in range(min(seq_len, max_seq_len)):
            padded_q_ptr[batch_id, seq_pos].copy_(q_ptr[start + seq_pos])


def _unpad_copy(
    raw_out_ptr,
    output_ptr,
    num_accept_tokens_ptr,
    cumsum_ptr,
    batch_size,
    token_per_batch,
    **_kwargs,
):
    for batch_id in range(batch_size):
        accept_len = int(num_accept_tokens_ptr[batch_id].item())
        out_start = int(cumsum_ptr[batch_id].item())
        for seq_pos in range(min(accept_len, token_per_batch)):
            output_ptr[out_start + seq_pos].copy_(raw_out_ptr[batch_id, seq_pos])


def _cu_seqlens(seq_lens):
    seq = torch.tensor(seq_lens, dtype=torch.int32)
    cu = torch.zeros(len(seq_lens) + 1, dtype=torch.int32)
    cu[1:] = torch.cumsum(seq, dim=0)
    return seq, cu


class TestDraftExtendPadUnpadGuards(CustomTestCase):
    def setUp(self):
        self._pad_patch = patch.object(
            pad_mod, "pad_draft_extend_query_kernel", _FakeKernel(_pad_copy)
        )
        self._unpad_patch = patch.object(
            pad_mod, "unpad_draft_extend_output_kernel", _FakeKernel(_unpad_copy)
        )
        self._pad_patch.start()
        self._unpad_patch.start()

    def tearDown(self):
        self._pad_patch.stop()
        self._unpad_patch.stop()

    def test_unpad_undersized_buffer_returns_all_tokens(self):
        seq_lens, cu = _cu_seqlens([3, 4, 3])
        raw_out = torch.arange(3 * 4 * _H * _D, dtype=torch.float32).reshape(
            3, 4, _H, _D
        )
        buf = torch.zeros((8, _H, _D))
        out = pad_mod.unpad_draft_extend_output(
            raw_out, cu, seq_lens, sum_seq_lens_q=10, unpad_output_buffer=buf
        )
        self.assertEqual(tuple(out.shape), (10, _H, _D))
        self.assertNotEqual(out.data_ptr(), buf.data_ptr())
        expected = torch.cat([raw_out[0, :3], raw_out[1, :4], raw_out[2, :3]], dim=0)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_unpad_fitting_buffer_is_reused(self):
        seq_lens, cu = _cu_seqlens([3, 4, 3])
        raw_out = torch.randn(3, 4, _H, _D)
        buf = torch.empty((16, _H, _D))
        out = pad_mod.unpad_draft_extend_output(
            raw_out, cu, seq_lens, sum_seq_lens_q=10, unpad_output_buffer=buf
        )
        self.assertEqual(out.data_ptr(), buf.data_ptr())
        expected = torch.cat([raw_out[0, :3], raw_out[1, :4], raw_out[2, :3]], dim=0)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_pad_noncontiguous_slice_fills_every_request(self):
        buf = torch.full((4, 4, _H, _D), -99.0)
        seq_lens, cu = _cu_seqlens([1, 2])
        q = torch.arange(1, 3 * _H * _D + 1, dtype=torch.float32).reshape(3, _H, _D)
        padded_q = buf[:2, :2, :, :]
        self.assertFalse(padded_q.is_contiguous())
        padded_q.zero_()
        out = pad_mod.pad_draft_extend_query(q, padded_q, seq_lens, cu)
        self.assertEqual(out.data_ptr(), padded_q.data_ptr())
        torch.testing.assert_close(out[0, 0], q[0], rtol=0, atol=0)
        torch.testing.assert_close(out[1, 0], q[1], rtol=0, atol=0)
        torch.testing.assert_close(out[1, 1], q[2], rtol=0, atol=0)
        torch.testing.assert_close(buf[0, 2:], torch.full_like(buf[0, 2:], -99.0))

    def test_pad_undersized_buffer_returns_full_batch(self):
        undersized = torch.zeros((4, 2, _H, _D))
        seq_lens, cu = _cu_seqlens([1, 2, 1, 2, 1])
        q = torch.randn(7, _H, _D)
        clamped = undersized[:5, :2, :, :]
        self.assertEqual(clamped.shape[0], 4)
        out = pad_mod.pad_draft_extend_query(q, clamped, seq_lens, cu)
        self.assertEqual(tuple(out.shape), (5, 2, _H, _D))
        self.assertNotEqual(out.data_ptr(), undersized.data_ptr())
        torch.testing.assert_close(out[0, 0], q[0], rtol=0, atol=0)
        torch.testing.assert_close(out[4, 0], q[6], rtol=0, atol=0)
        torch.testing.assert_close(out[1, 1], q[2], rtol=0, atol=0)

    def test_pad_fitting_contiguous_buffer_is_reused(self):
        seq_lens, cu = _cu_seqlens([2, 1, 3])
        q = torch.randn(6, _H, _D)
        padded_q = torch.zeros((3, 3, _H, _D))
        out = pad_mod.pad_draft_extend_query(q, padded_q, seq_lens, cu)
        self.assertIs(out, padded_q)
        torch.testing.assert_close(out[0, :2], q[:2], rtol=0, atol=0)
        torch.testing.assert_close(out[2, :3], q[3:], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
