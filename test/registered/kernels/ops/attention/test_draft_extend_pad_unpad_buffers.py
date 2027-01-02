"""Draft-extend pad/unpad must keep every logical row correct when CUDA-graph
buffers are undersized or the padded query destination is a non-contiguous slice.
"""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.pad import (
    pad_draft_extend_query,
    unpad_draft_extend_output,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required"
)

_H, _D = 8, 80  # head_dim > BLOCK_SIZE so both dim tiles run


def _cu_seqlens(seq_lens, device):
    seq = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    cu = torch.zeros(len(seq_lens) + 1, dtype=torch.int32, device=device)
    cu[1:] = torch.cumsum(seq, dim=0)
    return seq, cu


def _pad_reference(q, seq_lens, cu_seqlens, max_seq_len):
    batch = seq_lens.shape[0]
    out = q.new_zeros((batch, max_seq_len, q.shape[1], q.shape[2]))
    for b in range(batch):
        length = int(seq_lens[b].item())
        start = int(cu_seqlens[b].item())
        out[b, :length] = q[start : start + length]
    return out


def _unpad_reference(raw_out, seq_lens, cu_seqlens):
    rows = []
    for b in range(seq_lens.shape[0]):
        length = int(seq_lens[b].item())
        rows.append(raw_out[b, :length])
    return torch.cat(rows, dim=0)


def test_unpad_undersized_buffer_returns_full_token_count():
    device = "cuda"
    dtype = torch.bfloat16
    seq_lens, cu = _cu_seqlens([3, 4, 3], device)
    raw_out = (
        torch.arange(3 * 4 * _H * _D, device=device, dtype=torch.float32)
        .reshape(3, 4, _H, _D)
        .to(dtype)
    )
    buf = torch.zeros((8, _H, _D), dtype=dtype, device=device)
    out = unpad_draft_extend_output(
        raw_out, cu, seq_lens, sum_seq_lens_q=10, unpad_output_buffer=buf
    )
    torch.cuda.synchronize()
    ref = _unpad_reference(raw_out, seq_lens, cu)
    assert out.shape[0] == 10
    assert out.data_ptr() != buf.data_ptr()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_unpad_contiguous_buffer_reused_in_place():
    device = "cuda"
    dtype = torch.bfloat16
    seq_lens, cu = _cu_seqlens([3, 4, 3], device)
    raw_out = torch.randn(3, 4, _H, _D, device=device, dtype=dtype)
    buf = torch.empty((16, _H, _D), dtype=dtype, device=device)
    out = unpad_draft_extend_output(
        raw_out, cu, seq_lens, sum_seq_lens_q=10, unpad_output_buffer=buf
    )
    torch.cuda.synchronize()
    assert out.shape[0] == 10
    assert out.data_ptr() == buf.data_ptr()
    torch.testing.assert_close(
        out, _unpad_reference(raw_out, seq_lens, cu), rtol=0, atol=0
    )


def test_pad_noncontiguous_slice_writes_every_row():
    device = "cuda"
    dtype = torch.bfloat16
    max_bs, tokens_per_req = 4, 4
    buf = torch.full(
        (max_bs, tokens_per_req, _H, _D), -99.0, dtype=dtype, device=device
    )
    bs, max_seq = 2, 2
    seq_lens, cu = _cu_seqlens([1, 2], device)
    q = (
        torch.arange(1, 3 * _H * _D + 1, dtype=torch.float32, device=device)
        .reshape(3, _H, _D)
        .to(dtype)
    )
    padded_q = buf[:bs, :max_seq, :, :]
    assert not padded_q.is_contiguous()
    padded_q.zero_()
    out = pad_draft_extend_query(q, padded_q, seq_lens, cu)
    torch.cuda.synchronize()
    ref = _pad_reference(q, seq_lens, cu, max_seq)
    assert out.data_ptr() == padded_q.data_ptr()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    # The dense-layout bug wrote request 1 into request 0's unused tail.
    torch.testing.assert_close(
        buf[0, 2:], torch.full_like(buf[0, 2:], -99.0), rtol=0, atol=0
    )


def test_pad_undersized_buffer_returns_full_batch():
    device = "cuda"
    dtype = torch.bfloat16
    max_bs, max_seq = 4, 2
    undersized = torch.zeros((max_bs, max_seq, _H, _D), dtype=dtype, device=device)
    bs = 5
    seq_lens, cu = _cu_seqlens([1, 2, 1, 2, 1], device)
    q = torch.randn(7, _H, _D, device=device, dtype=dtype)
    clamped = undersized[:bs, :max_seq, :, :]
    assert clamped.shape[0] == max_bs
    out = pad_draft_extend_query(q, clamped, seq_lens, cu)
    torch.cuda.synchronize()
    ref = _pad_reference(q, seq_lens, cu, max_seq)
    assert out.shape == (bs, max_seq, _H, _D)
    assert out.data_ptr() != undersized.data_ptr()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_pad_contiguous_buffer_reused_in_place():
    device = "cuda"
    dtype = torch.bfloat16
    seq_lens, cu = _cu_seqlens([2, 1, 3], device)
    max_seq = 3
    q = torch.randn(6, _H, _D, device=device, dtype=dtype)
    padded_q = torch.zeros((3, max_seq, _H, _D), dtype=dtype, device=device)
    out = pad_draft_extend_query(q, padded_q, seq_lens, cu)
    torch.cuda.synchronize()
    assert out.data_ptr() == padded_q.data_ptr()
    torch.testing.assert_close(
        out, _pad_reference(q, seq_lens, cu, max_seq), rtol=0, atol=0
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
