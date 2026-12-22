"""Bounds and contiguity guards for the draft-extend pad/unpad kernels.

`pad_draft_extend_query` and `unpad_draft_extend_output` write packed outputs
with contiguous offsets. An undersized destination buffer made the kernels
write past the allocation, and a non-contiguous padded_q view wrote requests
into the wrong rows. The wrappers now reject those inputs, and the persistent
buffers are reused only when they can hold the call.
"""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.pad import (
    pad_draft_extend_query,
    unpad_draft_extend_output,
)
from sglang.srt.layers.attention.trtllm_mla_backend import (
    _draft_extend_padded_q_view,
    _unpad_output_buffer_fits,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")

H, D = 16, 32


def _layer():
    return SimpleNamespace(tp_q_head_num=H, head_dim=D)


def test_pad_rejects_undersized_padded_q():
    padded_q = torch.zeros((4, 2, H, D), dtype=torch.bfloat16, device="cuda")
    q = torch.ones((7, H, D), dtype=torch.bfloat16, device="cuda")
    seq_lens = torch.tensor([1, 2, 1, 2, 1], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 1, 3, 4, 6, 7], dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError):
        pad_draft_extend_query(q, padded_q, seq_lens, cu)


def test_pad_rejects_non_contiguous_padded_q():
    pooled = torch.zeros((2, 4, H, D), dtype=torch.bfloat16, device="cuda")
    padded_q = pooled[:2, :2]
    assert not padded_q.is_contiguous()
    q = torch.ones((3, H, D), dtype=torch.bfloat16, device="cuda")
    seq_lens = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 1, 3], dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError):
        pad_draft_extend_query(q, padded_q, seq_lens, cu)


def test_pad_rejects_mismatched_head_dims():
    padded_q = torch.zeros((2, 2, H, D), dtype=torch.bfloat16, device="cuda")
    q = torch.ones((3, H, D + 1), dtype=torch.bfloat16, device="cuda")
    seq_lens = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 1, 3], dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError):
        pad_draft_extend_query(q, padded_q, seq_lens, cu)


def test_pad_matches_reference():
    bs, max_seq = 3, 3
    seq_lens = torch.tensor([2, 1, 3], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 2, 3, 6], dtype=torch.int32, device="cuda")
    q = torch.randn((6, H, D), dtype=torch.bfloat16, device="cuda")
    padded_q = torch.zeros((bs, max_seq, H, D), dtype=torch.bfloat16, device="cuda")
    out = pad_draft_extend_query(q, padded_q, seq_lens, cu)
    for b in range(bs):
        start, length = int(cu[b]), int(seq_lens[b])
        assert torch.equal(out[b, :length], q[start : start + length])
        assert torch.count_nonzero(out[b, length:]) == 0


def test_unpad_rejects_undersized_buffer():
    raw_out = torch.ones((3, 4, H, D), dtype=torch.bfloat16, device="cuda")
    buf = torch.zeros((8, H, D), dtype=torch.bfloat16, device="cuda")
    seq_lens = torch.tensor([3, 4, 3], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 3, 7, 10], dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError):
        unpad_draft_extend_output(raw_out, cu, seq_lens, 10, unpad_output_buffer=buf)


def test_unpad_rejects_mismatched_tail_dims():
    raw_out = torch.ones((3, 4, H, D), dtype=torch.bfloat16, device="cuda")
    buf = torch.zeros((16, H, D + 1), dtype=torch.bfloat16, device="cuda")
    seq_lens = torch.tensor([3, 4, 3], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 3, 7, 10], dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError):
        unpad_draft_extend_output(raw_out, cu, seq_lens, 10, unpad_output_buffer=buf)


def test_unpad_matches_reference():
    raw_out = torch.randn((3, 4, H, D), dtype=torch.bfloat16, device="cuda")
    buf = torch.zeros((10, H, D), dtype=torch.bfloat16, device="cuda")
    seq_lens = torch.tensor([3, 4, 3], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 3, 7, 10], dtype=torch.int32, device="cuda")
    out = unpad_draft_extend_output(raw_out, cu, seq_lens, 10, unpad_output_buffer=buf)
    assert out.shape == (10, H, D)
    for b in range(3):
        start, length = int(cu[b]), int(seq_lens[b])
        assert torch.equal(out[start : start + length], raw_out[b, :length])


def test_unpad_output_buffer_fits_checks_capacity_and_tail():
    raw_out = torch.zeros((3, 4, H, D), dtype=torch.bfloat16, device="cuda")
    fits = torch.zeros((10, H, D), dtype=torch.bfloat16, device="cuda")
    short = torch.zeros((9, H, D), dtype=torch.bfloat16, device="cuda")
    wrong_tail = torch.zeros((10, H, D + 1), dtype=torch.bfloat16, device="cuda")
    assert _unpad_output_buffer_fits(fits, 10, raw_out)
    assert not _unpad_output_buffer_fits(short, 10, raw_out)
    assert not _unpad_output_buffer_fits(wrong_tail, 10, raw_out)


def test_padded_q_view_is_contiguous_prefix():
    buf = torch.full((4, 4, H, D), -99.0, dtype=torch.bfloat16, device="cuda")
    q = torch.randn((3, H, D), dtype=torch.bfloat16, device="cuda")
    view = _draft_extend_padded_q_view(buf, 2, 2, _layer(), q)
    assert view is not None
    assert view.shape == (2, 2, H, D) and view.is_contiguous()
    assert torch.count_nonzero(view) == 0

    seq_lens = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 1, 3], dtype=torch.int32, device="cuda")
    out = pad_draft_extend_query(q, view, seq_lens, cu)
    assert torch.equal(out[0, 0], q[0])
    assert torch.equal(out[1, 0], q[1])
    assert torch.equal(out[1, 1], q[2])


def test_padded_q_view_is_none_when_capacity_or_layout_misses():
    q = torch.zeros((10, H, D), dtype=torch.bfloat16, device="cuda")
    short = torch.zeros((4, 2, H, D), dtype=torch.bfloat16, device="cuda")
    assert _draft_extend_padded_q_view(short, 5, 2, _layer(), q) is None

    big = torch.zeros((4, 4, H, D), dtype=torch.bfloat16, device="cuda")
    assert _draft_extend_padded_q_view(big[:, :, :, : D - 1], 2, 2, _layer(), q) is None
    assert _draft_extend_padded_q_view(None, 2, 2, _layer(), q) is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
