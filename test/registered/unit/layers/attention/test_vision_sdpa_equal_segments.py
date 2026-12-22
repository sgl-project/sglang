"""Equal-length vision segments batched into one SDPA call stay bit-identical to one
call per segment wherever the batching is taken."""

import math
import sys

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from sglang.srt.layers.attention import vision
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
    reason="needs a GPU with PyTorch's flash SDPA",
)

NUM_HEADS = 16
HEAD_DIM = 72  # Qwen3-VL; flash runs it with 128-key blocks
NUM_SEGMENTS = 3


def _segment_lengths():
    """Lengths inside one key block, and multiples of 64 around the point where
    one segment fills the SMs and flash stops splitting keys."""
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    m_blocks = math.ceil(1.6 * num_sms / NUM_HEADS)
    return [100, 128, 129] + [64 * (m_blocks + d) for d in range(-2, 3)]


def _cu_seqlens(length):
    return length * torch.arange(NUM_SEGMENTS + 1, device="cuda", dtype=torch.int32)


def test_batched_segments_match_per_segment_calls():
    backend = vision.VisionSdpaAttention(
        head_dim=HEAD_DIM,
        num_heads=NUM_HEADS,
        num_kv_heads=NUM_HEADS,
        flatten_batch=True,
    )
    generator = torch.Generator(device="cuda").manual_seed(0)
    admitted = []
    for length in _segment_lengths():
        seq_lens = [length] * NUM_SEGMENTS
        q, k, v = (
            torch.randn(
                NUM_SEGMENTS * length,
                NUM_HEADS,
                HEAD_DIM,
                device="cuda",
                dtype=torch.bfloat16,
                generator=generator,
            )
            for _ in range(3)
        )
        # cuDNN SDPA is preferred on some GPUs; the batching only applies to flash.
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            batched = backend._sdpa_equal_segments(
                q=q, k=k, v=v, seq_lens=seq_lens, cu_seqlens=_cu_seqlens(length)
            )
            per_segment = backend._sdpa_per_sequence(q=q, k=k, v=v, seq_lens=seq_lens)
        unsplit = vision._flash_keeps_segment_unsplit(
            num_heads=NUM_HEADS, head_dim=HEAD_DIM, length=length, device_index=0
        )
        assert (batched is not None) == unsplit, length
        if batched is not None:
            admitted.append(length)
            assert torch.equal(batched, per_segment), length
    assert 100 in admitted and admitted[-1] == _segment_lengths()[-1]


def test_unequal_segments_are_not_batched():
    backend = vision.VisionSdpaAttention(
        head_dim=HEAD_DIM,
        num_heads=NUM_HEADS,
        num_kv_heads=NUM_HEADS,
        flatten_batch=True,
    )
    q = torch.randn(256, NUM_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        output = backend._sdpa_equal_segments(
            q=q, k=q, v=q, seq_lens=[128, 64, 64], cu_seqlens=None
        )
    assert output is None


def test_choice_is_reused_only_within_a_forward_and_layout(monkeypatch):
    """A layout that SDPA keeps off flash must not stop batching for another layout,
    and the blocks of one forward ask SDPA once."""
    backend = vision.VisionSdpaAttention(
        head_dim=HEAD_DIM,
        num_heads=NUM_HEADS,
        num_kv_heads=NUM_HEADS,
        flatten_batch=True,
    )
    choose = torch._fused_sdp_choice
    asked = []

    def choose_cudnn_for_64(q, *args, **kwargs):
        asked.append(q.shape[2])
        if q.shape[2] == 64:
            return int(SDPBackend.CUDNN_ATTENTION)
        return choose(q, *args, **kwargs)

    monkeypatch.setattr(torch, "_fused_sdp_choice", choose_cudnn_for_64)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for length, batches in ((64, False), (100, True), (64, False)):
            q = torch.randn(
                NUM_SEGMENTS * length,
                NUM_HEADS,
                HEAD_DIM,
                device="cuda",
                dtype=torch.bfloat16,
            )
            cu_seqlens = _cu_seqlens(length)
            asked.clear()
            for _ in range(3):  # three blocks of one forward
                output = backend._sdpa_equal_segments(
                    q=q,
                    k=q,
                    v=q,
                    seq_lens=[length] * NUM_SEGMENTS,
                    cu_seqlens=cu_seqlens,
                )
                assert (output is not None) == batches, length
            assert asked == ([length] if not batches else [length, length]), asked


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
