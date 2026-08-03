import sys

import pytest
import torch

from sglang.srt.layers.attention import vision
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def test_vision_flash3_forwards_causal_window(monkeypatch):
    """Causal sliding-window settings must reach the FA3 kernel."""

    recorded = {}

    def fake_flash_attn(q, k, v, **kwargs):
        recorded.update(kwargs)
        return q

    monkeypatch.setattr(vision, "_is_cuda", True)
    monkeypatch.setattr(vision, "flash_attn_func", fake_flash_attn, raising=False)

    attention = vision.VisionFlash3Attention(use_data_parallel=True)
    q = torch.zeros(3, 1, 8)
    cu_seqlens = torch.tensor([0, 1, 3], dtype=torch.int32)
    output = attention(
        q,
        q,
        q,
        cu_seqlens=cu_seqlens,
        bsz=1,
        seq_len=3,
        max_seqlen=17,
        causal=True,
        window_size=(128, 0),
    )

    assert output is q
    assert recorded["causal"] is True
    assert recorded["window_size"] == (128, 0)


def test_vision_triton_forwards_causal(monkeypatch):
    """Triton vision attention must honor the causal flag."""

    recorded = {}

    def fake_context_attention(q, k, v, output, *args, **kwargs):
        recorded["is_causal"] = kwargs["is_causal"]
        output.copy_(q)

    monkeypatch.setattr(vision, "context_attention_fwd", fake_context_attention)

    attention = vision.VisionTritonAttention(use_data_parallel=True)
    q = torch.zeros(3, 1, 8)
    cu_seqlens = torch.tensor([0, 1, 3], dtype=torch.int32)
    sequence_lengths = torch.tensor([1, 2], dtype=torch.int32)
    output = attention(
        q,
        q,
        q,
        cu_seqlens=cu_seqlens,
        bsz=1,
        seq_len=3,
        max_seqlen=17,
        sequence_lengths=sequence_lengths,
        causal=True,
    )

    assert torch.equal(output, q)
    assert recorded["is_causal"] is True


def test_vision_flash4_forwards_causal_window_and_sinks(monkeypatch):
    """FA4 must receive causal, window, and sink arguments."""

    recorded = {}

    def fake_flash_attn(q, k, v, **kwargs):
        recorded.update(kwargs)
        return q

    monkeypatch.setattr(vision, "_is_cuda", True)
    monkeypatch.setattr(vision, "flash_attn_func", fake_flash_attn, raising=False)

    attention = vision.VisionFlash4Attention(use_data_parallel=True)
    q = torch.zeros(3, 1, 8)
    cu_seqlens = torch.tensor([0, 1, 3], dtype=torch.int32)
    sinks = torch.ones(1)
    output = attention(
        q,
        q,
        q,
        cu_seqlens=cu_seqlens,
        bsz=1,
        seq_len=3,
        max_seqlen=17,
        causal=True,
        window_size=(128, 0),
        s_aux=sinks,
    )

    assert output is q
    assert recorded["causal"] is True
    assert recorded["window_size"] == (128, 0)
    assert recorded["sinks"] is sinks


def test_vision_sdpa_honors_causal_sliding_window():
    attention = vision.VisionSdpaAttention(
        head_dim=2,
        num_heads=1,
        num_kv_heads=1,
        flatten_batch=True,
    )
    q = torch.zeros(4, 1, 2)
    k = torch.zeros_like(q)
    values = torch.tensor([1.0, 2.0, 4.0, 8.0])
    v = values[:, None, None].expand(-1, 1, 2)

    output = attention(
        q,
        k,
        v,
        cu_seqlens=torch.tensor([0, 4], dtype=torch.int32),
        bsz=1,
        causal=True,
        window_size=(1, 0),
    )

    expected = torch.tensor([1.0, 1.5, 3.0, 6.0])
    torch.testing.assert_close(output[:, 0, 0], expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
