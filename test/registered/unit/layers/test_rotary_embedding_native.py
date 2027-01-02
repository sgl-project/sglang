import pytest
import torch

from sglang.srt.layers.rotary_embedding import base
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("rotary_dim", [64, 32])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_rope_packed_qkv(monkeypatch, is_neox, rotary_dim, dtype):
    monkeypatch.setattr(base, "_is_cpu", True)
    monkeypatch.setattr(base, "publish_role", lambda: None)
    rope = base.RotaryEmbedding(64, rotary_dim, 32, 10000, is_neox, torch.float32)
    positions = torch.tensor([7, 0, 15])
    qkv = torch.randn(3, 8, 64, dtype=dtype)
    original = qkv.clone()
    q, k, _ = qkv.split([4, 2, 2], dim=1)
    inputs = (q.flatten(1), k)
    q_out = (
        torch.empty_like(inputs[0], dtype=torch.float16)
        if dtype == torch.bfloat16
        else None
    )
    outputs = rope.forward_native(positions, *inputs, q_out=q_out)
    if q_out is not None:
        torch.testing.assert_close(q_out, outputs[0].to(q_out.dtype), rtol=0, atol=0)

    cos, sin = rope.cos_sin_cache[positions].chunk(2, dim=-1)
    for x, out in zip(inputs, outputs):
        expected = x.clone().view(3, -1, 64)
        prefix = expected[..., :rotary_dim]
        prefix.copy_(apply_rotary_emb(prefix, cos, sin, is_neox))
        torch.testing.assert_close(out, expected.view_as(x), rtol=0, atol=0)
        assert out.is_contiguous()
    torch.testing.assert_close(qkv, original, rtol=0, atol=0)
