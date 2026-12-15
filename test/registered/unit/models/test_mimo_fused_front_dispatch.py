from types import SimpleNamespace

import pytest
import torch

from sglang.srt.models import mimo_v2
from sglang.srt.models.mimo_v2 import MiMoV2Attention
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _DecodeMode:
    @staticmethod
    def is_decode_or_idle():
        return True

    @staticmethod
    def is_target_verify():
        return False


def _attention(*, folded: bool):
    layer = MiMoV2Attention.__new__(MiMoV2Attention)
    torch.nn.Module.__init__(layer)
    layer.q_size = 16 * 192
    layer.k_size = 192
    layer.v_size = 128
    layer.v_scale = 0.612
    layer.v_scale_folded = folded
    layer.attn = SimpleNamespace()
    layer.rotary_emb = lambda positions, q, k: (q, k)
    return layer


@pytest.mark.parametrize(("folded", "expected_scale"), [(False, 0.612), (True, 1.0)])
def test_fused_front_uses_effective_value_scale(monkeypatch, folded, expected_scale):
    layer = _attention(folded=folded)
    seen = []
    monkeypatch.setattr(mimo_v2, "mimo_fused_front_enabled", lambda: True)
    monkeypatch.setattr(mimo_v2, "enable_fused_set_kv_buffer", lambda batch: True)
    monkeypatch.setattr(mimo_v2, "is_cp_active", lambda batch: False)
    monkeypatch.setattr(mimo_v2, "create_fused_set_kv_buffer_arg", lambda **kwargs: {})
    monkeypatch.setattr(
        mimo_v2,
        "try_mimo_fused_rope_cache",
        lambda q, k, v, positions, rotary, scale, args: seen.append(scale) or True,
    )
    qkv = torch.zeros((2, layer.q_size + layer.k_size + layer.v_size))
    batch = SimpleNamespace(forward_mode=_DecodeMode())

    _, _, _, save_kv_cache = layer._prepare_qkv(
        torch.arange(2), torch.empty((2, 1)), batch, qkv=qkv
    )

    assert seen == [expected_scale]
    assert not save_kv_cache


def test_fused_front_respects_safety_gate(monkeypatch):
    layer = _attention(folded=False)
    monkeypatch.setattr(mimo_v2, "mimo_fused_front_enabled", lambda: True)
    monkeypatch.setattr(mimo_v2, "enable_fused_set_kv_buffer", lambda batch: False)
    monkeypatch.setattr(mimo_v2, "is_cp_active", lambda batch: False)
    monkeypatch.setattr(
        mimo_v2,
        "try_mimo_fused_rope_cache",
        lambda *args, **kwargs: pytest.fail("unsafe fused path was called"),
    )
    qkv = torch.zeros((2, layer.q_size + layer.k_size + layer.v_size))
    batch = SimpleNamespace(forward_mode=_DecodeMode())

    _, _, v, save_kv_cache = layer._prepare_qkv(
        torch.arange(2), torch.empty((2, 1)), batch, qkv=qkv
    )

    assert torch.equal(v, torch.zeros_like(v))
    assert save_kv_cache
