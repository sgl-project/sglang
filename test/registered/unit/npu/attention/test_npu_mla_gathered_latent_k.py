from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=2, suite="extra-a-test-npu")


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_mla_k_components_follow_gathered_token_order(monkeypatch, tp_size):
    from sglang.srt.hardware_backend.npu.modules import deepseek_v2_attention_mla_npu

    mla = deepseek_v2_attention_mla_npu
    rows = 2 * tp_size
    qkv = torch.arange(rows * 6, dtype=torch.float32).reshape(rows, 6)
    # The last rank owns the final two rows before all-gather.
    local = qkv[-2:]
    gather = Mock(side_effect=[qkv[:, :2], qkv[:, 2:]])
    monkeypatch.setattr(mla, "scattered_to_tp_attn_full", gather)
    monkeypatch.setattr(mla, "_use_ag_after_qlora", True)
    monkeypatch.setattr(mla, "is_mla_preprocess_enabled", lambda: False)
    monkeypatch.setattr(mla, "dsa_use_prefill_cp", lambda _: False)
    monkeypatch.setattr(
        mla,
        "get_attn_tp_context",
        lambda: SimpleNamespace(fetch_qkv_latent=lambda: local),
    )

    layer = SimpleNamespace(
        q_lora_rank=2,
        kv_lora_rank=2,
        qk_rope_head_dim=2,
        qk_nope_head_dim=2,
        qk_head_dim=4,
        num_local_heads=1,
        use_dsa=False,
        q_a_layernorm=lambda q: q,
        kv_a_layernorm=lambda k: 2 * k,
        q_b_proj=lambda q: (torch.cat((q, q), dim=-1), None),
        w_kc=torch.eye(2).unsqueeze(0),
        rotary_emb=None,
    )
    positions = torch.arange(rows)
    batch = SimpleNamespace()
    _, k_rope, _, k_latent, *_ = mla.forward_mla_prepare_npu(
        layer, positions, local, batch, None, input_on_attn_tp_slices=True
    )

    assert gather.call_count == 2
    torch.testing.assert_close(gather.call_args_list[1].args[0], local[:, 2:])
    torch.testing.assert_close(k_latent[:, 0], 2 * qkv[:, 2:4])
    torch.testing.assert_close(k_rope[:, 0], qkv[:, 4:])
