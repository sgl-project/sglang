from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=2, suite="extra-a-test-npu")


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_mla_k_components_follow_gathered_token_order(monkeypatch, tp_size):
    from sglang.srt.hardware_backend.npu.modules import deepseek_v2_attention_mla_npu
    from sglang.srt.layers.attention.dsa import dsa_npu_indexer

    mla = deepseek_v2_attention_mla_npu
    rows = 2 * tp_size
    qkv = torch.arange(rows * 6, dtype=torch.float32).reshape(rows, 6)
    # The last rank owns the final two rows before all-gather.
    local = qkv[-2:]
    gathered = iter((qkv[:, :2], qkv[:, 2:]))
    gathered_shapes = []

    def all_gather_into_tensor(output, shard):
        rank_ordered = next(gathered)
        assert shard.is_contiguous()
        assert output.shape == rank_ordered.shape
        torch.testing.assert_close(shard, rank_ordered[-local.shape[0] :])
        gathered_shapes.append(tuple(output.shape))
        output.copy_(rank_ordered)

    monkeypatch.setattr(
        dsa_npu_indexer, "attn_tp_all_gather_into_tensor", all_gather_into_tensor
    )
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
    batch = SimpleNamespace(input_ids=torch.arange(rows))
    _, k_rope, _, k_latent, *_ = mla.forward_mla_prepare_npu(
        layer, positions, local, batch, None, input_on_attn_tp_slices=True
    )

    assert gathered_shapes == [(rows, 2), (rows, 4)]
    torch.testing.assert_close(k_latent[:, 0], 2 * qkv[:, 2:4])
    torch.testing.assert_close(k_rope[:, 0], qkv[:, 4:])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
