"""Native draft KV commits use production rotary and prefix-valid pool writes."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
from sglang.srt.layers.rotary_embedding import base
from sglang.srt.layers.rotary_embedding.bailing_mrope import BailingMRotaryEmbedding
from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models.ling_v3_dspark import LingV3ForCausalLMDSparkMLA
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=4, suite="base-a-test-cpu")
register_cuda_ci(est_time=8, stage="base-b", runner_config="1-gpu-small")


@pytest.mark.parametrize("multimodal", [False, True])
@pytest.mark.parametrize("pd_prefill", [False, True])
@torch.no_grad()
def test_native_draft_kv_commit(multimodal, pd_prefill):
    if multimodal and not torch.cuda.is_available():
        pytest.skip("production multimodal rotary requires CUDA")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    config = BailingHybridConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_experts=1,
        q_lora_rank=64,
        kv_lora_rank=128,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        max_position_embeddings=32,
        vocab_size=32,
        pad_token_id=0,
        eos_token_id=1,
        attention_type=1,
        target_layer_ids=[0],
        block_size=2,
        markov_rank=4,
    )
    config.rope_parameters.update(
        rope_type="deepseek_yarn", factor=2.0, original_max_position_embeddings=16
    )
    if multimodal:
        config.rope_parameters.update(mrope_section=[8, 12, 12], video_rope=True)
    group = SimpleNamespace(world_size=1, rank_in_group=0, cpu_group=None)
    pp = SimpleNamespace(
        world_size=1, rank_in_group=0, is_first_rank=True, is_last_rank=True
    )
    with (
        published_topology(device=device),
        get_parallel().override(
            tp_group=group, attn_tp_group=group, moe_tp_group=group, pp_group=pp
        ),
        set_default_torch_dtype(dtype),
        torch.device(device),
        patch.object(base, "_is_cpu", True) if device == "cpu" else nullcontext(),
    ):
        torch.manual_seed(3)
        model = LingV3ForCausalLMDSparkMLA(config)
        for param in model.parameters():
            param.uniform_(-0.2, 0.2)
        pool = MLATokenToKVPool(
            size=15,
            page_size=1,
            dtype=dtype,
            kv_lora_rank=128,
            qk_rope_head_dim=64,
            layer_num=1,
            device=device,
            enable_memory_saver=False,
        )
        hidden = torch.randn(6, 128, device=device, dtype=dtype)
        positions = (
            torch.tensor(
                [[1, 2, 3, 5, 6, 7], [-2, -1, 1, 5, 6, 7], [3, 0, -3, 5, 6, 7]],
                device=device,
            )
            if multimodal
            else torch.arange(6, device=device)
        )
        slots = torch.tensor([[7, 3, 9], [2, 10, 4]], device=device)
        lengths = torch.tensor([2, 1], dtype=torch.int32, device=device)
        attention = model.layers[0].attention
        rotary = attention.rotary_emb
        assert isinstance(rotary, BailingMRotaryEmbedding) == multimodal
        context = model.project_target_hidden(hidden)
        projected, _ = attention.fused_qkv_a_proj_with_mqa(context)
        latent = projected[..., attention.q_lora_rank :]
        nope = attention.kv_a_layernorm(latent[..., :128]).unsqueeze(1)
        key = latent[..., 128:].unsqueeze(1)
        # Compare key-only rotation to the previous full-Q/K route bit for bit.
        _, full_key = rotary(
            positions,
            torch.zeros(6, attention.num_local_heads, 64, device=device, dtype=dtype),
            key.clone(),
        )
        key_only, empty = rotary(positions, key.clone(), key[:, :0])
        assert empty.numel() == 0
        torch.testing.assert_close(key_only, full_key, rtol=0, atol=0)
        # Independent position-to-angle reference also catches the wrong cache origin.
        inv_freq = rotary._compute_inv_freq(
            rotary.base if multimodal else rotary.scaling_factor
        ).to(device)
        if multimodal:
            axis = torch.tensor(
                [1 if i % 2 == 0 else 2 for i in range(24)] + [0] * 8, device=device
            )
            angles = positions[axis].T.float() * inv_freq
        else:
            angles = positions[:, None].float() * inv_freq
        cos, sin = (
            (angles.cos() * rotary.mscale).unsqueeze(1),
            (angles.sin() * rotary.mscale).unsqueeze(1),
        )
        even, odd = key.float()[..., ::2], key.float()[..., 1::2]
        reference = (
            torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1)
            .flatten(-2)
            .to(dtype)
        )
        torch.testing.assert_close(
            full_key,
            reference,
            rtol=0.02 if dtype == torch.bfloat16 else 1e-5,
            atol=0.003 if dtype == torch.bfloat16 else 1e-6,
        )
        if pd_prefill:
            model.prune_to_ctx_kv_injection()
            assert model.markov_head is model.confidence_head is None
            assert all(
                layer.mlp is layer.attention.o_proj is None for layer in model.layers
            )
        for prefix in (False, True):
            pool.kv_buffer[0].fill_(7)
            model.write_target_hidden_kv(
                target_hidden=hidden,
                pool=pool,
                positions=positions,
                cache_loc=slots.flatten(),
                swa_loc=slots.flatten().flip(0),
                cache_loc_2d=slots if prefix else None,
                commit_lens=lengths if prefix else None,
            )
            expected = torch.full_like(pool.kv_buffer[0], 7)
            rows = [0, 1, 3] if prefix else list(range(6))
            expected[slots.flatten()[rows]] = torch.cat((nope, full_key), dim=-1)[rows]
            torch.testing.assert_close(pool.kv_buffer[0], expected, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
