# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Hopper SM90 FA3 + prefix-cache CUDA Graph prompt rewrite."""

import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.longcat_image import (
    _can_use_qwen25vl_rewrite_cuda_graph,
    _gcfg_get,
    _Qwen25VLRewriteCUDAGraphDecoder,
)


def _is_sm90_fa3_available() -> bool:
    if (
        torch.version.hip is not None
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability()[0] != 9
    ):
        return False
    try:
        import sgl_fa3  # noqa: F401
        import sgl_kernel  # noqa: F401
    except Exception:
        return False
    return True


class _TinyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        return (xf * torch.rsqrt(var + self.variance_epsilon)).to(x.dtype) * self.weight


class _TinyRotary(nn.Module):
    def __init__(self, head_dim: int, max_pos: int = 512):
        super().__init__()
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        t = torch.arange(max_pos, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)


class _TinyAttn(nn.Module):
    def __init__(
        self,
        hidden: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rot: _TinyRotary,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_key_value_heads = num_kv_heads
        self.head_dim = head_dim
        self.scaling = head_dim**-0.5
        self.use_tensor_parallel = False
        self.sliding_window = None
        self.rotary_emb = rot
        self.q_proj = nn.Linear(
            hidden, num_heads * head_dim, bias=True, dtype=torch.bfloat16
        )
        self.k_proj = nn.Linear(
            hidden, num_kv_heads * head_dim, bias=True, dtype=torch.bfloat16
        )
        self.v_proj = nn.Linear(
            hidden, num_kv_heads * head_dim, bias=True, dtype=torch.bfloat16
        )
        self.o_proj = nn.Linear(
            num_heads * head_dim, hidden, bias=False, dtype=torch.bfloat16
        )

    def forward_ref(self, x: torch.Tensor) -> torch.Tensor:
        bsz, slen, _ = x.shape
        q = self.q_proj(x).view(bsz, slen, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, slen, self.num_key_value_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, slen, self.num_key_value_heads, self.head_dim)
        half = self.head_dim // 2
        cache = self.rotary_emb.cos_sin_cache[:slen].to(device=x.device, dtype=x.dtype)
        cos = cache[:, :half].view(1, slen, 1, half)
        sin = cache[:, half:].view(1, slen, 1, half)
        q = torch.cat(
            (
                q[..., :half] * cos - q[..., half:] * sin,
                q[..., half:] * cos + q[..., :half] * sin,
            ),
            dim=-1,
        )
        k = torch.cat(
            (
                k[..., :half] * cos - k[..., half:] * sin,
                k[..., half:] * cos + k[..., :half] * sin,
            ),
            dim=-1,
        )
        q = q.transpose(1, 2)
        k = k.transpose(1, 2).repeat_interleave(
            self.num_heads // self.num_key_value_heads, dim=1
        )
        v = v.transpose(1, 2).repeat_interleave(
            self.num_heads // self.num_key_value_heads, dim=1
        )
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, scale=self.scaling
        )
        out = out.transpose(1, 2).contiguous().view(bsz, slen, -1)
        return self.o_proj(out)


class _TinyMLP(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(inter, hidden, bias=False, dtype=torch.bfloat16)

    def forward_ref(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyLayer(nn.Module):
    def __init__(
        self, hidden: int, inter: int, n_q: int, n_kv: int, hd: int, rot: _TinyRotary
    ):
        super().__init__()
        self.input_layernorm = _TinyRMSNorm(hidden)
        self.self_attn = _TinyAttn(hidden, n_q, n_kv, hd, rot)
        self.post_attention_layernorm = _TinyRMSNorm(hidden)
        self.mlp = _TinyMLP(hidden, inter)

    def forward_ref(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn.forward_ref(self.input_layernorm(x))
        x = x + self.mlp.forward_ref(self.post_attention_layernorm(x))
        return x


class _TinyQwen25VL(nn.Module):
    def __init__(
        self,
        vocab: int = 256,
        hidden: int = 512,
        inter: int = 1024,
        n_layers: int = 2,
        n_q: int = 8,
        n_kv: int = 2,
        hd: int = 64,
    ):
        super().__init__()
        rot = _TinyRotary(hd, max_pos=512)
        lm = nn.Module()
        lm.config = types.SimpleNamespace(
            vocab_size=vocab,
            hidden_size=hidden,
            intermediate_size=inter,
            num_attention_heads=n_q,
            num_key_value_heads=n_kv,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            use_sliding_window=False,
        )
        lm.embed_tokens = nn.Embedding(vocab, hidden, dtype=torch.bfloat16)
        lm.layers = nn.ModuleList(
            [_TinyLayer(hidden, inter, n_q, n_kv, hd, rot) for _ in range(n_layers)]
        )
        lm.norm = _TinyRMSNorm(hidden)
        self.model = nn.Module()
        self.model.language_model = lm
        self.lm_head = nn.Linear(hidden, vocab, bias=False, dtype=torch.bfloat16)
        self.generation_config = {
            "do_sample": True,
            "top_k": 1,
            "temperature": 0.1,
            "top_p": 0.001,
            "repetition_penalty": 1.05,
            "eos_token_id": [vocab - 1, vocab - 2],
        }
        with torch.no_grad():
            for p in self.parameters():
                if p.ndim >= 2:
                    nn.init.normal_(p, std=0.02)

    def forward_ref(self, input_ids: torch.Tensor) -> torch.Tensor:
        lm = self.model.language_model
        h = lm.embed_tokens(input_ids)
        for layer in lm.layers:
            h = layer.forward_ref(h)
        return self.lm_head(lm.norm(h))


def test_gcfg_get_handles_dict_object_and_none():
    assert _gcfg_get(None, "top_k", 7) == 7
    assert _gcfg_get({"repetition_penalty": 1.05}, "repetition_penalty", 1.0) == 1.05
    assert _gcfg_get({"top_k": 1}, "missing", 9) == 9
    obj = types.SimpleNamespace(do_sample=True, top_k=1)
    assert _gcfg_get(obj, "do_sample", False) is True
    assert _gcfg_get(obj, "missing", "x") == "x"


def test_can_use_rejects_cpu_and_nondeterministic_sampling():
    model = _TinyQwen25VL()
    assert not _can_use_qwen25vl_rewrite_cuda_graph(model, torch.device("cpu"))
    if _is_sm90_fa3_available():
        dev = torch.device("cuda", torch.cuda.current_device())
        model_gpu = _TinyQwen25VL().to(dev)
        assert _can_use_qwen25vl_rewrite_cuda_graph(model_gpu, dev)
        model_gpu.generation_config["top_k"] = 50
        assert not _can_use_qwen25vl_rewrite_cuda_graph(model_gpu, dev)
        model_gpu.generation_config["top_k"] = 1
        model_gpu.generation_config["num_beams"] = 4
        assert not _can_use_qwen25vl_rewrite_cuda_graph(model_gpu, dev)


@pytest.mark.skipif(
    not _is_sm90_fa3_available(),
    reason="Requires NVIDIA Hopper SM90 GPU with sgl_fa3 and sgl_kernel",
)
def test_qwen25vl_rewrite_decoder_parity_prefix_cache_and_zero_copy_views():
    torch.manual_seed(0)
    dev = torch.device("cuda", torch.cuda.current_device())
    model = _TinyQwen25VL().to(dev).eval()

    shared_prefix = torch.randint(0, 200, (1, 140), device=dev, dtype=torch.long)
    ids1 = torch.cat(
        (shared_prefix, torch.randint(0, 200, (1, 12), device=dev, dtype=torch.long)),
        dim=1,
    )
    ids2 = torch.cat(
        (shared_prefix, torch.randint(0, 200, (1, 15), device=dev, dtype=torch.long)),
        dim=1,
    )

    with torch.no_grad():
        ref_logits_before = model.forward_ref(ids1).clone()

    decoder = _Qwen25VLRewriteCUDAGraphDecoder(model, dev, max_cache_len=256)

    # Zero-copy weight merge must preserve the encoder forward pass bit-for-bit.
    with torch.no_grad():
        ref_logits_after = model.forward_ref(ids1)
        assert torch.equal(ref_logits_before, ref_logits_after)

        # Prompt 1: cold prefill + populate prefix cache, verify per-step logit parity
        out1 = decoder.generate(
            ids1,
            max_new_tokens=16,
            repetition_penalty=1.05,
            eos_token_ids=set(),
            prefix_key="en",
        )
        assert len(out1) == 16
        assert "en" in decoder._prefix_cache

        # Check greedy + repetition_penalty reference on ids1
        seq_ref = ids1.clone()
        ref_tokens = []
        for _ in range(16):
            scores = model.forward_ref(seq_ref)[:, -1, :].float()
            seen = torch.zeros_like(scores, dtype=torch.bool)
            seen[0].index_fill_(0, seq_ref[0], True)
            pen = torch.where(scores < 0, scores * 1.05, scores / 1.05)
            scores = torch.where(seen, pen, scores)
            nxt = scores.argmax(dim=-1, keepdim=True)
            ref_tokens.append(int(nxt.item()))
            seq_ref = torch.cat((seq_ref, nxt), dim=1)
        assert out1 == ref_tokens

        # Prompt 2: prefix-cache HIT must match full prefill logits closely & produce identical tokens
        l_pref_hit = decoder._prefill_into_static_cache(ids2, prefix_key="en").float()
        l_full_ref = model.forward_ref(ids2)[:, -1, :].float()
        cos = F.cosine_similarity(
            l_pref_hit.view(-1), l_full_ref.view(-1), dim=0
        ).item()
        assert cos > 0.9995, f"Prefix-cache logit cosine similarity too low: {cos}"

        out2_hit = decoder.generate(
            ids2,
            max_new_tokens=16,
            repetition_penalty=1.05,
            eos_token_ids=set(),
            prefix_key="en",
        )
        out2_cold = decoder.generate(
            ids2,
            max_new_tokens=16,
            repetition_penalty=1.05,
            eos_token_ids=set(),
            prefix_key=None,
        )
        assert out2_hit == out2_cold

        # EOS early stop must truncate cleanly at the first occurrence of the EOS token
        out2_diverse = decoder.generate(
            ids2,
            max_new_tokens=16,
            repetition_penalty=10.0,
            eos_token_ids=set(),
            prefix_key="en",
        )
        eos_tok = out2_diverse[5]
        first_idx = out2_diverse.index(eos_tok)
        assert first_idx > 0
        out2_eos = decoder.generate(
            ids2,
            max_new_tokens=16,
            repetition_penalty=10.0,
            eos_token_ids={eos_tok},
            prefix_key="en",
        )
        assert out2_eos == out2_diverse[: first_idx + 1]
