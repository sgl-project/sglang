# SPDX-License-Identifier: Apache-2.0

import types
from unittest.mock import patch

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


def _rotate(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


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
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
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


def test_rewrite_graph_rejects_cpu():
    assert not _can_use_qwen25vl_rewrite_cuda_graph(
        _TinyQwen25VL(), torch.device("cpu")
    )


@pytest.mark.skipif(
    not _is_sm90_fa3_available(),
    reason="Requires NVIDIA Hopper SM90 GPU with sgl_fa3 and sgl_kernel",
)
@torch.no_grad()
def test_qwen25vl_rewrite_decoder_parity_prefix_cache_and_zero_copy_views():
    torch.manual_seed(0)
    dev = torch.device("cuda", torch.cuda.current_device())
    model = _TinyQwen25VL().to(dev).eval()

    assert _can_use_qwen25vl_rewrite_cuda_graph(model, dev)
    for key, value in (("top_k", 50), ("num_beams", 4)):
        with patch.dict(model.generation_config, {key: value}):
            assert not _can_use_qwen25vl_rewrite_cuda_graph(model, dev)

    shared_prefix = torch.randint(0, 200, (1, 140), device=dev)
    ids1, ids2 = [
        torch.cat((shared_prefix, torch.randint(0, 200, (1, n), device=dev)), dim=1)
        for n in (12, 15)
    ]
    before = model.forward_ref(ids1).clone()
    decoder = _Qwen25VLRewriteCUDAGraphDecoder(model, dev, max_cache_len=256)
    assert torch.equal(model.forward_ref(ids1), before)

    def generate(ids, *, prefix="en", penalty=1.05, eos=None):
        return decoder.generate(
            ids,
            max_new_tokens=16,
            repetition_penalty=penalty,
            eos_token_ids=set() if eos is None else {eos},
            prefix_key=prefix,
        )

    out1 = generate(ids1)
    assert "en" in decoder._prefix_cache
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

    cached = decoder._prefill_into_static_cache(ids2, prefix_key="en").float()
    full = model.forward_ref(ids2)[:, -1, :].float()
    assert F.cosine_similarity(cached.flatten(), full.flatten(), dim=0) > 0.9995
    assert generate(ids2) == generate(ids2, prefix=None)

    tokens = generate(ids2, penalty=10.0)
    eos = tokens[5]
    assert generate(ids2, penalty=10.0, eos=eos) == tokens[: tokens.index(eos) + 1]
