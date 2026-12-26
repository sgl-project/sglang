# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Qwen-Image-Layered multimodal caption SM90 FA3 CUDA Graph decoder."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages import (
    qwen_image_layered as mod,
)

_IS_SM90 = (
    torch.cuda.is_available()
    and torch.version.hip is None
    and torch.cuda.get_device_capability()[0] == 9
)


def _has_sgl_fa3() -> bool:
    try:
        import sgl_fa3  # noqa: F401
        import sgl_kernel  # noqa: F401

        return True
    except Exception:
        return False


def test_gcfg_get_handles_dict_obj_and_none():
    assert mod._gcfg_get(None, "repetition_penalty", 1.05) == 1.05
    assert mod._gcfg_get({"repetition_penalty": 1.1}, "repetition_penalty", 1.0) == 1.1
    assert mod._gcfg_get({"other": 1}, "repetition_penalty", 1.05) == 1.05
    obj = SimpleNamespace(eos_token_id=[151645, 151643], top_k=1)
    assert mod._gcfg_get(obj, "eos_token_id", None) == [151645, 151643]
    assert mod._gcfg_get(obj, "missing", 42) == 42


def test_extract_pkv_layer_supports_layers_key_cache_and_tuple():
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)

    pkv_layers = SimpleNamespace(layers=[SimpleNamespace(keys=k, values=v)])
    assert mod._extract_pkv_layer(pkv_layers, 0) == (k, v)

    pkv_kc = SimpleNamespace(key_cache=[k], value_cache=[v])
    assert mod._extract_pkv_layer(pkv_kc, 0) == (k, v)

    pkv_tup = ((k, v),)
    assert mod._extract_pkv_layer(pkv_tup, 0) == (k, v)


def test_can_use_cuda_graph_rejects_cpu_and_incompatible_models():
    assert mod._can_use_qwen25vl_caption_cuda_graph(None, torch.device("cpu")) is False
    dummy = SimpleNamespace()
    assert mod._can_use_qwen25vl_caption_cuda_graph(dummy, torch.device("cpu")) is False


class _TinyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (
            xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        ).to(x.dtype) * self.weight


class _TinyRotary(nn.Module):
    def __init__(self, head_dim: int, max_pos: int = 256):
        super().__init__()
        half = head_dim // 2
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, half, dtype=torch.float32) / half)
        )
        pos = torch.arange(max_pos, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer(
            "cos_sin_cache",
            torch.cat([freqs.cos(), freqs.sin()], dim=-1).to(torch.bfloat16),
            persistent=False,
        )


class _TinyAttn(nn.Module):
    def __init__(self, hidden: int, num_heads: int, num_kv_heads: int, head_dim: int):
        super().__init__()
        self.num_heads = num_heads
        self.num_key_value_heads = num_kv_heads
        self.head_dim = head_dim
        self.scaling = head_dim**-0.5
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
        self.rotary_emb = _TinyRotary(head_dim)


class _TinyMLP(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(inter, hidden, bias=False, dtype=torch.bfloat16)


class _TinyLayer(nn.Module):
    def __init__(
        self, hidden: int, num_heads: int, num_kv_heads: int, head_dim: int, inter: int
    ):
        super().__init__()
        self.input_layernorm = _TinyRMSNorm(hidden)
        self.self_attn = _TinyAttn(hidden, num_heads, num_kv_heads, head_dim)
        self.post_attention_layernorm = _TinyRMSNorm(hidden)
        self.mlp = _TinyMLP(hidden, inter)


class _TinyMultimodalVL(nn.Module):
    """Minimal Qwen2.5-VL-shaped model with non-zero multimodal rope_deltas."""

    def __init__(
        self,
        vocab: int = 128,
        hidden: int = 256,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        head_dim: int = 64,
        inter: int = 512,
        num_layers: int = 2,
        rope_delta: int = -12,
    ):
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab,
            hidden_size=hidden,
            intermediate_size=inter,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            num_hidden_layers=num_layers,
            rms_norm_eps=1e-6,
            sliding_window=None,
            use_sliding_window=False,
        )
        self._rope_delta = rope_delta
        lm = nn.Module()
        lm.config = self.config
        lm.embed_tokens = nn.Embedding(vocab, hidden, dtype=torch.bfloat16)
        lm.layers = nn.ModuleList(
            [
                _TinyLayer(hidden, num_heads, num_kv_heads, head_dim, inter)
                for _ in range(num_layers)
            ]
        )
        lm.norm = _TinyRMSNorm(hidden)
        self.model = nn.Module()
        self.model.language_model = lm
        self.model.rope_deltas = None
        self.lm_head = nn.Linear(hidden, vocab, bias=False, dtype=torch.bfloat16)

    def _eager_forward_tokens(
        self, input_ids: torch.Tensor, past_kv=None, start_kv: int = 0
    ):
        lm = self.model.language_model
        h = lm.embed_tokens(input_ids)
        bsz, seqlen, _ = h.shape
        device = h.device
        # Simulate multimodal rope_deltas computed during prefill
        if past_kv is None:
            self.model.rope_deltas = torch.tensor(
                [[self._rope_delta]], device=device, dtype=torch.long
            )
            rope_pos = torch.arange(seqlen, device=device, dtype=torch.long)
        else:
            rope_pos = torch.arange(
                start_kv + self._rope_delta,
                start_kv + self._rope_delta + seqlen,
                device=device,
                dtype=torch.long,
            )

        new_kv = []
        for idx, layer in enumerate(lm.layers):
            res = h
            hn = layer.input_layernorm(h)
            sa = layer.self_attn
            hd = sa.head_dim
            half = hd // 2
            q = sa.q_proj(hn).view(bsz, seqlen, sa.num_heads, hd)
            k = sa.k_proj(hn).view(bsz, seqlen, sa.num_key_value_heads, hd)
            v = sa.v_proj(hn).view(bsz, seqlen, sa.num_key_value_heads, hd)

            cache = sa.rotary_emb.cos_sin_cache[rope_pos]
            cos = cache[:, :half].view(1, seqlen, 1, half)
            sin = cache[:, half:].view(1, seqlen, 1, half)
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

            k_bh = k.transpose(1, 2)
            v_bh = v.transpose(1, 2)
            if past_kv is not None:
                pk, pv = past_kv[idx]
                k_bh = torch.cat([pk, k_bh], dim=2)
                v_bh = torch.cat([pv, v_bh], dim=2)
            new_kv.append((k_bh, v_bh))

            rep = sa.num_heads // sa.num_key_value_heads
            k_rep = k_bh.repeat_interleave(rep, dim=1)
            v_rep = v_bh.repeat_interleave(rep, dim=1)
            q_bh = q.transpose(1, 2)
            attn = torch.nn.functional.scaled_dot_product_attention(
                q_bh,
                k_rep,
                v_rep,
                is_causal=(past_kv is None and seqlen > 1),
                scale=sa.scaling,
            )
            o = sa.o_proj(attn.transpose(1, 2).contiguous().view(bsz, seqlen, -1))
            h = res + o
            res = h
            hn2 = layer.post_attention_layernorm(h)
            m = layer.mlp.down_proj(
                torch.nn.functional.silu(layer.mlp.gate_proj(hn2))
                * layer.mlp.up_proj(hn2)
            )
            h = res + m

        h = lm.norm(h)
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, past_key_values=tuple(new_kv))

    def forward(
        self,
        input_ids,
        attention_mask=None,
        pixel_values=None,
        image_grid_thw=None,
        use_cache=True,
        cache_position=None,
        logits_to_keep=None,
    ):
        out = self._eager_forward_tokens(input_ids, past_kv=None, start_kv=0)
        if logits_to_keep == 1:
            return SimpleNamespace(
                logits=out.logits[:, -1:, :], past_key_values=out.past_key_values
            )
        return out


@pytest.mark.skipif(
    not (_IS_SM90 and _has_sgl_fa3()),
    reason="Hopper SM90 CUDA GPU with sgl_fa3 and sgl_kernel required",
)
def test_sm90_multimodal_caption_cuda_graph_decoder_parity_and_eos():
    torch.manual_seed(123)
    device = torch.device("cuda")
    model = _TinyMultimodalVL(rope_delta=-12).to(device).eval()

    assert mod._can_use_qwen25vl_caption_cuda_graph(model, device) is True

    # Verify non-zero rope_deltas, repetition_penalty=1.05, and weight merge bit-exactness!
    input_ids = torch.randint(1, 100, (1, 24), device=device, dtype=torch.long)
    with torch.no_grad():
        prefill_before = model._eager_forward_tokens(input_ids).logits.clone()

    dec = mod._Qwen25VLMultimodalCaptionCUDAGraphDecoder(
        model, device, max_cache_len=128
    )
    with torch.no_grad():
        prefill_after = model._eager_forward_tokens(input_ids).logits.clone()
    assert torch.equal(prefill_before, prefill_after)

    # Eager reference decode with repetition_penalty=1.05
    max_new = 12
    rep_pen = 1.05
    with torch.no_grad():
        out = model._eager_forward_tokens(input_ids)
        pkv = out.past_key_values
        seen = set(input_ids[0].tolist())
        ref_toks = []
        logits = out.logits[0, -1].float()
        for step in range(max_new):
            sc = logits.clone()
            for tid in seen:
                sc[tid] = sc[tid] * rep_pen if sc[tid] < 0 else sc[tid] / rep_pen
            tok = int(sc.argmax().item())
            ref_toks.append(tok)
            seen.add(tok)
            if step + 1 < max_new:
                out = model._eager_forward_tokens(
                    torch.tensor([[tok]], device=device, dtype=torch.long),
                    past_kv=pkv,
                    start_kv=24 + step,
                )
                pkv = out.past_key_values
                logits = out.logits[0, -1].float()

        cg_toks = dec.generate(
            input_ids=input_ids,
            max_new_tokens=max_new,
            repetition_penalty=rep_pen,
            eos_token_ids=set(),
        )
    assert cg_toks == ref_toks

    # Verify early EOS truncation cuts right at the first EOS token.
    eos_tok = ref_toks[4]
    with torch.no_grad():
        cg_eos = dec.generate(
            input_ids=input_ids,
            max_new_tokens=max_new,
            repetition_penalty=rep_pen,
            eos_token_ids={eos_tok},
        )
    assert cg_eos == ref_toks[:5]
