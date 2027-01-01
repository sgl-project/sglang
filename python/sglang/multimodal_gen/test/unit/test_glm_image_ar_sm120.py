"""Unit tests for SM120 monolithic CUDA-Graphed GLM-Image AR decode."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    FLASH_DECODE_SPLITS,
    can_use_glm_image_ar_sm120,
    glm_image_ar_sm120_ops,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.glm_image_ar_sm120 import (
    Sm120GlmImageArDecoder,
    _extract_kv_layer,
    _is_model_eligible,
    try_generate_glm_image_ar_sm120,
)

requires_sm120 = pytest.mark.skipif(
    not can_use_glm_image_ar_sm120(),
    reason="SM120 GLM-Image AR CUDA JIT kernels require Blackwell SM120 GPU",
)


def _ref_glm_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    normed = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(
        torch.bfloat16
    )
    return normed * weight


def _ref_rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class _ToyRmsNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _ref_glm_rmsnorm(x, self.weight, self.eps)


class _ToyRotaryEmb(nn.Module):
    def __init__(self, rotary_dim: int = 64) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            10000.0
            ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [3, B, S]; use channel 0 for toy test
        pos = position_ids[0].float().unsqueeze(-1)  # [B, S, 1]
        freqs = pos * self.inv_freq.view(1, 1, -1)  # [B, S, 32]
        emb = torch.cat([freqs, freqs], dim=-1)  # [B, S, 64]
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class _ToyLayerCache:
    def __init__(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        self.keys = keys
        self.values = values


class _ToyCache:
    def __init__(self, layers: list[_ToyLayerCache]) -> None:
        self.layers = layers


class _ToyAttention(nn.Module):
    def __init__(self, hidden: int = 4096, bias: bool = True) -> None:
        super().__init__()
        self.num_q_heads = 32
        self.num_kv_heads = 2
        self.head_dim = 128
        self.scaling = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(hidden, 32 * 128, bias=bias, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(hidden, 2 * 128, bias=bias, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(hidden, 2 * 128, bias=bias, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(32 * 128, hidden, bias=False, dtype=torch.bfloat16)
        for p in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            nn.init.normal_(p.weight, std=0.02)
            if p.bias is not None:
                nn.init.normal_(p.bias, std=0.01)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        layer_cache: _ToyLayerCache | None,
    ) -> tuple[torch.Tensor, _ToyLayerCache]:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq_len, 32, 128).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq_len, 2, 128).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, 2, 128).transpose(1, 2)
        cos_u = cos.unsqueeze(1)
        sin_u = sin.unsqueeze(1)
        q_rot = (q[..., :64] * cos_u) + (_ref_rotate_half(q[..., :64]) * sin_u)
        k_rot = (k[..., :64] * cos_u) + (_ref_rotate_half(k[..., :64]) * sin_u)
        q = torch.cat([q_rot, q[..., 64:]], dim=-1)
        k = torch.cat([k_rot, k[..., 64:]], dim=-1)
        if layer_cache is not None:
            k = torch.cat([layer_cache.keys, k], dim=2)
            v = torch.cat([layer_cache.values, v], dim=2)
        new_cache = _ToyLayerCache(k, v)
        k_rep = k.repeat_interleave(16, dim=1)
        v_rep = v.repeat_interleave(16, dim=1)
        attn_out = F.scaled_dot_product_attention(
            q, k_rep, v_rep, is_causal=(seq_len > 1 and layer_cache is None)
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        return self.o_proj(attn_out), new_cache


class _ToyMlp(nn.Module):
    def __init__(self, hidden: int = 4096, inter: int = 512) -> None:
        super().__init__()
        self.gate_up_proj = nn.Linear(
            hidden, 2 * inter, bias=False, dtype=torch.bfloat16
        )
        self.down_proj = nn.Linear(inter, hidden, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(self.gate_up_proj.weight, std=0.02)
        nn.init.normal_(self.down_proj.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(u * F.silu(g))


class _ToyDecoderLayer(nn.Module):
    def __init__(self, hidden: int = 4096, inter: int = 512, bias: bool = True) -> None:
        super().__init__()
        self.input_layernorm = _ToyRmsNorm(hidden)
        self.self_attn = _ToyAttention(hidden, bias=bias)
        self.post_self_attn_layernorm = _ToyRmsNorm(hidden)
        self.post_attention_layernorm = _ToyRmsNorm(hidden)
        self.mlp = _ToyMlp(hidden, inter)
        self.post_mlp_layernorm = _ToyRmsNorm(hidden)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        layer_cache: _ToyLayerCache | None,
    ) -> tuple[torch.Tensor, _ToyLayerCache]:
        res = hidden_states
        h = self.input_layernorm(hidden_states)
        h, new_cache = self.self_attn(h, cos, sin, layer_cache)
        h = res + self.post_self_attn_layernorm(h)
        res = h
        h = self.mlp(self.post_attention_layernorm(h))
        h = res + self.post_mlp_layernorm(h)
        return h, new_cache


class _ToyGlmImageVlm(nn.Module):
    def __init__(
        self,
        num_layers: int = 2,
        vocab_size: int = 256,
        inter: int = 512,
        qkv_bias: bool = True,
        eos_token_id: int | None = 15,
    ) -> None:
        super().__init__()
        cfg = SimpleNamespace(
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=2,
            head_dim=128,
            hidden_act="silu",
            rms_norm_eps=1e-5,
            rope_parameters={"partial_rotary_factor": 0.5},
        )
        lm = nn.Module()
        lm.config = cfg
        lm.embed_tokens = nn.Embedding(vocab_size, 4096, dtype=torch.bfloat16)
        nn.init.normal_(lm.embed_tokens.weight, std=0.05)
        lm.layers = nn.ModuleList(
            [_ToyDecoderLayer(4096, inter, bias=qkv_bias) for _ in range(num_layers)]
        )
        lm.norm = _ToyRmsNorm(4096)
        lm.rotary_emb = _ToyRotaryEmb(64)

        base = nn.Module()
        base.language_model = lm
        base._cached_decode_position_ids = None
        base._prefill_len = 0
        self.model = base

        self.lm_head = nn.Linear(4096, vocab_size, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(self.lm_head.weight, std=0.05)
        self.generation_config = SimpleNamespace(
            do_sample=True,
            num_beams=None,
            repetition_penalty=None,
            min_new_tokens=None,
            min_length=None,
            bad_words_ids=None,
            suppress_tokens=None,
            begin_suppress_tokens=None,
            typical_p=None,
            min_p=None,
            temperature=0.9,
            top_p=0.75,
            top_k=vocab_size,
            eos_token_id=eos_token_id,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: _ToyCache | None = None,
        use_cache: bool = True,
        logits_to_keep: int = 1,
        **kwargs,
    ):
        del use_cache, kwargs
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        past_len = (
            0 if past_key_values is None else past_key_values.layers[0].keys.shape[2]
        )
        pos_1d = torch.arange(past_len, past_len + seq_len, device=device)
        pos_3d = pos_1d.view(1, 1, -1).repeat(3, bsz, 1)
        if past_key_values is None:
            self.model._prefill_len = seq_len
            self.model._cached_decode_position_ids = None

        lm = self.model.language_model
        h = lm.embed_tokens(input_ids)
        cos, sin = lm.rotary_emb(h, pos_3d)
        new_layers = []
        for idx, layer in enumerate(lm.layers):
            lc = None if past_key_values is None else past_key_values.layers[idx]
            h, nc = layer(h, cos, sin, lc)
            new_layers.append(nc)
        h = lm.norm(h)
        logits = self.lm_head(h[:, -logits_to_keep:, :])
        return SimpleNamespace(logits=logits, past_key_values=_ToyCache(new_layers))


@requires_sm120
def test_sm120_individual_kernels_accuracy() -> None:
    ops = glm_image_ar_sm120_ops()
    device = torch.device("cuda")
    torch.manual_seed(7)

    # 1. embed_rmsnorm & post_norm_add_pre_norm
    D, eps = 4096, 1e-5
    embed_w = torch.randn(64, D, device=device, dtype=torch.bfloat16)
    w0 = torch.randn(D, device=device, dtype=torch.bfloat16)
    d_tok = torch.tensor([17], device=device, dtype=torch.int64)
    out_res = torch.empty(D, device=device, dtype=torch.bfloat16)
    out_norm = torch.empty(D, device=device, dtype=torch.bfloat16)
    ops.embed_rmsnorm(out_res, out_norm, embed_w, w0, d_tok, eps)
    assert torch.equal(out_res, embed_w[17])
    assert torch.equal(out_norm, _ref_glm_rmsnorm(embed_w[17], w0, eps))

    res = torch.randn(D, device=device, dtype=torch.bfloat16)
    res_ref = res.clone()
    in_x = torch.randn(D, device=device, dtype=torch.bfloat16)
    pw = torch.randn(D, device=device, dtype=torch.bfloat16)
    nw = torch.randn(D, device=device, dtype=torch.bfloat16)
    ops.post_norm_add_pre_norm(res, out_norm, in_x, pw, nw, eps)
    res_ref = res_ref + _ref_glm_rmsnorm(in_x, pw, eps)
    norm_ref = _ref_glm_rmsnorm(res_ref, nw, eps)
    torch.testing.assert_close(res, res_ref, atol=4e-2, rtol=1e-2)
    torch.testing.assert_close(out_norm, norm_ref, atol=4e-2, rtol=1e-2)

    # 2. qkv_gemv (vec32 + bias, and vec16 fallback K=40)
    for K, has_bias in [(4096, True), (4096, False), (40, True)]:
        x = torch.randn(K, device=device, dtype=torch.bfloat16) * 0.2
        wq = torch.randn(128, K, device=device, dtype=torch.bfloat16) * 0.05
        wk = torch.randn(64, K, device=device, dtype=torch.bfloat16) * 0.05
        wv = torch.randn(64, K, device=device, dtype=torch.bfloat16) * 0.05
        bq = torch.randn(128, device=device, dtype=torch.bfloat16) * 0.1
        bk = torch.randn(64, device=device, dtype=torch.bfloat16) * 0.1
        bv = torch.randn(64, device=device, dtype=torch.bfloat16) * 0.1
        qo = torch.empty(128, device=device, dtype=torch.bfloat16)
        ko = torch.empty(64, device=device, dtype=torch.bfloat16)
        vo = torch.empty(64, device=device, dtype=torch.bfloat16)
        ops.qkv_gemv(qo, ko, vo, x, wq, wk, wv, bq, bk, bv, has_bias)
        ref_q = F.linear(x.float(), wq.float(), bq.float() if has_bias else None).to(
            torch.bfloat16
        )
        ref_k = F.linear(x.float(), wk.float(), bk.float() if has_bias else None).to(
            torch.bfloat16
        )
        ref_v = F.linear(x.float(), wv.float(), bv.float() if has_bias else None).to(
            torch.bfloat16
        )
        torch.testing.assert_close(qo, ref_q, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(ko, ref_k, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(vo, ref_v, atol=1e-2, rtol=1e-2)

    # 3. gate_up_swiglu_gemv vs FP64 oracle (must be strictly more accurate than eager BF16)
    x = torch.randn(D, device=device, dtype=torch.bfloat16) * 0.5
    wgu = torch.randn(2 * 1024, D, device=device, dtype=torch.bfloat16) * 0.04
    out_mlp = torch.empty(1024, device=device, dtype=torch.bfloat16)
    ops.gate_up_swiglu_gemv(out_mlp, x, wgu)
    g64, u64 = F.linear(x.double(), wgu.double()).chunk(2, dim=-1)
    oracle = F.silu(g64) * u64
    g_bf, u_bf = F.linear(x, wgu).chunk(2, dim=-1)
    eager = (F.silu(g_bf) * u_bf).double()
    rms_eager = (eager - oracle).pow(2).mean().sqrt().item()
    rms_sm120 = (out_mlp.double() - oracle).pow(2).mean().sqrt().item()
    assert rms_sm120 < rms_eager

    # 4. lm_head_gemv_fp32
    wlm = torch.randn(512, D, device=device, dtype=torch.bfloat16) * 0.04
    out_lm = torch.empty(512, device=device, dtype=torch.float32)
    inv_temp = 1.0 / 0.9
    ops.lm_head_gemv_fp32(out_lm, x, wlm, inv_temp)
    ref_lm = F.linear(x.double(), wlm.double()) * inv_temp
    torch.testing.assert_close(out_lm.double(), ref_lm, atol=1e-4, rtol=1e-4)

    # 5. mrope_kv_append + gqa_flash_decode across short & long KV lengths
    for kv_pos in (1, 17, 257):
        k_cache = torch.randn(512, 2, 128, device=device, dtype=torch.bfloat16) * 0.3
        v_cache = torch.randn(512, 2, 128, device=device, dtype=torch.bfloat16) * 0.3
        q_in = torch.randn(32, 128, device=device, dtype=torch.bfloat16) * 0.3
        k_in = torch.randn(2, 128, device=device, dtype=torch.bfloat16) * 0.3
        v_in = torch.randn(2, 128, device=device, dtype=torch.bfloat16) * 0.3
        cos_t = torch.randn(8, 64, device=device, dtype=torch.bfloat16)
        sin_t = torch.randn(8, 64, device=device, dtype=torch.bfloat16)
        d_step = torch.tensor([3], device=device, dtype=torch.int32)
        d_kv_pos = torch.tensor([kv_pos], device=device, dtype=torch.int32)

        q_test = q_in.clone()
        ops.mrope_kv_append(
            q_test, k_in, v_in, k_cache, v_cache, cos_t, sin_t, d_step, d_kv_pos
        )
        assert torch.equal(v_cache[kv_pos], v_in)

        out_attn = torch.empty(32, 128, device=device, dtype=torch.bfloat16)
        pm = torch.empty(32, FLASH_DECODE_SPLITS, device=device, dtype=torch.float32)
        pl = torch.empty(32, FLASH_DECODE_SPLITS, device=device, dtype=torch.float32)
        po = torch.empty(
            32, FLASH_DECODE_SPLITS, 128, device=device, dtype=torch.float32
        )
        sm_scale = 1.0 / math.sqrt(128.0)
        ops.gqa_flash_decode(
            out_attn, q_test, k_cache, v_cache, pm, pl, po, d_kv_pos, sm_scale
        )
        ks = (
            k_cache[: kv_pos + 1]
            .permute(1, 0, 2)
            .unsqueeze(0)
            .repeat_interleave(16, dim=1)
            .float()
        )
        vs = (
            v_cache[: kv_pos + 1]
            .permute(1, 0, 2)
            .unsqueeze(0)
            .repeat_interleave(16, dim=1)
            .float()
        )
        scores = (
            torch.matmul(q_test.view(1, 32, 1, 128).float(), ks.transpose(-1, -2))
            * sm_scale
        )
        attn_ref = (
            torch.matmul(F.softmax(scores, dim=-1), vs).view(32, 128).to(torch.bfloat16)
        )
        torch.testing.assert_close(out_attn, attn_ref, atol=1e-2, rtol=1e-2)


@requires_sm120
def test_sm120_end_to_end_logit_parity_determinism_and_invalidation() -> None:
    device = torch.device("cuda")
    torch.manual_seed(123)
    model = (
        _ToyGlmImageVlm(num_layers=2, vocab_size=256, inter=512, eos_token_id=None)
        .to(device)
        .eval()
    )
    inputs = {
        "input_ids": torch.tensor([[1, 5, 9, 12, 3]], device=device, dtype=torch.long)
    }

    # 1. Multi-step teacher-forced logit parity against exact PyTorch forward
    with torch.no_grad():
        pre = model(**inputs, use_cache=True, logits_to_keep=1)
        prefill_len = inputs["input_ids"].shape[-1]
        tok = pre.logits[0, -1, :].argmax().view(1, 1)
        past = pre.past_key_values

        dec = Sm120GlmImageArDecoder(model, device)
        dec._ensure_capacity(prefill_len + 32, 32)
        for i in range(dec._num_layers):
            k_pre, v_pre = _extract_kv_layer(past, i)
            dec._k_caches[i][:prefill_len].copy_(k_pre[0].transpose(0, 1))
            dec._v_caches[i][:prefill_len].copy_(v_pre[0].transpose(0, 1))
        dec._populate_decode_rope_tables(model, prefill_len, 8)

        for step in range(8):
            dec._d_cur_token.fill_(int(tok.item()))
            dec._d_step.fill_(step)
            dec._d_kv_pos.fill_(prefill_len + step)
            dec._run_one_step_ops(
                model, inv_temp=1.0, top_p=1.0, sample_and_advance=False
            )
            hf_out = model(
                input_ids=tok, past_key_values=past, use_cache=True, logits_to_keep=1
            )
            past = hf_out.past_key_values
            cos = F.cosine_similarity(
                dec._logits_fp32.unsqueeze(0),
                hf_out.logits[0, -1, :].float().unsqueeze(0),
            ).item()
            assert cos > 0.9995
            tok = hf_out.logits[0, -1, :].argmax().view(1, 1)

    # 2. Monolithic CUDA Graph generation: Run 1 (capture) == Run 2 (replay), distinct seeds differ
    torch.manual_seed(101)
    out1 = try_generate_glm_image_ar_sm120(model, inputs, max_new_tokens=24)
    assert out1 is not None and out1.shape == (24,)

    torch.manual_seed(101)
    out2 = try_generate_glm_image_ar_sm120(model, inputs, max_new_tokens=24)
    assert out2 is not None and torch.equal(out1, out2)

    torch.manual_seed(202)
    out3 = try_generate_glm_image_ar_sm120(model, inputs, max_new_tokens=24)
    assert out3 is not None and not torch.equal(out1, out3)

    # 3. Weight-pointer invalidation: replacing weights triggers clean re-capture
    with torch.no_grad():
        lm = model.model.language_model
        lm.embed_tokens.weight.fill_(1.0)
        lm.norm.weight.fill_(1.0)
        for layer in lm.layers:
            layer.self_attn.o_proj.weight.zero_()
            layer.mlp.down_proj.weight.zero_()
        new_lm_w = torch.zeros_like(model.lm_head.weight)
        new_lm_w[42].fill_(1.0)
        model.lm_head.weight = nn.Parameter(new_lm_w)
    torch.manual_seed(101)
    out_new = try_generate_glm_image_ar_sm120(model, inputs, max_new_tokens=8)
    assert out_new is not None and torch.all(out_new == 42)

    # 4. EOS truncation stops immediately after first EOS token
    model.generation_config.eos_token_id = 42
    torch.manual_seed(101)
    out_eos = try_generate_glm_image_ar_sm120(model, inputs, max_new_tokens=16)
    assert out_eos is not None and out_eos.tolist() == [42]


@requires_sm120
def test_sm120_eligibility_guards() -> None:
    device = torch.device("cuda")
    model = _ToyGlmImageVlm(num_layers=1, vocab_size=128, inter=256).to(device).eval()
    inputs = {"input_ids": torch.tensor([[1, 2, 3]], device=device, dtype=torch.long)}
    assert _is_model_eligible(model, inputs, max_new_tokens=8) is not None

    # Batch size > 1 rejected
    bad_batch = {
        "input_ids": torch.tensor([[1, 2], [3, 4]], device=device, dtype=torch.long)
    }
    assert _is_model_eligible(model, bad_batch, max_new_tokens=8) is None

    # do_sample=False rejected
    model.generation_config.do_sample = False
    assert _is_model_eligible(model, inputs, max_new_tokens=8) is None
    model.generation_config.do_sample = True

    # top_k < vocab_size rejected
    model.generation_config.top_k = 32
    assert _is_model_eligible(model, inputs, max_new_tokens=8) is None
    model.generation_config.top_k = 128

    # Forward hook rejected
    handle = model.model.language_model.layers[0].register_forward_hook(
        lambda m, i, o: o
    )
    try:
        assert _is_model_eligible(model, inputs, max_new_tokens=8) is None
    finally:
        handle.remove()
    assert _is_model_eligible(model, inputs, max_new_tokens=8) is not None

    # Training mode rejected
    model.train()
    assert _is_model_eligible(model, inputs, max_new_tokens=8) is None
    model.eval()

    # Non-SM120 arch rejected
    with patch(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.glm_image_ar_sm120.can_use_glm_image_ar_sm120",
        return_value=False,
    ):
        assert try_generate_glm_image_ar_sm120(model, inputs, max_new_tokens=8) is None


def test_quality_exact_bypasses_sm120_fast_path() -> None:
    from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows

    assert quality_allows("lossless", "lossless") is True
    assert quality_allows("high", "lossless") is True
    assert quality_allows("exact", "lossless") is False
