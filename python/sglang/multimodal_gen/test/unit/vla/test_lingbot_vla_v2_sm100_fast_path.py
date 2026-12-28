# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

from sglang.kernels.ops.diffusion import (
    lingbot_vla_action_rope_split_gqa_attn,
    lingbot_vla_add_adaptive_rmsnorm,
    lingbot_vla_add_rmsnorm,
    lingbot_vla_prefix_causal_gqa,
    lingbot_vla_qkv_qknorm_rope,
    lingbot_vla_rmsnorm,
    lingbot_vla_routed_experts,
    lingbot_vla_routed_experts_sm100,
    lingbot_vla_router_topk4,
    lingbot_vla_silu_mul,
)
from sglang.multimodal_gen.runtime.models.vlas.lingbot_vla_v2_core import (
    _attention,
    _pack_linears_zero_copy,
    _PackedKVCache,
    can_use_lingbot_vla_fast_path,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="LingBot tests require a GPU",
)
requires_cuda = pytest.mark.skipif(
    torch.version.cuda is None, reason="LingBot SM100 kernels require NVIDIA CUDA"
)


def test_fast_path_dispatch_on_current_device(monkeypatch) -> None:
    flag = "SGLANG_DIFFUSION_LINGBOT_VLA_SM90_FAST_PATH"
    sm = torch.cuda.get_device_capability()
    cuda = torch.version.cuda is not None
    dispatch = can_use_lingbot_vla_fast_path

    monkeypatch.delenv(flag, raising=False)
    assert dispatch("cuda", torch.bfloat16, "lossless") == (
        cuda and sm in ((10, 0), (10, 3))
    )

    monkeypatch.setenv(flag, "1")
    for quality in ("lossless", "high"):
        assert dispatch("cuda", torch.bfloat16, quality) == (
            cuda and sm in ((9, 0), (10, 0), (10, 3))
        )
    assert not dispatch("cuda", torch.bfloat16, "exact")
    assert not dispatch("cuda", torch.bfloat16, "lossless", is_robotwin=True)
    assert not dispatch("cuda", torch.float16, "lossless")
    assert not dispatch("cpu", torch.bfloat16, "lossless")


def _rmsnorm_fp64(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xd = x.double()
    return xd * torch.rsqrt((xd * xd).mean(dim=-1, keepdim=True) + eps) * w.double()


def _rms(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean((a.double() - b.double()) ** 2)).item())


@requires_cuda
@pytest.mark.parametrize("batch", [1, 2])
def test_qkv_qknorm_rope_and_prefix_causal_gqa(batch: int) -> None:
    torch.manual_seed(0)
    seqlen, hq, hkv, hd = 131, 32, 8, 128
    qkv = (
        torch.randn(
            (batch, seqlen, (hq + 2 * hkv) * hd), device="cuda", dtype=torch.bfloat16
        )
        * 0.5
    )
    qw = torch.randn((hd,), device="cuda", dtype=torch.bfloat16)
    kw = torch.randn((hd,), device="cuda", dtype=torch.bfloat16)
    cos = torch.randn((batch, seqlen, hd), device="cuda", dtype=torch.float32)
    sin = torch.randn((batch, seqlen, hd), device="cuda", dtype=torch.float32)

    q_p, k_p, v_p = lingbot_vla_qkv_qknorm_rope(
        qkv, qw, kw, cos, sin, num_heads=hq, num_kv_heads=hkv, head_dim=hd
    )

    q_raw = qkv[..., : hq * hd].view(batch, seqlen, hq, hd)
    k_raw = qkv[..., hq * hd : (hq + hkv) * hd].view(batch, seqlen, hkv, hd)
    v_raw = qkv[..., (hq + hkv) * hd :].view(batch, seqlen, hkv, hd)
    assert torch.equal(v_p, v_raw)

    q_ref, k_ref = apply_rotary_pos_emb(
        lingbot_vla_rmsnorm(q_raw, qw, 1e-6).float(),
        lingbot_vla_rmsnorm(k_raw, kw, 1e-6).float(),
        cos,
        sin,
        unsqueeze_dim=2,
    )
    assert _rms(q_p, q_ref) < 6e-3
    assert _rms(k_p, k_ref) < 6e-3

    # Test causal GQA including all-False masked rows (must be finite, no NaN!)
    valid = torch.ones((batch, seqlen), device="cuda", dtype=torch.bool)
    valid[:, 70:110] = False
    causal = torch.ones((seqlen, seqlen), device="cuda", dtype=torch.bool).tril()
    amask = valid[:, None, :] & valid[:, :, None] & causal

    ref_attn = _attention(q_ref, k_ref, v_raw.float(), amask).to(torch.bfloat16)
    fused_attn = lingbot_vla_prefix_causal_gqa(q_p, k_p, v_p, valid)
    assert torch.isfinite(fused_attn).all()
    assert (fused_attn[:, 70:110] == 0).all()
    for b in range(batch):
        vr = valid[b]
        assert _rms(fused_attn[b, vr], ref_attn[b, vr]) < 5e-3


@requires_cuda
def test_add_rmsnorm_and_silu_mul_match_fp64_oracle() -> None:
    torch.manual_seed(1)
    res = torch.randn((1, 129, 2560), device="cuda", dtype=torch.bfloat16)
    delta = torch.randn((1, 129, 2560), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((2560,), device="cuda", dtype=torch.bfloat16)

    s_fp64 = res.double() + delta.double()
    n_fp64 = _rmsnorm_fp64(s_fp64, w)
    n_eager = lingbot_vla_rmsnorm(res + delta, w, 1e-6)
    s_out, n_out = lingbot_vla_add_rmsnorm(res, delta, w)

    assert torch.equal(s_out, res + delta)
    assert _rms(n_out, n_fp64) <= _rms(n_eager, n_fp64) * 1.05 + 1e-5

    gu = torch.randn((129, 2 * 704), device="cuda", dtype=torch.bfloat16)
    g, u = gu.chunk(2, dim=-1)
    sm_fp64 = F.silu(g.double()) * u.double()
    sm_eager = F.silu(g) * u
    sm_fused = lingbot_vla_silu_mul(gu)
    assert _rms(sm_fused, sm_fp64) <= _rms(sm_eager, sm_fp64) * 1.02 + 1e-5


@requires_cuda
def test_add_adaptive_rmsnorm_matches_eager() -> None:
    torch.manual_seed(2)
    res = torch.randn((2, 51, 768), device="cuda", dtype=torch.bfloat16)
    delta = torch.randn((2, 51, 768), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((768,), device="cuda", dtype=torch.bfloat16)
    g1d = torch.randn((768,), device="cuda", dtype=torch.bfloat16)
    b1d = torch.randn((768,), device="cuda", dtype=torch.bfloat16)

    gamma = g1d.expand(res.shape[0], -1)
    beta = b1d.expand(res.shape[0], -1)
    for update, expected in ((delta, res + delta), (None, res)):
        eager = lingbot_vla_rmsnorm(expected, w, 1e-6, gamma, beta)
        sum_out, norm_out = lingbot_vla_add_adaptive_rmsnorm(res, update, w, g1d, b1d)
        if update is None:
            assert sum_out is res
        torch.testing.assert_close(sum_out, expected, atol=0, rtol=0)
        assert _rms(norm_out, eager) < 2e-3


@requires_cuda
@pytest.mark.parametrize("batch", [1, 2])
def test_action_rope_split_gqa_attn_matches_eager(batch: int) -> None:
    torch.manual_seed(3)
    s_q, s_p, hq, hkv, hd = 51, 197, 32, 8, 128
    qkv = (
        torch.randn(
            (batch, s_q, (hq + 2 * hkv) * hd), device="cuda", dtype=torch.bfloat16
        )
        * 0.5
    )
    pk = torch.randn((batch, s_p, hkv, hd), device="cuda", dtype=torch.bfloat16) * 0.5
    pv = torch.randn((batch, s_p, hkv, hd), device="cuda", dtype=torch.bfloat16) * 0.5
    valid = torch.ones((batch, s_p), device="cuda", dtype=torch.bool)
    valid[:, 120:160] = False
    cos = torch.randn((batch, s_q, hd), device="cuda", dtype=torch.float32)
    sin = torch.randn((batch, s_q, hd), device="cuda", dtype=torch.float32)

    suf_mask = torch.ones((batch, s_q, s_q), device="cuda", dtype=torch.bool)
    suf_mask[:, 0, 1:] = False
    full_mask = torch.cat((valid[:, None].expand(-1, s_q, -1), suf_mask), dim=-1)

    qs = qkv[..., : hq * hd].view(batch, s_q, hq, hd).float()
    ks = qkv[..., hq * hd : (hq + hkv) * hd].view(batch, s_q, hkv, hd).float()
    vs = qkv[..., (hq + hkv) * hd :].view(batch, s_q, hkv, hd).float()
    qr, kr = apply_rotary_pos_emb(qs, ks, cos, sin, unsqueeze_dim=2)
    ref = _attention(
        qr,
        torch.cat((pk.float(), kr), dim=1),
        torch.cat((pv.float(), vs), dim=1),
        full_mask,
    ).to(torch.bfloat16)

    fused = lingbot_vla_action_rope_split_gqa_attn(
        qkv, pk, pv, valid, cos, sin, num_heads=hq, num_kv_heads=hkv, head_dim=hd
    )
    assert fused.shape == ref.shape
    assert _rms(fused, ref) < 3e-3
    assert (fused.float() - ref.float()).abs().max().item() < 2e-2


@requires_cuda
@pytest.mark.parametrize("tokens", [51, 204])
def test_router_topk4_and_routed_experts_sm100_bit_exact(tokens: int) -> None:
    torch.manual_seed(4)
    width, experts, expert_width = 768, 32, 512
    x = torch.randn((tokens, width), device="cuda", dtype=torch.bfloat16)
    gw = torch.randn((experts, width), device="cuda", dtype=torch.bfloat16) * 0.05
    gb = torch.randn((experts,), device="cuda", dtype=torch.float32) * 0.01

    scores = F.linear(x.float(), gw.float()).sigmoid()
    ch_ref = (scores + gb).topk(4, dim=-1).indices
    w_ref = scores.gather(1, ch_ref)
    f0, f1, f2, f3 = w_ref.unbind(-1)
    w_ref = (w_ref / (((f0 + f1) + (f2 + f3)).unsqueeze(-1) + 1e-20) * 4.0).to(
        torch.bfloat16
    )

    ch_fast, w_fast = lingbot_vla_router_topk4(x, gw, gb, 4.0)
    assert torch.equal(ch_ref.int(), ch_fast)
    assert torch.equal(w_ref, w_fast)

    w_gate = (
        torch.randn((experts, expert_width, width), device="cuda", dtype=torch.bfloat16)
        * 0.05
    )
    w_up = (
        torch.randn((experts, expert_width, width), device="cuda", dtype=torch.bfloat16)
        * 0.05
    )
    w_down = (
        torch.randn((experts, width, expert_width), device="cuda", dtype=torch.bfloat16)
        * 0.05
    )
    shared = torch.randn((tokens, width), device="cuda", dtype=torch.bfloat16)
    res = torch.randn((tokens, width), device="cuda", dtype=torch.bfloat16)

    ref_moe = res + (
        lingbot_vla_routed_experts(x, w_ref, ch_ref, w_gate, w_up, w_down).to(
            torch.bfloat16
        )
        + shared
    )
    expert_inputs = (x, w_fast, ch_fast, w_gate, w_up, w_down)
    fast_moe = lingbot_vla_routed_experts_sm100(
        *expert_inputs, shared_out=shared, residual=res
    )
    assert torch.equal(ref_moe, fast_moe)
    nw = torch.randn((width,), device="cuda", dtype=torch.bfloat16)
    ng = torch.randn((width,), device="cuda", dtype=torch.bfloat16)
    nb = torch.randn((width,), device="cuda", dtype=torch.bfloat16)
    out_h, out_n = lingbot_vla_routed_experts_sm100(
        *expert_inputs,
        shared_out=shared,
        residual=res,
        next_norm_weight=nw,
        next_gamma=ng,
        next_beta=nb,
    )
    _, ref_n = lingbot_vla_add_adaptive_rmsnorm(ref_moe, None, nw, ng, nb)
    assert torch.equal(out_h, ref_moe)
    assert torch.equal(out_n, ref_n)
    if torch.cuda.get_device_capability() == (9, 0):
        ref = lingbot_vla_rmsnorm(ref_moe[None], nw, 1e-6, ng[None], nb[None])[0]
        h, n = lingbot_vla_routed_experts_sm100(
            *expert_inputs,
            shared_out=shared,
            residual=res,
            next_norm_weight=nw,
            next_gamma=ng,
            next_beta=nb,
            release_norm=True,
        )
        assert torch.equal(h, ref_moe)
        assert torch.equal(n.view(torch.int16), ref.view(torch.int16))
        _, n = lingbot_vla_add_adaptive_rmsnorm(
            ref_moe, None, nw, ng, nb, release_norm=True
        )
        assert torch.equal(n.view(torch.int16), ref.view(torch.int16))


def test_pack_linears_zero_copy_and_packed_kv_cache() -> None:
    l1 = torch.nn.Linear(32, 64, bias=True).cuda().to(torch.bfloat16)
    l2 = torch.nn.Linear(32, 16, bias=True).cuda().to(torch.bfloat16)
    x = torch.randn((4, 32), device="cuda", dtype=torch.bfloat16)
    ref1, ref2 = l1(x), l2(x)

    w_pack, b_pack = _pack_linears_zero_copy((l1, l2))
    assert l1.weight.data_ptr() == w_pack.data_ptr()
    assert l2.weight.data_ptr() == w_pack[64:].data_ptr()
    assert torch.equal(l1(x), ref1)
    assert torch.equal(l2(x), ref2)
    packed_out = F.linear(x, w_pack, b_pack)
    assert _rms(packed_out[:, :64], ref1) < 1e-3
    assert _rms(packed_out[:, 64:], ref2) < 1e-3

    k_all = torch.randn((4, 1, 10, 8, 128), device="cuda", dtype=torch.bfloat16)
    v_all = torch.randn((4, 1, 10, 8, 128), device="cuda", dtype=torch.bfloat16)
    cache = _PackedKVCache(k_all, v_all)
    assert len(cache) == len(k_all)
    k, v = cache[2]
    assert k.data_ptr() == k_all[2].data_ptr()
    assert v.data_ptr() == v_all[2].data_ptr()
    assert cache.k_all is k_all and cache.v_all is v_all
