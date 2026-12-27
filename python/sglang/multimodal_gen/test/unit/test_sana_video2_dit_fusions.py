# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    SANA_VIDEO2_DIT_FUSIONS,
    SANA_VIDEO2_SOFTMAX_ATTENTION,
    sana_video2_add3,
    sana_video2_add_gated,
    sana_video2_block_attn_residual,
    sana_video2_gate_residual,
    sana_video2_mul_sigmoid_gate,
    sana_video2_silu_mul,
    sana_video2_softmax_qkv_prep,
)
from sglang.multimodal_gen.configs.models.dits.sana_video2 import (
    SanaVideo2ArchConfig,
    SanaVideo2Config,
)
from sglang.multimodal_gen.runtime.distributed.parallelism.sequence import SpShard
from sglang.multimodal_gen.runtime.models.dits.sana_video2 import (
    BlockAttentionResidual,
    GatedLinearAttention,
    SanaVideo2Transformer3DModel,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    toggle_quality_fusions,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="SANA-Video 2.0 fused DiT kernels require CUDA",
)


def _make_model() -> SanaVideo2Transformer3DModel:
    cfg = SanaVideo2Config(
        arch_config=SanaVideo2ArchConfig(
            hidden_size=256,
            depth=4,
            num_heads=4,
            linear_head_dim=64,
            softmax_head_dim=128,
            in_channels=4,
            caption_channels=16,
            model_max_length=16,
            mlp_ratio=2.0,
            attn_res_block_size=2,
            qk_norm=True,
            cross_norm=True,
        )
    )
    return SanaVideo2Transformer3DModel(cfg).eval()


@pytest.mark.parametrize(
    "batch,tokens,dim,active_count,has_partial",
    [
        (1, 1, 256, 1, False),
        (1, 1, 256, 1, True),
        (2, 37, 256, 2, True),
        (2, 128, 2560, 4, False),
        (2, 128, 2560, 4, True),
        (1, 19, 16, 3, True),
    ],
)
@torch.no_grad()
def test_block_attn_residual_matches_fp64_oracle(
    batch, tokens, dim, active_count, has_partial
):
    torch.manual_seed(101)
    cap = active_count + 2
    values = torch.randn(cap, batch, tokens, dim, device="cuda", dtype=torch.bfloat16)
    partial = (
        torch.randn(batch, tokens, dim, device="cuda", dtype=torch.bfloat16)
        if has_partial
        else None
    )
    proj = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.5

    # Reference eager BF16 path
    mod = BlockAttentionResidual(dim).to(device="cuda", dtype=torch.bfloat16)
    mod.attn_proj.weight.copy_(proj.unsqueeze(0))
    vals_ref = values.clone()
    keys_ref = torch.empty_like(vals_ref)
    for i in range(active_count):
        keys_ref[i] = mod.key_norm(vals_ref[i].unsqueeze(0)).squeeze(0)
    ref_bf16 = mod.attend_buffer(
        mod.attn_proj, vals_ref, keys_ref, active_count, partial
    )

    # Fused kernel
    fused = sana_video2_block_attn_residual(values, proj, active_count, partial)

    # FP64 oracle
    srcs = [values[i].double() for i in range(active_count)]
    if has_partial:
        srcs.append(partial.double())
    if len(srcs) == 1:
        oracle = srcs[0]
        assert torch.equal(fused, values[0])
    else:
        st = torch.stack(srcs, dim=0)
        kn = st * (st.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        logits = torch.einsum("d,nbtd->nbt", proj.double(), kn)
        oracle = torch.einsum("nbt,nbtd->btd", logits.softmax(0), st)

        rms_ref = (ref_bf16.double() - oracle).square().mean().sqrt().item()
        rms_fused = (fused.double() - oracle).square().mean().sqrt().item()
        assert rms_fused <= rms_ref * 1.05 + 1e-6
    torch.testing.assert_close(fused, oracle.to(torch.bfloat16), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "batch,tokens,heads,hd,use_qk_norm,use_rope",
    [
        (1, 1, 4, 16, True, True),
        (2, 37, 4, 64, True, True),
        (2, 128, 20, 128, True, True),
        (1, 33, 4, 64, False, True),
        (2, 29, 4, 64, True, False),
    ],
)
@torch.no_grad()
def test_linear_attention_fused_matches_fp64_oracle(
    batch, tokens, heads, hd, use_qk_norm, use_rope
):
    torch.manual_seed(202)
    dim = heads * hd
    x = torch.randn(batch, tokens, dim, device="cuda", dtype=torch.bfloat16)
    attn = (
        GatedLinearAttention(dim, hd, qk_norm=use_qk_norm, fp32_attention=True)
        .to(device="cuda", dtype=torch.bfloat16)
        .eval()
    )
    if use_rope:
        ang = torch.randn(tokens, hd // 2, device="cuda", dtype=torch.float64)
        freqs = torch.polar(torch.ones_like(ang), ang)[None, None]
        cos_sin = (
            freqs.real.reshape(-1, hd // 2).float().contiguous(),
            freqs.imag.reshape(-1, hd // 2).float().contiguous(),
        )
    else:
        freqs = None
        cos_sin = None

    ref = attn(x, rotary_emb=freqs, use_fused=False)
    fused = attn(x, rotary_emb=freqs, use_fused=True, cos_sin=cos_sin)

    # FP64 oracle for core (using BF16 projection outputs so we isolate kernel error)
    qkv = attn.qkv(x)
    q, k, v = qkv.double().reshape(batch, tokens, 3, dim).unbind(2)
    if use_qk_norm:
        q = (
            q
            * (q.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
            * attn.q_norm.weight.double()
        )
        k = (
            k
            * (k.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
            * attn.k_norm.weight.double()
        )
    q = q.reshape(batch, tokens, heads, hd).transpose(1, 2)
    k = k.reshape(batch, tokens, heads, hd).transpose(1, 2)
    v = v.reshape(batch, tokens, heads, hd).transpose(1, 2)
    if use_rope:
        q = torch.view_as_real(
            torch.view_as_complex(q.unflatten(-1, (-1, 2))) * freqs
        ).flatten(-2)
        k = torch.view_as_real(
            torch.view_as_complex(k.unflatten(-1, (-1, 2))) * freqs
        ).flatten(-2)
    beta = attn.beta_proj(x).double().sigmoid().transpose(1, 2).unsqueeze(-1)
    k = k * beta
    kv_t = k.transpose(-1, -2) @ v
    out64 = q @ kv_t
    out64 = (
        out64
        * (out64.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
        * attn.o_norm.weight.double()
    )
    out64 = out64.transpose(1, 2).reshape(batch, tokens, dim)
    out64 = out64 * attn.output_gate(x).double().sigmoid()
    oracle = F.linear(out64, attn.proj.weight.double(), attn.proj.bias.double())

    rms_ref = (ref.double() - oracle).square().mean().sqrt().item()
    rms_fused = (fused.double() - oracle).square().mean().sqrt().item()
    assert rms_fused <= rms_ref * 1.15 + 1e-5
    torch.testing.assert_close(fused, ref, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("layout_bshd", [True, False])
@pytest.mark.parametrize("tokens,heads,hd", [(1, 4, 16), (37, 4, 64), (64, 10, 256)])
@torch.no_grad()
def test_softmax_qkv_prep(layout_bshd, tokens, heads, hd):
    torch.manual_seed(303)
    batch = 2
    dim = heads * hd
    qkv = torch.randn(batch, tokens, 3 * dim, device="cuda", dtype=torch.bfloat16)
    qw = torch.randn(dim, device="cuda", dtype=torch.bfloat16)
    kw = torch.randn(dim, device="cuda", dtype=torch.bfloat16)
    ang = torch.randn(tokens, hd // 2, device="cuda", dtype=torch.float64)
    freqs = torch.polar(torch.ones_like(ang), ang)[None, None]
    cos = freqs.real.reshape(-1, hd // 2).float().contiguous()
    sin = freqs.imag.reshape(-1, hd // 2).float().contiguous()

    qo, ko, vo = sana_video2_softmax_qkv_prep(
        qkv, qw, kw, cos, sin, heads, eps=1e-5, layout_bshd=layout_bshd
    )

    q, k, v = qkv.reshape(batch, tokens, 3, dim).unbind(2)

    def norm_rope(x, weight):
        xf = x.float()
        norm = (
            xf * (xf.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * weight.float()
        ).to(x.dtype)
        rows = norm.view(batch, tokens, heads, hd).transpose(1, 2)
        rotated = torch.view_as_complex(rows.double().unflatten(-1, (-1, 2))) * freqs
        return torch.view_as_real(rotated).flatten(-2).to(x.dtype)

    q, k = norm_rope(q, qw), norm_rope(k, kw)
    v = v.view(batch, tokens, heads, hd).transpose(1, 2)
    if layout_bshd:
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    torch.testing.assert_close(qo, q, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(ko, k, atol=2e-2, rtol=2e-2)
    assert torch.equal(vo, v)


@pytest.mark.parametrize("tokens,dim", [(1, 64), (37, 256), (64, 2560)])
@torch.no_grad()
def test_elementwise_fusions(tokens, dim):
    torch.manual_seed(303)
    batch = 2
    a = torch.randn(batch, tokens, dim, device="cuda", dtype=torch.bfloat16)
    b = torch.randn_like(a)
    c = torch.randn_like(a)
    g = torch.randn(batch, 1, dim, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(
        sana_video2_mul_sigmoid_gate(a, b), a * b.sigmoid(), atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        sana_video2_silu_mul(a, b), F.silu(a) * b, atol=2e-2, rtol=2e-2
    )
    d_f, xd_f = sana_video2_gate_residual(a, b, g, tokens)
    d_r = g * b
    torch.testing.assert_close(d_f, d_r, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(xd_f, a + d_r, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        sana_video2_add_gated(a, b, g, tokens), a + g * b, atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        sana_video2_add3(a, b, c), a + (b + c), atol=2e-2, rtol=2e-2
    )


@torch.no_grad()
def test_full_model_quality_tiers_masks_and_exact_roundtrip():
    torch.manual_seed(404)
    model = _make_model().to(device="cuda", dtype=torch.bfloat16)
    assert not SANA_VIDEO2_DIT_FUSIONS.is_enabled(model)
    assert not SANA_VIDEO2_SOFTMAX_ATTENTION.is_enabled(model.blocks[3].attn)

    x = torch.randn(2, 4, 2, 3, 4, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(2, 16, 16, device="cuda", dtype=torch.bfloat16)
    t_t2v = torch.tensor([500.0, 20.0], device="cuda")
    t_ti2v = t_t2v[:, None, None, None, None].repeat(1, 1, 2, 1, 1)
    t_ti2v[:, :, 0] = 0.0

    prefix_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        ],
        device="cuda",
    )
    non_prefix_mask = torch.tensor(
        [
            [1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        device="cuda",
    )
    all_zero_row_mask = torch.zeros_like(prefix_mask)

    for timestep in (t_t2v, t_ti2v):
        for mask in (None, prefix_mask, non_prefix_mask, all_zero_row_mask):
            toggle_quality_fusions([model], "exact")
            ref = model(x, timestep, y, mask)

            toggle_quality_fusions([model], "lossless")
            assert SANA_VIDEO2_DIT_FUSIONS.is_enabled(model)
            assert not SANA_VIDEO2_SOFTMAX_ATTENTION.is_enabled(model.blocks[3].attn)
            out_lossless = model(x, timestep, y, mask)
            torch.testing.assert_close(out_lossless, ref, atol=4e-2, rtol=4e-2)

            toggle_quality_fusions([model], "high")
            assert SANA_VIDEO2_DIT_FUSIONS.is_enabled(model)
            assert SANA_VIDEO2_SOFTMAX_ATTENTION.is_enabled(model.blocks[3].attn)
            out_high = model(x, timestep, y, mask)
            torch.testing.assert_close(out_high, ref, atol=5e-2, rtol=5e-2)

            toggle_quality_fusions([model], "exact")
            restored = model(x, timestep, y, mask)
            assert torch.equal(restored, ref)


@pytest.mark.parametrize("quality", ["lossless", "high"])
@torch.no_grad()
def test_cuda_graph_capture_and_dynamic_mask_replay(quality):
    torch.manual_seed(505)
    model = _make_model().to(device="cuda", dtype=torch.bfloat16)
    toggle_quality_fusions([model], quality)

    x = torch.randn(2, 4, 2, 3, 4, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(2, 16, 16, device="cuda", dtype=torch.bfloat16)
    t = torch.tensor([500.0, 20.0], device="cuda")
    mask = torch.zeros(2, 16, device="cuda", dtype=torch.long)
    mask[0, :6] = 1
    mask[1, :10] = 1

    # Eager warmup on non-default stream before capture (mirrors BCG runner)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            _ = model(x, t, y, mask)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_graph = model(x, t, y, mask)

    # Replay with different prompt lengths AND poisoned padding tokens!
    mask.zero_()
    mask[0, :3] = 1
    mask[1, :13] = 1
    y[0, 3:] = 500.0
    y[1, 13:] = -500.0
    graph.replay()
    torch.cuda.synchronize()

    out_eager = model(x, t, y, mask)
    torch.testing.assert_close(out_graph, out_eager, atol=1e-2, rtol=1e-2)

    # Also verify padding values had zero effect on graph output
    y[0, 3:] = -900.0
    y[1, 13:] = 900.0
    out_graph_prev = out_graph.clone()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_graph, out_graph_prev)


@torch.no_grad()
def test_linear_attention_sp_shard_tail_padding_parity(monkeypatch):
    import sglang.multimodal_gen.runtime.models.dits.sana_video2 as mod

    torch.manual_seed(606)
    dim, hd = 128, 32
    attn = GatedLinearAttention(dim, hd).to(device="cuda", dtype=torch.bfloat16).eval()
    x = torch.randn(2, 13, dim, device="cuda", dtype=torch.bfloat16)
    ang = torch.randn(13, hd // 2, device="cuda", dtype=torch.float64)
    freqs = torch.polar(torch.ones_like(ang), ang)[None, None]

    def cos_sin(cache):
        return tuple(
            x.reshape(-1, hd // 2).float().contiguous()
            for x in (cache.real, cache.imag)
        )

    # The last rank has three live rows and two padding rows.
    pad = x[:, -1:].repeat(1, 2, 1)
    x_pad = torch.cat([x, pad], dim=1)
    f_pad = torch.cat([freqs, freqs[:, :, -1:].repeat(1, 1, 2, 1)], dim=2)
    chunks_x = x_pad.chunk(3, dim=1)
    chunks_f = f_pad.chunk(3, dim=2)
    shards = [
        SpShard(sp_rank=r, sp_size=3, orig_len=13, local_len=5, num_pad=2)
        for r in range(3)
    ]

    def run_shard(rank):
        cache = chunks_f[rank]
        return attn(
            chunks_x[rank],
            rotary_emb=cache,
            shard=shards[rank],
            use_fused=True,
            cos_sin=cos_sin(cache),
        )

    partial_kvs = []

    def collect(kv):
        partial_kvs.append(kv.clone())
        return kv

    monkeypatch.setattr(mod, "sequence_model_parallel_all_reduce", collect)
    for rank in range(3):
        run_shard(rank)
    assert len(partial_kvs) == 3
    total_kv = torch.stack(partial_kvs).sum(dim=0)
    monkeypatch.setattr(mod, "sequence_model_parallel_all_reduce", lambda _: total_kv)
    sp_out = torch.cat([run_shard(r) for r in range(3)], dim=1)[:, :13]
    full_out = attn(x, rotary_emb=freqs, use_fused=True, cos_sin=cos_sin(freqs))
    torch.testing.assert_close(sp_out, full_out, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("quality", ["lossless", "high"])
def test_full_model_runs_under_inference_mode(quality):
    torch.manual_seed(707)
    model = _make_model().to(device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        x = torch.randn(2, 4, 2, 3, 4, device="cuda", dtype=torch.bfloat16)
        y = torch.randn(2, 16, 16, device="cuda", dtype=torch.bfloat16)
        t_step = torch.tensor([500.0, 20.0], device="cuda")
        mask = torch.zeros(2, 16, device="cuda", dtype=torch.long)
        mask[0, :5] = 1
        mask[1, :11] = 1
        toggle_quality_fusions([model], "exact")
        ref = model(x, t_step, y, mask)
        toggle_quality_fusions([model], quality)
        out = model(x, t_step, y, mask)
        torch.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)
