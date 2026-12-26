# SPDX-License-Identifier: Apache-2.0
"""Unit and FP64-oracle accuracy tests for ABot-World-Iris Triton fusions."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_GELU,
    IRIS_FUSED_OPS,
    can_use_iris_vae_rmsnorm_silu,
    iris_ca_res_ln_modulate,
    iris_gather_rope_kv,
    iris_ln_modulate,
    iris_qkv_rmsnorm_q_rope,
    iris_res_gate_ln_modulate,
    iris_res_gate_ln_modulate_final,
    iris_sa_res_gate_affine_ln,
    iris_vae_rmsnorm_silu,
)
from sglang.multimodal_gen.configs.pipeline_configs.abot_world_iris import (
    IrisPipelineConfig,
)
from sglang.multimodal_gen.runtime.models.dits.abot_world_iris import (
    IrisLayerCache,
    IrisTransformer3DModel,
    _grid_phases,
    _rotate,
)
from sglang.multimodal_gen.runtime.models.vaes.abot_world_iris import (
    FusedIrisVAERMSNorm,
    IrisWanVAE,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    use_vae_decode_quality,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    toggle_quality_fusions,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Iris Triton kernels"
)


def _rms_err(a: torch.Tensor, ref_f64: torch.Tensor) -> float:
    diff = a.double() - ref_f64
    return float(diff.square().mean().sqrt().item())


@requires_cuda
@pytest.mark.parametrize("channels", [256, 512, 1024])
@pytest.mark.parametrize("with_conv_bias", [False, True])
@pytest.mark.parametrize("apply_silu", [True, False])
@torch.no_grad()
def test_iris_vae_rmsnorm_silu_5d_fp64_oracle(channels, with_conv_bias, apply_silu):
    torch.manual_seed(0)
    x = torch.randn(1, channels, 2, 8, 8, device="cuda", dtype=torch.bfloat16).to(
        memory_format=torch.channels_last_3d
    )
    gamma = (
        torch.randn(channels, 1, 1, 1, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
    )
    conv_bias = (
        torch.randn(channels, device="cuda", dtype=torch.bfloat16) * 0.2
        if with_conv_bias
        else None
    )
    assert can_use_iris_vae_rmsnorm_silu(x, gamma, None, conv_bias)

    fused = iris_vae_rmsnorm_silu(
        x, gamma, None, conv_bias=conv_bias, eps=1e-6, apply_silu=apply_silu
    )
    assert fused.is_contiguous(memory_format=torch.channels_last_3d)

    # Eager BF16 reference
    x_e = x
    if conv_bias is not None:
        x_e = x_e + conv_bias.to(x_e.dtype).view(1, -1, 1, 1, 1)
    with torch.autocast("cuda", enabled=False):
        rms_e = (x_e.square().mean(dim=1, keepdim=True) + 1e-6).sqrt()
        eager = (x_e / rms_e) * gamma
    if apply_silu:
        eager = F.silu(eager)

    # FP64 oracle (same aten conv_bias add boundary)
    x_f64 = x_e.double()
    rms_64 = (x_f64.square().mean(dim=1, keepdim=True) + 1e-6).sqrt()
    oracle = (x_f64 / rms_64) * gamma.double()
    if apply_silu:
        oracle = oracle * torch.sigmoid(oracle)

    fused_err = _rms_err(fused, oracle)
    eager_err = _rms_err(eager, oracle)
    assert fused_err <= eager_err + 1e-4, f"fused={fused_err} > eager={eager_err}"
    torch.testing.assert_close(fused, eager, atol=2.5e-2, rtol=2e-2)


@requires_cuda
@torch.no_grad()
def test_iris_vae_rmsnorm_4d_nhwc():
    torch.manual_seed(1)
    x = torch.randn(2, 1024, 6, 8, device="cuda", dtype=torch.bfloat16).to(
        memory_format=torch.channels_last
    )
    gamma = torch.randn(1024, 1, 1, device="cuda", dtype=torch.bfloat16) * 0.3 + 1.0
    assert can_use_iris_vae_rmsnorm_silu(x, gamma)
    fused = iris_vae_rmsnorm_silu(x, gamma, None, apply_silu=False)
    assert fused.is_contiguous(memory_format=torch.channels_last)

    x64 = x.double()
    oracle = (
        x64 / (x64.square().mean(dim=1, keepdim=True) + 1e-6).sqrt()
    ) * gamma.double()
    with torch.autocast("cuda", enabled=False):
        eager = (x / (x.square().mean(dim=1, keepdim=True) + 1e-6).sqrt()) * gamma
    assert _rms_err(fused, oracle) <= _rms_err(eager, oracle) + 1e-4


@requires_cuda
@pytest.mark.parametrize("batch", [1, 2])
@torch.no_grad()
def test_iris_dit_norm_modulation_kernels_fp64_oracle(batch):
    torch.manual_seed(2)
    seq_len, dim, prefix = 48, 3072, 16
    x = torch.randn(batch, seq_len, dim, device="cuda", dtype=torch.bfloat16)
    upd = torch.randn(batch, seq_len, dim, device="cuda", dtype=torch.bfloat16) * 0.2
    ca = (
        torch.randn(batch, seq_len - prefix, dim, device="cuda", dtype=torch.bfloat16)
        * 0.2
    )
    t1 = torch.randn(1, 6, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    t2 = torch.randn(1, 6, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    t_final = torch.randn(1, 2, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    mod = torch.randn(batch, 6, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    temb = torch.randn(batch, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    nw = torch.randn(dim, device="cuda", dtype=torch.float32) * 0.2 + 1.0
    nb = torch.randn(dim, device="cuda", dtype=torch.float32) * 0.1

    # 1. iris_ln_modulate
    fused_ln = iris_ln_modulate(x, t1, mod, eps=1e-6)
    shift, scale = (t1 + mod).chunk(6, dim=1)[:2]
    eager_ln = F.layer_norm(x, (dim,), eps=1e-6) * (1 + scale) + shift
    s64, sc64 = (t1.double() + mod.double()).chunk(6, dim=1)[:2]
    oracle_ln = F.layer_norm(x.double(), (dim,), eps=1e-6) * (1.0 + sc64) + s64
    assert _rms_err(fused_ln, oracle_ln) <= _rms_err(eager_ln, oracle_ln) + 1e-4

    # 2. iris_sa_res_gate_affine_ln
    fx, fn = iris_sa_res_gate_affine_ln(
        x, upd, t1, mod, nw, nb, eps=1e-6, prefix=prefix
    )
    gate = (t1 + mod).chunk(6, dim=1)[2]
    ex = x + gate * upd
    en = F.layer_norm(ex[:, prefix:], (dim,), nw.to(x.dtype), nb.to(x.dtype), 1e-6)
    g64 = (t1.double() + mod.double()).chunk(6, dim=1)[2]
    ox = (x.double() + g64 * upd.double()).to(x.dtype).double()
    on = F.layer_norm(
        ox[:, prefix:], (dim,), nw.to(x.dtype).double(), nb.to(x.dtype).double(), 1e-6
    )
    assert _rms_err(fx, ox) <= _rms_err(ex, ox) + 1e-4
    assert _rms_err(fn, on) <= _rms_err(en, on) + 1e-4

    # 3. iris_ca_res_ln_modulate
    fx2, fn2 = iris_ca_res_ln_modulate(fx, ca, t1, mod, eps=1e-6, prefix=prefix)
    ff_s, ff_sc = (t1 + mod).chunk(6, dim=1)[3:5]
    evid = fx[:, prefix:] + ca
    ex2 = torch.cat((fx[:, :prefix], evid), dim=1)
    en2 = F.layer_norm(ex2, (dim,), eps=1e-6) * (1 + ff_sc) + ff_s
    torch.testing.assert_close(fx2, ex2, atol=2e-2, rtol=2e-2)
    ffs64, ffsc64 = (t1.double() + mod.double()).chunk(6, dim=1)[3:5]
    on2 = F.layer_norm(ex2.double(), (dim,), eps=1e-6) * (1.0 + ffsc64) + ffs64
    assert _rms_err(fn2, on2) <= _rms_err(en2, on2) + 1e-4

    # 4. iris_res_gate_ln_modulate (cross-block)
    fx3, fn3 = iris_res_gate_ln_modulate(fx2, upd, t1, mod, t2, eps=1e-6)
    ff_g = (t1 + mod).chunk(6, dim=1)[5]
    ex3 = fx2 + ff_g * upd
    s2, sc2 = (t2 + mod).chunk(6, dim=1)[:2]
    en3 = F.layer_norm(ex3, (dim,), eps=1e-6) * (1 + sc2) + s2
    ffg64 = (t1.double() + mod.double()).chunk(6, dim=1)[5]
    ox3 = (fx2.double() + ffg64 * upd.double()).to(x.dtype).double()
    s2_64, sc2_64 = (t2.double() + mod.double()).chunk(6, dim=1)[:2]
    on3 = F.layer_norm(ox3, (dim,), eps=1e-6) * (1.0 + sc2_64) + s2_64
    assert _rms_err(fn3, on3) <= _rms_err(en3, on3) + 1e-4

    # 5. iris_res_gate_ln_modulate_final
    fout = iris_res_gate_ln_modulate_final(
        fx2, upd, t1, mod, t_final, temb, eps=1e-6, prefix=prefix
    )
    fs, fsc = (t_final + temb[:, None]).chunk(2, dim=1)
    eout = F.layer_norm(ex3[:, prefix:], (dim,), eps=1e-6) * (1 + fsc) + fs
    fs64, fsc64 = (t_final.double() + temb.double()[:, None]).chunk(2, dim=1)
    oout = F.layer_norm(ox3[:, prefix:], (dim,), eps=1e-6) * (1.0 + fsc64) + fs64
    assert _rms_err(fout, oout) <= _rms_err(eout, oout) + 1e-4


@requires_cuda
@pytest.mark.parametrize("batch", [1, 2])
@torch.no_grad()
def test_iris_qkv_rmsnorm_rope_and_gather_kv(batch):
    torch.manual_seed(3)
    num_heads, head_dim = 24, 128
    dim = num_heads * head_dim
    cur_len = 24
    ref_t = 12
    cache_len = ref_t + 36
    total_k = ref_t + 40
    prefix_len = total_k - cur_len
    start = cache_len + cur_len - total_k + ref_t  # evicts oldest 20 tokens

    phase = _grid_phases(torch.arange(2, device="cuda"), 4, 5, head_dim)
    # Pad/slice to total_k
    k_phase = torch.cat((phase, phase), dim=0)[:total_k]
    k_freqs = torch.polar(torch.ones_like(k_phase), k_phase)[:, None]
    q_freqs = k_freqs[-cur_len:]
    k_cos = torch.cos(k_phase).float().contiguous()
    k_sin = torch.sin(k_phase).float().contiguous()
    q_cos = k_cos[-cur_len:].contiguous()
    q_sin = k_sin[-cur_len:].contiguous()

    qkv = torch.randn(batch, cur_len, 3 * dim, device="cuda", dtype=torch.bfloat16)
    wq = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    wk = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    cache_k = torch.randn(
        batch, cache_len, num_heads, head_dim, device="cuda", dtype=torch.bfloat16
    )
    cache_v = torch.randn(
        batch, cache_len, num_heads, head_dim, device="cuda", dtype=torch.bfloat16
    )

    k_rot_buf = torch.empty(
        batch, total_k, num_heads, head_dim, device="cuda", dtype=torch.bfloat16
    )
    v_buf = torch.empty(
        batch, total_k, num_heads, head_dim, device="cuda", dtype=torch.bfloat16
    )

    q_rot, k_unrot, _, _ = iris_qkv_rmsnorm_q_rope(
        qkv,
        wq,
        wk,
        q_cos,
        q_sin,
        num_heads=num_heads,
        head_dim=head_dim,
        eps=1e-6,
        k_rot_buf=k_rot_buf,
        k_rot_offset=prefix_len,
        v_buf=v_buf,
        v_offset=prefix_len,
        need_k_unrot=True,
    )
    iris_gather_rope_kv(
        cache_k,
        cache_v,
        k_cos,
        k_sin,
        k_rot_buf,
        v_buf,
        ref_tokens=ref_t,
        start=start,
        prefix_len=prefix_len,
    )

    # Eager reference with cast_x_before_out_mul=True and FP64 complex128 _rotate
    q_raw, k_raw, v_raw = qkv.chunk(3, dim=-1)
    q_norm = (
        (
            q_raw.float()
            * torch.rsqrt(q_raw.float().square().mean(-1, keepdim=True) + 1e-6)
        ).to(torch.bfloat16)
        * wq
    ).unflatten(-1, (num_heads, head_dim))
    k_norm = (
        (
            k_raw.float()
            * torch.rsqrt(k_raw.float().square().mean(-1, keepdim=True) + 1e-6)
        ).to(torch.bfloat16)
        * wk
    ).unflatten(-1, (num_heads, head_dim))
    v_ref_new = v_raw.unflatten(-1, (num_heads, head_dim))

    k_all_ref = torch.cat((cache_k[:, :ref_t], cache_k[:, start:], k_norm), dim=1)
    v_all_ref = torch.cat((cache_v[:, :ref_t], cache_v[:, start:], v_ref_new), dim=1)
    q_rot_ref = _rotate(q_norm, q_freqs)
    k_rot_ref = _rotate(k_all_ref, k_freqs)

    torch.testing.assert_close(k_unrot, k_norm, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(q_rot, q_rot_ref, atol=2.5e-2, rtol=2e-2)
    torch.testing.assert_close(k_rot_buf, k_rot_ref, atol=2.5e-2, rtol=2e-2)
    assert torch.equal(v_buf, v_all_ref)


@requires_cuda
@torch.no_grad()
def test_iris_wan_vae_quality_gate_exact_and_lossless():
    torch.manual_seed(4)
    cfg = IrisPipelineConfig().vae_config
    cfg.arch_config.base_dim = 32
    cfg.arch_config.decoder_base_dim = 32
    cfg.arch_config.z_dim = 8
    cfg.arch_config.dim_mult = (1, 2)
    cfg.arch_config.num_res_blocks = 1
    cfg.arch_config.temperal_downsample = (True,)
    cfg.arch_config.in_channels = 12
    cfg.arch_config.out_channels = 12
    cfg.arch_config.patch_size = 2
    cfg.arch_config.is_residual = True
    cfg.load_encoder = False
    cfg.load_decoder = True
    cfg.use_feature_cache = True
    cfg.use_parallel_decode = False

    vae = IrisWanVAE(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    assert any(isinstance(m, FusedIrisVAERMSNorm) for m in vae.decoder.modules())
    z = torch.randn(1, 8, 2, 4, 4, device="cuda", dtype=torch.bfloat16)

    with use_vae_decode_quality(vae, "exact"):
        out_exact_1 = vae.decode(z)
        assert not vae.decoder.conv_in.weight.is_contiguous(
            memory_format=torch.channels_last_3d
        )

    with use_vae_decode_quality(vae, "lossless"):
        out_lossless = vae.decode(z)
        assert vae.decoder.conv_in.weight.is_contiguous(
            memory_format=torch.channels_last_3d
        )

    with use_vae_decode_quality(vae, "exact"):
        out_exact_2 = vae.decode(z)
        assert not vae.decoder.conv_in.weight.is_contiguous(
            memory_format=torch.channels_last_3d
        )

    assert torch.equal(out_exact_1, out_exact_2)
    torch.testing.assert_close(out_lossless, out_exact_1, atol=5e-2, rtol=5e-2)


@requires_cuda
@pytest.mark.usefixtures("single_process_model_parallel")
@torch.no_grad()
def test_iris_transformer_model_quality_toggle_and_eviction():

    torch.manual_seed(5)
    from sglang.multimodal_gen.configs.models.dits.wanvideo import (
        WanVideoArchConfig,
        WanVideoConfig,
    )

    cfg = WanVideoConfig(
        arch_config=WanVideoArchConfig(
            num_layers=2,
            num_attention_heads=4,
            attention_head_dim=64,
            ffn_dim=512,
            in_channels=8,
            out_channels=8,
            text_dim=64,
            local_attn_size=3,
            qk_norm="rms_norm_across_heads",
            cross_attn_norm=True,
        )
    )

    model = (
        IrisTransformer3DModel(cfg, {}).to(device="cuda", dtype=torch.bfloat16).eval()
    )
    for p in model.parameters():
        p.normal_(mean=0.0, std=0.02)

    latent1 = torch.randn(1, 8, 1, 4, 4, device="cuda", dtype=torch.bfloat16)
    latent2 = torch.randn(1, 8, 2, 4, 4, device="cuda", dtype=torch.bfloat16)
    latent3 = torch.randn(1, 8, 2, 4, 4, device="cuda", dtype=torch.bfloat16)
    t_zero = torch.zeros(1, device="cuda", dtype=torch.bfloat16)
    t_mid = torch.full((1,), 500.0, device="cuda", dtype=torch.bfloat16)
    ctx = torch.randn(1, 8, 64, device="cuda", dtype=torch.bfloat16)
    action = torch.randn(1, 256, 1, 2, 2, device="cuda", dtype=torch.bfloat16)

    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

    def run_sequence():
        cache = [IrisLayerCache() for _ in model.blocks]
        from sglang.multimodal_gen.configs.sample.abot_world_iris import (
            IrisSamplingParams,
        )

        with set_forward_context(0, None, Req(sampling_params=IrisSamplingParams())):
            o1 = model(latent1, t_zero, ctx, action, cache, commit=True)
            o2 = model(latent2, t_mid, ctx, action, cache, commit=False)
            o3 = model(latent2, t_zero, ctx, action, cache, commit=True)
            # Triggers sliding-window eviction (1 + 2 + 2 > local_attn_size=3)
            o4 = model(latent3, t_mid, ctx, action, cache, commit=False)
            o5 = model(latent3, t_zero, ctx, action, cache, commit=True)
        return (o1, o2, o3, o4, o5), cache

    toggle_quality_fusions([model], "exact")
    assert not IRIS_FUSED_OPS.is_enabled(model)
    assert not FUSED_LINEAR_GELU.is_enabled(model.blocks[0].ffn)
    exact_outs_1, exact_cache = run_sequence()

    toggle_quality_fusions([model], "lossless")
    assert IRIS_FUSED_OPS.is_enabled(model)
    assert FUSED_LINEAR_GELU.is_enabled(model.blocks[0].ffn)
    fused_outs, fused_cache = run_sequence()

    toggle_quality_fusions([model], "exact")
    exact_outs_2, _ = run_sequence()

    for a, b in zip(exact_outs_1, exact_outs_2, strict=True):
        assert torch.equal(a, b)
    for a, b in zip(fused_outs, exact_outs_1, strict=True):
        torch.testing.assert_close(a, b, atol=5e-2, rtol=5e-2)
    for fc, ec in zip(fused_cache, exact_cache, strict=True):
        assert fc.keys.shape == ec.keys.shape
        assert fc.values.shape == ec.values.shape
        torch.testing.assert_close(fc.keys, ec.keys, atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(fc.values, ec.values, atol=5e-2, rtol=5e-2)
