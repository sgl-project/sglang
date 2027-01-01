# SPDX-License-Identifier: Apache-2.0
"""Unit tests for GLM-Image Hopper SM90 fused CUDA C++ and QuACK WGMMA ops."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.sites.glm_image_sm90_site import (
    GLM_IMAGE_SM90_FUSIONS,
    _is_sm90_cuda,
    _load_quack_sm90,
    can_use_glm_sm90_quack_linear_gelu,
    can_use_glm_sm90_quack_packed_qkv,
    glm_sm90_dual_stream_ln_modulate,
    glm_sm90_dual_stream_resnorm_modulate,
    glm_sm90_dual_stream_resnorm_modulate_split,
    glm_sm90_packed_qkv_qknorm_rope,
    glm_sm90_qknorm_rope_inplace,
    glm_sm90_quack_linear_gelu,
    glm_sm90_quack_packed_qkv,
)

requires_sm90 = pytest.mark.skipif(
    not _is_sm90_cuda(),
    reason="Requires Hopper SM90 CUDA GPU",
)
requires_sm90_quack = pytest.mark.skipif(
    not (_is_sm90_cuda() and _load_quack_sm90() is not None),
    reason="Requires Hopper SM90 CUDA GPU with quack-kernels installed",
)


@requires_sm90
@pytest.mark.parametrize(
    ("b", "t_txt", "t_img"), [(1, 1, 1024), (1, 64, 4096), (2, 16, 1024)]
)
def test_glm_sm90_packed_qkv_qknorm_rope_beats_bf16_vs_fp32_oracle(
    b: int, t_txt: int, t_img: int
) -> None:
    torch.manual_seed(0)
    h, dh = 32, 128
    d = h * dh
    t = t_txt + t_img
    eps = 1e-5

    qkv = torch.randn(b, t, 3 * d, device="cuda", dtype=torch.bfloat16)
    freqs = torch.randn(t_img, 64, device="cuda", dtype=torch.float32)
    cos, sin = freqs.cos().contiguous(), freqs.sin().contiguous()

    q_out, k_out, v_out = glm_sm90_packed_qkv_qknorm_rope(qkv, cos, sin, h, t_txt, eps)

    # Also test unpacked in-place variant.
    q_in = qkv[..., :d].contiguous().view(b, t, h, dh)
    k_in = qkv[..., d : 2 * d].contiguous().view(b, t, h, dh)
    q_ip, k_ip = glm_sm90_qknorm_rope_inplace(q_in, k_in, cos, sin, t_txt, eps)
    assert torch.equal(q_out, q_ip)
    assert torch.equal(k_out, k_ip)

    # FP32 oracle.
    q_ref, k_ref, v_ref = qkv.float().split(d, dim=-1)
    q_ref = F.layer_norm(q_ref.view(b, t, h, dh), (dh,), eps=eps)
    k_ref = F.layer_norm(k_ref.view(b, t, h, dh), (dh,), eps=eps)
    for t_ref in (q_ref, k_ref):
        img = t_ref[:, t_txt:]
        x1, x2 = img[..., :64], img[..., 64:]
        c = cos.view(1, t_img, 1, 64)
        s = sin.view(1, t_img, 1, 64)
        t_ref[:, t_txt:] = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)

    # Unfused BF16 reference (baseline behavior).
    q_bf = F.layer_norm(qkv[..., :d].view(b, t, h, dh), (dh,), eps=eps).bfloat16()
    img_bf = q_bf[:, t_txt:].float()
    x1, x2 = img_bf[..., :64], img_bf[..., 64:]
    c = cos.view(1, t_img, 1, 64)
    s = sin.view(1, t_img, 1, 64)
    q_bf[:, t_txt:] = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).bfloat16()

    assert torch.equal(v_out, qkv[..., 2 * d :].contiguous().view(b, t, h, dh))
    cuda_err = (q_out.float() - q_ref).abs()
    bf_err = (q_bf.float() - q_ref).abs()
    assert cuda_err.mean().item() <= bf_err.mean().item()
    assert cuda_err.max().item() <= bf_err.max().item()


@requires_sm90
@pytest.mark.parametrize(
    ("b", "t_txt", "t_img"), [(1, 1, 1024), (1, 32, 4096), (2, 8, 1024)]
)
def test_glm_sm90_dual_stream_norms_match_fp32_oracle(
    b: int, t_txt: int, t_img: int
) -> None:
    torch.manual_seed(1)
    d = 4096
    t = t_txt + t_img
    eps = 1e-5

    x = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16) * 0.5
    res = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16) * 0.5
    g_i, sc_i, sh_i = [
        torch.randn(b, d, device="cuda", dtype=torch.bfloat16) * 0.2 for _ in range(3)
    ]
    g_t, sc_t, sh_t = [
        torch.randn(b, d, device="cuda", dtype=torch.bfloat16) * 0.2 for _ in range(3)
    ]

    # 1. LN + modulate only
    ln_out = glm_sm90_dual_stream_ln_modulate(x, sc_i, sh_i, sc_t, sh_t, t_txt, eps)
    ln_ref = torch.cat(
        [
            F.layer_norm(x[:, :t_txt].float(), (d,), eps=eps)
            * (1.0 + sc_t.unsqueeze(1).float())
            + sh_t.unsqueeze(1).float(),
            F.layer_norm(x[:, t_txt:].float(), (d,), eps=eps)
            * (1.0 + sc_i.unsqueeze(1).float())
            + sh_i.unsqueeze(1).float(),
        ],
        dim=1,
    )
    assert (ln_out.float() - ln_ref).abs().max().item() < 0.03
    assert (ln_out.float() - ln_ref).abs().mean().item() < 3e-3

    # 2. ResNorm + modulate (joint & split must be bit-identical!)
    norm_o, res_o = glm_sm90_dual_stream_resnorm_modulate(
        x, res, g_i, sc_i, sh_i, g_t, sc_t, sh_t, t_txt, eps
    )
    norm_sp, res_sp = glm_sm90_dual_stream_resnorm_modulate_split(
        x[:, t_txt:].contiguous(),
        x[:, :t_txt].contiguous(),
        res,
        g_i,
        sc_i,
        sh_i,
        g_t,
        sc_t,
        sh_t,
        t_txt,
        eps,
    )
    assert torch.equal(norm_o, norm_sp)
    assert torch.equal(res_o, res_sp)

    r_ref = torch.cat(
        [
            res[:, :t_txt].float() + g_t.unsqueeze(1).float() * x[:, :t_txt].float(),
            res[:, t_txt:].float() + g_i.unsqueeze(1).float() * x[:, t_txt:].float(),
        ],
        dim=1,
    )
    n_ref = torch.cat(
        [
            F.layer_norm(r_ref[:, :t_txt], (d,), eps=eps)
            * (1.0 + sc_t.unsqueeze(1).float())
            + sh_t.unsqueeze(1).float(),
            F.layer_norm(r_ref[:, t_txt:], (d,), eps=eps)
            * (1.0 + sc_i.unsqueeze(1).float())
            + sh_i.unsqueeze(1).float(),
        ],
        dim=1,
    )
    assert (res_o.float() - r_ref).abs().max().item() < 0.02
    assert (norm_o.float() - n_ref).abs().max().item() < 0.03


@requires_sm90_quack
def test_glm_sm90_quack_ops_and_cuda_graph() -> None:
    torch.manual_seed(2)
    x_qkv = torch.randn(1, 4097, 4096, device="cuda", dtype=torch.bfloat16) * 0.5
    w_qkv = torch.randn(12288, 4096, device="cuda", dtype=torch.bfloat16) * 0.02
    b_qkv = torch.randn(12288, device="cuda", dtype=torch.bfloat16) * 0.02

    x_ff = torch.randn(1, 4096, 4096, device="cuda", dtype=torch.bfloat16) * 0.5
    w_ff = torch.randn(16384, 4096, device="cuda", dtype=torch.bfloat16) * 0.02
    b_ff = torch.randn(16384, device="cuda", dtype=torch.bfloat16) * 0.02

    assert can_use_glm_sm90_quack_packed_qkv(x_qkv, w_qkv, b_qkv)
    lin_ff = torch.nn.Linear(
        4096, 16384, bias=True, device="cuda", dtype=torch.bfloat16
    )
    assert can_use_glm_sm90_quack_linear_gelu(lin_ff, x_ff)
    assert not can_use_glm_sm90_quack_linear_gelu(
        lin_ff, torch.empty(1, 1024, 4096, device="cuda", dtype=torch.bfloat16)
    )

    eager_qkv = glm_sm90_quack_packed_qkv(x_qkv, w_qkv, b_qkv)
    eager_ff = glm_sm90_quack_linear_gelu(x_ff, w_ff, b_ff)
    assert torch.equal(eager_qkv, F.linear(x_qkv, w_qkv, b_qkv))

    ref_ff = F.gelu(
        F.linear(x_ff.float(), w_ff.float(), b_ff.float()), approximate="tanh"
    )
    assert (eager_ff.float() - ref_ff).abs().max().item() < 0.03

    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_qkv = glm_sm90_quack_packed_qkv(x_qkv, w_qkv, b_qkv)
        g_ff = glm_sm90_quack_linear_gelu(x_ff, w_ff, b_ff)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_qkv, eager_qkv)
    assert torch.equal(g_ff, eager_ff)


@requires_sm90
def test_glm_sm90_two_block_parity_and_exact_gate() -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29577")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    from sglang.multimodal_gen.configs.models.dits.glmimage import GlmImageDitConfig
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        maybe_init_distributed_environment_and_model_parallel,
    )
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )
    from sglang.multimodal_gen.runtime.models.dits.glm_image import (
        GlmImageTransformer2DModel,
    )
    from sglang.multimodal_gen.runtime.server_args import (
        ServerArgs,
        get_global_server_args,
        set_global_server_args,
    )

    maybe_init_distributed_environment_and_model_parallel(1, 1)
    try:
        get_global_server_args()
    except ValueError:
        set_global_server_args(ServerArgs(model_path="zai-org/GLM-Image"))

    cfg = GlmImageDitConfig()
    cfg.arch_config.num_layers = 2
    cfg.arch_config.num_attention_heads = 32
    cfg.arch_config.attention_head_dim = 128

    torch.manual_seed(7)
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda"):
        model = GlmImageTransformer2DModel(config=cfg, hf_config={}).eval()
    torch.set_default_dtype(torch.float32)
    for name, p in model.named_parameters():
        with torch.no_grad():
            if "norm" in name and p.ndim == 1:
                p.fill_(1.0)
            else:
                p.normal_(0.0, 0.02)
    model.post_load_weights()

    hs = torch.randn(1, 16, 128, 128, device="cuda", dtype=torch.bfloat16) * 0.25
    ehs = [torch.randn(1, 1, 1472, device="cuda", dtype=torch.bfloat16) * 0.25]
    prior_id = torch.randint(0, 16384, (1, 4096), device="cuda", dtype=torch.long)
    prior_drop = torch.zeros(1, 4096, device="cuda", dtype=torch.bool)
    ts = torch.tensor([500.0], device="cuda", dtype=torch.float32)
    target_size = torch.tensor([[1024.0, 1024.0]], device="cuda", dtype=torch.bfloat16)
    crop = torch.zeros(1, 2, device="cuda", dtype=torch.bfloat16)

    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        GLM_IMAGE_SM90_FUSIONS.unmount(model)
        out_exact_before = model(hs, ehs, prior_id, prior_drop, ts, target_size, crop)

        assert GLM_IMAGE_SM90_FUSIONS.mount(model)
        out_lossless = model(hs, ehs, prior_id, prior_drop, ts, target_size, crop)

        GLM_IMAGE_SM90_FUSIONS.unmount(model)
        out_exact_after = model(hs, ehs, prior_id, prior_drop, ts, target_size, crop)

    assert torch.equal(out_exact_before, out_exact_after)
    cos = F.cosine_similarity(
        out_lossless.float().flatten(), out_exact_before.float().flatten(), dim=0
    ).item()
    assert cos > 0.9999


@pytest.mark.skipif(not _is_sm90_cuda(), reason="SM90 Hopper CUDA required")
def test_glm_sm90_repeated_determinism():
    """Guard against shared-memory WAR races across repeated launches."""
    from sglang.kernels.ops.diffusion import (
        glm_sm90_dual_stream_ln_modulate,
        glm_sm90_dual_stream_resnorm_modulate,
        glm_sm90_dual_stream_resnorm_modulate_split,
    )

    torch.manual_seed(123)
    b, t_txt, t_img, d = 1, 1, 4096, 4096
    x = torch.randn(b, t_txt + t_img, d, device="cuda", dtype=torch.bfloat16) * 0.5
    res = torch.randn_like(x) * 0.5
    g_i = torch.randn(b, d, device="cuda", dtype=torch.bfloat16) * 0.1
    s_i = torch.randn(b, d, device="cuda", dtype=torch.bfloat16) * 0.1
    sh_i = torch.randn(b, d, device="cuda", dtype=torch.bfloat16) * 0.1
    g_t = torch.randn(b, d, device="cuda", dtype=torch.bfloat16) * 0.1
    s_t = torch.randn(b, d, device="cuda", dtype=torch.bfloat16) * 0.1
    sh_t = torch.randn(b, d, device="cuda", dtype=torch.bfloat16) * 0.1

    ref_ln = glm_sm90_dual_stream_ln_modulate(x, s_i, sh_i, s_t, sh_t, t_txt, 1e-5)
    ref_rn, ref_res = glm_sm90_dual_stream_resnorm_modulate(
        x, res, g_i, s_i, sh_i, g_t, s_t, sh_t, t_txt, 1e-5
    )
    x_img = x[:, t_txt:].contiguous()
    x_txt = x[:, :t_txt].contiguous()
    ref_sp, ref_sp_res = glm_sm90_dual_stream_resnorm_modulate_split(
        x_img, x_txt, res, g_i, s_i, sh_i, g_t, s_t, sh_t, t_txt, 1e-5
    )
    assert torch.equal(ref_rn, ref_sp)
    assert torch.equal(ref_res, ref_sp_res)
    for _ in range(25):
        cur_ln = glm_sm90_dual_stream_ln_modulate(x, s_i, sh_i, s_t, sh_t, t_txt, 1e-5)
        cur_rn, cur_res = glm_sm90_dual_stream_resnorm_modulate(
            x, res, g_i, s_i, sh_i, g_t, s_t, sh_t, t_txt, 1e-5
        )
        cur_sp, cur_sp_res = glm_sm90_dual_stream_resnorm_modulate_split(
            x_img, x_txt, res, g_i, s_i, sh_i, g_t, s_t, sh_t, t_txt, 1e-5
        )
        assert torch.equal(ref_ln, cur_ln)
        assert torch.equal(ref_rn, cur_rn)
        assert torch.equal(ref_res, cur_res)
        assert torch.equal(ref_sp, cur_sp)
        assert torch.equal(ref_sp_res, cur_sp_res)
