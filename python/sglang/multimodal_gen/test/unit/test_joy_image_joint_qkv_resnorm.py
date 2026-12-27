# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sglang.kernels.ops import diffusion as diffusion_kernels
from sglang.kernels.ops.diffusion import BitExactFusionGate
from sglang.multimodal_gen.runtime.layers.layernorm import (
    LayerNormScaleShift,
    RMSNorm,
    apply_qk_norm_with_optional_rope,
)
from sglang.multimodal_gen.runtime.models.dits import joy_image

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA",
)


def _make_qkv_inputs(
    batch: int,
    img_tokens: int,
    txt_tokens: int,
    heads: int,
    dtype: torch.dtype,
    with_txt_rope: bool = False,
):
    head_dim = 128
    img_qkv = torch.randn(
        batch, img_tokens, 3, heads, head_dim, device="cuda", dtype=dtype
    )
    txt_qkv = torch.randn(
        batch, txt_tokens, 3, heads, head_dim, device="cuda", dtype=dtype
    )
    iq_norm = RMSNorm(head_dim, eps=1e-6).to(device="cuda", dtype=dtype)
    ik_norm = RMSNorm(head_dim, eps=1e-6).to(device="cuda", dtype=dtype)
    tq_norm = RMSNorm(head_dim, eps=1e-5).to(device="cuda", dtype=dtype)
    tk_norm = RMSNorm(head_dim, eps=1e-5).to(device="cuda", dtype=dtype)
    for norm in (iq_norm, ik_norm, tq_norm, tk_norm):
        norm.weight.data.normal_()
    img_angles = torch.randn(
        img_tokens, head_dim // 2, device="cuda", dtype=torch.float32
    )
    vis_cache = torch.cat((img_angles.cos(), img_angles.sin()), dim=-1).contiguous()
    txt_cache = None
    if with_txt_rope:
        txt_angles = torch.randn(
            txt_tokens, head_dim // 2, device="cuda", dtype=torch.float32
        )
        txt_cache = torch.cat((txt_angles.cos(), txt_angles.sin()), dim=-1).contiguous()
    return (
        img_qkv,
        txt_qkv,
        iq_norm,
        ik_norm,
        tq_norm,
        tk_norm,
        vis_cache,
        txt_cache,
    )


def _reference_joint_qkv(
    img_q,
    img_k,
    img_v,
    txt_q,
    txt_k,
    txt_v,
    iq_norm,
    ik_norm,
    tq_norm,
    tk_norm,
    vis_cache,
    txt_cache,
):
    q1, k1 = apply_qk_norm_with_optional_rope(
        q=img_q.contiguous(),
        k=img_k.contiguous(),
        q_norm=iq_norm,
        k_norm=ik_norm,
        head_dim=128,
        cos_sin_cache=vis_cache,
        freqs_complex=None,
        is_neox=False,
        allow_inplace=True,
    )
    q2, k2 = apply_qk_norm_with_optional_rope(
        q=txt_q.contiguous(),
        k=txt_k.contiguous(),
        q_norm=tq_norm,
        k_norm=tk_norm,
        head_dim=128,
        cos_sin_cache=txt_cache,
        freqs_complex=None,
        is_neox=False,
        allow_inplace=True,
    )
    return tuple(
        torch.cat((a, b), dim=1) for a, b in ((q1, q2), (k1, k2), (img_v, txt_v))
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("batch", "img_tokens", "txt_tokens", "heads", "with_txt_rope"),
    [
        (1, 257, 63, 32, False),
        (2, 129, 37, 16, False),
        (1, 65, 19, 15, False),
        (2, 96, 31, 16, True),
    ],
)
@torch.inference_mode()
def test_joy_joint_qkv_qknorm_rope_bit_exact_and_cudagraph(
    dtype, batch, img_tokens, txt_tokens, heads, with_txt_rope, monkeypatch
):
    torch.manual_seed(42)
    gate = BitExactFusionGate("test Joy joint QKV", per_signature=True)
    monkeypatch.setattr(joy_image, "_JOY_JOINT_QKV_QKNORM_ROPE", gate)
    (
        img_qkv,
        txt_qkv,
        iq_norm,
        ik_norm,
        tq_norm,
        tk_norm,
        vis_cache,
        txt_cache,
    ) = _make_qkv_inputs(batch, img_tokens, txt_tokens, heads, dtype, with_txt_rope)
    # Keep views into the packed inputs so replay observes the in-place updates.
    args = (
        *img_qkv.unbind(2),
        *txt_qkv.unbind(2),
        iq_norm,
        ik_norm,
        tq_norm,
        tk_norm,
        vis_cache,
        txt_cache,
    )
    pristine_i = img_qkv.clone()
    pristine_t = txt_qkv.clone()

    def check(outputs):
        for actual, expected in zip(outputs, _reference_joint_qkv(*args), strict=True):
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        assert torch.equal(img_qkv.view(torch.int16), pristine_i.view(torch.int16))
        assert torch.equal(txt_qkv.view(torch.int16), pristine_t.view(torch.int16))

    check(joy_image._joy_joint_qkv_qknorm_rope(*args, None, None))
    assert gate.verified_sigs and not gate.disabled

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = joy_image._joy_joint_qkv_qknorm_rope(*args, None, None)
    img_qkv.add_(0.125)
    txt_qkv.mul_(0.75)
    iq_norm.weight.mul_(1.125)
    tk_norm.weight.add_(0.25)
    vis_cache.neg_()
    if txt_cache is not None:
        txt_cache.neg_()
    pristine_i.copy_(img_qkv)
    pristine_t.copy_(txt_qkv)
    graph.replay()
    check(captured)


def test_joy_joint_qkv_grad_and_hook_fallback(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("grad or hooked input must use reference fallback")

    monkeypatch.setattr(diffusion_kernels, "fused_joint_qkv_qknorm_rope", unexpected)
    (
        img_qkv,
        txt_qkv,
        iq_norm,
        ik_norm,
        tq_norm,
        tk_norm,
        vis_cache,
        txt_cache,
    ) = _make_qkv_inputs(1, 32, 16, 4, torch.bfloat16, False)

    def project(image):
        return joy_image._joy_joint_qkv_qknorm_rope(
            *image.unbind(2),
            *txt_qkv.unbind(2),
            iq_norm,
            ik_norm,
            tq_norm,
            tk_norm,
            vis_cache,
            txt_cache,
            None,
            None,
        )

    with torch.enable_grad():
        image = img_qkv.clone().requires_grad_(True)
        jq, jk, jv = project(image)
        (jq.sum() + jk.sum() + jv.sum()).backward()
        assert image.grad is not None

    with iq_norm.register_forward_hook(lambda *_: None), torch.inference_mode():
        project(img_qkv)


@pytest.mark.parametrize(("batch", "tokens"), [(1, 256), (2, 128)])
@torch.inference_mode()
def test_joy_gated_residual_norm_bit_exact_and_cudagraph(batch, tokens, monkeypatch):
    dtype = torch.bfloat16
    torch.manual_seed(99)
    gate = BitExactFusionGate("test Joy resnorm", per_signature=True)
    monkeypatch.setattr(joy_image, "_JOY_RESIDUAL_NORM", gate)
    hidden = 4096
    res = torch.randn(batch, tokens, hidden, device="cuda", dtype=dtype)
    upd = torch.randn_like(res)
    mod_table = torch.randn(batch, 6, hidden, device="cuda", dtype=dtype)
    g = mod_table[:, 2]
    shift = mod_table[:, 3]
    scale = mod_table[:, 4]
    norm = LayerNormScaleShift(hidden, eps=1e-6, elementwise_affine=False).to("cuda")

    args = (res, upd, g, norm, shift, scale)

    def check(actual_res, actual_y):
        expected = joy_image.fused_add_gate(res, upd, g)
        y = norm(expected, shift=shift, scale=scale)
        assert torch.equal(actual_res.view(torch.int16), expected.view(torch.int16))
        assert torch.equal(actual_y.view(torch.int16), y.view(torch.int16))

    check(*joy_image._joy_gated_residual_norm(*args))
    assert gate.verified_sigs and not gate.disabled

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = joy_image._joy_gated_residual_norm(*args)
    res.add_(0.25)
    upd.mul_(0.5)
    mod_table.neg_()
    graph.replay()
    check(*captured)


def test_joy_gated_residual_norm_hook_and_grad_fallback(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("hooked or grad input must retain unfused fallback")

    monkeypatch.setattr(
        diffusion_kernels, "fused_scale_residual_norm_scale_shift", unexpected
    )
    hidden = 512
    res = torch.randn(1, 32, hidden, device="cuda", dtype=torch.bfloat16)
    upd = torch.randn_like(res)
    g = torch.randn(1, hidden, device="cuda", dtype=torch.bfloat16)
    shift = torch.randn_like(g)
    scale = torch.randn_like(g)
    norm = LayerNormScaleShift(hidden, eps=1e-6, elementwise_affine=False).to("cuda")

    called = []
    with (
        norm.register_forward_hook(lambda *_: called.append(True)),
        torch.inference_mode(),
    ):
        joy_image._joy_gated_residual_norm(res, upd, g, norm, shift, scale)
    assert called == [True]

    res_g = res.clone().requires_grad_(True)
    new_r, y = joy_image._joy_gated_residual_norm(res_g, upd, g, norm, shift, scale)
    (new_r.sum() + y.sum()).backward()
    assert res_g.grad is not None


@torch.inference_mode()
def test_joy_gated_residual_norm_fp16_uses_reference_fallback(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("fp16 gated residual norm must use reference fallback")

    monkeypatch.setattr(
        diffusion_kernels, "fused_scale_residual_norm_scale_shift", unexpected
    )
    hidden = 512
    res = torch.randn(1, 32, hidden, device="cuda", dtype=torch.float16)
    upd = torch.randn_like(res)
    g = torch.randn(1, hidden, device="cuda", dtype=torch.float16)
    shift = torch.randn_like(g)
    scale = torch.randn_like(g)
    norm = LayerNormScaleShift(hidden, eps=1e-6, elementwise_affine=False).to("cuda")
    ref_r = joy_image.fused_add_gate(res, upd, g)
    ref_y = norm(ref_r, shift=shift, scale=scale)
    opt_r, opt_y = joy_image._joy_gated_residual_norm(res, upd, g, norm, shift, scale)
    assert torch.equal(opt_r.view(torch.int16), ref_r.view(torch.int16))
    assert torch.equal(opt_y.view(torch.int16), ref_y.view(torch.int16))
