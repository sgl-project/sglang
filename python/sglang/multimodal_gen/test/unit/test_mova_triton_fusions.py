# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MOVA fused DiT/bridge Triton kernels and quality-gated fusions."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_GELU,
    MOVA_FUSED_OPS,
    can_use_mova_fused_norm,
    can_use_mova_rmsnorm_neox_rope,
    mova_gated_residual_layernorm,
    mova_mul_add,
    mova_rmsnorm_neox_rope_,
)
from sglang.multimodal_gen.configs.models.bridges.mova_dual_tower import (
    MOVADualTowerArchConfig,
    MOVADualTowerConfig,
)
from sglang.multimodal_gen.configs.models.dits.mova_audio import (
    MOVAAudioArchConfig,
    MOVAAudioConfig,
)
from sglang.multimodal_gen.configs.models.dits.mova_video import (
    MOVAVideoArchConfig,
    MOVAVideoConfig,
)
from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
    apply_flashinfer_rope_qk_inplace,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.bridges.mova_dual_tower import (
    DualTowerConditionalBridge,
)
from sglang.multimodal_gen.runtime.models.dits.mova_audio_dit import WanAudioModel
from sglang.multimodal_gen.runtime.models.dits.mova_video_dit import (
    _MOVAGELUMLP,
    WanModel,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    toggle_quality_fusions,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.mova import (
    MOVADenoisingStage,
)
from sglang.multimodal_gen.test.unit.host_sync_guard import tiny_dit_runtime

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="MOVA Triton kernels require CUDA"
)


@requires_cuda
@pytest.mark.parametrize("dim", [128, 1536, 5120])
@pytest.mark.parametrize(
    "gate_kind", ["broadcast", "per_token", "scalar_one", "scalar_half", "tensor_1"]
)
@torch.no_grad()
def test_mova_gated_residual_layernorm_affine_vs_fp64_oracle(dim: int, gate_kind: str):
    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    b, s = 2, 37
    res = torch.randn(b, s, dim, device=device, dtype=dtype)
    x = torch.randn(b, s, dim, device=device, dtype=dtype)
    ln = nn.LayerNorm(dim, eps=1e-6).to(device=device, dtype=dtype)
    nn.init.normal_(ln.weight, mean=1.0, std=0.1)
    nn.init.normal_(ln.bias, mean=0.0, std=0.1)

    if gate_kind == "broadcast":
        gate = torch.randn(b, 1, dim, device=device, dtype=dtype)
        g64 = gate.double()
        eager_res = res + gate * x
    elif gate_kind == "per_token":
        gate = torch.randn(b, s, dim, device=device, dtype=dtype)
        g64 = gate.double()
        eager_res = res + gate * x
    elif gate_kind == "scalar_one":
        gate = None
        g64 = 1.0
        eager_res = res + x
    elif gate_kind == "scalar_half":
        gate = 0.5
        g64 = 0.5
        eager_res = res + x * 0.5
    else:
        gate = torch.tensor([0.75], device=device, dtype=torch.float32)
        g64 = gate.double()
        eager_res = (res + x * gate).to(dtype)

    assert can_use_mova_fused_norm(res, x)
    y_fused, r_fused = mova_gated_residual_layernorm(
        res, x, gate, ln.weight, ln.bias, None, None, 1e-6
    )
    y_eager = ln(eager_res)

    r64 = res.double() + g64 * x.double()
    m64 = r64.mean(dim=-1, keepdim=True)
    v64 = ((r64 - m64) ** 2).mean(dim=-1, keepdim=True)
    y64 = (r64 - m64) * torch.rsqrt(v64 + 1e-6) * ln.weight.double() + ln.bias.double()

    fused_r_rms = (r_fused.double() - r64).pow(2).mean().sqrt().item()
    eager_r_rms = (eager_res.double() - r64).pow(2).mean().sqrt().item()
    fused_y_rms = (y_fused.double() - y64).pow(2).mean().sqrt().item()
    eager_y_rms = (y_eager.double() - y64).pow(2).mean().sqrt().item()

    assert fused_r_rms <= eager_r_rms * 1.05 + 1e-6
    assert fused_y_rms <= eager_y_rms * 1.05 + 1e-6
    torch.testing.assert_close(y_fused, y_eager, rtol=2e-2, atol=4e-2)


@requires_cuda
@pytest.mark.parametrize("dim", [128, 1536, 5120])
@pytest.mark.parametrize("has_seq", [False, True])
@torch.no_grad()
def test_mova_gated_residual_layernorm_scale_shift_vs_fp64_oracle(
    dim: int, has_seq: bool
):
    torch.manual_seed(1)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    b, s = 2, 29
    res = torch.randn(b, s, dim, device=device, dtype=dtype)
    x = torch.randn(b, s, dim, device=device, dtype=dtype)
    mod_shape = (b, s, dim) if has_seq else (b, 1, dim)
    gate = torch.randn(*mod_shape, device=device, dtype=dtype)
    scale = torch.randn(*mod_shape, device=device, dtype=dtype)
    shift = torch.randn(*mod_shape, device=device, dtype=dtype)

    y_fused, r_fused = mova_gated_residual_layernorm(
        res, x, gate, None, None, scale, shift, 1e-6
    )

    r64 = res.double() + gate.double() * x.double()
    m64 = r64.mean(dim=-1, keepdim=True)
    v64 = ((r64 - m64) ** 2).mean(dim=-1, keepdim=True)
    y64 = (r64 - m64) * torch.rsqrt(v64 + 1e-6) * (
        1.0 + scale.double()
    ) + shift.double()

    y_rms = (y_fused.double() - y64).pow(2).mean().sqrt().item()
    assert y_rms < 5e-3
    torch.testing.assert_close(r_fused, r64.to(dtype), rtol=1e-2, atol=2e-2)


@requires_cuda
@pytest.mark.parametrize("dim,num_heads", [(128, 1), (1536, 12), (5120, 40)])
@torch.no_grad()
def test_mova_rmsnorm_neox_rope_vs_fp64_oracle(dim: int, num_heads: int):
    torch.manual_seed(2)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    b, s, head_dim = 2, 65, 128
    x0 = torch.randn(b, s, dim, device=device, dtype=dtype)
    norm = RMSNorm(dim, eps=1e-6).to(device=device, dtype=dtype)
    nn.init.normal_(norm.weight, mean=1.0, std=0.1)
    angles = torch.randn(s, head_dim // 2, device=device, dtype=torch.float32)
    cos_sin = torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()

    assert can_use_mova_rmsnorm_neox_rope(x0, norm.weight, cos_sin, head_dim)

    # Eager reference (with redundant clone as in baseline bridge)
    qn = norm(x0).view(b, s, num_heads, head_dim)
    q_ref, _ = apply_flashinfer_rope_qk_inplace(qn, qn.clone(), cos_sin, is_neox=True)
    q_ref = q_ref.view(b, s, dim)

    # Fused single-tensor in-place kernel
    q_fused = x0.clone()
    mova_rmsnorm_neox_rope_(q_fused, norm.weight, cos_sin, 1e-6, head_dim)

    # FP64 oracle
    xf = x0.double()
    xn = (
        xf
        * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)
        * norm.weight.double()
    ).view(b, s, num_heads, head_dim)
    c64 = cos_sin[:, : head_dim // 2].double().view(1, s, 1, head_dim // 2)
    s64 = cos_sin[:, head_dim // 2 :].double().view(1, s, 1, head_dim // 2)
    q64 = torch.cat(
        [
            xn[..., : head_dim // 2] * c64 - xn[..., head_dim // 2 :] * s64,
            xn[..., head_dim // 2 :] * c64 + xn[..., : head_dim // 2] * s64,
        ],
        dim=-1,
    ).view(b, s, dim)

    ref_rms = (q_ref.double() - q64).pow(2).mean().sqrt().item()
    fused_rms = (q_fused.double() - q64).pow(2).mean().sqrt().item()
    assert fused_rms <= ref_rms * 1.05 + 1e-6
    torch.testing.assert_close(q_fused, q_ref, rtol=2e-2, atol=2e-2)


@requires_cuda
@pytest.mark.parametrize("dim", [128, 1536, 5120])
@torch.no_grad()
def test_mova_mul_add_matches_reference(dim: int):
    torch.manual_seed(3)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    res = torch.randn(2, 41, dim, device=device, dtype=dtype)
    x = torch.randn(2, 41, dim, device=device, dtype=dtype)
    gate = torch.randn(2, 1, dim, device=device, dtype=dtype)
    out = mova_mul_add(res, x, gate)
    ref = (res.float() + gate.float() * x.float()).to(dtype)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@requires_cuda
@pytest.mark.usefixtures("single_process_model_parallel")
@torch.no_grad()
def test_mova_gelu_mlp_mounts_fused_linear_gelu():
    torch.manual_seed(4)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    mlp = _MOVAGELUMLP(256, 512).to(device=device, dtype=dtype)
    for p in mlp.parameters():
        p.normal_(0.0, 0.02)
    x = torch.randn(2, 32, 256, device=device, dtype=dtype)

    toggle_quality_fusions([mlp], "exact")
    assert not FUSED_LINEAR_GELU.is_enabled(mlp)
    out_exact = mlp(x)

    toggle_quality_fusions([mlp], "lossless")
    assert FUSED_LINEAR_GELU.is_enabled(mlp)
    out_lossless = mlp(x)

    torch.testing.assert_close(out_lossless, out_exact, rtol=2e-2, atol=2e-2)


@requires_cuda
@pytest.mark.usefixtures("single_process_model_parallel")
@torch.no_grad()
def test_mova_dual_tower_exact_vs_lossless_parity():
    device = torch.device("cuda")
    dtype = torch.bfloat16
    with tiny_dit_runtime(dtype), set_forward_context(0, None, quality="exact"):
        torch.manual_seed(5)
        tower = dict(dim=256, ffn_dim=512, text_dim=64, freq_dim=32, num_heads=2)
        video_dit = WanModel(
            MOVAVideoConfig(
                arch_config=MOVAVideoArchConfig(
                    in_dim=4,
                    out_dim=4,
                    num_layers=4,
                    require_vae_embedding=False,
                    **tower,
                )
            ),
            hf_config={},
        )
        audio_dit = WanAudioModel(
            MOVAAudioConfig(
                arch_config=MOVAAudioArchConfig(
                    in_dim=8, out_dim=8, num_layers=2, patch_size=(1,), **tower
                )
            ),
            hf_config={},
        )
        bridge = DualTowerConditionalBridge(
            MOVADualTowerConfig(
                arch_config=MOVADualTowerArchConfig(
                    visual_layers=4,
                    audio_layers=2,
                    visual_hidden_dim=256,
                    audio_hidden_dim=256,
                    head_dim=128,
                )
            )
        )
        for m in (video_dit, audio_dit, bridge):
            m.to(device=device, dtype=dtype)
            for p in m.parameters():
                p.normal_(0.0, 0.02)

        stage = MOVADenoisingStage(
            video_dit=video_dit,
            video_dit_2=None,
            audio_dit=audio_dit,
            dual_tower_bridge=bridge,
            scheduler=None,
        )
        visual = torch.randn(1, 4, 2, 4, 6, device=device, dtype=dtype)
        audio = torch.randn(1, 8, 12, device=device, dtype=dtype)
        context = torch.randn(1, 5, 64, device=device, dtype=dtype)
        tv = torch.tensor([500.0], device=device)
        ta = torch.tensor([500.0], device=device)

        toggle_quality_fusions([video_dit, audio_dit, bridge], "exact")
        assert not MOVA_FUSED_OPS.is_enabled(video_dit)
        v_exact_1, a_exact_1 = stage.inference_single_step(
            video_dit, visual, audio, None, context, tv, ta, 24.0
        )
        v_exact_2, a_exact_2 = stage.inference_single_step(
            video_dit, visual, audio, None, context, tv, ta, 24.0
        )
        assert torch.equal(v_exact_1, v_exact_2)
        assert torch.equal(a_exact_1, a_exact_2)

        toggle_quality_fusions([video_dit, audio_dit, bridge], "lossless")
        assert MOVA_FUSED_OPS.is_enabled(video_dit)
        assert MOVA_FUSED_OPS.is_enabled(bridge)
        with set_forward_context(0, None, quality="lossless"):
            v_lossless_1, a_lossless_1 = stage.inference_single_step(
                video_dit, visual, audio, None, context, tv, ta, 24.0
            )
            v_lossless_2, a_lossless_2 = stage.inference_single_step(
                video_dit, visual, audio, None, context, tv, ta, 24.0
            )
        assert torch.equal(v_lossless_1, v_lossless_2)
        assert torch.equal(a_lossless_1, a_lossless_2)
        torch.testing.assert_close(v_lossless_1, v_exact_1, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(a_lossless_1, a_exact_1, rtol=3e-2, atol=3e-2)
