import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    LTX2_RMS_NORM_MODULATE,
    can_use_ltx2_gated_resnorm,
    can_use_ltx2_gated_resnorm_modulate,
    can_use_ltx2_res_rmsnorm_dual_modulate,
    ltx2_gated_resnorm,
    ltx2_gated_resnorm_modulate,
    ltx2_res_rmsnorm_dual_modulate,
    residual_gate_add,
)
from sglang.multimodal_gen.configs.models.dits.ltx_2 import (
    LTX2ArchConfig,
    LTX2Config,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    set_forward_context,
)
from sglang.multimodal_gen.runtime.models.dits.ltx_2 import (
    LTX2VideoTransformer3DModel,
)

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")
requires_cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.version.hip is None),
    reason="requires NVIDIA CUDA",
)


def _fp64_rmsnorm(x64: torch.Tensor, eps: float) -> torch.Tensor:
    return x64 * torch.rsqrt(x64.pow(2).mean(dim=-1, keepdim=True) + eps)


@requires_cuda
@pytest.mark.parametrize("hidden", [2048, 4096])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("per_token", [False, True])
@torch.no_grad()
def test_ltx2_resnorm_kernels_bitexact_residual_and_fp64_oracle(
    hidden: int, batch: int, per_token: bool
):
    torch.manual_seed(42 + hidden + batch + int(per_token))
    tokens = 67
    eps = 1e-6
    residual = torch.randn(batch, tokens, hidden, device="cuda", dtype=torch.bfloat16)
    update = (
        torch.randn(batch, tokens, hidden, device="cuda", dtype=torch.bfloat16) * 0.25
    )

    if per_token:
        gate = (
            torch.randn(batch, tokens, hidden, device="cuda", dtype=torch.bfloat16)
            * 0.5
        )
        s1 = (
            torch.randn(batch, tokens, hidden, device="cuda", dtype=torch.bfloat16)
            * 0.2
        )
        sh1 = (
            torch.randn(batch, tokens, hidden, device="cuda", dtype=torch.bfloat16)
            * 0.2
        )
        s2 = (
            torch.randn(batch, tokens, hidden, device="cuda", dtype=torch.bfloat16)
            * 0.2
        )
        sh2 = (
            torch.randn(batch, tokens, hidden, device="cuda", dtype=torch.bfloat16)
            * 0.2
        )
    else:
        # Strided (B, 1, D) views from unbind, matching get_ada_values / fused_ada_values9
        table = (
            torch.randn(batch, 1, 5, hidden, device="cuda", dtype=torch.bfloat16) * 0.25
        )
        gate, s1, sh1, s2, sh2 = table.unbind(dim=2)

    assert can_use_ltx2_gated_resnorm(residual, update, gate)
    assert can_use_ltx2_gated_resnorm_modulate(residual, update, gate, s1, sh1)
    assert can_use_ltx2_res_rmsnorm_dual_modulate(
        residual, update, s1, sh1, s2, sh2, gate=None
    )
    assert can_use_ltx2_res_rmsnorm_dual_modulate(
        residual, update, s1, sh1, s2, sh2, gate=gate
    )

    ref_gated_res = residual_gate_add(residual, update, gate)
    ref_add_res = residual + update

    # 1. Site A: gated_resnorm
    res_a, norm_a = ltx2_gated_resnorm(residual, update, gate, eps)
    assert torch.equal(res_a, ref_gated_res)
    ref64_n = _fp64_rmsnorm(ref_gated_res.double(), eps)
    ref_bf16_n = F.rms_norm(ref_gated_res, (hidden,), eps=eps).double()
    rms_f = (norm_a.double() - ref64_n).pow(2).mean().sqrt().item()
    rms_r = (ref_bf16_n - ref64_n).pow(2).mean().sqrt().item()
    assert rms_f <= 1.5 * max(rms_r, 1e-6)

    # 2. Site C/D: gated_resnorm_modulate
    res_c, mod_c = ltx2_gated_resnorm_modulate(residual, update, gate, s1, sh1, eps)
    assert torch.equal(res_c, ref_gated_res)
    ref64_m1 = ref64_n * (1.0 + s1.double()) + sh1.double()
    ref_bf16_m1 = (
        F.rms_norm(ref_gated_res, (hidden,), eps=eps) * (1 + s1) + sh1
    ).double()
    rms_f = (mod_c.double() - ref64_m1).pow(2).mean().sqrt().item()
    rms_r = (ref_bf16_m1 - ref64_m1).pow(2).mean().sqrt().item()
    max_f = (mod_c.double() - ref64_m1).abs().max().item()
    max_r = (ref_bf16_m1 - ref64_m1).abs().max().item()
    assert rms_f <= 1.5 * max(rms_r, 1e-6)
    assert max_f <= 1.5 * max(max_r, 1e-6)

    # 3. Site B (ungated LTX-2): add_resnorm_dual_mod
    res_b, m1_b, m2_b = ltx2_res_rmsnorm_dual_modulate(
        residual, update, s1, sh1, s2, sh2, eps, gate=None
    )
    assert torch.equal(res_b, ref_add_res)
    ref64_nb = _fp64_rmsnorm(ref_add_res.double(), eps)
    for out, sc, sh in ((m1_b, s1, sh1), (m2_b, s2, sh2)):
        ref64_m = ref64_nb * (1.0 + sc.double()) + sh.double()
        ref_bf16_m = (
            F.rms_norm(ref_add_res, (hidden,), eps=eps) * (1 + sc) + sh
        ).double()
        assert (out.double() - ref64_m).pow(2).mean().sqrt().item() <= 1.5 * max(
            (ref_bf16_m - ref64_m).pow(2).mean().sqrt().item(), 1e-6
        )

    # 4. Site B (gated LTX-2.3): gated_resnorm_dual_mod
    res_bg, m1_bg, m2_bg = ltx2_res_rmsnorm_dual_modulate(
        residual, update, s1, sh1, s2, sh2, eps, gate=gate
    )
    assert torch.equal(res_bg, ref_gated_res)
    for out, sc, sh in ((m1_bg, s1, sh1), (m2_bg, s2, sh2)):
        ref64_m = ref64_n * (1.0 + sc.double()) + sh.double()
        ref_bf16_m = (
            F.rms_norm(ref_gated_res, (hidden,), eps=eps) * (1 + sc) + sh
        ).double()
        assert (out.double() - ref64_m).pow(2).mean().sqrt().item() <= 1.5 * max(
            (ref_bf16_m - ref64_m).pow(2).mean().sqrt().item(), 1e-6
        )


@requires_cuda
@torch.no_grad()
def test_ltx2_resnorm_guards_reject_unsupported_inputs():
    x_ok = torch.randn(2, 16, 4096, device="cuda", dtype=torch.bfloat16)
    g_ok = torch.randn(2, 1, 4096, device="cuda", dtype=torch.bfloat16)
    assert can_use_ltx2_gated_resnorm(x_ok, x_ok, g_ok)

    # Unsupported hidden dim
    x_512 = torch.randn(2, 16, 512, device="cuda", dtype=torch.bfloat16)
    g_512 = torch.randn(2, 1, 512, device="cuda", dtype=torch.bfloat16)
    assert not can_use_ltx2_gated_resnorm(x_512, x_512, g_512)

    # Non-contiguous activation
    x_nc = torch.randn(2, 4096, 16, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    assert not can_use_ltx2_gated_resnorm(x_nc, x_ok, g_ok)

    # FP32 / CPU
    assert not can_use_ltx2_gated_resnorm(x_ok.float(), x_ok.float(), g_ok.float())
    assert not can_use_ltx2_gated_resnorm(x_ok.cpu(), x_ok.cpu(), g_ok.cpu())


@requires_cuda
@pytest.mark.parametrize("cross_attention_adaln", [False, True])
@torch.no_grad()
def test_ltx2_model_resnorm_fusions_hooks_and_stg(cross_attention_adaln: bool):
    from sglang.multimodal_gen.runtime.server_args.server_args import (
        ServerArgs,
        set_global_server_args,
    )

    set_global_server_args(ServerArgs(model_path="dummy"))
    torch.manual_seed(0)
    arch = LTX2ArchConfig(
        num_layers=2,
        num_attention_heads=32,
        attention_head_dim=128,
        audio_num_attention_heads=32,
        audio_attention_head_dim=64,
        cross_attention_dim=4096,
        audio_cross_attention_dim=2048,
        caption_channels=128,
        in_channels=128,
        out_channels=128,
        audio_in_channels=128,
        audio_out_channels=128,
        cross_attention_adaln=cross_attention_adaln,
        rope_type="split",
    )
    cfg = LTX2Config(arch_config=arch)
    with torch.device("cuda"):
        torch.set_default_dtype(torch.bfloat16)
        model = LTX2VideoTransformer3DModel(cfg, hf_config={}).eval()
        torch.set_default_dtype(torch.float32)
    for param in model.parameters():
        param.normal_(0.0, 0.02)

    B, F_lat, H_lat, W_lat, A, T_txt = 2, 2, 2, 4, 8, 12
    V = F_lat * H_lat * W_lat
    x = torch.randn(B, V, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    ax = torch.randn(B, A, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    enc = torch.randn(B, T_txt, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    aenc = torch.randn(B, T_txt, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    t = torch.full((B,), 500.0, device="cuda", dtype=torch.float32)

    kwargs = dict(
        hidden_states=x,
        audio_hidden_states=ax,
        encoder_hidden_states=enc,
        audio_encoder_hidden_states=aenc,
        timestep=t,
        audio_timestep=t,
        num_frames=F_lat,
        height=H_lat,
        width=W_lat,
        fps=24.0,
        audio_num_frames=A,
        return_latents=False,
        return_dict=False,
    )
    if cross_attention_adaln:
        kwargs["prompt_timestep"] = t
        kwargs["audio_prompt_timestep"] = t

    with set_forward_context(current_timestep=0, attn_metadata=None):
        ref_v, ref_a = model(**kwargs)

        assert LTX2_RMS_NORM_MODULATE.mount(model)
        try:
            fused_v, fused_a = model(**kwargs)
            torch.testing.assert_close(fused_v, ref_v, atol=5e-2, rtol=5e-2)
            torch.testing.assert_close(fused_a, ref_a, atol=5e-2, rtol=5e-2)

            # Hook safety: forward hook sees materialized block-0 output and matches non-hooked output
            seen = []
            h = model.transformer_blocks[0].register_forward_hook(
                lambda _m, _i, out: seen.append((out[0].clone(), out[1].clone()))
            )
            try:
                hook_v, hook_a = model(**kwargs)
            finally:
                h.remove()
            assert len(seen) == 1
            torch.testing.assert_close(hook_v, fused_v, atol=5e-2, rtol=5e-2)
            torch.testing.assert_close(hook_a, fused_a, atol=5e-2, rtol=5e-2)

            # STG capture compatibility
            stg_out = model(**kwargs, ltx2_stg_capture_block=1)
            assert len(stg_out) == 3
            torch.testing.assert_close(stg_out[0], fused_v, atol=5e-2, rtol=5e-2)
            assert torch.equal(stg_out[2][0], seen[0][0])
        finally:
            LTX2_RMS_NORM_MODULATE.unmount(model)
