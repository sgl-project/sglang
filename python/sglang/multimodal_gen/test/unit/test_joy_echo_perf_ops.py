"""Unit tests for JoyEcho block-diagonal varlen, memory caching, lazy PIL, and 2-segment piecewise AdaLN."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import (
    DynamicCudnnSDPAImpl,
)
from sglang.multimodal_gen.runtime.layers.attention.layer import (
    _maybe_forward_block_diag_varlen,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context,
    set_forward_context,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.joy_echo.denoising import (
    JoyEchoDMDDenoisingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.joy_echo.memory import (
    MemoryEntry,
    PairedAudioVideoMemoryBank,
    _LazyVideoFrameSequence,
    build_memory_self_attention_block_mask,
    build_memory_self_attention_varlen_spec,
    build_paired_memory_cross_mask,
    build_paired_memory_cross_varlen_spec,
    video_uint8_to_pil_frames,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.joy_echo.piecewise_modulate import (
    expand_piecewise_mod,
    piecewise_gated_resnorm,
    piecewise_gated_resnorm_modulate,
    piecewise_modulate,
    piecewise_res_rmsnorm_dual_modulate,
    piecewise_residual_gate_add,
    piecewise_rms_norm_modulate,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.denoising import (
    LTX2ModelInputs,
)


def _spec_to_bool_mask(spec, batch_size: int, q_len: int, k_len: int) -> torch.Tensor:
    mask = torch.zeros(batch_size, q_len, k_len, dtype=torch.bool)
    q_bounds = spec.cu_seqlens_q_host
    k_bounds = spec.cu_seqlens_k_host
    assert len(q_bounds) == len(k_bounds)
    for qs, qe, ks, ke in zip(
        q_bounds[:-1], q_bounds[1:], k_bounds[:-1], k_bounds[1:], strict=True
    ):
        b = qs // q_len
        assert (qe - 1) // q_len == b
        assert ks // k_len == b and (ke - 1) // k_len == b
        mask[b, qs - b * q_len : qe - b * q_len, ks - b * k_len : ke - b * k_len] = True
    return mask


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("num_slots", [1, 3, 7])
def test_paired_cross_and_audio_self_varlen_specs_match_masks(num_slots: int) -> None:
    device = torch.device("cuda")
    batch_size = 2
    mv = 390 * num_slots
    tv = 640
    ma = 96 * num_slots
    ta = 121
    segs = tuple(tuple([96] * num_slots) for _ in range(batch_size))

    a2v_mask = build_paired_memory_cross_mask(
        batch_size=batch_size,
        query_memory_seq_len=mv,
        query_target_seq_len=tv,
        kv_memory_seq_len=ma,
        kv_target_seq_len=ta,
        num_memory_slots=num_slots,
        device=device,
        kv_segment_lengths=segs,
    )
    a2v_spec = build_paired_memory_cross_varlen_spec(
        batch_size=batch_size,
        query_memory_seq_len=mv,
        query_target_seq_len=tv,
        kv_memory_seq_len=ma,
        kv_target_seq_len=ta,
        num_memory_slots=num_slots,
        device=device,
        kv_segment_lengths=segs,
    )
    assert a2v_spec is not None
    assert torch.equal(
        a2v_mask.cpu(), _spec_to_bool_mask(a2v_spec, batch_size, mv + tv, ma + ta)
    )

    v2a_mask = build_paired_memory_cross_mask(
        batch_size=batch_size,
        query_memory_seq_len=ma,
        query_target_seq_len=ta,
        kv_memory_seq_len=mv,
        kv_target_seq_len=tv,
        num_memory_slots=num_slots,
        device=device,
        query_segment_lengths=segs,
    )
    v2a_spec = build_paired_memory_cross_varlen_spec(
        batch_size=batch_size,
        query_memory_seq_len=ma,
        query_target_seq_len=ta,
        kv_memory_seq_len=mv,
        kv_target_seq_len=tv,
        num_memory_slots=num_slots,
        device=device,
        query_segment_lengths=segs,
    )
    assert v2a_spec is not None
    assert torch.equal(
        v2a_mask.cpu(), _spec_to_bool_mask(v2a_spec, batch_size, ma + ta, mv + tv)
    )

    aud_mask = build_memory_self_attention_block_mask(
        batch_size=batch_size,
        memory_seq_len=ma,
        target_seq_len=ta,
        device=device,
    )
    aud_spec = build_memory_self_attention_varlen_spec(
        batch_size=batch_size,
        memory_seq_len=ma,
        target_seq_len=ta,
        device=device,
    )
    assert aud_mask is not None and aud_spec is not None
    assert torch.equal(
        aud_mask.cpu(), _spec_to_bool_mask(aud_spec, batch_size, ma + ta, ma + ta)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_block_diag_varlen_dispatch_and_exact_gate() -> None:
    device = torch.device("cuda")
    mv, tv, ma, ta = 128, 256, 64, 96
    segs = ((64,),)
    a2v_mask = build_paired_memory_cross_mask(
        batch_size=1,
        query_memory_seq_len=mv,
        query_target_seq_len=tv,
        kv_memory_seq_len=ma,
        kv_target_seq_len=ta,
        num_memory_slots=1,
        device=device,
        kv_segment_lengths=segs,
    )
    a2v_spec = build_paired_memory_cross_varlen_spec(
        batch_size=1,
        query_memory_seq_len=mv,
        query_target_seq_len=tv,
        kv_memory_seq_len=ma,
        kv_target_seq_len=ta,
        num_memory_slots=1,
        device=device,
        kv_segment_lengths=segs,
    )
    assert a2v_spec is not None

    q = torch.randn(1, mv + tv, 8, 64, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, ma + ta, 8, 64, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, ma + ta, 8, 64, device=device, dtype=torch.bfloat16)
    impl = DynamicCudnnSDPAImpl(
        num_heads=8, head_size=64, causal=False, softmax_scale=64**-0.5
    )

    batch = Req(height=64, width=64)
    batch.extra["block_diag_varlen_masks"] = {(True, 1, mv + tv, ma + ta): a2v_spec}
    batch.sampling_params.quality = "exact"

    with set_forward_context(
        current_timestep=0, attn_metadata=None, forward_batch=batch, quality="exact"
    ):
        assert (
            _maybe_forward_block_diag_varlen(
                impl,
                is_cross_attention=True,
                q=q,
                k=k,
                v=v,
                attn_mask=a2v_mask,
                forward_context=get_forward_context(),
            )
            is None
        )

    batch.sampling_params.quality = "lossless"
    with set_forward_context(
        current_timestep=0, attn_metadata=None, forward_batch=batch, quality="lossless"
    ):
        out = _maybe_forward_block_diag_varlen(
            impl,
            is_cross_attention=True,
            q=q,
            k=k,
            v=v,
            attn_mask=a2v_mask,
            forward_context=get_forward_context(),
        )
    assert out is not None
    ref = F.scaled_dot_product_attention(
        q.double().transpose(1, 2),
        k.double().transpose(1, 2),
        v.double().transpose(1, 2),
        attn_mask=a2v_mask.unsqueeze(1),
    ).transpose(1, 2)
    rms_err = (out.double() - ref).pow(2).mean().sqrt().item()
    assert rms_err < 1e-3


def test_lazy_video_frame_sequence_is_bit_exact_and_lazy() -> None:
    rng = np.random.default_rng(7)
    video_f32 = torch.from_numpy(
        rng.uniform(-0.1, 1.1, size=(20, 16, 24, 3)).astype(np.float32)
    )
    eager_u8 = (video_f32.clamp(0, 1) * 255).to(torch.uint8)
    eager_pils = video_uint8_to_pil_frames(eager_u8)

    lazy = _LazyVideoFrameSequence(video_f32)
    assert len(lazy) == 20
    sliced = lazy[3:12]
    assert len(sliced) == 9
    for got, ref in zip(sliced, eager_pils[3:12], strict=True):
        assert isinstance(got, Image.Image)
        assert got.tobytes() == ref.tobytes()
    assert lazy[0].tobytes() == eager_pils[0].tobytes()
    assert lazy[-1].tobytes() == eager_pils[-1].tobytes()

    bank = PairedAudioVideoMemoryBank(max_size=4)
    audio = torch.zeros(1, 32, 8)
    meta = bank.save_memory_slot(
        lazy,
        audio,
        audio_window_size=16,
        video_clip_num_frames=5,
        audio_window_selection_mode="center",
    )
    assert meta["video_clip_length"] == 5
    entry = bank.memory[0]
    assert isinstance(entry, MemoryEntry)
    assert isinstance(entry.frame, list) and len(entry.frame) == 5
    start, end = meta["video_clip_start"], meta["video_clip_end"]
    for got, ref in zip(entry.frame, eager_pils[start:end], strict=True):
        assert got.tobytes() == ref.tobytes()


def test_extract_and_collapse_uniform_timesteps() -> None:
    t1d = torch.tensor([0.5, 0.25])
    assert torch.equal(
        JoyEchoDMDDenoisingStage._extract_uniform_scalar_timestep(t1d), t1d
    )

    t2d_exp = t1d.view(2, 1).expand(2, 16)
    assert torch.equal(
        JoyEchoDMDDenoisingStage._extract_uniform_scalar_timestep(t2d_exp), t1d
    )

    t3d_exp = t1d.view(2, 1, 1).expand(2, 16, 1)
    assert torch.equal(
        JoyEchoDMDDenoisingStage._extract_uniform_scalar_timestep(t3d_exp), t1d
    )

    t3d_nonuniform = torch.arange(32, dtype=torch.float32).view(2, 16, 1)
    assert (
        JoyEchoDMDDenoisingStage._extract_uniform_scalar_timestep(t3d_nonuniform)
        is None
    )

    dummy = torch.zeros(2, 16, 4)
    mi = LTX2ModelInputs(
        latent_model_input=dummy,
        audio_latent_model_input=dummy,
        audio_num_frames_latent=16,
        video_coords=dummy,
        audio_coords=dummy,
        timestep_video=t3d_exp,
        timestep_audio=t3d_nonuniform,
        prompt_timestep_video=None,
        prompt_timestep_audio=None,
        video_self_attention_mask=None,
        audio_self_attention_mask=None,
        a2v_cross_attention_mask=None,
        v2a_cross_attention_mask=None,
    )
    collapsed = JoyEchoDMDDenoisingStage._collapse_uniform_token_timesteps(mi)
    assert collapsed.timestep_video.shape == (2,)
    assert torch.equal(collapsed.timestep_video, t1d)
    assert collapsed.timestep_audio is t3d_nonuniform


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("batch_size,hidden", [(1, 4096), (2, 2048)])
def test_piecewise_modulate_triton_ops_match_fp64_oracle(
    batch_size: int, hidden: int
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(123)
    tokens, split = 193, 65
    eps = 1e-6

    x = torch.randn(batch_size, tokens, hidden, device=device, dtype=torch.bfloat16)
    u = torch.randn(batch_size, tokens, hidden, device=device, dtype=torch.bfloat16)
    ada = torch.randn(batch_size, 2, 9, hidden, device=device, dtype=torch.bfloat16)
    sh, sc, g, sh2, sc2, *_ = ada.unbind(2)

    g_f = expand_piecewise_mod(g, split, tokens)
    sc_f = expand_piecewise_mod(sc, split, tokens)
    sh_f = expand_piecewise_mod(sh, split, tokens)
    sc2_f = expand_piecewise_mod(sc2, split, tokens)
    sh2_f = expand_piecewise_mod(sh2, split, tokens)

    x64, u64 = x.double(), u.double()
    g64, sc64, sh64 = g_f.double(), sc_f.double(), sh_f.double()
    sc2_64, sh2_64 = sc2_f.double(), sh2_f.double()

    def rms(a: torch.Tensor, b: torch.Tensor) -> float:
        return (a.double() - b.double()).pow(2).mean().sqrt().item()

    # 1. piecewise_modulate
    got_mod = piecewise_modulate(x, sc, sh, split)
    ora_mod = x64 * (1.0 + sc64) + sh64
    assert rms(got_mod, ora_mod) <= rms(x * (1 + sc_f) + sh_f, ora_mod)

    # 2. piecewise_residual_gate_add
    got_rga = piecewise_residual_gate_add(x, u, g, split)
    ora_rga = x64 + u64 * g64
    assert rms(got_rga, ora_rga) <= rms(x + u * g_f, ora_rga)

    # 3. piecewise_rms_norm_modulate
    got_rnm = piecewise_rms_norm_modulate(x, sc, sh, split, eps)
    ora_xnorm = x64 * torch.rsqrt(x64.pow(2).mean(dim=-1, keepdim=True) + eps)
    ora_rnm = ora_xnorm * (1.0 + sc64) + sh64
    assert rms(got_rnm, ora_rnm) <= rms(
        F.rms_norm(x, (hidden,), eps=eps) * (1 + sc_f) + sh_f, ora_rnm
    )

    # 4. piecewise_gated_resnorm
    got_r, got_n = piecewise_gated_resnorm(x, u, g, split, eps)
    ora_res = x64 + u64 * g64
    ora_norm = ora_res * torch.rsqrt(ora_res.pow(2).mean(dim=-1, keepdim=True) + eps)
    assert rms(got_r, ora_res) < 5e-3
    assert rms(got_n, ora_norm) < 5e-3

    # 5. piecewise_gated_resnorm_modulate
    got_r2, got_m2 = piecewise_gated_resnorm_modulate(x, u, g, sc, sh, split, eps)
    ora_m2 = ora_norm * (1.0 + sc64) + sh64
    assert torch.equal(got_r2, got_r)
    assert rms(got_m2, ora_m2) < 6e-3

    # 6. piecewise_res_rmsnorm_dual_modulate (gated and ungated)
    got_rd, got_d1, got_d2 = piecewise_res_rmsnorm_dual_modulate(
        x, u, sc, sh, sc2, sh2, split, eps, gate=g
    )
    ora_d2 = ora_norm * (1.0 + sc2_64) + sh2_64
    assert torch.equal(got_rd, got_r)
    assert rms(got_d1, ora_m2) < 6e-3
    assert rms(got_d2, ora_d2) < 6e-3

    got_ru, got_u1, got_u2 = piecewise_res_rmsnorm_dual_modulate(
        x, u, sc, sh, sc2, sh2, split, eps, gate=None
    )
    ora_ru = x64 + u64
    ora_un = ora_ru * torch.rsqrt(ora_ru.pow(2).mean(dim=-1, keepdim=True) + eps)
    assert rms(got_ru, ora_ru) < 5e-3
    assert rms(got_u1, ora_un * (1.0 + sc64) + sh64) < 6e-3
    assert rms(got_u2, ora_un * (1.0 + sc2_64) + sh2_64) < 6e-3


def test_piecewise_modulate_cpu_fallback() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 10, 16)
    u = torch.randn(1, 10, 16)
    g = torch.randn(1, 2, 16)
    sc = torch.randn(1, 2, 16)
    sh = torch.randn(1, 2, 16)
    sc2 = torch.randn(1, 2, 16)
    sh2 = torch.randn(1, 2, 16)
    split = 4
    r, m1, m2 = piecewise_res_rmsnorm_dual_modulate(
        x, u, sc, sh, sc2, sh2, split, 1e-6, gate=g
    )
    ref_r = x + u * expand_piecewise_mod(g, split, 10)
    ref_n = F.rms_norm(ref_r, (16,), eps=1e-6)
    assert torch.allclose(r, ref_r, atol=1e-5)
    assert torch.allclose(
        m1,
        ref_n * (1 + expand_piecewise_mod(sc, split, 10))
        + expand_piecewise_mod(sh, split, 10),
        atol=1e-5,
    )
    assert torch.allclose(
        m2,
        ref_n * (1 + expand_piecewise_mod(sc2, split, 10))
        + expand_piecewise_mod(sh2, split, 10),
        atol=1e-5,
    )
