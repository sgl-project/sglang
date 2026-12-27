# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_GELU,
    LONGLIVE2_FUSED_OPS,
    longlive2_ca_res_ln_modulate,
    longlive2_ln_modulate,
    longlive2_qkv_rmsnorm_rope,
    longlive2_res_gate_ln_modulate,
    longlive2_res_gate_ln_modulate_final,
    longlive2_sa_res_gate_affine_ln,
)
from sglang.multimodal_gen.configs.models.dits.longlive2 import (
    LongLive2ArchConfig,
    LongLive2VideoConfig,
)
from sglang.multimodal_gen.configs.sample.longlive2 import LongLive2SamplingParams
from sglang.multimodal_gen.runtime.layers.kvcache.causal_attention_cache import (
    CausalSelfAttentionKVCache,
    CrossAttentionKVCache,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.longlive2 import (
    LongLive2Transformer3DModel,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    toggle_quality_fusions,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for LongLive-2.0 Triton kernels",
)


def _rms_err(a: torch.Tensor, ref_f64: torch.Tensor) -> float:
    return float((a.double() - ref_f64).square().mean().sqrt().item())


def _expand_per_frame(param_bf1d: torch.Tensor, frame_seqlen: int) -> torch.Tensor:
    # param_bf1d: [B, F, 1, D] -> [B, F * frame_seqlen, D]
    return param_bf1d.expand(-1, -1, frame_seqlen, -1).flatten(1, 2)


@pytest.mark.parametrize("batch", [1, 2])
@torch.no_grad()
def test_longlive2_norm_modulate_kernels_fp64_oracle(batch):
    torch.manual_seed(10)
    num_frames, frame_seqlen, dim = 4, 16, 3072
    seq_len = num_frames * frame_seqlen

    x = torch.randn(batch, seq_len, dim, device="cuda", dtype=torch.bfloat16)
    upd = torch.randn(batch, seq_len, dim, device="cuda", dtype=torch.bfloat16) * 0.2
    ca = torch.randn(batch, seq_len, dim, device="cuda", dtype=torch.bfloat16) * 0.2
    t1 = torch.randn(1, 6, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    t2 = torch.randn(1, 6, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    t_final = torch.randn(1, 2, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    temb = (
        torch.randn(batch, num_frames, 6, dim, device="cuda", dtype=torch.float32) * 0.1
    )
    final_temb = (
        torch.randn(batch, num_frames, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    )
    nw = torch.randn(dim, device="cuda", dtype=torch.float32) * 0.2 + 1.0
    nb = torch.randn(dim, device="cuda", dtype=torch.float32) * 0.1

    def modulate(states, shift, scale):
        norm = F.layer_norm(states.double(), (dim,), eps=1e-6)
        return norm * (
            1.0 + _expand_per_frame(scale, frame_seqlen)
        ) + _expand_per_frame(shift, frame_seqlen)

    f_ln = longlive2_ln_modulate(x, t1, temb, num_frames=num_frames, eps=1e-6)
    e1 = t1.double().unsqueeze(1) + temb.double()
    sh, sc, gt, csh, csc, cgt = e1.chunk(6, dim=2)
    o_ln = modulate(x, sh, sc)
    assert _rms_err(f_ln, o_ln) < 1e-2

    f_sa_norm, f_sa_x = longlive2_sa_res_gate_affine_ln(
        x, upd, t1, temb, nw, nb, num_frames=num_frames, eps=1e-6
    )
    o_sa_res = x.double() + _expand_per_frame(gt, frame_seqlen) * upd.double()
    o_sa_norm = F.layer_norm(o_sa_res, (dim,), nw.double(), nb.double(), 1e-6)
    assert _rms_err(f_sa_x, o_sa_res) < 1e-2
    assert _rms_err(f_sa_norm, o_sa_norm) < 1e-2

    f_ca_norm, f_ca_x = longlive2_ca_res_ln_modulate(
        f_sa_x, ca, t1, temb, num_frames=num_frames, eps=1e-6
    )
    o_ca_res = f_sa_x.double() + ca.double()
    o_ca_norm = modulate(o_ca_res, csh, csc)
    assert _rms_err(f_ca_x, o_ca_res) < 1e-2
    assert _rms_err(f_ca_norm, o_ca_norm) < 1e-2

    f_nx, f_nn = longlive2_res_gate_ln_modulate(
        f_ca_x, upd, t1, temb, t2, num_frames=num_frames, eps=1e-6
    )
    o_nx = (
        (f_ca_x.double() + _expand_per_frame(cgt, frame_seqlen) * upd.double())
        .to(x.dtype)
        .double()
    )
    sh2, sc2 = (t2.double().unsqueeze(1) + temb.double()).chunk(6, dim=2)[:2]
    o_nn = modulate(o_nx, sh2, sc2)
    assert _rms_err(f_nx, o_nx) < 1e-2
    assert _rms_err(f_nn, o_nn) < 1e-2

    f_out = longlive2_res_gate_ln_modulate_final(
        f_ca_x, upd, t1, temb, t_final, final_temb, num_frames=num_frames, eps=1e-6
    )
    fsh, fsc = (t_final.double().unsqueeze(1) + final_temb.double().unsqueeze(2)).chunk(
        2, dim=2
    )
    o_out = modulate(o_nx, fsh, fsc)
    assert _rms_err(f_out, o_out) < 1e-2


@pytest.mark.parametrize("batch", [1, 2])
@torch.no_grad()
def test_longlive2_qkv_rmsnorm_rope_and_direct_kv_slot(batch):
    torch.manual_seed(11)
    num_heads, head_dim = 24, 128
    dim = num_heads * head_dim
    chunk = 16
    cache_size = 48
    sink_tokens = 16

    def make_cache():
        k = torch.zeros(
            batch, cache_size, num_heads, head_dim, device="cuda", dtype=torch.bfloat16
        )
        return CausalSelfAttentionKVCache(
            k=k,
            v=torch.zeros_like(k),
            global_end_index=torch.zeros(1, device="cuda", dtype=torch.long),
            local_end_index=torch.zeros(1, device="cuda", dtype=torch.long),
            cache_size=cache_size,
            sink_tokens=sink_tokens,
            attention_window_size=cache_size,
        )

    c_ref = make_cache()
    c_dir = make_cache()
    wq = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    wk = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0

    # The repeated offset overwrites a chunk before rolling the pinned cache.
    for step, start in enumerate([0, 16, 16, 32, 48, 64]):
        qkv = torch.randn(batch, chunk, 3 * dim, device="cuda", dtype=torch.bfloat16)
        phase = torch.randn(chunk, head_dim // 2, device="cuda", dtype=torch.float64)
        cos = torch.cos(phase).float().contiguous()
        sin = torch.sin(phase).float().contiguous()

        slot = c_dir.prepare_write_slot(
            num_new_tokens=chunk,
            num_input_heads=num_heads,
            current_chunk_start=start,
        )
        q_in, k_in, v_in = qkv.chunk(3, dim=-1)
        args = (q_in, k_in, v_in, wq, wk, cos, sin)
        q_rot, _, _ = longlive2_qkv_rmsnorm_rope(
            *args,
            num_heads=num_heads,
            head_dim=head_dim,
            eps=1e-6,
            k_dst=c_dir.k,
            v_dst=c_dir.v,
            dst_offset=slot[0],
        )
        view_dir = c_dir.finalize_write_slot(slot)

        q_ref_s, k_ref_s, v_ref_s = longlive2_qkv_rmsnorm_rope(
            *args, num_heads=num_heads, head_dim=head_dim, eps=1e-6
        )
        view_ref = c_ref.update_and_get_attention_kv(
            key=k_ref_s,
            value=v_ref_s,
            current_chunk_start=start,
        )

        assert torch.equal(q_rot, q_ref_s)
        assert torch.equal(view_dir.k, view_ref.k)
        assert torch.equal(view_dir.v, view_ref.v)
        assert torch.equal(c_dir.k, c_ref.k)
        assert torch.equal(c_dir.v, c_ref.v)

        if step == 3:
            c_dir.pin_current_chunk(chunk)
            c_ref.pin_current_chunk(chunk)

        cf = torch.polar(torch.ones_like(phase), phase)[:, None]
        for raw, weight, rotated in ((q_in, wq, q_rot), (k_in, wk, k_ref_s)):
            x = raw.double()
            norm = (
                x
                * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
                * weight.double()
            )
            pairs = torch.view_as_complex(
                norm.view(batch, chunk, num_heads, head_dim // 2, 2)
            )
            reference = torch.view_as_real(pairs * cf).flatten(-2)
            assert _rms_err(rotated, reference) < 1.5e-2
        assert torch.equal(v_ref_s, v_in.unflatten(-1, (num_heads, head_dim)))


@pytest.mark.usefixtures("single_process_model_parallel")
@torch.no_grad()
def test_longlive2_transformer_model_quality_toggle_and_causal_chunks():
    torch.manual_seed(12)
    cfg = LongLive2VideoConfig(
        arch_config=LongLive2ArchConfig(
            num_layers=2,
            num_attention_heads=4,
            attention_head_dim=64,
            ffn_dim=512,
            in_channels=8,
            out_channels=8,
            text_dim=64,
            local_attn_size=6,
            sink_size=2,
            num_frames_per_block=2,
            sliding_window_num_frames=6,
            qk_norm="rms_norm_across_heads",
            cross_attn_norm=True,
        )
    )
    model = (
        LongLive2Transformer3DModel(cfg, {})
        .to(device="cuda", dtype=torch.bfloat16)
        .eval()
    )
    for p in model.parameters():
        p.normal_(mean=0.0, std=0.02)

    lat1 = torch.randn(1, 8, 2, 4, 4, device="cuda", dtype=torch.bfloat16)
    lat2 = torch.randn(1, 8, 2, 4, 4, device="cuda", dtype=torch.bfloat16)
    ctx = torch.randn(1, 8, 64, device="cuda", dtype=torch.bfloat16)
    t_mid = torch.full((1, 2), 500.0, device="cuda", dtype=torch.float32)
    t_zero = torch.zeros((1, 2), device="cuda", dtype=torch.float32)

    def run_seq():
        kv = [
            CausalSelfAttentionKVCache(
                k=torch.zeros(1, 24, 4, 64, device="cuda", dtype=torch.bfloat16),
                v=torch.zeros(1, 24, 4, 64, device="cuda", dtype=torch.bfloat16),
                global_end_index=torch.zeros(1, device="cuda", dtype=torch.long),
                local_end_index=torch.zeros(1, device="cuda", dtype=torch.long),
                cache_size=24,
                sink_tokens=8,
                attention_window_size=24,
            )
            for _ in model.blocks
        ]
        ca = [
            CrossAttentionKVCache(
                k=torch.zeros(1, 8, 4, 64, device="cuda", dtype=torch.bfloat16),
                v=torch.zeros(1, 8, 4, 64, device="cuda", dtype=torch.bfloat16),
            )
            for _ in model.blocks
        ]
        req = Req(sampling_params=LongLive2SamplingParams())
        outputs = []
        with set_forward_context(0, None, req):
            for latent, start, frame in ((lat1, 0, 0), (lat2, 8, 2)):
                for timestep in (t_mid, t_zero):
                    outputs.append(
                        model(
                            latent,
                            ctx,
                            timestep,
                            kv_cache=kv,
                            crossattn_cache=ca,
                            current_start=start,
                            start_frame=frame,
                        )
                    )
        return outputs, kv

    toggle_quality_fusions([model], "exact")
    assert not LONGLIVE2_FUSED_OPS.is_enabled(model)
    assert not FUSED_LINEAR_GELU.is_enabled(model.blocks[0].ffn)
    exact_1, exact_kv = run_seq()

    toggle_quality_fusions([model], "lossless")
    assert LONGLIVE2_FUSED_OPS.is_enabled(model)
    assert FUSED_LINEAR_GELU.is_enabled(model.blocks[0].ffn)
    fused_outs, fused_kv = run_seq()

    toggle_quality_fusions([model], "exact")
    exact_2, _ = run_seq()

    for a, b in zip(exact_1, exact_2, strict=True):
        assert torch.equal(a, b)
    for a, b in zip(fused_outs, exact_1, strict=True):
        torch.testing.assert_close(a, b, atol=5e-2, rtol=5e-2)
    for fk, ek in zip(fused_kv, exact_kv, strict=True):
        torch.testing.assert_close(fk.k, ek.k, atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(fk.v, ek.v, atol=5e-2, rtol=5e-2)
