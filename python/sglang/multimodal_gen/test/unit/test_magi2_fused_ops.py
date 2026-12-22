# SPDX-License-Identifier: Apache-2.0
"""Unit tests for fused BF16 Triton structural ops for MAGI-2 Preview DiT."""

import pytest
import torch

from sglang.multimodal_gen.runtime.models.dits.magi2_fused_ops import (
    clear_magi2_fused_caches,
    fused_attn_sigmoid_gate_inplace,
    fused_mhc_mix_input_and_norm,
    fused_mhc_mix_output_and_prep,
    fused_mhc_mix_output_inplace,
    fused_mhc_prep,
    fused_qk_norm_partial_rope,
    fused_swiglu7_interleaved,
    is_magi2_fused_dit_enabled,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_preview import (
    Magi2MHC,
    Magi2ModalityRMSNorm,
    apply_partial_rope,
    sinkhorn_knopp,
    swiglu7_interleaved,
)


def test_env_flag_default_off(monkeypatch):
    monkeypatch.delenv("SGLANG_MAGI2_FUSED_DIT_OPS", raising=False)
    assert is_magi2_fused_dit_enabled() is False
    monkeypatch.setenv("SGLANG_MAGI2_FUSED_DIT_OPS", "1")
    assert is_magi2_fused_dit_enabled() is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("hidden", [512, 3072])
@pytest.mark.parametrize("num_mod", [1, 3])
def test_fused_mhc_chain_parity(hidden: int, num_mod: int):
    torch.manual_seed(0)
    device = torch.device("cuda")
    T = 256
    streams = torch.randn((T, 4, hidden), dtype=torch.bfloat16, device=device)
    block_out = torch.randn((T, hidden), dtype=torch.bfloat16, device=device)
    mod_ids = torch.cat(
        [
            torch.full((T // num_mod,), i, dtype=torch.long, device=device)
            for i in range(num_mod)
        ]
    )
    if mod_ids.numel() < T:
        mod_ids = torch.cat(
            [mod_ids, torch.zeros(T - mod_ids.numel(), dtype=torch.long, device=device)]
        )

    mhc_norm = Magi2ModalityRMSNorm(4 * hidden, num_modality=num_mod).to(
        device=device, dtype=torch.bfloat16
    )
    pre_norm = Magi2ModalityRMSNorm(hidden, num_modality=num_mod).to(
        device=device, dtype=torch.bfloat16
    )
    mhc = Magi2MHC(num_stream=4, hidden_size=hidden, sinkhorn_iters=20).to(
        device=device, dtype=torch.float32
    )
    mhc_norm.weight.data.normal_(1.0, 0.1)
    pre_norm.weight.data.normal_(1.0, 0.1)
    mhc.phi_fused.data.normal_(0.0, 0.02)

    clear_magi2_fused_caches()
    with torch.inference_mode():
        normed = mhc_norm(streams.reshape(T, -1), mod_ids, out_dtype=torch.float32)
        h_pre, h_post, h_res = mhc.project(normed)
        ref_pre = torch.sigmoid(mhc.alpha_pre * mhc.matmul_scale * h_pre + mhc.bias_pre)
        ref_post = 2.0 * torch.sigmoid(
            mhc.alpha_post * mhc.matmul_scale * h_post + mhc.bias_post
        )
        ref_res = sinkhorn_knopp(
            mhc.alpha_res * mhc.matmul_scale * h_res + mhc.bias_res,
            num_iters=mhc.sinkhorn_iters,
            eps=mhc.eps,
        )
        cand_pre, cand_post, cand_res = fused_mhc_prep(streams, mhc_norm, mhc, mod_ids)
        assert (
            torch.nn.functional.cosine_similarity(
                cand_pre.reshape(-1), ref_pre.reshape(-1), dim=0
            )
            > 0.9999
        )
        assert (
            torch.nn.functional.cosine_similarity(
                cand_post.reshape(-1), ref_post.reshape(-1), dim=0
            )
            > 0.9999
        )
        assert (
            torch.nn.functional.cosine_similarity(
                cand_res.reshape(-1), ref_res.reshape(-1), dim=0
            )
            > 0.9999
        )

        ref_in = pre_norm(mhc.mix_input(streams, h_pre), mod_ids)
        cand_in = fused_mhc_mix_input_and_norm(streams, cand_pre, pre_norm, mod_ids)
        assert (
            torch.nn.functional.cosine_similarity(
                cand_in.float().reshape(-1), ref_in.float().reshape(-1), dim=0
            )
            > 0.99995
        )

        ref_s = mhc.mix_output(streams, block_out, h_post, h_res)
        nh_pre, nh_post, nh_res = mhc.project(
            mhc_norm(ref_s.reshape(T, -1), mod_ids, out_dtype=torch.float32)
        )
        ref_npre = torch.sigmoid(
            mhc.alpha_pre * mhc.matmul_scale * nh_pre + mhc.bias_pre
        )
        ref_nres = sinkhorn_knopp(
            mhc.alpha_res * mhc.matmul_scale * nh_res + mhc.bias_res,
            num_iters=mhc.sinkhorn_iters,
            eps=mhc.eps,
        )

        s_ip = streams.clone()
        fused_mhc_mix_output_inplace(s_ip, block_out, cand_post, cand_res)
        assert (
            torch.nn.functional.cosine_similarity(
                s_ip.float().reshape(-1), ref_s.float().reshape(-1), dim=0
            )
            > 0.99999
        )

        s_f = streams.clone()
        s_f, f_pre, f_post, f_res = fused_mhc_mix_output_and_prep(
            s_f, block_out, cand_post, cand_res, mhc_norm, mhc, mod_ids
        )
        assert (
            torch.nn.functional.cosine_similarity(
                s_f.float().reshape(-1), ref_s.float().reshape(-1), dim=0
            )
            > 0.99999
        )
        assert (
            torch.nn.functional.cosine_similarity(
                f_pre.reshape(-1), ref_npre.reshape(-1), dim=0
            )
            > 0.9999
        )
        assert (
            torch.nn.functional.cosine_similarity(
                f_res.reshape(-1), ref_nres.reshape(-1), dim=0
            )
            > 0.9999
        )

        # Verify weight reload invalidation works cleanly
        mhc.phi_fused.data.mul_(-1.0)
        clear_magi2_fused_caches()
        h_pre2, _, _ = mhc.project(normed)
        ref_pre2 = torch.sigmoid(
            mhc.alpha_pre * mhc.matmul_scale * h_pre2 + mhc.bias_pre
        )
        cand_pre2, _, _ = fused_mhc_prep(streams, mhc_norm, mhc, mod_ids)
        assert (
            torch.nn.functional.cosine_similarity(
                cand_pre2.reshape(-1), ref_pre2.reshape(-1), dim=0
            )
            > 0.9999
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_qk_rope_swiglu7_and_gate_parity():
    torch.manual_seed(0)
    device = torch.device("cuda")
    T, H, D = 256, 24, 128
    x = torch.randn((T, H, D), dtype=torch.bfloat16, device=device)
    rope = torch.randn((T, 96), dtype=torch.float32, device=device)
    mod_ids = torch.zeros(T, dtype=torch.long, device=device)
    norm = Magi2ModalityRMSNorm(D, num_modality=1).to(
        device=device, dtype=torch.bfloat16
    )
    norm.weight.data.normal_(1.0, 0.1)

    sin, cos = rope.tensor_split(2, -1)
    ref = apply_partial_rope(norm(x, mod_ids, out_dtype=torch.float32), cos, sin).to(
        torch.bfloat16
    )
    cand = fused_qk_norm_partial_rope(x, norm, rope, mod_ids)
    assert (
        torch.nn.functional.cosine_similarity(
            cand.float().reshape(-1), ref.float().reshape(-1), dim=0
        )
        > 0.99995
    )

    z = torch.randn((T, 2048), dtype=torch.bfloat16, device=device)
    ref_sw = swiglu7_interleaved(z)
    cand_sw = fused_swiglu7_interleaved(z)
    assert (
        torch.nn.functional.cosine_similarity(
            cand_sw.float().reshape(-1), ref_sw.float().reshape(-1), dim=0
        )
        > 0.99995
    )

    gate = torch.randn((T, H), dtype=torch.bfloat16, device=device)
    ref_g = x * torch.sigmoid(gate).unsqueeze(-1)
    cand_g = fused_attn_sigmoid_gate_inplace(x.clone(), gate)
    assert (
        torch.nn.functional.cosine_similarity(
            cand_g.float().reshape(-1), ref_g.float().reshape(-1), dim=0
        )
        > 0.99995
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_empty_token_guards_and_weak_cache():
    from weakref import WeakKeyDictionary
    from sglang.multimodal_gen.runtime.models.dits.magi2_fused_ops import (
        _QKVG_WEIGHT_CACHE,
    )

    assert isinstance(_QKVG_WEIGHT_CACHE, WeakKeyDictionary)
    device = torch.device("cuda")
    mhc_norm = Magi2ModalityRMSNorm(4 * 512, num_modality=1).to(
        device=device, dtype=torch.bfloat16
    )
    pre_norm = Magi2ModalityRMSNorm(512, num_modality=1).to(
        device=device, dtype=torch.bfloat16
    )
    mhc = Magi2MHC(num_stream=4, hidden_size=512, sinkhorn_iters=20).to(
        device=device, dtype=torch.float32
    )
    empty_s = torch.empty((0, 4, 512), dtype=torch.bfloat16, device=device)
    empty_b = torch.empty((0, 512), dtype=torch.bfloat16, device=device)
    pre, post, res = fused_mhc_prep(empty_s, mhc_norm, mhc, None)
    assert pre.shape == (0, 4) and res.shape == (0, 4, 4)
    assert fused_mhc_mix_input_and_norm(empty_s, pre, pre_norm, None).shape == (0, 512)
    assert fused_mhc_mix_output_inplace(empty_s, empty_b, post, res).shape == (
        0,
        4,
        512,
    )
    s2, p2, _, r2 = fused_mhc_mix_output_and_prep(
        empty_s, empty_b, post, res, mhc_norm, mhc, None
    )
    assert s2.shape == (0, 4, 512) and p2.shape == (0, 4) and r2.shape == (0, 4, 4)
    assert fused_swiglu7_interleaved(
        torch.empty((0, 512), dtype=torch.bfloat16, device=device)
    ).shape == (0, 256)
