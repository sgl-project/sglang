# SPDX-License-Identifier: Apache-2.0
"""Kernel numerical parity tests for MAGI-2 Preview mHC and sigmoid-gate Triton ops."""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops.diffusion import (
    magi2_preview_attn_sigmoid_gate_inplace,
    magi2_preview_mhc_mix_input_and_norm,
    magi2_preview_mhc_mix_output_and_prep,
    magi2_preview_mhc_mix_output_inplace,
    magi2_preview_mhc_prep,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
    Magi2ModalityRMSNorm,
    modality_runs,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_preview import (
    Magi2MHC,
    sinkhorn_knopp,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(),
    reason="CUDA required",
)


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
    runs = list(modality_runs(mod_ids)) if num_mod > 1 else None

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
        cand_pre, cand_post, cand_res = magi2_preview_mhc_prep(
            streams,
            mhc_norm.weight,
            mhc.phi_fused,
            mhc.alpha_pre,
            mhc.alpha_post,
            mhc.alpha_res,
            mhc.bias_pre,
            mhc.bias_post,
            mhc.bias_res,
            num_modality=num_mod,
            norm_eps=mhc_norm.eps,
            matmul_scale=mhc.matmul_scale,
            sinkhorn_iters=mhc.sinkhorn_iters,
            mhc_eps=mhc.eps,
            modality_runs_list=runs,
        )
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
        cand_in = magi2_preview_mhc_mix_input_and_norm(
            streams,
            cand_pre,
            pre_norm.weight,
            num_modality=num_mod,
            norm_eps=pre_norm.eps,
            modality_runs_list=runs,
        )
        assert (
            torch.nn.functional.cosine_similarity(
                cand_in.float().reshape(-1), ref_in.float().reshape(-1), dim=0
            )
            > 0.99995
        )

        ref_s = mhc.mix_output(streams, block_out, h_post, h_res)
        nh_pre, _, nh_res = mhc.project(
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
        magi2_preview_mhc_mix_output_inplace(s_ip, block_out, cand_post, cand_res)
        assert (
            torch.nn.functional.cosine_similarity(
                s_ip.float().reshape(-1), ref_s.float().reshape(-1), dim=0
            )
            > 0.99999
        )

        s_f = streams.clone()
        s_f, f_pre, _, f_res = magi2_preview_mhc_mix_output_and_prep(
            s_f,
            block_out,
            cand_post,
            cand_res,
            mhc_norm.weight,
            mhc.phi_fused,
            mhc.alpha_pre,
            mhc.alpha_post,
            mhc.alpha_res,
            mhc.bias_pre,
            mhc.bias_post,
            mhc.bias_res,
            num_modality=num_mod,
            norm_eps=mhc_norm.eps,
            matmul_scale=mhc.matmul_scale,
            sinkhorn_iters=mhc.sinkhorn_iters,
            mhc_eps=mhc.eps,
            modality_runs_list=runs,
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


def test_attn_sigmoid_gate_inplace_parity():
    torch.manual_seed(0)
    device = torch.device("cuda")
    T, H, D = 256, 24, 128
    x = torch.randn((T, H, D), dtype=torch.bfloat16, device=device)
    gate = torch.randn((T, H), dtype=torch.bfloat16, device=device)
    ref_g = x * torch.sigmoid(gate).unsqueeze(-1)
    cand_g = magi2_preview_attn_sigmoid_gate_inplace(x.clone(), gate)
    assert (
        torch.nn.functional.cosine_similarity(
            cand_g.float().reshape(-1), ref_g.float().reshape(-1), dim=0
        )
        > 0.99995
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
