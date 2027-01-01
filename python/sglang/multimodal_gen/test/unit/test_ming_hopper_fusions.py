# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Ming-Image Hopper SM90+ bit-exact CUDA kernels."""

from __future__ import annotations

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.norm.ming_hopper_fusions_jit import (
    can_use_ming_adaln_prep,
    can_use_ming_qkv_qknorm_rope,
    can_use_ming_rmsnorm_scale,
    can_use_ming_transition,
    ming_adaln_prep,
    ming_qkv_qknorm_rope,
    ming_rmsnorm_res,
    ming_rmsnorm_res_norm_scale,
    ming_rmsnorm_scale,
)
from sglang.multimodal_gen.runtime.models.dits.ming_image import MingRMSNorm

try:
    import flashinfer
except ImportError:
    flashinfer = None


def _require_sm90_plus() -> None:
    if not torch.cuda.is_available() or not current_arch().is_sm_at_least(9):
        pytest.skip("Requires CUDA SM90+ GPU")


@pytest.mark.parametrize("batch_size,seq_len", [(1, 128), (1, 1056), (2, 64)])
def test_ming_qkv_qknorm_rope_bitexact(batch_size: int, seq_len: int) -> None:
    _require_sm90_plus()
    if flashinfer is None:
        pytest.skip("Requires flashinfer")

    device = torch.device("cuda")
    torch.manual_seed(0)
    num_heads, head_dim = 30, 128
    dim = num_heads * head_dim
    eps = 1e-5

    qkv = torch.randn(batch_size, seq_len, 3 * dim, device=device, dtype=torch.bfloat16)
    norm_q = MingRMSNorm(head_dim, eps=eps).to(device=device, dtype=torch.bfloat16)
    norm_k = MingRMSNorm(head_dim, eps=eps).to(device=device, dtype=torch.bfloat16)
    norm_q.weight.data.normal_()
    norm_k.weight.data.normal_()

    cos = torch.randn(seq_len, head_dim // 2, device=device, dtype=torch.float32)
    sin = torch.randn(seq_len, head_dim // 2, device=device, dtype=torch.float32)
    cos_sin_cache = torch.cat([cos, sin], dim=-1).contiguous()
    positions = torch.arange(seq_len, device=device, dtype=torch.long).repeat(
        batch_size
    )

    assert can_use_ming_qkv_qknorm_rope(
        qkv,
        norm_q.weight,
        norm_k.weight,
        cos_sin_cache,
        None,
        num_heads,
        num_heads,
        head_dim,
    )
    assert can_use_ming_qkv_qknorm_rope(
        qkv,
        norm_q.weight,
        norm_k.weight,
        cos_sin_cache,
        positions,
        num_heads,
        num_heads,
        head_dim,
    )

    q_ref, k_ref, v_ref = qkv.split([dim, dim, dim], dim=-1)
    q_ref = norm_q(q_ref.contiguous().view(batch_size, seq_len, num_heads, head_dim))
    k_ref = norm_k(k_ref.contiguous().view(batch_size, seq_len, num_heads, head_dim))
    v_ref = v_ref.contiguous().view(batch_size, seq_len, num_heads, head_dim)
    q_fi = q_ref.clone().view(batch_size * seq_len, dim)
    k_fi = k_ref.clone().view(batch_size * seq_len, dim)
    flashinfer.apply_rope_with_cos_sin_cache_inplace(
        positions, q_fi, k_fi, head_dim, cos_sin_cache, is_neox=False
    )
    q_ref = q_fi.view(batch_size, seq_len, num_heads, head_dim)
    k_ref = k_fi.view(batch_size, seq_len, num_heads, head_dim)

    q_out, k_out, v_out = ming_qkv_qknorm_rope(
        qkv, norm_q.weight, norm_k.weight, cos_sin_cache, None, num_heads, eps
    )
    assert torch.equal(q_ref, q_out)
    assert torch.equal(k_ref, k_out)
    assert torch.equal(v_ref, v_out)

    q_out2, k_out2, v_out2 = ming_qkv_qknorm_rope(
        qkv, norm_q.weight, norm_k.weight, cos_sin_cache, positions, num_heads, eps
    )
    assert torch.equal(q_ref, q_out2)
    assert torch.equal(k_ref, k_out2)
    assert torch.equal(v_ref, v_out2)


@pytest.mark.parametrize("batch_size,seq_len", [(1, 128), (1, 1056), (2, 64)])
def test_ming_adaln_and_transition_bitexact(batch_size: int, seq_len: int) -> None:
    _require_sm90_plus()

    device = torch.device("cuda")
    torch.manual_seed(1)
    dim = 3840
    eps = 1e-5

    x = torch.randn(batch_size, seq_len, dim, device=device, dtype=torch.bfloat16)
    upd = torch.randn(batch_size, seq_len, dim, device=device, dtype=torch.bfloat16)
    adaln = torch.randn(batch_size, 4 * dim, device=device, dtype=torch.bfloat16)

    norm1 = MingRMSNorm(dim, eps=eps).to(device=device, dtype=torch.bfloat16)
    norm2 = MingRMSNorm(dim, eps=eps).to(device=device, dtype=torch.bfloat16)
    norm1.weight.data.normal_()
    norm2.weight.data.normal_()

    assert can_use_ming_adaln_prep(adaln)
    s_msa, g_msa, s_mlp, g_mlp = ming_adaln_prep(adaln)
    s_msa_r, g_msa_r, s_mlp_r, g_mlp_r = adaln.unsqueeze(1).chunk(4, dim=2)
    assert torch.equal(1.0 + s_msa_r, s_msa)
    assert torch.equal(torch.tanh(g_msa_r), g_msa)
    assert torch.equal(1.0 + s_mlp_r, s_mlp)
    assert torch.equal(torch.tanh(g_mlp_r), g_mlp)

    assert can_use_ming_rmsnorm_scale(x, norm1.weight, s_msa)
    ref_ns = norm1(x) * (1.0 + s_msa_r)
    out_ns = ming_rmsnorm_scale(x, norm1.weight, s_msa, eps)
    assert torch.equal(ref_ns, out_ns)

    assert can_use_ming_transition(upd, x, norm1.weight, g_msa, norm2.weight, s_mlp)
    ref_res = x + norm1(upd) * torch.tanh(g_msa_r)
    ref_nxt = norm2(ref_res) * (1.0 + s_mlp_r)
    out_res, out_nxt = ming_rmsnorm_res_norm_scale(
        upd, x, norm1.weight, g_msa, norm2.weight, s_mlp, eps
    )
    assert torch.equal(ref_res, out_res)
    assert torch.equal(ref_nxt, out_nxt)

    out_res_only = ming_rmsnorm_res(upd, x, norm1.weight, g_msa, eps)
    assert torch.equal(ref_res, out_res_only)


def test_ming_hopper_guards_reject_invalid_inputs() -> None:
    _require_sm90_plus()
    device = torch.device("cuda")
    x_f32 = torch.randn(1, 32, 3840, device=device, dtype=torch.float32)
    w_bf16 = torch.randn(3840, device=device, dtype=torch.bfloat16)
    s_bf16 = torch.randn(1, 1, 3840, device=device, dtype=torch.bfloat16)
    assert not can_use_ming_rmsnorm_scale(x_f32, w_bf16, s_bf16)

    x_wrong_dim = torch.randn(1, 32, 3072, device=device, dtype=torch.bfloat16)
    assert not can_use_ming_rmsnorm_scale(
        x_wrong_dim, w_bf16[:3072], s_bf16[..., :3072]
    )
