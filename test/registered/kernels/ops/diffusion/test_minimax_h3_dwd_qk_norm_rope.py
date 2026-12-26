# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 DWD refiner: fused q/k RMSNorm+rotate and SwiGLU, bit for bit.

The Sol-H3 decoder layers of ``minimax_h3_dwd.py`` run eager fp32 RMSNorm +
half-dim rotate chains and a packed SwiGLU.  Every fused result must be
``torch.equal`` to its eager reference; a tolerance here would hide a real
rounding difference.
"""

import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    can_use_dwd_qk_rmsnorm_rotate,
    dwd_qk_rmsnorm_rotate_bitexact,
    fused_packed_silu_mul_bitexact,
)
from sglang.multimodal_gen.runtime.models.dits import minimax_h3_dwd as dwd
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_dwd import (
    MiniMaxH3DWDPixelRefiner,
    _rope,
    _rotate_,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

HEADS, HEAD_DIM, EPS = 32, 64, 1e-5


def _eager_qk(qkv, cos, sin, token_rows, rope_rows):
    L = rope_rows
    q = F.rms_norm(qkv[:, :, 0].float(), (HEAD_DIM,), eps=EPS).to(torch.bfloat16)
    k = F.rms_norm(qkv[:, :, 1].float(), (HEAD_DIM,), eps=EPS).to(torch.bfloat16)
    if token_rows:
        emb = (
            cos[:token_rows].float().view(1, token_rows, 1, 24),
            sin[:token_rows].float().view(1, token_rows, 1, 24),
        )
        _rotate_(q[:token_rows].view(1, token_rows, HEADS, HEAD_DIM), emb)
        _rotate_(k[:token_rows].view(1, token_rows, HEADS, HEAD_DIM), emb)
    return q, k


@pytest.mark.parametrize("token_rows", [0, 2, 4])
def test_dwd_qk_rmsnorm_rotate_bitexact(token_rows):
    torch.manual_seed(0)
    T, H, W = 2, 2, 1
    L = T * H * W
    nb = (T + 4) // 5
    rows = L + nb * 5
    qkv = torch.randn(rows, HEADS, 3, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    qkv = qkv * 2.0
    rope = _rope(T, H, W, 0, 0, "cuda")
    cos = rope[0].reshape(L, 24).to(torch.bfloat16).contiguous()
    sin = rope[1].reshape(L, 24).to(torch.bfloat16).contiguous()
    assert can_use_dwd_qk_rmsnorm_rotate(qkv, cos, sin, token_rows, L)
    q_ref, k_ref = _eager_qk(qkv, cos, sin, token_rows, L)
    q, k = dwd_qk_rmsnorm_rotate_bitexact(qkv, cos, sin, token_rows, L, EPS)
    assert q.shape == q_ref.shape and k.shape == k_ref.shape
    assert torch.equal(q.view(torch.int16), q_ref.view(torch.int16))
    assert torch.equal(k.view(torch.int16), k_ref.view(torch.int16))


def test_dwd_qk_rmsnorm_rotate_rejects_bad_inputs():
    qkv = torch.zeros(3, HEADS, 3, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    cos = torch.zeros(2, 24, device="cuda", dtype=torch.bfloat16)
    assert not can_use_dwd_qk_rmsnorm_rotate(qkv.float(), cos, cos, 2, 2)
    assert not can_use_dwd_qk_rmsnorm_rotate(qkv, cos, cos, 3, 4)
    assert not can_use_dwd_qk_rmsnorm_rotate(qkv, cos, cos, 3, 3)
    qkv_bad = torch.zeros(3, HEADS, 3, 32, device="cuda", dtype=torch.bfloat16)
    assert not can_use_dwd_qk_rmsnorm_rotate(qkv_bad, cos, cos, 2, 2)


def test_dwd_swiglu_bitexact():
    torch.manual_seed(1)
    packed = torch.randn(1, 4096, 16384, device="cuda", dtype=torch.bfloat16)
    gate, up = packed.chunk(2, dim=-1)
    ref = F.silu(gate) * up
    out = fused_packed_silu_mul_bitexact(packed)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("T", [1, 7])
def test_dwd_refiner_fused_matches_eager(T):
    torch.manual_seed(2)
    refiner = MiniMaxH3DWDPixelRefiner(64, (4, 32, 32), 5, num_layers=2)
    with torch.no_grad():
        for p in refiner.parameters():
            p.normal_(std=0.02)
    refiner = refiner.to("cuda", torch.bfloat16)
    token_grid = (T, 2, 3)
    features = torch.randn(1, T * 2 * 3, 64, device="cuda", dtype=torch.bfloat16)

    gates = (dwd._DWD_SWIGLU, dwd._DWD_QK_NORM_ROPE)
    saved = [(g.disabled, set(g.verified_sigs), g.verified) for g in gates]
    try:
        for g in gates:
            g.disabled = False
            g.verified = False
            g.verified_sigs.clear()
        fused = refiner(features, token_grid)
        assert all(len(g.verified_sigs) > 0 for g in gates)
        assert not any(g.disabled for g in gates)
        for g in gates:
            g.disabled = True
        eager = refiner(features, token_grid)
        assert torch.equal(fused.view(torch.int16), eager.view(torch.int16))
    finally:
        for g, (disabled, sigs, verified) in zip(gates, saved):
            g.disabled = disabled
            g.verified = verified
            g.verified_sigs.clear()
            g.verified_sigs.update(sigs)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
