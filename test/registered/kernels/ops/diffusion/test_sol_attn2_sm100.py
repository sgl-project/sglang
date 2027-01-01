"""Correctness and input-contract tests for the Blackwell SM100a (B200) Sol-Attn2 JIT kernel."""

import functools
import math
import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.jit.utils.compile.parallel import parallel_compile
from sglang.kernels.ops.diffusion import (
    SolAttn2State,
    can_use_sol_attn2_sm100,
    sol_attn2_sm100,
)
from sglang.kernels.ops.diffusion.attention.sol_attn2_sm100_jit import (
    _core_module,
    _prep_module,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not can_use_sol_attn2_sm100(),
    reason="requires Blackwell SM100a (B200)",
)

_HEAD_DIM = 128
_SOL2_T16_SCALE = 6.0 * 0.046875


@pytest.fixture(scope="module", autouse=True)
def _build_all():
    parallel_compile(
        [
            _prep_module,
            functools.partial(_core_module, False),
            functools.partial(_core_module, True),
        ]
    )


def _structured_qkv(t_q: int, t_k: int, heads: int, seed: int = 7):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def _make(t: int, blk_std: float, tok_std: float) -> torch.Tensor:
        nb = (t + 63) // 64
        blk = torch.randn((1, nb, 1, heads, _HEAD_DIM), device="cuda", generator=gen)
        tok = torch.randn((1, nb, 64, heads, _HEAD_DIM), device="cuda", generator=gen)
        x = (blk * blk_std + tok * tok_std).reshape(1, nb * 64, heads, _HEAD_DIM)
        return x[:, :t].to(torch.bfloat16).contiguous()

    return (
        _make(t_q, 0.16, 0.12),
        _make(t_k, 0.16, 0.12),
        _make(t_k, 0.25, 0.15),
    )


def _fp32_sdpa_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    qf = q.float().transpose(1, 2)
    kf = k.float().transpose(1, 2)
    vf = v.float().transpose(1, 2)
    out = F.scaled_dot_product_attention(qf, kf, vf).transpose(1, 2).contiguous()
    return out


def _fp32_lse_reference(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    qf = q[0].float().transpose(0, 1)  # [H, T_q, D]
    kf = k[0].float().transpose(0, 1)  # [H, T_k, D]
    logits = torch.bmm(qf, kf.transpose(1, 2)) * (_HEAD_DIM**-0.5)
    return torch.logsumexp(logits, dim=-1)


def _rel_l2_and_cos(
    actual: torch.Tensor, expected: torch.Tensor
) -> tuple[float, float]:
    a = actual.float().reshape(-1)
    e = expected.float().reshape(-1)
    rel_l2 = (a - e).norm().item() / e.norm().clamp_min(1e-8).item()
    cos = F.cosine_similarity(a.unsqueeze(0), e.unsqueeze(0)).item()
    return rel_l2, cos


@pytest.mark.parametrize(
    "t_q,t_k,heads,max_rel_l2",
    [
        (2048, 2048, 4, 0.04),
        (4096, 4096, 4, 0.04),
        (65, 65, 2, 0.09),
        (257, 257, 2, 0.09),
        (2117, 2117, 4, 0.06),
        (513, 1027, 4, 0.09),
    ],
)
def test_dense_4bit_matches_fp32_reference(t_q, t_k, heads, max_rel_l2):
    """Broken SM100a max reduction, tail masking, or cross-attention indexing breaks dense 4-bit output."""
    q, k, v = _structured_qkv(t_q, t_k, heads, seed=11 + t_q)
    out = sol_attn2_sm100(q, k, v, beta=0.0, prefix=t_k)
    ref = _fp32_sdpa_reference(q, k, v)

    assert out.shape == q.shape
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    rel_l2, cos = _rel_l2_and_cos(out, ref)
    assert rel_l2 < max_rel_l2, f"rel_l2={rel_l2:.4f} >= {max_rel_l2}"
    assert cos > 0.995, f"cos={cos:.6f}"


@pytest.mark.parametrize("t,heads,prefix", [(256, 2, 64), (4096, 4, 256)])
def test_sparse_state_prefix_and_lse(t, heads, prefix):
    """Regressions in routing moments, prefix forcing, state packing, or basis/denom LSE fail here."""
    q, k, v = _structured_qkv(t, t, heads, seed=23 + t)
    out_deploy = sol_attn2_sm100(q, k, v, beta=1.0, prefix=prefix, return_state=False)
    out_state, state = sol_attn2_sm100(
        q, k, v, beta=1.0, prefix=prefix, return_state=True
    )

    assert torch.equal(out_deploy, out_state)
    assert isinstance(state, SolAttn2State)
    nq = (t + 127) // 128
    nb64 = (t + 63) // 64
    word_stride = (nb64 + 31) // 32
    assert state.words.shape == (heads, nq, word_stride)
    assert state.words.dtype == torch.uint32
    assert state.basis.shape == (heads, t)
    assert state.basis.dtype == torch.float32
    assert state.denominator.shape == (heads, t)
    assert state.denominator.dtype == torch.float32
    assert torch.isfinite(state.basis).all()
    assert (state.denominator > 0).all()

    # Decode packed uint32 block mask [H, NQ, NB64] and verify prefix forcing + sparsity.
    bits = (
        (
            state.words.to(torch.int64).unsqueeze(-1)
            >> torch.arange(32, device="cuda", dtype=torch.int64)
        )
        & 1
    ).reshape(heads, nq, word_stride * 32)[:, :, :nb64]
    sink_blks = (prefix + 63) // 64
    prefix_qtiles = (prefix + 127) // 128
    assert torch.all(bits[:, :, :sink_blks] == 1)
    assert torch.all(bits[:, :prefix_qtiles, :] == 1)
    if t >= 4096:
        density = bits[:, prefix_qtiles:, sink_blks:].float().mean().item()
        assert 0.05 < density < 0.85, f"unexpected sparse density={density:.3f}"

    ref = _fp32_sdpa_reference(q, k, v)
    rel_l2, cos = _rel_l2_and_cos(out_state, ref)
    assert rel_l2 < 0.12, f"sparse rel_l2={rel_l2:.4f}"
    assert cos > 0.99, f"sparse cos={cos:.6f}"

    # Verify the MAGI-2 sink LSE formula against exact FP32 logsumexp.
    lse_sol2 = (
        state.denominator.log()
        - math.log(_SOL2_T16_SCALE)
        + state.basis * math.log(2.0)
    )
    lse_ref = _fp32_lse_reference(q, k)
    lse_mean_err = (lse_sol2 - lse_ref).abs().mean().item()
    assert lse_mean_err < 0.10, f"LSE mean_err={lse_mean_err:.4f}"


def test_rejects_invalid_inputs():
    """Invalid head_dim, prefix, beta, autograd, or non-contiguous inputs must raise."""
    q = torch.randn((1, 128, 2, _HEAD_DIM), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    with pytest.raises(ValueError, match="128"):
        sol_attn2_sm100(
            q[..., :64].contiguous(),
            k[..., :64].contiguous(),
            v[..., :64].contiguous(),
            1.0,
        )
    with pytest.raises(ValueError, match="prefix"):
        sol_attn2_sm100(q, k, v, 1.0, prefix=-1)
    with pytest.raises(ValueError, match="prefix"):
        sol_attn2_sm100(q, k, v, 1.0, prefix=129)
    with pytest.raises(ValueError, match="beta"):
        sol_attn2_sm100(q, k, v, float("nan"))
    with pytest.raises(ValueError, match="beta"):
        sol_attn2_sm100(q, k, v, True)
    q_noncontig = torch.randn(
        (1, 2, 128, _HEAD_DIM), device="cuda", dtype=torch.bfloat16
    ).transpose(1, 2)
    with pytest.raises(RuntimeError, match="contiguous"):
        sol_attn2_sm100(q_noncontig, k, v, 0.0)
    with pytest.raises(RuntimeError, match="inference-only"):
        q_grad = q.clone().requires_grad_(True)
        sol_attn2_sm100(q_grad, k, v, 0.0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
