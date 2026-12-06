"""Bit-exact Praxis-1 fused RoPE + RMSNorm + head-transpose tests."""

import sys
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.diffusion import (
    can_use_praxis_qk_rope_rmsnorm,
    can_use_praxis_rope_rmsnorm,
    praxis_qk_rope_rmsnorm,
    praxis_rope_rmsnorm,
)
from sglang.kernels.ops.diffusion.common import fast_launch
from sglang.multimodal_gen.runtime.models.dits.praxis_layers import (
    _ACTION_EXPERT_QK_GATE,
    _GATED_ATTN_QK_GATE,
    ActionExpertBlock,
    Fp32RMSNorm,
    GatedAttention,
    RotaryEmbedding,
    apply_rope,
    rms_norm,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _rope_table(b: int, s: int, head_dim: int, device: torch.device) -> torch.Tensor:
    rope = RotaryEmbedding(
        dim=head_dim,
        effective_dim=min(64, head_dim),
        base=26_000_000,
        table_size=1_000_000,
    )
    positions = torch.arange(s, device=device, dtype=torch.int64)[None].expand(b, -1)
    if b > 1:
        positions = positions + torch.arange(b, device=device)[:, None] * 129_600
    return rope(positions)


def _eager_gated_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    rope: torch.Tensor,
    q_norm: Fp32RMSNorm,
    k_norm: Fp32RMSNorm,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, s, _ = q.shape
    qh = q.reshape(b, s, -1, 128).permute(0, 2, 1, 3)
    kh = k.reshape(b, s, -1, 128).permute(0, 2, 1, 3)
    return q_norm(apply_rope(qh, rope)), k_norm(apply_rope(kh, rope))


def _eager_action_qk(
    x: torch.Tensor, rope: torch.Tensor, num_heads: int, eps: float = 1e-4
) -> torch.Tensor:
    b, s, _ = x.shape
    xh = x.view(b, s, num_heads, 64).transpose(1, 2)
    return rms_norm(apply_rope(xh, rope), eps=eps)


@pytest.mark.parametrize(
    "b,s,b_rope,hq,hkv,w_dtype,scale",
    [
        (1, 1, 1, 24, 8, torch.bfloat16, 1.0),
        (1, 33, 1, 24, 8, torch.bfloat16, 1e-4),
        (1, 257, 1, 24, 8, torch.float32, 10.0),
        (2, 513, 1, 24, 8, torch.bfloat16, 100.0),
        (2, 129, 2, 4, 2, torch.bfloat16, 1e-2),
    ],
)
@torch.inference_mode()
def test_praxis_qk_rope_rmsnorm_matches_eager(b, s, b_rope, hq, hkv, w_dtype, scale):
    torch.manual_seed(0)
    device = torch.device("cuda")
    q = torch.randn(b, s, hq * 128, device=device, dtype=torch.bfloat16) * scale
    k = torch.randn(b, s, hkv * 128, device=device, dtype=torch.bfloat16) * scale
    rope = _rope_table(b_rope, s, 128, device)
    q_norm = Fp32RMSNorm(128).to(device=device, dtype=w_dtype)
    k_norm = Fp32RMSNorm(128).to(device=device, dtype=w_dtype)
    q_norm.weight.uniform_(-0.5, 0.5)
    k_norm.weight.uniform_(-0.5, 0.5)

    assert can_use_praxis_qk_rope_rmsnorm(q, k, rope, q_norm.weight, k_norm.weight)
    q_got, k_got = praxis_qk_rope_rmsnorm(q, k, rope, q_norm.weight, k_norm.weight)
    q_ref, k_ref = _eager_gated_qk(q, k, rope, q_norm, k_norm)
    assert q_got.is_contiguous() and k_got.is_contiguous()
    assert torch.equal(q_got, q_ref)
    assert torch.equal(k_got, k_ref)


@pytest.mark.parametrize(
    "b,s,b_rope,heads,strided,scale",
    [
        (1, 33, 1, 16, False, 1.0),
        (1, 33, 1, 16, True, 1e-4),
        (1, 1025, 1, 16, True, 1e-2),
        (2, 257, 1, 16, True, 10.0),
        (2, 129, 2, 4, False, 100.0),
    ],
)
@torch.inference_mode()
def test_praxis_rope_rmsnorm_matches_eager(b, s, b_rope, heads, strided, scale):
    torch.manual_seed(1)
    device = torch.device("cuda")
    if strided:
        kv = (
            torch.randn(b, s, 2 * heads * 64, device=device, dtype=torch.bfloat16)
            * scale
        )
        x, _ = kv.chunk(2, dim=-1)
    else:
        x = torch.randn(b, s, heads * 64, device=device, dtype=torch.bfloat16) * scale
    rope = _rope_table(b_rope, s, 64, device)

    assert can_use_praxis_rope_rmsnorm(x, rope)
    got = praxis_rope_rmsnorm(x, rope)
    ref = _eager_action_qk(x, rope, heads)
    assert got.is_contiguous()
    assert torch.equal(got, ref)


@torch.inference_mode()
def test_praxis_gated_attention_and_action_expert_fast_path():
    _GATED_ATTN_QK_GATE.disabled = False
    _GATED_ATTN_QK_GATE.verified = False
    _ACTION_EXPERT_QK_GATE.disabled = False
    _ACTION_EXPERT_QK_GATE.verified = False

    torch.manual_seed(2)
    device = torch.device("cuda")

    # GatedAttention (production head_dim=128, GQA 24:8)
    attn = (
        GatedAttention(dim=3072, head_dim=128, num_kv_heads=8, backend="triton")
        .to(device=device, dtype=torch.bfloat16)
        .eval()
    )
    for param in attn.parameters():
        param.normal_(std=0.05)
    x = torch.randn(1, 64, 3072, device=device, dtype=torch.bfloat16)
    rope = _rope_table(1, 64, 128, device)
    mask = torch.ones(64, 64, device=device, dtype=torch.bool)
    with patch.object(_GATED_ATTN_QK_GATE, "disabled", True):
        eager_out = attn(x, rope=rope, mask=mask)
    fused_out = attn(x, rope=rope, mask=mask)
    assert _GATED_ATTN_QK_GATE.verified
    assert not _GATED_ATTN_QK_GATE.disabled
    assert torch.equal(fused_out, eager_out)

    # ActionExpertBlock (cross-attention with q_len != kv_len and self-attention)
    for is_cross in (True, False):
        block = (
            ActionExpertBlock(dim=1024, num_heads=16, head_dim=64, is_cross=is_cross)
            .to(device=device, dtype=torch.bfloat16)
            .eval()
        )
        for param in block.parameters():
            param.normal_(std=0.05)
        q_len = 33
        kv_len = 97 if is_cross else q_len
        ex = torch.randn(1, q_len, 1024, device=device, dtype=torch.bfloat16)
        cond = torch.randn(1, q_len, 1024, device=device, dtype=torch.bfloat16)
        kv_source = (
            torch.randn(1, kv_len, 1024, device=device, dtype=torch.bfloat16)
            if is_cross
            else None
        )
        q_table = _rope_table(1, q_len, 64, device)
        k_table = _rope_table(1, kv_len, 64, device) if is_cross else q_table
        ex_mask = torch.ones(q_len, kv_len, device=device, dtype=torch.bool)
        with patch.object(_ACTION_EXPERT_QK_GATE, "disabled", True):
            ex_eager = block(
                ex,
                cond,
                kv_source=kv_source,
                mask=ex_mask,
                q_table=q_table,
                k_table=k_table,
            )
        ex_fused = block(
            ex,
            cond,
            kv_source=kv_source,
            mask=ex_mask,
            q_table=q_table,
            k_table=k_table,
        )
        assert _ACTION_EXPERT_QK_GATE.verified
        assert not _ACTION_EXPERT_QK_GATE.disabled
        assert torch.equal(ex_fused, ex_eager)


def test_praxis_guards_reject_unsupported_inputs():
    device = torch.device("cuda")
    q = torch.randn(1, 8, 256, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 128, device=device, dtype=torch.bfloat16)
    rope128 = _rope_table(1, 8, 128, device)
    w = torch.zeros(128, device=device, dtype=torch.bfloat16)

    assert not can_use_praxis_qk_rope_rmsnorm(q.float(), k.float(), rope128, w, w)
    assert not can_use_praxis_qk_rope_rmsnorm(
        q.cpu(), k.cpu(), rope128.cpu(), w.cpu(), w.cpu()
    )
    q_grad = q.clone().requires_grad_(True)
    assert not can_use_praxis_qk_rope_rmsnorm(q_grad, k, rope128, w, w)

    x64 = torch.randn(1, 8, 128, device=device, dtype=torch.bfloat16)
    rope64 = _rope_table(1, 8, 64, device)
    assert not can_use_praxis_rope_rmsnorm(x64.float(), rope64)
    assert not can_use_praxis_rope_rmsnorm(x64.transpose(1, 2), rope64)
    assert not can_use_praxis_rope_rmsnorm(x64.clone().requires_grad_(True), rope64)


@torch.inference_mode()
def test_praxis_replay_launches_and_cuda_graph(monkeypatch):
    monkeypatch.setattr(fast_launch, "_ENABLED", True)
    torch.manual_seed(3)
    device = torch.device("cuda")

    q = torch.randn(1, 64, 24 * 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 64, 8 * 128, device=device, dtype=torch.bfloat16)
    rope128 = _rope_table(1, 64, 128, device)
    q_norm = Fp32RMSNorm(128).to(device=device, dtype=torch.bfloat16)
    k_norm = Fp32RMSNorm(128).to(device=device, dtype=torch.bfloat16)
    q_norm.weight.uniform_(-0.2, 0.2)
    k_norm.weight.uniform_(-0.2, 0.2)

    # Warmup (records @replay_launches) and verify second call replays without
    # re-running the Python wrapper body.
    from sglang.kernels.ops.diffusion.rope import praxis_rope_rmsnorm_triton as mod

    q1, k1 = praxis_qk_rope_rmsnorm(q, k, rope128, q_norm.weight, k_norm.weight)
    q2 = torch.randn_like(q)
    k2 = torch.randn_like(k)
    with patch.object(
        mod,
        "can_use_praxis_qk_rope_rmsnorm",
        side_effect=AssertionError("not replayed"),
    ):
        q_got, k_got = praxis_qk_rope_rmsnorm(
            q2, k2, rope128, q_norm.weight, k_norm.weight
        )
    q_ref, k_ref = _eager_gated_qk(q2, k2, rope128, q_norm, k_norm)
    assert torch.equal(q_got, q_ref)
    assert torch.equal(k_got, k_ref)

    x64 = torch.randn(1, 33, 16 * 64, device=device, dtype=torch.bfloat16)
    rope64 = _rope_table(1, 33, 64, device)
    praxis_rope_rmsnorm(x64, rope64)
    x64_2 = torch.randn_like(x64)
    with patch.object(
        mod, "can_use_praxis_rope_rmsnorm", side_effect=AssertionError("not replayed")
    ):
        x64_got = praxis_rope_rmsnorm(x64_2, rope64)
    assert torch.equal(x64_got, _eager_action_qk(x64_2, rope64, 16))

    # CUDA graph capture and replay on new inputs.
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        gq, gk = praxis_qk_rope_rmsnorm(q, k, rope128, q_norm.weight, k_norm.weight)
    q.copy_(q2)
    k.copy_(k2)
    g.replay()
    assert torch.equal(gq, q_ref)
    assert torch.equal(gk, k_ref)
    del q1, k1


@torch.inference_mode()
def test_praxis_gate_skips_first_sight_verify_during_graph_capture(monkeypatch):
    _GATED_ATTN_QK_GATE.disabled = False
    _GATED_ATTN_QK_GATE.verified = False
    device = torch.device("cuda")
    attn = (
        GatedAttention(dim=3072, head_dim=128, num_kv_heads=8, backend="triton")
        .to(device=device, dtype=torch.bfloat16)
        .eval()
    )
    x = torch.randn(1, 16, 3072, device=device, dtype=torch.bfloat16)
    rope = _rope_table(1, 16, 128, device)
    q, k, _ = attn.in_proj(x)
    expected = attn._eager_qk(q, k, rope)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    actual = attn._prepare_qk(q, k, rope)
    assert not _GATED_ATTN_QK_GATE.verified
    assert not _GATED_ATTN_QK_GATE.disabled
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
