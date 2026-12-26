"""Bit-exact Praxis-1 fused RoPE + RMSNorm + head-transpose tests."""

import sys
from contextlib import nullcontext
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
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.praxis import (
    aten_rms_norm,
    eager_expert_qk,
    eager_gated_qk,
    praxis_rope_table,
)

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture
def fresh_gates(monkeypatch):
    # The gates are module globals shared by every GatedAttention and ActionExpertBlock.
    for gate in (_GATED_ATTN_QK_GATE, _ACTION_EXPERT_QK_GATE):
        monkeypatch.setattr(gate, "disabled", False)
        monkeypatch.setattr(gate, "verified", False)


@pytest.mark.parametrize(
    "b,s,b_rope,hq,hkv,w_dtype,scale",
    [
        (1, 1, 1, 24, 8, torch.bfloat16, 1.0),
        (1, 33, 1, 24, 8, torch.bfloat16, 1e-4),
        (1, 257, 1, 24, 8, torch.float32, 10.0),
        (2, 513, 1, 24, 8, torch.bfloat16, 100.0),
        (2, 129, 2, 4, 12, torch.bfloat16, 1e-2),
    ],
)
@torch.inference_mode()
def test_praxis_qk_rope_rmsnorm_matches_eager(b, s, b_rope, hq, hkv, w_dtype, scale):
    torch.manual_seed(0)
    device = torch.device("cuda")
    q = torch.randn(b, s, hq * 128, device=device, dtype=torch.bfloat16) * scale
    k = torch.randn(b, s, hkv * 128, device=device, dtype=torch.bfloat16) * scale
    rope = praxis_rope_table(b_rope, s, 128, device)
    q_norm = Fp32RMSNorm(128).to(device=device, dtype=w_dtype)
    k_norm = Fp32RMSNorm(128).to(device=device, dtype=w_dtype)
    q_norm.weight.uniform_(-0.5, 0.5)
    k_norm.weight.uniform_(-0.5, 0.5)

    assert can_use_praxis_qk_rope_rmsnorm(q, k, rope, q_norm.weight, k_norm.weight)
    q_got, k_got = praxis_qk_rope_rmsnorm(q, k, rope, q_norm.weight, k_norm.weight)
    # The kernel implements ATen's reduction order, not PyTorch's optional
    # Quack replacement. Change only the oracle, not the kernel under test.
    with aten_rms_norm():
        q_ref, k_ref = eager_gated_qk(q, k, rope, q_norm, k_norm)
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
    rope = praxis_rope_table(b_rope, s, 64, device)

    assert can_use_praxis_rope_rmsnorm(x, rope)
    got = praxis_rope_rmsnorm(x, rope)
    ref = eager_expert_qk(x, rope, heads)
    assert got.is_contiguous()
    assert torch.equal(got, ref)


@pytest.mark.parametrize("worker_policy", [True, False])
@torch.inference_mode()
def test_praxis_gated_attention_fast_path(worker_policy, fresh_gates):
    torch.manual_seed(2)
    device = torch.device("cuda")

    # GatedAttention (production head_dim=128, GQA 24:8)
    with aten_rms_norm() if worker_policy else nullcontext():
        attn = (
            GatedAttention(dim=3072, head_dim=128, num_kv_heads=8, backend="triton")
            .to(device=device, dtype=torch.bfloat16)
            .eval()
        )
        for param in attn.parameters():
            param.normal_(std=0.05)
        x = torch.randn(1, 64, 3072, device=device, dtype=torch.bfloat16)
        rope = praxis_rope_table(1, 64, 128, device)
        mask = torch.ones(64, 64, device=device, dtype=torch.bool)
        with patch.object(_GATED_ATTN_QK_GATE, "disabled", True):
            eager_out = attn(x, rope=rope, mask=mask)
        fused_out = attn(x, rope=rope, mask=mask)
    if worker_policy:
        assert attn._fuse_qk
        assert _GATED_ATTN_QK_GATE.verified
    else:
        assert bool(_GATED_ATTN_QK_GATE.verified) == attn._fuse_qk
    assert not _GATED_ATTN_QK_GATE.disabled
    assert torch.equal(fused_out, eager_out)


@torch.inference_mode()
def test_praxis_gated_attention_skips_fusion_when_not_aten_rmsnorm(
    monkeypatch, fresh_gates
):
    from sglang.multimodal_gen.runtime.models.dits import praxis_layers

    monkeypatch.setattr(praxis_layers, "uses_aten_rms_norm", lambda: False)
    device = torch.device("cuda")
    attn = (
        GatedAttention(dim=3072, head_dim=128, num_kv_heads=8, backend="triton")
        .to(device=device, dtype=torch.bfloat16)
        .eval()
    )
    assert not attn._fuse_qk
    for param in attn.parameters():
        param.normal_(std=0.05)
    x = torch.randn(1, 16, 3072, device=device, dtype=torch.bfloat16)
    rope = praxis_rope_table(1, 16, 128, device)
    q, k, _ = attn.in_proj(x)
    expected = attn._eager_qk(q, k, rope)
    actual = attn._prepare_qk(q, k, rope)
    assert not _GATED_ATTN_QK_GATE.verified
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)


@torch.inference_mode()
def test_praxis_action_expert_fast_path(fresh_gates):
    torch.manual_seed(2)
    device = torch.device("cuda")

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
        q_table = praxis_rope_table(1, q_len, 64, device)
        k_table = praxis_rope_table(1, kv_len, 64, device) if is_cross else q_table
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
    rope128 = praxis_rope_table(1, 8, 128, device)
    w = torch.zeros(128, device=device, dtype=torch.bfloat16)

    assert not can_use_praxis_qk_rope_rmsnorm(q.float(), k.float(), rope128, w, w)
    assert not can_use_praxis_qk_rope_rmsnorm(
        q.cpu(), k.cpu(), rope128.cpu(), w.cpu(), w.cpu()
    )
    q_grad = q.clone().requires_grad_(True)
    assert not can_use_praxis_qk_rope_rmsnorm(q_grad, k, rope128, w, w)

    x64 = torch.randn(1, 8, 128, device=device, dtype=torch.bfloat16)
    rope64 = praxis_rope_table(1, 8, 64, device)
    assert not can_use_praxis_rope_rmsnorm(x64.float(), rope64)
    assert not can_use_praxis_rope_rmsnorm(x64.transpose(1, 2), rope64)
    assert not can_use_praxis_rope_rmsnorm(x64.clone().requires_grad_(True), rope64)

    # A recorded launch must not skip the grad check.
    with torch.no_grad():
        praxis_qk_rope_rmsnorm(q, k, rope128, w, w)
        praxis_rope_rmsnorm(x64, rope64)
    with pytest.raises(ValueError):
        praxis_qk_rope_rmsnorm(q_grad, k, rope128, w, w)
    with pytest.raises(ValueError):
        praxis_rope_rmsnorm(x64.clone().requires_grad_(True), rope64)


@torch.inference_mode()
def test_praxis_replay_launches_and_cuda_graph(monkeypatch):
    monkeypatch.setattr(fast_launch, "_ENABLED", True)
    torch.manual_seed(3)
    device = torch.device("cuda")

    q = torch.randn(1, 64, 24 * 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 64, 8 * 128, device=device, dtype=torch.bfloat16)
    rope128 = praxis_rope_table(1, 64, 128, device)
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
    with aten_rms_norm():
        q_ref, k_ref = eager_gated_qk(q2, k2, rope128, q_norm, k_norm)
    assert torch.equal(q_got, q_ref)
    assert torch.equal(k_got, k_ref)

    x64 = torch.randn(1, 33, 16 * 64, device=device, dtype=torch.bfloat16)
    rope64 = praxis_rope_table(1, 33, 64, device)
    praxis_rope_rmsnorm(x64, rope64)
    x64_2 = torch.randn_like(x64)
    with patch.object(
        mod, "can_use_praxis_rope_rmsnorm", side_effect=AssertionError("not replayed")
    ):
        x64_got = praxis_rope_rmsnorm(x64_2, rope64)
    assert torch.equal(x64_got, eager_expert_qk(x64_2, rope64, 16))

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
def test_praxis_gate_skips_first_sight_verify_during_graph_capture(
    monkeypatch, fresh_gates
):
    device = torch.device("cuda")
    with aten_rms_norm():
        attn = (
            GatedAttention(dim=3072, head_dim=128, num_kv_heads=8, backend="triton")
            .to(device=device, dtype=torch.bfloat16)
            .eval()
        )
        # QKVProjection allocates with torch.empty; garbage NaNs would fail torch.equal.
        for param in attn.parameters():
            param.normal_(std=0.05)
        x = torch.randn(1, 16, 3072, device=device, dtype=torch.bfloat16)
        rope = praxis_rope_table(1, 16, 128, device)
        q, k, _ = attn.in_proj(x)
        expected = attn._eager_qk(q, k, rope)

        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        actual = attn._prepare_qk(q, k, rope)
    assert not _GATED_ATTN_QK_GATE.verified
    assert not _GATED_ATTN_QK_GATE.disabled
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)


@torch.inference_mode()
def test_praxis_oom_propagates_and_keeps_fusion(fresh_gates):
    from sglang.kernels.ops import diffusion as diffusion_ops

    torch.manual_seed(4)
    device = torch.device("cuda")
    q = torch.randn(1, 16, 3072, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 16, 1024, device=device, dtype=torch.bfloat16)
    rope128 = praxis_rope_table(1, 16, 128, device)
    rope64 = praxis_rope_table(1, 16, 64, device)
    with aten_rms_norm():
        attn = GatedAttention(
            dim=3072, head_dim=128, num_kv_heads=8, backend="triton"
        ).to(device=device, dtype=torch.bfloat16)
        block = ActionExpertBlock(
            dim=1024, num_heads=16, head_dim=64, is_cross=False
        ).to(device=device, dtype=torch.bfloat16)
        for gate, op, prepare in (
            (
                _GATED_ATTN_QK_GATE,
                "praxis_qk_rope_rmsnorm",
                lambda: attn._prepare_qk(q, k, rope128),
            ),
            (
                _ACTION_EXPERT_QK_GATE,
                "praxis_rope_rmsnorm",
                lambda: block._prepare_qk_tensor(k, rope64),
            ),
        ):
            # An OOM before the first-sight check, then one after it.
            for verified in (False, True):
                assert gate.verified is verified
                with (
                    patch.object(
                        diffusion_ops,
                        op,
                        side_effect=torch.OutOfMemoryError("simulated OOM"),
                    ),
                    pytest.raises(torch.OutOfMemoryError),
                ):
                    prepare()
                assert gate.verified is verified
                assert not gate.disabled
                prepare()
                assert gate.verified


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
