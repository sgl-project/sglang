# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU parity and registry tests for LTX-2 DiT Triton fast paths."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

try:
    import torch_npu
except ImportError:
    torch_npu = None

_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()
_NPU_ONLY = pytest.mark.skipif(not _HAS_NPU, reason="Requires Ascend NPU")


def _eager_rms_norm_modulate(
    x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float
) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), eps=eps) * (1 + scale) + shift


def _eager_split_rotary(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    b, t, _ = x.shape
    _, h, _, r = cos.shape
    xv = x.reshape(b, t, h, -1).swapaxes(1, 2)
    split_x = xv.reshape(*xv.shape[:-1], 2, r)
    out = split_x * cos.unsqueeze(-2)
    out[..., :1, :].addcmul_(-sin.unsqueeze(-2), split_x[..., 1:, :])
    out[..., 1:, :].addcmul_(sin.unsqueeze(-2), split_x[..., :1, :])
    return (
        out.reshape(*out.shape[:-2], 2 * r).swapaxes(1, 2).reshape(b, t, -1).to(x.dtype)
    )


def test_diffusion_registry_ltx2_npu_capabilities():
    import sglang.kernels.ops.diffusion  # noqa: F401
    from sglang.kernels.registry import registry
    from sglang.kernels.spec import CapabilityRequirement, KernelBackend

    for op_name in (
        "diffusion.ltx2_rms_norm_modulate_npu",
        "diffusion.ltx2_gated_resnorm_npu",
        "diffusion.ltx2_gated_resnorm_modulate_npu",
        "diffusion.ltx2_res_rmsnorm_dual_modulate_npu",
        "diffusion.apply_ltx2_split_rotary_emb_npu",
    ):
        spec = registry.get_backend(op_name, KernelBackend.TRITON)
        assert spec is not None, f"Missing TRITON registration for {op_name}"
        assert spec.capabilities == frozenset({CapabilityRequirement.NPU})


@_NPU_ONLY
@pytest.mark.parametrize(
    "batch,seq_len,hidden,mod_batch,per_token,strided_unbind",
    [
        (1, 64, 4096, 1, False, False),
        (2, 33, 4096, 1, True, False),
        (2, 16, 4096, 2, False, True),
        (1, 64, 2048, 1, False, False),
        (2, 1, 2048, 2, True, False),
        (1, 17, 3072, 1, False, False),
        (1, 0, 2048, 1, False, False),
    ],
)
def test_ltx2_rms_norm_modulate_npu_parity(
    batch, seq_len, hidden, mod_batch, per_token, strided_unbind
):
    from sglang.kernels.ops.diffusion import (
        can_use_ltx2_rms_norm_modulate_npu,
        ltx2_rms_norm_modulate_npu,
    )

    torch.manual_seed(42)
    x = torch.randn(batch, seq_len, hidden, device="npu", dtype=torch.bfloat16)
    s_t = seq_len if per_token else 1
    if strided_unbind:
        packed = (
            torch.randn(mod_batch, s_t, 3, hidden, device="npu", dtype=torch.bfloat16)
            * 0.2
        )
        shift, scale, _ = packed.unbind(dim=2)
    else:
        scale = (
            torch.randn(mod_batch, s_t, hidden, device="npu", dtype=torch.bfloat16)
            * 0.2
        )
        shift = (
            torch.randn(mod_batch, s_t, hidden, device="npu", dtype=torch.bfloat16)
            * 0.2
        )
    with torch.no_grad():
        if seq_len > 0:
            assert can_use_ltx2_rms_norm_modulate_npu(x, scale, shift)
        else:
            assert not can_use_ltx2_rms_norm_modulate_npu(x, scale, shift)
        out = ltx2_rms_norm_modulate_npu(x, scale, shift, 1e-6)
        ref = _eager_rms_norm_modulate(x, scale, shift, 1e-6)
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=1e-2)


@_NPU_ONLY
@pytest.mark.parametrize(
    "batch,seq_len,hidden,mod_batch,per_token,has_gate",
    [
        (1, 64, 4096, 1, False, True),
        (2, 33, 4096, 1, True, True),
        (1, 64, 2048, 1, False, True),
        (2, 19, 3072, 2, False, True),
        (2, 19, 4096, 2, False, False),
        (1, 1, 2048, 1, True, False),
    ],
)
def test_ltx2_resnorm_fusions_npu_parity(
    batch, seq_len, hidden, mod_batch, per_token, has_gate
):
    from sglang.kernels.ops.diffusion import (
        can_use_ltx2_gated_resnorm_modulate_npu,
        can_use_ltx2_gated_resnorm_npu,
        can_use_ltx2_res_rmsnorm_dual_modulate_npu,
        ltx2_gated_resnorm_modulate_npu,
        ltx2_gated_resnorm_npu,
        ltx2_res_rmsnorm_dual_modulate_npu,
    )

    torch.manual_seed(43)
    r = torch.randn(batch, seq_len, hidden, device="npu", dtype=torch.bfloat16)
    u = torch.randn(batch, seq_len, hidden, device="npu", dtype=torch.bfloat16)
    s_t = seq_len if per_token else 1
    packed = (
        torch.randn(mod_batch, s_t, 5, hidden, device="npu", dtype=torch.bfloat16) * 0.2
    )
    g, s1, sh1, s2, sh2 = packed.unbind(dim=2)

    with torch.no_grad():
        if has_gate:
            assert can_use_ltx2_gated_resnorm_npu(r, u, g)
            ro, no = ltx2_gated_resnorm_npu(r, u, g, 1e-6)
            ref_r = r + u * g
            ref_n = F.rms_norm(ref_r, (hidden,), eps=1e-6)
            assert torch.equal(ro, ref_r)
            torch.testing.assert_close(no.float(), ref_n.float(), atol=2e-2, rtol=1e-2)

            assert can_use_ltx2_gated_resnorm_modulate_npu(r, u, g, s1, sh1)
            ro2, mo1 = ltx2_gated_resnorm_modulate_npu(r, u, g, s1, sh1, 1e-6)
            assert torch.equal(ro2, ref_r)
            torch.testing.assert_close(
                mo1.float(), (ref_n * (1 + s1) + sh1).float(), atol=2e-2, rtol=1e-2
            )

        gate_arg = g if has_gate else None
        assert can_use_ltx2_res_rmsnorm_dual_modulate_npu(
            r, u, s1, sh1, s2, sh2, gate=gate_arg
        )
        rd, m1, m2 = ltx2_res_rmsnorm_dual_modulate_npu(
            r, u, s1, sh1, s2, sh2, 1e-6, gate=gate_arg
        )
        ref_rd = r + u * g if has_gate else r + u
        ref_nd = F.rms_norm(ref_rd, (hidden,), eps=1e-6)
        assert torch.equal(rd, ref_rd)
        torch.testing.assert_close(
            m1.float(), (ref_nd * (1 + s1) + sh1).float(), atol=2e-2, rtol=1e-2
        )
        torch.testing.assert_close(
            m2.float(), (ref_nd * (1 + s2) + sh2).float(), atol=2e-2, rtol=1e-2
        )


@_NPU_ONLY
@pytest.mark.parametrize(
    "batch,seq_len,num_heads,head_dim",
    [
        (1, 128, 32, 128),
        (2, 33, 32, 64),
        (1, 17, 24, 96),
        (1, 1, 32, 128),
    ],
)
def test_ltx2_split_rotary_npu_bitexact(batch, seq_len, num_heads, head_dim):
    from sglang.kernels.ops.diffusion import (
        apply_ltx2_split_rotary_emb_npu,
        can_use_ltx2_split_rotary_npu,
    )

    torch.manual_seed(44)
    x = torch.randn(
        batch, seq_len, num_heads * head_dim, device="npu", dtype=torch.bfloat16
    )
    cos = torch.randn(
        batch, num_heads, seq_len, head_dim // 2, device="npu", dtype=torch.bfloat16
    )
    sin = torch.randn(
        batch, num_heads, seq_len, head_dim // 2, device="npu", dtype=torch.bfloat16
    )
    with torch.no_grad():
        assert can_use_ltx2_split_rotary_npu(x, cos, sin)
        out = apply_ltx2_split_rotary_emb_npu(x, cos, sin)
        ref = _eager_split_rotary(x, cos, sin)
    assert torch.equal(out, ref)


@_NPU_ONLY
def test_ltx2_npu_guards_autograd_compile_and_fractal_nz():
    from sglang.kernels.ops.diffusion import (
        apply_ltx2_split_rotary_emb_npu,
        can_use_ltx2_gated_resnorm_modulate_npu,
        can_use_ltx2_gated_resnorm_npu,
        can_use_ltx2_res_rmsnorm_dual_modulate_npu,
        can_use_ltx2_rms_norm_modulate_npu,
        can_use_ltx2_split_rotary_npu,
        ltx2_rms_norm_modulate_npu,
    )

    x = torch.randn(1, 16, 64, device="npu", dtype=torch.bfloat16)
    s = torch.randn(1, 1, 64, device="npu", dtype=torch.bfloat16)
    cos = torch.randn(1, 2, 16, 16, device="npu", dtype=torch.bfloat16)

    with torch.enable_grad():
        assert not can_use_ltx2_rms_norm_modulate_npu(x, s, s)
        assert not can_use_ltx2_gated_resnorm_npu(x, x, s)
        assert not can_use_ltx2_gated_resnorm_modulate_npu(x, x, s, s, s)
        assert not can_use_ltx2_res_rmsnorm_dual_modulate_npu(x, x, s, s, s, s, gate=s)
        assert not can_use_ltx2_split_rotary_npu(x, cos, cos)

    with torch.no_grad(), patch("torch.compiler.is_compiling", return_value=True):
        assert not can_use_ltx2_rms_norm_modulate_npu(x, s, s)
        assert not can_use_ltx2_gated_resnorm_npu(x, x, s)
        assert not can_use_ltx2_gated_resnorm_modulate_npu(x, x, s, s, s)
        assert not can_use_ltx2_res_rmsnorm_dual_modulate_npu(x, x, s, s, s, s, gate=s)
        assert not can_use_ltx2_split_rotary_npu(x, cos, cos)

    with torch.no_grad(), patch.object(torch_npu, "get_npu_format", return_value=29):
        assert not can_use_ltx2_rms_norm_modulate_npu(x, s, s)
        assert not can_use_ltx2_gated_resnorm_npu(x, x, s)
        assert not can_use_ltx2_gated_resnorm_modulate_npu(x, x, s, s, s)
        assert not can_use_ltx2_res_rmsnorm_dual_modulate_npu(x, x, s, s, s, s, gate=s)
        assert not can_use_ltx2_split_rotary_npu(x, cos, cos)
        with pytest.raises(ValueError):
            ltx2_rms_norm_modulate_npu(x, s, s, 1e-6)
        with pytest.raises(ValueError):
            apply_ltx2_split_rotary_emb_npu(x, cos, cos)

    # Oversized half_dim > 1024 must be rejected cleanly.
    big_x = torch.randn(1, 2, 4096, device="npu", dtype=torch.bfloat16)
    big_cos = torch.randn(1, 1, 2, 2048, device="npu", dtype=torch.bfloat16)
    with torch.no_grad():
        assert not can_use_ltx2_split_rotary_npu(big_x, big_cos, big_cos)
        with pytest.raises(ValueError):
            apply_ltx2_split_rotary_emb_npu(big_x, big_cos, big_cos)

    # Head stride that would overflow int32 2D offsets must be rejected cleanly.
    from sglang.kernels.ops.diffusion.norm import ltx2_dit_npu_triton as ltx2_mod

    # Direct boundary/overflow checks (including masked tile lanes and single-head).
    assert ltx2_mod._split_rotary_offsets_fit_int32(32, 64, 70_400_000, 70_400_000)
    assert not ltx2_mod._split_rotary_offsets_fit_int32(
        32, 64, 200_000_000, 200_000_000
    )
    assert not ltx2_mod._split_rotary_offsets_fit_int32(
        3, 17, (ltx2_mod._INT32_MAX - 20) // 2, 17
    )
    assert ltx2_mod._split_rotary_offsets_fit_int32(1, 64, 1 << 40, 1 << 40)

    x_ovf = torch.randn(1, 1, 1024, device="npu", dtype=torch.bfloat16)
    cos_ovf = torch.randn(1, 16, 1, 32, device="npu", dtype=torch.bfloat16)
    with (
        torch.no_grad(),
        patch.object(ltx2_mod, "_split_rotary_offsets_fit_int32", return_value=False),
    ):
        assert not can_use_ltx2_split_rotary_npu(x_ovf, cos_ovf, cos_ovf)
        with pytest.raises(ValueError):
            apply_ltx2_split_rotary_emb_npu(x_ovf, cos_ovf, cos_ovf)
