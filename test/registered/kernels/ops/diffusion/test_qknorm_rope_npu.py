# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU parity and guard tests for ``fused_inplace_qknorm_rope_npu``."""

from __future__ import annotations

import sys
from unittest import mock

import pytest
import torch

import sglang.kernels.ops.diffusion.rope.qknorm_rope_npu_triton as qknorm_npu_mod
from sglang.kernels.ops.diffusion import (
    can_use_fused_inplace_qknorm_rope_npu,
    fused_inplace_qknorm_rope_npu,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")

try:
    import torch_npu
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


def _reference_qknorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    is_neox: bool,
    eps: float,
    rope_dim: int,
    round_norm_before_rope: bool,
    cache_has_full_width: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    def _rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = xf * rstd * w.float()
        return out.to(x.dtype).float() if round_norm_before_rope else out

    cs = cos_sin_cache.index_select(0, positions.long()).view(
        q.shape[0], q.shape[1], 1, -1
    )
    cs = cs.float()
    half = rope_dim // 2

    def _rope(x_norm: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        x_rot = x_norm[..., :rope_dim]
        x_pass = x_norm[..., rope_dim:]
        if is_neox:
            x1, x2 = x_rot[..., :half], x_rot[..., half:]
            if cache_has_full_width:
                c1, c2 = cs[..., :half], cs[..., half:rope_dim]
                s1, s2 = (
                    cs[..., rope_dim : rope_dim + half],
                    cs[..., rope_dim + half :],
                )
            else:
                c1 = c2 = cs[..., :half]
                s1 = s2 = cs[..., half:]
            out_rot = torch.cat((x1 * c1 - x2 * s1, x2 * c2 + x1 * s2), dim=-1)
        else:
            x0, x1 = x_rot[..., 0::2], x_rot[..., 1::2]
            if cache_has_full_width:
                c0, c1 = cs[..., 0:rope_dim:2], cs[..., 1:rope_dim:2]
                s0, s1 = cs[..., rope_dim::2], cs[..., rope_dim + 1 :: 2]
            else:
                c0 = c1 = cs[..., :half]
                s0 = s1 = cs[..., half:]
            out_rot = torch.empty_like(x_rot)
            out_rot[..., 0::2] = x0 * c0 - x1 * s0
            out_rot[..., 1::2] = x1 * c1 + x0 * s1
        out = torch.cat((out_rot, x_pass), dim=-1) if x_pass.shape[-1] > 0 else out_rot
        return out.to(out_dtype)

    return _rope(_rmsnorm(q, qw), q.dtype), _rope(_rmsnorm(k, kw), k.dtype)


def test_registry_advertises_npu_for_fused_inplace_qknorm_rope():
    import sglang.kernels.ops.diffusion as diff_ops
    from sglang.kernels.registry import registry
    from sglang.kernels.spec import CapabilityRequirement, KernelBackend

    spec = registry.get_backend(
        "diffusion.fused_inplace_qknorm_rope", KernelBackend.TRITON
    )
    assert spec is not None
    assert spec.target.endswith(":fused_inplace_qknorm_rope_npu")
    assert CapabilityRequirement.NPU in spec.capabilities
    assert diff_ops.fused_inplace_qknorm_rope_npu is fused_inplace_qknorm_rope_npu
    assert (
        diff_ops.can_use_fused_inplace_qknorm_rope_npu
        is can_use_fused_inplace_qknorm_rope_npu
    )


def test_can_use_fused_inplace_qknorm_rope_npu_rejects_cpu():
    q = torch.randn(1, 16, 4, 64, dtype=torch.bfloat16)
    k = torch.randn(1, 16, 4, 64, dtype=torch.bfloat16)
    qw = torch.ones(64, dtype=torch.bfloat16)
    kw = torch.ones(64, dtype=torch.bfloat16)
    cache = torch.randn(16, 64, dtype=torch.float32)
    pos = torch.arange(16, dtype=torch.long)
    assert not can_use_fused_inplace_qknorm_rope_npu(
        q, k, qw, kw, cache, pos, is_neox=True, head_dim=64, rope_dim=64
    )


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("is_neox", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("cache_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("round_norm", [False, True])
@pytest.mark.parametrize("full_width", [False, True])
def test_fused_inplace_qknorm_rope_npu_parity(
    is_neox: bool,
    dtype: torch.dtype,
    cache_dtype: torch.dtype,
    round_norm: bool,
    full_width: bool,
):
    if round_norm and cache_dtype not in (dtype, torch.float32):
        pytest.skip("round_norm_before_rope requires matching or fp32 cache dtype")
    torch.manual_seed(42)
    dev = torch.device("npu:0")
    b, s, hq, hk, d, rot = 2, 65, 16, 8, 128, 128
    q0 = torch.randn(b, s, hq, d, device=dev, dtype=dtype)
    k0 = torch.randn(b, s, hk, d, device=dev, dtype=dtype)
    qw = (torch.rand(d, device=dev, dtype=dtype) + 0.5).contiguous()
    kw = (torch.rand(d, device=dev, dtype=dtype) + 0.5).contiguous()
    cwidth = 2 * rot if full_width else rot
    cache = torch.randn(s + 10, cwidth, device=dev, dtype=cache_dtype)
    pos = torch.randint(0, s + 10, (b * s,), device=dev, dtype=torch.long)

    with torch.no_grad():
        assert can_use_fused_inplace_qknorm_rope_npu(
            q0,
            k0,
            qw,
            kw,
            cache,
            pos,
            is_neox=is_neox,
            head_dim=d,
            rope_dim=rot,
            round_norm_before_rope=round_norm,
            cache_has_full_width=full_width,
        )
        q_ref, k_ref = _reference_qknorm_rope(
            q0,
            k0,
            qw,
            kw,
            cache,
            pos,
            is_neox=is_neox,
            eps=1e-6,
            rope_dim=rot,
            round_norm_before_rope=round_norm,
            cache_has_full_width=full_width,
        )
        q_out, k_out = q0.clone(), k0.clone()
        fused_inplace_qknorm_rope_npu(
            q_out,
            k_out,
            qw,
            kw,
            cache,
            pos,
            is_neox=is_neox,
            eps=1e-6,
            head_dim=d,
            rope_dim=rot,
            round_norm_before_rope=round_norm,
            cache_has_full_width=full_width,
        )
        atol = 3e-2 if dtype is torch.bfloat16 else 5e-3
        rtol = 2e-2 if dtype is torch.bfloat16 else 5e-3
        torch.testing.assert_close(q_out, q_ref, atol=atol, rtol=rtol)
        torch.testing.assert_close(k_out, k_ref, atol=atol, rtol=rtol)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("is_neox", [False, True])
@pytest.mark.parametrize(
    ("b", "s", "hq", "hk", "d", "rot"),
    [
        (1, 129, 24, 24, 64, 64),
        (1, 129, 24, 24, 128, 64),
        (1, 64, 7, 3, 128, 32),
        (1, 64, 1, 1, 128, 128),
        (1, 64, 8, 8, 256, 256),
        (1, 64, 8, 8, 256, 128),
    ],
)
def test_fused_inplace_qknorm_rope_npu_shapes_and_partial_rot(
    is_neox: bool, b: int, s: int, hq: int, hk: int, d: int, rot: int
):
    torch.manual_seed(42)
    dev = torch.device("npu:0")
    q0 = torch.randn(b, s, hq, d, device=dev, dtype=torch.bfloat16)
    k0 = torch.randn(b, s, hk, d, device=dev, dtype=torch.bfloat16)
    qw = (torch.rand(d, device=dev, dtype=torch.bfloat16) + 0.5).contiguous()
    kw = (torch.rand(d, device=dev, dtype=torch.bfloat16) + 0.5).contiguous()
    cache = torch.randn(s, rot, device=dev, dtype=torch.float32)
    pos = torch.arange(s, device=dev, dtype=torch.long).repeat(b)

    with torch.no_grad():
        q_ref, k_ref = _reference_qknorm_rope(
            q0,
            k0,
            qw,
            kw,
            cache,
            pos,
            is_neox=is_neox,
            eps=1e-6,
            rope_dim=rot,
            round_norm_before_rope=False,
            cache_has_full_width=False,
        )
        q_out, k_out = q0.clone(), k0.clone()
        fused_inplace_qknorm_rope_npu(
            q_out,
            k_out,
            qw,
            kw,
            cache,
            pos,
            is_neox=is_neox,
            eps=1e-6,
            head_dim=d,
            rope_dim=rot,
        )
        torch.testing.assert_close(q_out, q_ref, atol=3e-2, rtol=2e-2)
        torch.testing.assert_close(k_out, k_ref, atol=3e-2, rtol=2e-2)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("is_neox", [False, True])
def test_fused_inplace_qknorm_rope_npu_strided_qkv_leaves_v_untouched(is_neox: bool):
    torch.manual_seed(42)
    dev = torch.device("npu:0")
    b, s, hq, hk, d = 2, 64, 12, 6, 128
    qkv = torch.randn(b, s, (hq + 2 * hk) * d, device=dev, dtype=torch.bfloat16)
    q_slice = qkv[:, :, : hq * d].view(b, s, hq, d)
    k_slice = qkv[:, :, hq * d : (hq + hk) * d].view(b, s, hk, d)
    v_slice = qkv[:, :, (hq + hk) * d :].view(b, s, hk, d)
    v_before = v_slice.clone()

    qw = (torch.rand(d, device=dev, dtype=torch.bfloat16) + 0.5).contiguous()
    kw = (torch.rand(d, device=dev, dtype=torch.bfloat16) + 0.5).contiguous()
    cache = torch.randn(s, d, device=dev, dtype=torch.float32)
    pos = torch.arange(s, device=dev, dtype=torch.long).repeat(b)

    with torch.no_grad():
        q_ref, k_ref = _reference_qknorm_rope(
            q_slice.clone(),
            k_slice.clone(),
            qw,
            kw,
            cache,
            pos,
            is_neox=is_neox,
            eps=1e-6,
            rope_dim=d,
            round_norm_before_rope=False,
            cache_has_full_width=False,
        )
        assert not can_use_fused_inplace_qknorm_rope_npu(
            q_slice,
            k_slice,
            qw,
            kw,
            cache,
            pos,
            is_neox=is_neox,
            head_dim=d,
            rope_dim=d,
            allow_strided_qk=False,
        )
        assert can_use_fused_inplace_qknorm_rope_npu(
            q_slice,
            k_slice,
            qw,
            kw,
            cache,
            pos,
            is_neox=is_neox,
            head_dim=d,
            rope_dim=d,
            allow_strided_qk=True,
        )
        fused_inplace_qknorm_rope_npu(
            q_slice,
            k_slice,
            qw,
            kw,
            cache,
            pos,
            is_neox=is_neox,
            eps=1e-6,
            head_dim=d,
            rope_dim=d,
            allow_strided_qk=True,
        )
        assert torch.equal(v_slice, v_before)
        torch.testing.assert_close(q_slice, q_ref, atol=3e-2, rtol=2e-2)
        torch.testing.assert_close(k_slice, k_ref, atol=3e-2, rtol=2e-2)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("is_neox", [False, True])
def test_fused_inplace_qknorm_rope_npu_large_tokens_above_65535(is_neox: bool):
    torch.manual_seed(42)
    dev = torch.device("npu:0")
    b, s, h, d = 1, 70000, 2, 64
    q0 = torch.randn(b, s, h, d, device=dev, dtype=torch.bfloat16)
    k0 = torch.randn(b, s, h, d, device=dev, dtype=torch.bfloat16)
    qw = (torch.rand(d, device=dev, dtype=torch.bfloat16) + 0.5).contiguous()
    kw = (torch.rand(d, device=dev, dtype=torch.bfloat16) + 0.5).contiguous()
    cache = torch.randn(s, d, device=dev, dtype=torch.float32)
    pos = torch.arange(s, device=dev, dtype=torch.long)

    with torch.no_grad():
        q_ref, k_ref = _reference_qknorm_rope(
            q0,
            k0,
            qw,
            kw,
            cache,
            pos,
            is_neox=is_neox,
            eps=1e-6,
            rope_dim=d,
            round_norm_before_rope=False,
            cache_has_full_width=False,
        )
        q_out, k_out = q0.clone(), k0.clone()
        fused_inplace_qknorm_rope_npu(
            q_out, k_out, qw, kw, cache, pos, is_neox=is_neox, head_dim=d, rope_dim=d
        )
        torch.testing.assert_close(q_out, q_ref, atol=3e-2, rtol=2e-2)
        torch.testing.assert_close(k_out, k_ref, atol=3e-2, rtol=2e-2)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_fused_inplace_qknorm_rope_npu_guards():
    dev = torch.device("npu:0")
    q = torch.randn(1, 16, 4, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 16, 4, 128, device=dev, dtype=torch.bfloat16)
    qw = torch.ones(128, device=dev, dtype=torch.bfloat16)
    kw = torch.ones(128, device=dev, dtype=torch.bfloat16)
    cache = torch.randn(16, 128, device=dev, dtype=torch.float32)
    pos = torch.arange(16, device=dev, dtype=torch.long)

    with torch.enable_grad():
        assert not can_use_fused_inplace_qknorm_rope_npu(
            q, k, qw, kw, cache, pos, is_neox=True, head_dim=128, rope_dim=128
        )
        with pytest.raises(RuntimeError):
            fused_inplace_qknorm_rope_npu(
                q, k, qw, kw, cache, pos, is_neox=True, head_dim=128, rope_dim=128
            )

    with torch.no_grad():
        with mock.patch("torch.compiler.is_compiling", return_value=True):
            assert not can_use_fused_inplace_qknorm_rope_npu(
                q, k, qw, kw, cache, pos, is_neox=True, head_dim=128, rope_dim=128
            )

        with mock.patch.object(torch_npu, "get_npu_format", return_value=29):
            assert not can_use_fused_inplace_qknorm_rope_npu(
                q, k, qw, kw, cache, pos, is_neox=True, head_dim=128, rope_dim=128
            )
            with pytest.raises(RuntimeError):
                fused_inplace_qknorm_rope_npu(
                    q, k, qw, kw, cache, pos, is_neox=True, head_dim=128, rope_dim=128
                )

        with mock.patch.object(
            qknorm_npu_mod, "_has_ascend_triton", return_value=False
        ):
            assert not can_use_fused_inplace_qknorm_rope_npu(
                q, k, qw, kw, cache, pos, is_neox=True, head_dim=128, rope_dim=128
            )

        # Exact alias q is k must be rejected for in-place mutation safety.
        assert not can_use_fused_inplace_qknorm_rope_npu(
            q, q, qw, kw, cache, pos, is_neox=True, head_dim=128, rope_dim=128
        )
        # Disjoint contiguous views sharing one storage (e.g. buf.unbind(0)) MUST be allowed.
        qk_buf = torch.randn(2, 1, 16, 4, 128, device=dev, dtype=torch.bfloat16)
        q_u, k_u = qk_buf.unbind(0)
        assert can_use_fused_inplace_qknorm_rope_npu(
            q_u, k_u, qw, kw, cache, pos, is_neox=True, head_dim=128, rope_dim=128
        )
        # Contiguous B>1, S==1 with non-canonical stride(1)==1 must match reference!
        q_s1 = (
            torch.randn(4, 4, 128, device=dev, dtype=torch.bfloat16)
            .unsqueeze(-1)
            .permute(0, 3, 1, 2)
        )
        k_s1 = (
            torch.randn(4, 4, 128, device=dev, dtype=torch.bfloat16)
            .unsqueeze(-1)
            .permute(0, 3, 1, 2)
        )
        assert q_s1.is_contiguous() and q_s1.stride(1) == 1
        pos_s1 = torch.arange(4, device=dev, dtype=torch.long)
        q_s1_ref, k_s1_ref = _reference_qknorm_rope(
            q_s1.clone(),
            k_s1.clone(),
            qw,
            kw,
            cache,
            pos_s1,
            is_neox=True,
            eps=1e-6,
            rope_dim=128,
            round_norm_before_rope=False,
            cache_has_full_width=False,
        )
        fused_inplace_qknorm_rope_npu(
            q_s1, k_s1, qw, kw, cache, pos_s1, is_neox=True, head_dim=128, rope_dim=128
        )
        torch.testing.assert_close(q_s1, q_s1_ref, atol=3e-2, rtol=2e-2)
        torch.testing.assert_close(k_s1, k_s1_ref, atol=3e-2, rtol=2e-2)

        # Unsupported head_dim, rope_dim, empty cache, None weight, and FP32 activation.
        q96 = torch.randn(1, 16, 4, 96, device=dev, dtype=torch.bfloat16)
        k96 = torch.randn(1, 16, 4, 96, device=dev, dtype=torch.bfloat16)
        w96 = torch.ones(96, device=dev, dtype=torch.bfloat16)
        c96 = torch.randn(16, 96, device=dev, dtype=torch.float32)
        assert not can_use_fused_inplace_qknorm_rope_npu(
            q96, k96, w96, w96, c96, pos, is_neox=True, head_dim=96, rope_dim=96
        )
        assert not can_use_fused_inplace_qknorm_rope_npu(
            q, k, qw, kw, c96, pos, is_neox=True, head_dim=128, rope_dim=96
        )
        assert not can_use_fused_inplace_qknorm_rope_npu(
            q,
            k,
            qw,
            kw,
            cache[:0].contiguous(),
            pos,
            is_neox=True,
            head_dim=128,
            rope_dim=128,
        )
        assert not can_use_fused_inplace_qknorm_rope_npu(
            q, k, None, kw, cache, pos, is_neox=True, head_dim=128, rope_dim=128
        )
        assert not can_use_fused_inplace_qknorm_rope_npu(
            q.float(),
            k.float(),
            qw.float(),
            kw.float(),
            cache,
            pos,
            is_neox=True,
            head_dim=128,
            rope_dim=128,
        )


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_apply_qk_norm_rope_npu_norm_type_dispatch():
    """Verify apply_qk_norm_rope admits exact RMSNorm and rejects custom norms (e.g. ZImageRMSNorm)."""
    from sglang.multimodal_gen.runtime.layers import layernorm

    class _CustomBf16RMSNorm(torch.nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(dim))
            self.variance_epsilon = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_dtype = x.dtype
            out = x * torch.rsqrt(
                x.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon
            )
            return (out * self.weight.to(device=x.device, dtype=x.dtype)).to(orig_dtype)

    dev = torch.device("npu:0")
    q = torch.randn(1, 16, 4, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 16, 4, 128, device=dev, dtype=torch.bfloat16)
    cache = torch.randn(16, 128, device=dev, dtype=torch.float32)
    pos = torch.arange(16, device=dev, dtype=torch.long)

    with torch.no_grad():
        # Exact RMSNorm with default flags dispatches to the fused NPU kernel.
        q_norm = layernorm.RMSNorm(128, eps=1e-6).to(device=dev, dtype=torch.bfloat16)
        k_norm = layernorm.RMSNorm(128, eps=1e-6).to(device=dev, dtype=torch.bfloat16)
        with mock.patch.object(
            layernorm,
            "fused_inplace_qknorm_rope_npu",
            wraps=layernorm.fused_inplace_qknorm_rope_npu,
        ) as spy:
            layernorm.apply_qk_norm_rope(
                q.clone(),
                k.clone(),
                q_norm,
                k_norm,
                128,
                cache,
                is_neox=True,
                positions=pos,
            )
            assert spy.call_count == 1

        # Custom BF16 RMSNorm (like ZImageRMSNorm) must NOT enter the FP32-accum NPU kernel.
        custom_q = _CustomBf16RMSNorm(128, eps=1e-6).to(
            device=dev, dtype=torch.bfloat16
        )
        custom_k = _CustomBf16RMSNorm(128, eps=1e-6).to(
            device=dev, dtype=torch.bfloat16
        )
        with mock.patch.object(
            layernorm,
            "fused_inplace_qknorm_rope_npu",
            wraps=layernorm.fused_inplace_qknorm_rope_npu,
        ) as spy:
            layernorm.apply_qk_norm_rope(
                q.clone(),
                k.clone(),
                custom_q,
                custom_k,
                128,
                cache,
                is_neox=True,
                positions=pos,
            )
            assert spy.call_count == 0

        # RMSNorm with cast_x_before_out_mul=True or variance_size_override must also fall back.
        cast_norm = layernorm.RMSNorm(128, eps=1e-6, cast_x_before_out_mul=True).to(
            device=dev, dtype=torch.bfloat16
        )
        var_norm = layernorm.RMSNorm(128, eps=1e-6, var_hidden_size=64).to(
            device=dev, dtype=torch.bfloat16
        )
        for bad_q, bad_k in ((cast_norm, k_norm), (q_norm, var_norm)):
            with mock.patch.object(
                layernorm,
                "fused_inplace_qknorm_rope_npu",
                wraps=layernorm.fused_inplace_qknorm_rope_npu,
            ) as spy:
                layernorm.apply_qk_norm_rope(
                    q.clone(),
                    k.clone(),
                    bad_q,
                    bad_k,
                    128,
                    cache,
                    is_neox=True,
                    positions=pos,
                )
                assert spy.call_count == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
