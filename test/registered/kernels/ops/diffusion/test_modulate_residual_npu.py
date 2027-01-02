# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU bit-exact parity and guard tests for modulate/residual kernels."""

from __future__ import annotations

import sys
from unittest import mock

import pytest
import torch

import sglang.kernels.ops.diffusion.modulate.modulate_residual_npu_triton as npu_mod
from sglang.kernels.ops.diffusion import (
    can_use_modulate_scale_shift_npu,
    can_use_residual_gate_add_npu,
    can_use_residual_gate_fp32_npu,
    modulate_scale_shift,
    modulate_scale_shift_npu,
    residual_gate_add,
    residual_gate_add_npu,
    residual_gate_fp32,
    residual_gate_fp32_npu,
)
from sglang.kernels.ops.diffusion.common.partial_sum import PartialSum
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")

try:
    import torch_npu
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


def test_registry_advertises_npu_backends():
    import sglang.kernels.ops.diffusion as diff_ops
    from sglang.kernels.registry import registry
    from sglang.kernels.spec import CapabilityRequirement, KernelBackend

    rga_spec = registry.get_backend("diffusion.residual_gate_add", KernelBackend.TRITON)
    assert rga_spec is not None
    assert rga_spec.target.endswith(":residual_gate_add_npu")
    assert CapabilityRequirement.NPU in rga_spec.capabilities

    mod_spec = registry.get_backend(
        "diffusion.modulate_scale_shift", KernelBackend.TRITON
    )
    assert mod_spec is not None
    assert mod_spec.target.endswith(":modulate_scale_shift_npu")
    assert CapabilityRequirement.NPU in mod_spec.capabilities

    fp32_spec = registry.get_backend(
        "diffusion.residual_gate_fp32", KernelBackend.TRITON
    )
    assert fp32_spec is not None
    assert CapabilityRequirement.NPU in fp32_spec.capabilities
    assert CapabilityRequirement.CUDA in fp32_spec.capabilities

    assert diff_ops.residual_gate_add_npu is residual_gate_add_npu
    assert diff_ops.can_use_residual_gate_add_npu is can_use_residual_gate_add_npu
    assert diff_ops.modulate_scale_shift_npu is modulate_scale_shift_npu
    assert diff_ops.can_use_modulate_scale_shift_npu is can_use_modulate_scale_shift_npu
    assert diff_ops.residual_gate_fp32_npu is residual_gate_fp32_npu
    assert diff_ops.can_use_residual_gate_fp32_npu is can_use_residual_gate_fp32_npu


def test_cpu_tensors_rejected_and_wrappers_fallback_cleanly():
    torch.manual_seed(42)
    x = torch.randn(2, 16, 64, dtype=torch.bfloat16)
    u = torch.randn(2, 16, 64, dtype=torch.bfloat16)
    g = torch.randn(2, 1, 64, dtype=torch.bfloat16)
    sc = torch.randn(2, 64, dtype=torch.bfloat16)
    sh = torch.randn(2, 64, dtype=torch.bfloat16)

    assert not can_use_residual_gate_add_npu(x, u, g)
    assert not can_use_modulate_scale_shift_npu(x, sc, sh)
    assert not can_use_residual_gate_fp32_npu(x, u, g)

    assert torch.equal(residual_gate_add(x, u, g), x + u * g)
    assert torch.equal(
        modulate_scale_shift(x, sc, sh), x * (1 + sc[:, None]) + sh[:, None]
    )
    assert torch.equal(
        residual_gate_fp32(x, u, g), (x.float() + g.float() * u.float()).to(x.dtype)
    )


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "shape,gate_kind",
    [
        ((1, 1, 128), "shared"),
        ((4, 1, 128), "batched_unbind"),
        ((1, 17, 384), "shared"),
        ((1, 1025, 3072), "shared"),
        ((2, 17, 1152), "full"),
        ((2, 65, 2240), "per_token"),
        ((2, 33, 4096), "batched_contig"),
        ((4, 19, 6144), "batched_unbind"),
        ((33, 3072), "2d_shared"),
        ((33, 3072), "2d_per_token"),
        ((2, 3, 17, 128), "4d_shared"),
        ((2, 3, 17, 128), "4d_per_token"),
    ],
)
def test_residual_gate_add_npu_bit_exact(dtype, shape, gate_kind):
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    x = torch.randn(shape, device=dev, dtype=dtype)
    u = torch.randn(shape, device=dev, dtype=dtype)

    if gate_kind == "full":
        g = torch.randn(shape, device=dev, dtype=dtype)
    elif gate_kind == "shared":
        g = torch.randn(1, 1, shape[-1], device=dev, dtype=dtype)
    elif gate_kind == "2d_shared":
        g = torch.randn(1, shape[-1], device=dev, dtype=dtype)
    elif gate_kind == "4d_shared":
        g = torch.randn(1, 1, 1, shape[-1], device=dev, dtype=dtype)
    elif gate_kind == "per_token":
        g = torch.randn(*shape[:-1], 1, device=dev, dtype=dtype)
    elif gate_kind == "2d_per_token":
        g = torch.randn(shape[0], 1, device=dev, dtype=dtype)
    elif gate_kind == "4d_per_token":
        g = torch.randn(*shape[:-1], 1, device=dev, dtype=dtype)
    elif gate_kind == "batched_contig":
        g = torch.randn(shape[0], 1, shape[-1], device=dev, dtype=dtype)
    elif gate_kind == "batched_unbind":
        # Non-contiguous AdaLN unbind view across batch dim.
        packed = torch.randn(shape[0], 6, shape[-1], device=dev, dtype=dtype)
        g = packed[:, 2:3, :]
        assert not g.is_contiguous()
    else:
        raise AssertionError(gate_kind)

    ref = x + u * g
    out = residual_gate_add_npu(x, u, g)
    assert torch.equal(out, ref)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "shape,strided_mod",
    [
        ((1, 1, 128), False),
        ((4, 1, 128), True),
        ((1, 17, 384), False),
        ((1, 1025, 3072), False),
        ((2, 33, 4096), False),
        ((4, 19, 6144), True),
        ((2, 65, 1152), True),
    ],
)
def test_modulate_scale_shift_npu_bit_exact(dtype, shape, strided_mod):
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    B, S, D = shape
    x = torch.randn(B, S, D, device=dev, dtype=dtype)
    if strided_mod:
        packed = torch.randn(B, 6, D, device=dev, dtype=dtype)
        scale, shift = packed[:, 1, :], packed[:, 4, :]
        assert not scale.is_contiguous() and not shift.is_contiguous()
    else:
        scale = torch.randn(B, D, device=dev, dtype=dtype)
        shift = torch.randn(B, D, device=dev, dtype=dtype)

    ref = x * (1 + scale[:, None]) + shift[:, None]
    out = modulate_scale_shift_npu(x, scale, shift)
    assert torch.equal(out, ref)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("gate_fp32", [False, True])
@pytest.mark.parametrize(
    "shape,gate_batch,strided_gate",
    [
        ((1, 17, 128), 1, False),
        ((4, 1, 128), 4, True),
        ((1, 1025, 3072), 1, False),
        ((2, 33, 4096), 1, False),
        ((2, 33, 4096), 2, False),
        ((4, 19, 6144), 4, True),
    ],
)
def test_residual_gate_fp32_npu_bit_exact(
    dtype, gate_fp32, shape, gate_batch, strided_gate
):
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    B, S, D = shape
    x = torch.randn(B, S, D, device=dev, dtype=dtype)
    u = torch.randn(B, S, D, device=dev, dtype=dtype)
    g_dtype = torch.float32 if gate_fp32 else dtype
    if strided_gate:
        packed = torch.randn(gate_batch, 6, D, device=dev, dtype=g_dtype)
        g = packed[:, 3:4, :]
        assert not g.is_contiguous()
    else:
        g = torch.randn(gate_batch, 1, D, device=dev, dtype=g_dtype)

    ref = (x.float() + g.float() * u.float()).to(x.dtype)
    out = residual_gate_fp32_npu(x, u, g)
    assert torch.equal(out, ref)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_residual_gate_fp32_npu_rounding_not_fma_or_bf16_product():
    """Verify FP32 multiply-then-add semantics (distinct from BF16 product rounding and FMA)."""
    dev = torch.device("npu:0")
    # Pad to D=16 to satisfy exact-divisor BLOCK_C >= 16 while placing exact sentinel
    # values at lane 0 (non-FMA cancellation and BF16-product divergence).
    x = torch.zeros(1, 2, 16, device=dev, dtype=torch.bfloat16)
    u = torch.zeros(1, 2, 16, device=dev, dtype=torch.bfloat16)
    g = torch.ones(1, 1, 16, device=dev, dtype=torch.bfloat16)

    # Row 0: BF16 product rounding diverges from FP32 product (1.0078125 * 1.0078125).
    x[0, 0, 0] = 0.0
    u[0, 0, 0] = torch.tensor(1.0078125, dtype=torch.bfloat16)
    g[0, 0, 0] = torch.tensor(1.0078125, dtype=torch.bfloat16)
    # Row 1: Cancellation near 1.0 where FMA vs separate FP32 mul/add differ.
    x_f32 = torch.full((1, 2, 16), -1.0, device=dev, dtype=torch.float32)
    u_f32 = torch.full((1, 2, 16), 1.0 + 2**-23, device=dev, dtype=torch.float32)
    g_f32 = torch.full((1, 1, 16), 1.0 + 2**-23, device=dev, dtype=torch.float32)

    ref_bf16 = (x.float() + g.float() * u.float()).to(torch.bfloat16)
    out_bf16 = residual_gate_fp32_npu(x, u, g)
    assert torch.equal(out_bf16, ref_bf16)

    ref_f32 = x_f32 + g_f32 * u_f32
    out_f32 = residual_gate_fp32_npu(x_f32, u_f32, g_f32)
    assert torch.equal(out_f32, ref_f32)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_public_wrappers_dispatch_and_partial_sum():
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    # 33.5M elements exceeds the A2 32M threshold so all three wrappers dispatch on both A2 and A5.
    x = torch.randn(1, 8192, 4096, device=dev, dtype=torch.bfloat16)
    u = torch.randn(1, 8192, 4096, device=dev, dtype=torch.bfloat16)
    g = torch.randn(1, 1, 4096, device=dev, dtype=torch.bfloat16)
    sc = torch.randn(1, 4096, device=dev, dtype=torch.bfloat16)
    sh = torch.randn(1, 4096, device=dev, dtype=torch.bfloat16)

    with mock.patch.object(
        npu_mod,
        "_launch_residual_gate_add_npu",
        wraps=npu_mod._launch_residual_gate_add_npu,
    ) as spy_rga:
        out_rga = residual_gate_add(x, u, g)
        assert spy_rga.call_count == 1
        assert torch.equal(out_rga, x + u * g)

    # PartialSum reduces (u + peer) and recurses cleanly through the NPU path.
    peer = torch.randn(1, 8192, 4096, device=dev, dtype=torch.bfloat16)
    with mock.patch.object(
        npu_mod,
        "_launch_residual_gate_add_npu",
        wraps=npu_mod._launch_residual_gate_add_npu,
    ) as spy_ps:
        out_ps = residual_gate_add(x, PartialSum(u, peer), g)
        assert spy_ps.call_count == 1
        assert torch.equal(out_ps, x + (u + peer) * g)
    del peer

    with mock.patch.object(
        npu_mod,
        "_launch_modulate_scale_shift_npu",
        wraps=npu_mod._launch_modulate_scale_shift_npu,
    ) as spy_mod:
        out_mod = modulate_scale_shift(x, sc, sh)
        assert spy_mod.call_count == 1
        assert torch.equal(out_mod, x * (1 + sc[:, None]) + sh[:, None])

    with mock.patch.object(
        npu_mod,
        "_launch_residual_gate_fp32_npu",
        wraps=npu_mod._launch_residual_gate_fp32_npu,
    ) as spy_fp32:
        out_fp32 = residual_gate_fp32(x, u, g)
        assert spy_fp32.call_count == 1
        assert torch.equal(out_fp32, (x.float() + g.float() * u.float()).to(x.dtype))


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_autograd_backward_and_compile_fallback():
    dev = torch.device("npu:0")
    torch.manual_seed(42)

    # Autograd backward falls back to eager and produces identical gradients.
    with torch.enable_grad():
        x = torch.randn(2, 16, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
        u = torch.randn(2, 16, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
        g = torch.randn(2, 1, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
        sc = torch.randn(2, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
        sh = torch.randn(2, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)

        y1 = residual_gate_add(x, u, g)
        y2 = modulate_scale_shift(x, sc, sh)
        y3 = residual_gate_fp32(x, u, g)
        (y1.float().sum() + y2.float().sum() + y3.float().sum()).backward()
        grads = [t.grad.clone() for t in (x, u, g, sc, sh)]

        for t in (x, u, g, sc, sh):
            t.grad = None
        r1 = x + u * g
        r2 = x * (1 + sc[:, None]) + sh[:, None]
        r3 = (x.float() + g.float() * u.float()).to(x.dtype)
        (r1.float().sum() + r2.float().sum() + r3.float().sum()).backward()
        for got, exp in zip(grads, (x.grad, u.grad, g.grad, sc.grad, sh.grad)):
            assert torch.equal(got, exp)

    # Outer wrappers must bypass NPU inline import/launch when torch.compiler.is_compiling().
    x_i = torch.randn(2, 16, 64, device=dev, dtype=torch.bfloat16)
    u_i = torch.randn(2, 16, 64, device=dev, dtype=torch.bfloat16)
    g_i = torch.randn(2, 1, 64, device=dev, dtype=torch.bfloat16)
    sc_i = torch.randn(2, 64, device=dev, dtype=torch.bfloat16)
    sh_i = torch.randn(2, 64, device=dev, dtype=torch.bfloat16)
    with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
        with (
            mock.patch.object(
                npu_mod, "try_residual_gate_add_npu", side_effect=AssertionError
            ),
            mock.patch.object(
                npu_mod, "try_modulate_scale_shift_npu", side_effect=AssertionError
            ),
            mock.patch.object(
                npu_mod, "try_residual_gate_fp32_npu", side_effect=AssertionError
            ),
        ):
            assert torch.equal(residual_gate_add(x_i, u_i, g_i), x_i + u_i * g_i)
            assert torch.equal(
                modulate_scale_shift(x_i, sc_i, sh_i),
                x_i * (1 + sc_i[:, None]) + sh_i[:, None],
            )
            assert torch.equal(
                residual_gate_fp32(x_i, u_i, g_i),
                (x_i.float() + g_i.float() * u_i.float()).to(x_i.dtype),
            )


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_guards_a2_threshold_autograd_compile_format_and_shapes():
    dev = torch.device("npu:0")
    x = torch.randn(2, 16, 64, device=dev, dtype=torch.bfloat16)
    u = torch.randn(2, 16, 64, device=dev, dtype=torch.bfloat16)
    g = torch.randn(2, 1, 64, device=dev, dtype=torch.bfloat16)
    sc = torch.randn(2, 64, device=dev, dtype=torch.bfloat16)
    sh = torch.randn(2, 64, device=dev, dtype=torch.bfloat16)

    # A2 threshold blocks tiny BF16/FP16 tensors for residual_gate_add & modulate_scale_shift
    # BEFORE querying torch_npu.get_npu_format, while residual_gate_fp32 always dispatches;
    # 950 accepts all sizes.
    with (
        mock.patch.object(npu_mod, "_is_ascend_950", return_value=False),
        mock.patch.object(
            torch_npu,
            "get_npu_format",
            side_effect=AssertionError(
                "get_npu_format must not run below A2 threshold"
            ),
        ),
    ):
        assert not can_use_residual_gate_add_npu(x, u, g)
        assert not can_use_modulate_scale_shift_npu(x, sc, sh)
    with mock.patch.object(npu_mod, "_is_ascend_950", return_value=False):
        assert can_use_residual_gate_fp32_npu(x, u, g)
    with mock.patch.object(npu_mod, "_is_ascend_950", return_value=True):
        assert can_use_residual_gate_add_npu(x, u, g)
        assert can_use_modulate_scale_shift_npu(x, sc, sh)
        assert can_use_residual_gate_fp32_npu(x, u, g)

        # Inference tensors (requires_grad=False) still dispatch inside enable_grad().
        with torch.enable_grad():
            assert can_use_residual_gate_add_npu(x, u, g)
            assert can_use_modulate_scale_shift_npu(x, sc, sh)
            assert can_use_residual_gate_fp32_npu(x, u, g)
            x_grad = x.clone().requires_grad_(True)
            assert not can_use_residual_gate_add_npu(x_grad, u, g)
            assert not can_use_modulate_scale_shift_npu(x_grad, sc, sh)
            assert not can_use_residual_gate_fp32_npu(x_grad, u, g)

        # torch.compiler.is_compiling() and active TorchDispatchMode reject NPU Triton launch.
        with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
            assert not can_use_residual_gate_add_npu(x, u, g)
            assert not can_use_modulate_scale_shift_npu(x, sc, sh)
            assert not can_use_residual_gate_fp32_npu(x, u, g)

        with mock.patch.object(
            npu_mod, "_get_current_dispatch_mode", return_value=object()
        ):
            assert not can_use_residual_gate_add_npu(x, u, g)
            assert not can_use_modulate_scale_shift_npu(x, sc, sh)
            assert not can_use_residual_gate_fp32_npu(x, u, g)

        # Non-plain NPU format (e.g. FRACTAL_NZ=29) rejected cleanly.
        with mock.patch.object(torch_npu, "get_npu_format", return_value=29):
            assert not can_use_residual_gate_add_npu(x, u, g)
            assert not can_use_modulate_scale_shift_npu(x, sc, sh)
            assert not can_use_residual_gate_fp32_npu(x, u, g)

        # Non-unit inner stride on gate/scale/shift rejected cleanly.
        g_strided = torch.randn(2, 1, 128, device=dev, dtype=torch.bfloat16)[:, :, ::2]
        sc_strided = torch.randn(2, 128, device=dev, dtype=torch.bfloat16)[:, ::2]
        assert not can_use_residual_gate_add_npu(x, u, g_strided)
        assert not can_use_modulate_scale_shift_npu(x, sc_strided, sh)
        assert not can_use_residual_gate_fp32_npu(x, u, g_strided)

        # Non-divisible hidden dim (24 & -24 == 8 < 16) rejected cleanly.
        x_odd = torch.randn(1, 16, 24, device=dev, dtype=torch.bfloat16)
        u_odd = torch.randn(1, 16, 24, device=dev, dtype=torch.bfloat16)
        g_odd = torch.randn(1, 1, 24, device=dev, dtype=torch.bfloat16)
        sc_odd = torch.randn(1, 24, device=dev, dtype=torch.bfloat16)
        sh_odd = torch.randn(1, 24, device=dev, dtype=torch.bfloat16)
        assert not can_use_residual_gate_add_npu(x_odd, u_odd, g_odd)
        assert not can_use_modulate_scale_shift_npu(x_odd, sc_odd, sh_odd)
        assert not can_use_residual_gate_fp32_npu(x_odd, u_odd, g_odd)

        # Empty tensor rejected cleanly.
        x_empty = torch.empty(1, 0, 64, device=dev, dtype=torch.bfloat16)
        u_empty = torch.empty(1, 0, 64, device=dev, dtype=torch.bfloat16)
        g_e = torch.randn(1, 1, 64, device=dev, dtype=torch.bfloat16)
        sc_e = torch.randn(1, 64, device=dev, dtype=torch.bfloat16)
        sh_e = torch.randn(1, 64, device=dev, dtype=torch.bfloat16)
        assert not can_use_residual_gate_add_npu(x_empty, u_empty, g_e)
        assert not can_use_modulate_scale_shift_npu(x_empty, sc_e, sh_e)
        assert not can_use_residual_gate_fp32_npu(x_empty, u_empty, g_e)

        # Non-contiguous x rejected cleanly.
        x_nc = x.transpose(1, 2)
        u_nc = u.transpose(1, 2)
        assert not can_use_residual_gate_add_npu(x_nc, u_nc, g)
        assert not can_use_modulate_scale_shift_npu(x_nc, sc, sh)
        assert not can_use_residual_gate_fp32_npu(x_nc, u_nc, g)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
