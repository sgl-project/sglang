# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU bit-exactness and guard tests for fused SiLU-mul activation ops."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

try:
    import torch_npu
except ImportError:
    torch_npu = None

try:
    import triton
except ImportError:
    triton = None

_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()
_NPU_ONLY = pytest.mark.skipif(not _HAS_NPU, reason="Requires Ascend NPU")
_NPU_TRITON_ONLY = pytest.mark.skipif(
    not (_HAS_NPU and triton is not None), reason="Requires Ascend NPU with Triton"
)


def test_registry_advertises_npu_for_silu_mul():
    import sglang.kernels.ops.diffusion  # noqa: F401
    from sglang.kernels.registry import registry
    from sglang.kernels.spec import CapabilityRequirement, KernelBackend

    spec = registry.get_backend("diffusion.silu_mul", KernelBackend.TRITON)
    assert spec is not None
    assert CapabilityRequirement.CUDA in spec.capabilities
    assert CapabilityRequirement.NPU in spec.capabilities


@_NPU_TRITON_ONLY
@pytest.mark.parametrize(
    "shape",
    [
        (1, 4096, 3072),
        (2, 17, 513),
        (1, 16384, 12288),
        (1, 70000, 64),
        (1, 1, 1),
    ],
)
def test_fused_silu_mul_bitexact_npu(shape):
    from sglang.kernels.ops.diffusion import (
        can_use_silu_mul_bitexact_npu,
        fused_silu_mul_bitexact,
    )

    torch.manual_seed(42)
    a = torch.randn(shape, device="npu", dtype=torch.bfloat16) * 4.0
    b = torch.randn(shape, device="npu", dtype=torch.bfloat16) * 4.0
    with torch.no_grad():
        assert can_use_silu_mul_bitexact_npu(a, b)
        out = fused_silu_mul_bitexact(a, b)
        ref = F.silu(a) * b
    assert torch.equal(out, ref)


@_NPU_TRITON_ONLY
def test_fused_silu_mul_bitexact_npu_extreme_values():
    from sglang.kernels.ops.diffusion import fused_silu_mul_bitexact

    vals = torch.tensor(
        [0.0, -0.0, 1e-6, -1e-6, 1e-38, -1e-38, 1.0, -1.0, 12.0, -12.0, 40.0, -40.0],
        device="npu",
        dtype=torch.bfloat16,
    )
    a = vals.repeat(64)
    b = vals.flip(0).repeat(64)
    with torch.no_grad():
        out = fused_silu_mul_bitexact(a, b)
        ref = F.silu(a) * b
    assert torch.equal(out, ref)


@_NPU_TRITON_ONLY
@pytest.mark.parametrize("hidden", [17, 384, 3072, 12288])
@pytest.mark.parametrize("strided_in", [False, True])
@pytest.mark.parametrize("strided_out", [False, True])
def test_fused_packed_silu_mul_bitexact_npu(hidden, strided_in, strided_out):
    from sglang.kernels.ops.diffusion import (
        can_use_packed_silu_mul_bitexact_npu,
        fused_packed_silu_mul_bitexact,
    )

    torch.manual_seed(42)
    batch, seq = 2, 19
    if strided_in:
        buf_in = torch.randn(batch, seq, 3 * hidden, device="npu", dtype=torch.bfloat16)
        x = buf_in[..., : 2 * hidden]
    else:
        x = torch.randn(batch, seq, 2 * hidden, device="npu", dtype=torch.bfloat16)

    out_buf = None
    if strided_out:
        wide = torch.full(
            (batch, seq, 2 * hidden), -7.0, device="npu", dtype=torch.bfloat16
        )
        out_buf = wide[..., :hidden]
        sentinel = wide[..., hidden:].clone()

    with torch.no_grad():
        assert can_use_packed_silu_mul_bitexact_npu(x, out_buf)
        out = fused_packed_silu_mul_bitexact(x, out_buf)
        ref = F.silu(x[..., :hidden]) * x[..., hidden:]

    assert torch.equal(out, ref)
    if strided_out:
        assert out.data_ptr() == out_buf.data_ptr()
        assert torch.equal(wide[..., hidden:], sentinel)


@_NPU_TRITON_ONLY
def test_fused_packed_silu_mul_bitexact_npu_large_rows():
    from sglang.kernels.ops.diffusion import fused_packed_silu_mul_bitexact

    torch.manual_seed(7)
    x = torch.randn(1, 70000, 128, device="npu", dtype=torch.bfloat16)
    with torch.no_grad():
        out = fused_packed_silu_mul_bitexact(x)
        ref = F.silu(x[..., :64]) * x[..., 64:]
    assert torch.equal(out, ref)


@_NPU_TRITON_ONLY
def test_silu_mul_bitexact_npu_guards():
    from sglang.kernels.ops.diffusion import (
        can_use_packed_silu_mul_bitexact_npu,
        can_use_silu_mul_bitexact_npu,
        fused_packed_silu_mul_bitexact,
        fused_silu_mul_bitexact,
    )
    from sglang.kernels.ops.diffusion.sites.bitexact_gate import _can_verify_now

    a = torch.randn(1, 16, 64, device="npu", dtype=torch.bfloat16)
    b = torch.randn(1, 16, 64, device="npu", dtype=torch.bfloat16)
    packed = torch.randn(1, 16, 128, device="npu", dtype=torch.bfloat16)

    # 1. Autograd enabled must be rejected.
    with torch.enable_grad():
        assert not can_use_silu_mul_bitexact_npu(a, b)
        assert not can_use_packed_silu_mul_bitexact_npu(packed)
        with pytest.raises(RuntimeError):
            fused_silu_mul_bitexact(a, b)
        with pytest.raises(RuntimeError):
            fused_packed_silu_mul_bitexact(packed)

    # 2. torch.compiler.is_compiling() must be rejected.
    with torch.no_grad(), patch("torch.compiler.is_compiling", return_value=True):
        assert not can_use_silu_mul_bitexact_npu(a, b)
        assert not can_use_packed_silu_mul_bitexact_npu(packed)
        with pytest.raises(RuntimeError):
            fused_silu_mul_bitexact(a, b)
        with pytest.raises(RuntimeError):
            fused_packed_silu_mul_bitexact(packed)

    # 3. FRACTAL_NZ (format 29) must be rejected.
    with torch.no_grad(), patch.object(torch_npu, "get_npu_format", return_value=29):
        assert not can_use_silu_mul_bitexact_npu(a, b)
        assert not can_use_packed_silu_mul_bitexact_npu(packed)
        with pytest.raises(RuntimeError):
            fused_silu_mul_bitexact(a, b)
        with pytest.raises(RuntimeError):
            fused_packed_silu_mul_bitexact(packed)

    # 4. Aliased output sharing storage with packed input must be rejected.
    with torch.no_grad():
        alias_out = packed[..., :64]
        assert not can_use_packed_silu_mul_bitexact_npu(packed, alias_out)
        with pytest.raises(RuntimeError):
            fused_packed_silu_mul_bitexact(packed, alias_out)

    # 5. Overlapping row stride on out must be rejected.
    with torch.no_grad():
        small = torch.randn(128, device="npu", dtype=torch.bfloat16)
        overlap_out = torch.as_strided(small, size=(1, 16, 64), stride=(16, 1, 1))
        assert not can_use_packed_silu_mul_bitexact_npu(packed, overlap_out)
        with pytest.raises(RuntimeError):
            fused_packed_silu_mul_bitexact(packed, overlap_out)

    # 6. NPU stream capture must block BitExactFusionGate first-sight host sync.
    with patch.object(
        torch.npu, "is_current_stream_capturing", return_value=True, create=True
    ):
        assert not _can_verify_now()
