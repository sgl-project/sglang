# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU parity and guard tests for ``fused_rope_rotate_half_bitexact``."""

from __future__ import annotations

import sys
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.diffusion.rope.rope_rotate_half_bitexact import (
    can_use_rope_rotate_half_bitexact_npu,
    fused_rope_rotate_half_bitexact,
)
from sglang.kernels.ops.diffusion.sites.bitexact_gate import (
    BitExactFusionGate,
    _can_verify_now,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")

try:
    import torch_npu
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


def _eager_rotate_half(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    rot = cos.shape[-1]
    cos_4d = cos.view(x.shape[0], x.shape[1], 1, rot)
    sin_4d = sin.view(x.shape[0], x.shape[1], 1, rot)
    x_rot = x[..., :rot]
    x1, x2 = x_rot.chunk(2, dim=-1)
    rotated = torch.cat((-x2, x1), dim=-1)
    out = x_rot * cos_4d + rotated * sin_4d
    if rot < x.shape[-1]:
        out = torch.cat((out, x[..., rot:]), dim=-1)
    return out


def test_registry_advertises_npu_for_rope_rotate_half():
    import sglang.kernels.ops.diffusion as diff_ops
    from sglang.kernels.registry import registry
    from sglang.kernels.spec import CapabilityRequirement, KernelBackend

    matches = registry.get("diffusion.rope_rotate_half")
    assert len(matches) == 1
    assert matches[0].target.endswith(":fused_rope_rotate_half_bitexact")
    assert CapabilityRequirement.CUDA in matches[0].capabilities
    assert CapabilityRequirement.NPU in matches[0].capabilities
    assert (
        registry.get_backend("diffusion.rope_rotate_half", KernelBackend.TRITON)
        is matches[0]
    )
    assert diff_ops.can_use_rope_rotate_half_bitexact_npu is (
        can_use_rope_rotate_half_bitexact_npu
    )


def test_can_use_rope_rotate_half_bitexact_npu_rejects_cpu():
    x = torch.randn(1, 16, 4, 64, dtype=torch.bfloat16)
    cos = torch.randn(16, 64, dtype=torch.bfloat16)
    sin = torch.randn(16, 64, dtype=torch.bfloat16)
    assert not can_use_rope_rotate_half_bitexact_npu(x, cos, sin)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("table_ndim", [2, 4])
@pytest.mark.parametrize(
    ("b", "s", "h", "d", "rot"),
    [
        (1, 129, 32, 128, 128),
        (2, 65, 24, 128, 128),
        (1, 257, 32, 128, 64),
        (1, 193, 24, 128, 96),
        (1, 96, 12, 112, 64),
        (1, 128, 16, 64, 64),
        (1, 128, 8, 32, 32),
        (1, 64, 7, 128, 128),
        (1, 64, 1, 128, 128),
    ],
)
def test_fused_rope_rotate_half_bitexact_npu(
    b: int, s: int, h: int, d: int, rot: int, table_ndim: int
):
    torch.manual_seed(42)
    dev = torch.device("npu:0")
    x = torch.randn(b, s, h, d, device=dev, dtype=torch.bfloat16)
    tshape = (b * s, rot) if table_ndim == 2 else (b, s, 1, rot)
    cos = torch.randn(*tshape, device=dev, dtype=torch.bfloat16)
    sin = torch.randn(*tshape, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        assert can_use_rope_rotate_half_bitexact_npu(x, cos, sin)
        out = fused_rope_rotate_half_bitexact(x, cos, sin)
        ref = _eager_rotate_half(x, cos, sin)
        assert torch.equal(out, ref)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_fused_rope_rotate_half_bitexact_npu_gate_and_extreme_values():
    dev = torch.device("npu:0")
    vals = torch.tensor(
        [0.0, -0.0, 1.0, -1.0, 1e-4, -1e-4, 123.5, -65000.0],
        device=dev,
        dtype=torch.bfloat16,
    )
    x = vals.repeat(1, 16, 4, 16)[:, :16, :4, :128].contiguous()
    cos = vals.repeat(16, 16)[:, :128].contiguous()
    sin = vals.flip(0).repeat(16, 16)[:, :128].contiguous()
    gate = BitExactFusionGate("test NPU rotate-half RoPE")
    with torch.no_grad():
        out = gate.run(
            lambda: fused_rope_rotate_half_bitexact(x, cos, sin),
            lambda: _eager_rotate_half(x, cos, sin),
        )
        assert gate.verified
        assert not gate.disabled
        assert torch.equal(out, _eager_rotate_half(x, cos, sin))


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_fused_rope_rotate_half_bitexact_npu_large_rows():
    torch.manual_seed(42)
    dev = torch.device("npu:0")
    x = torch.randn(1, 70000, 4, 64, device=dev, dtype=torch.bfloat16)
    cos = torch.randn(70000, 64, device=dev, dtype=torch.bfloat16)
    sin = torch.randn(70000, 64, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        assert can_use_rope_rotate_half_bitexact_npu(x, cos, sin)
        out = fused_rope_rotate_half_bitexact(x, cos, sin)
        ref = _eager_rotate_half(x, cos, sin)
        assert torch.equal(out, ref)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_rope_rotate_half_bitexact_npu_guards():
    dev = torch.device("npu:0")
    x = torch.randn(1, 16, 8, 128, device=dev, dtype=torch.bfloat16)
    cos = torch.randn(16, 128, device=dev, dtype=torch.bfloat16)
    sin = torch.randn(16, 128, device=dev, dtype=torch.bfloat16)

    with torch.enable_grad():
        assert not can_use_rope_rotate_half_bitexact_npu(x, cos, sin)
        with pytest.raises(RuntimeError):
            fused_rope_rotate_half_bitexact(x, cos, sin)

    with torch.no_grad():
        with mock.patch("torch.compiler.is_compiling", return_value=True):
            assert not can_use_rope_rotate_half_bitexact_npu(x, cos, sin)

        with mock.patch.object(torch_npu, "get_npu_format", return_value=29):
            assert not can_use_rope_rotate_half_bitexact_npu(x, cos, sin)
            with pytest.raises(RuntimeError):
                fused_rope_rotate_half_bitexact(x, cos, sin)

        with mock.patch.object(
            torch.npu, "is_current_stream_capturing", return_value=True
        ):
            assert not _can_verify_now()

        # Non-contiguous, FP32, mismatched shape, unsupported half (rot=24 -> half=12)
        assert not can_use_rope_rotate_half_bitexact_npu(x.transpose(1, 2), cos, sin)
        assert not can_use_rope_rotate_half_bitexact_npu(
            x.float(), cos.float(), sin.float()
        )
        assert not can_use_rope_rotate_half_bitexact_npu(
            x, cos[:, :24].contiguous(), sin[:, :24].contiguous()
        )
        assert not can_use_rope_rotate_half_bitexact_npu(
            x[:, :0].contiguous(), cos[:0].contiguous(), sin[:0].contiguous()
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
