# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Ascend NPU Triton interleaved rotary embedding fast path."""

from __future__ import annotations

import pytest
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


def _fp32_interleaved_ref(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool = True
) -> torch.Tensor:
    if interleaved and cos.shape[-1] == x.shape[-1]:
        cos = cos[..., ::2]
        sin = sin[..., ::2]
    cos = cos.unsqueeze(-2).float()
    sin = sin.unsqueeze(-2).float()
    x1 = x[..., ::2].float()
    x2 = x[..., 1::2].float()
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return torch.stack((o1, o2), dim=-1).flatten(-2).to(x.dtype)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("cos_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("full_cos", [False, True])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 8, 64),
        (1, 17, 24, 128),
        (2, 64, 32, 64),
        (2, 129, 24, 128),
        (1, 256, 40, 128),
        (1, 32, 4, 96),
        (1, 16, 4, 256),
        (1, 16, 4, 48),
        (1, 16, 4, 2),
        (1, 16, 1, 512),
        (1, 8, 4, 512),
        (128, 24, 128),
    ],
)
def test_rotary_embedding_npu_parity(
    shape: tuple[int, ...],
    full_cos: bool,
    cos_dtype: torch.dtype,
    dtype: torch.dtype,
) -> None:
    from sglang.kernels.ops.diffusion.rope.rotary_npu_triton import (
        apply_rotary_embedding_npu,
        can_use_rotary_embedding_npu,
    )

    if dtype == torch.float16 and cos_dtype == torch.bfloat16:
        cos_dtype = torch.float16

    dev = torch.device("npu")
    torch.manual_seed(42)
    x = torch.randn(shape, device=dev, dtype=dtype)
    t_dim = shape[0] if len(shape) == 3 else shape[1]
    d_dim = shape[-1]
    ang = torch.randn((t_dim, d_dim // 2), device=dev, dtype=torch.float32)
    cos = torch.cos(ang).to(cos_dtype)
    sin = torch.sin(ang).to(cos_dtype)
    if full_cos:
        cos = torch.repeat_interleave(cos, 2, dim=-1)
        sin = torch.repeat_interleave(sin, 2, dim=-1)

    with torch.no_grad():
        assert can_use_rotary_embedding_npu(x, cos, sin, interleaved=True)
        got = apply_rotary_embedding_npu(x, cos, sin, interleaved=True)
        ref = _fp32_interleaved_ref(x, cos, sin, interleaved=True)

    atol = 1e-5 if dtype == torch.float32 else 2e-3
    torch.testing.assert_close(got, ref, atol=atol, rtol=atol)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize(
    "cos_shape",
    [
        (1, 64),
        (32, 64),
        (1, 1, 64),
        (1, 32, 64),
        (2, 1, 64),
        (2, 32, 64),
        (2, 32, 128),
    ],
)
def test_rotary_embedding_npu_broadcast_shapes(cos_shape: tuple[int, ...]) -> None:
    from sglang.kernels.ops.diffusion.rope.rotary_npu_triton import (
        apply_rotary_embedding_npu,
        can_use_rotary_embedding_npu,
    )

    dev = torch.device("npu")
    torch.manual_seed(7)
    x = torch.randn((2, 32, 12, 128), device=dev, dtype=torch.bfloat16)
    ang = torch.randn(cos_shape, device=dev, dtype=torch.float32)
    cos = torch.cos(ang)
    sin = torch.sin(ang)

    with torch.no_grad():
        assert can_use_rotary_embedding_npu(x, cos, sin, interleaved=True)
        got = apply_rotary_embedding_npu(x, cos, sin, interleaved=True)
        ref = _fp32_interleaved_ref(x, cos, sin, interleaved=True)

    torch.testing.assert_close(got, ref, atol=2e-3, rtol=2e-3)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_rotary_embedding_npu_long_sequence_grid_bound() -> None:
    from sglang.kernels.ops.diffusion.rope.rotary_npu_triton import (
        apply_rotary_embedding_npu,
        can_use_rotary_embedding_npu,
    )

    dev = torch.device("npu")
    torch.manual_seed(11)
    # T > 65535 exercises 1D grid chunking + int64 pointer widening on Ascend NPU.
    x = torch.randn((1, 70000, 4, 128), device=dev, dtype=torch.bfloat16)
    ang = torch.randn((70000, 64), device=dev, dtype=torch.float32)
    cos = torch.cos(ang)
    sin = torch.sin(ang)

    with torch.no_grad():
        assert can_use_rotary_embedding_npu(x, cos, sin, interleaved=True)
        got = apply_rotary_embedding_npu(x, cos, sin, interleaved=True)
        ref = _fp32_interleaved_ref(x, cos, sin, interleaved=True)

    torch.testing.assert_close(got, ref, atol=2e-3, rtol=2e-3)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_rotary_embedding_npu_guards_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang.kernels.ops.diffusion.rope.rotary_npu_triton import (
        MAX_FUSED_HEAD_SIZE,
        apply_rotary_embedding_npu,
        can_use_rotary_embedding_npu,
    )

    dev = torch.device("npu")
    x = torch.randn((1, 16, 8, 128), device=dev, dtype=torch.bfloat16)
    cos = torch.ones((16, 64), device=dev, dtype=torch.float32)
    sin = torch.zeros((16, 64), device=dev, dtype=torch.float32)

    # Grad enabled -> False
    assert not can_use_rotary_embedding_npu(x, cos, sin, interleaved=True)

    with torch.no_grad():
        assert can_use_rotary_embedding_npu(x, cos, sin, interleaved=True)
        # Non-contiguous x -> False
        assert not can_use_rotary_embedding_npu(
            x.transpose(1, 2), cos, sin, interleaved=True
        )
        # Non-contiguous cos/sin -> False
        cos_full = torch.ones((16, 128), device=dev, dtype=torch.float32)
        sin_full = torch.zeros((16, 128), device=dev, dtype=torch.float32)
        assert not can_use_rotary_embedding_npu(
            x, cos_full[:, ::2], sin_full[:, ::2], interleaved=True
        )
        # Full-D cos when interleaved=False -> False
        assert not can_use_rotary_embedding_npu(
            x, cos_full, sin_full, interleaved=False
        )
        # Odd head_size -> False
        x_odd = torch.randn((1, 4, 2, 63), device=dev, dtype=torch.bfloat16)
        c_odd = torch.ones((4, 31), device=dev, dtype=torch.float32)
        assert not can_use_rotary_embedding_npu(x_odd, c_odd, c_odd, interleaved=True)
        # Empty tensors -> can_use False, direct apply returns empty_like
        for empty_shape in ((0, 16, 8, 128), (1, 0, 8, 128), (1, 16, 0, 128)):
            x_empty = torch.empty(empty_shape, device=dev, dtype=torch.bfloat16)
            t_empty = empty_shape[1]
            c_empty = torch.ones((t_empty, 64), device=dev, dtype=torch.float32)
            assert not can_use_rotary_embedding_npu(
                x_empty, c_empty, c_empty, interleaved=True
            )
            out_empty = apply_rotary_embedding_npu(
                x_empty, c_empty, c_empty, interleaved=True
            )
            assert out_empty.shape == empty_shape and out_empty.dtype == x_empty.dtype
        # Head size > MAX_FUSED_HEAD_SIZE -> False
        big_d = MAX_FUSED_HEAD_SIZE + 2
        x_big = torch.randn((1, 4, 2, big_d), device=dev, dtype=torch.bfloat16)
        c_big = torch.ones((4, big_d // 2), device=dev, dtype=torch.float32)
        assert not can_use_rotary_embedding_npu(x_big, c_big, c_big, interleaved=True)
        # CPU tensors -> False
        assert not can_use_rotary_embedding_npu(
            x.cpu(), cos.cpu(), sin.cpu(), interleaved=True
        )

        # torch.compiler.is_compiling() -> False
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        assert not can_use_rotary_embedding_npu(x, cos, sin, interleaved=True)
        monkeypatch.undo()

        # Active under default NPU BF16 autocast (kernel promotes to FP32 internally)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            assert can_use_rotary_embedding_npu(x, cos, sin, interleaved=True)
            out_amp = apply_rotary_embedding_npu(x, cos, sin, interleaved=True)
            torch.testing.assert_close(
                out_amp,
                _fp32_interleaved_ref(x, cos, sin, interleaved=True),
                atol=2e-3,
                rtol=2e-3,
            )

    with pytest.raises(ValueError, match="Incompatible cos/sin"):
        apply_rotary_embedding_npu(x, cos_full, sin_full, interleaved=False)
    with pytest.raises(ValueError, match="same NPU device"):
        apply_rotary_embedding_npu(x.cpu(), cos.cpu(), sin.cpu(), interleaved=True)
    with pytest.raises(ValueError, match="Unsupported dtypes"):
        apply_rotary_embedding_npu(x.to(torch.int32), cos, sin, interleaved=True)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_fallback_npu_dispatch_preserves_rotary_mul_and_uses_triton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sglang.kernels.ops.diffusion.common.fallback_npu as fallback_npu
    import sglang.kernels.ops.diffusion.rope.rotary_npu_triton as rope_npu

    dev = torch.device("npu")
    torch.manual_seed(13)

    triton_calls = 0
    orig_apply = rope_npu.apply_rotary_embedding_npu

    def _counting_apply(*args, **kwargs):
        nonlocal triton_calls
        triton_calls += 1
        return orig_apply(*args, **kwargs)

    monkeypatch.setattr(rope_npu, "apply_rotary_embedding_npu", _counting_apply)

    rotary_mul_calls = 0

    def _fake_rotary_mul(x_4d, cos_4d, sin_4d):
        nonlocal rotary_mul_calls
        rotary_mul_calls += 1
        return x_4d

    monkeypatch.setattr(fallback_npu.npu_rope_ops, "rotary_mul", _fake_rotary_mul)

    # 1. interleaved=True 4D dispatches to Triton NPU kernel.
    x4 = torch.randn((1, 32, 8, 128), device=dev, dtype=torch.bfloat16)
    ang = torch.randn((32, 64), device=dev, dtype=torch.float32)
    cos, sin = torch.cos(ang), torch.sin(ang)
    with torch.no_grad():
        y4 = fallback_npu.apply_rotary_embedding_native(x4, cos, sin, interleaved=True)
    assert triton_calls == 1
    assert rotary_mul_calls == 0
    torch.testing.assert_close(
        y4, _fp32_interleaved_ref(x4, cos, sin, interleaved=True), atol=2e-3, rtol=2e-3
    )

    # 2. interleaved=False 4D also dispatches to Triton NPU kernel.
    with torch.no_grad():
        y4_non = fallback_npu.apply_rotary_embedding_native(
            x4, cos, sin, interleaved=False
        )
    assert triton_calls == 2
    assert rotary_mul_calls == 0
    torch.testing.assert_close(
        y4_non,
        _fp32_interleaved_ref(x4, cos, sin, interleaved=False),
        atol=2e-3,
        rtol=2e-3,
    )

    # 3. interleaved=False 3D preserves sgl_kernel_npu rotary_mul.
    x3 = torch.randn((32, 8, 128), device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        _ = fallback_npu.apply_rotary_embedding_native(x3, cos, sin, interleaved=False)
    assert triton_calls == 2
    assert rotary_mul_calls == 1
