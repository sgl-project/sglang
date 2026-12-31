# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Ascend NPU Triton complex/interleaved rotary embedding fast path."""

from __future__ import annotations

import pytest
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


def _eager_complex_ref(x: torch.Tensor, complex_freqs: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    xc = torch.view_as_complex(x.to(torch.float32).reshape(*shape[:-1], -1, 2))
    freqs = complex_freqs
    if freqs.dim() == 2:
        freqs = freqs.unsqueeze(-2)
    if x.dim() == 4 and freqs.dim() == 3:
        freqs = freqs.unsqueeze(0)
    xo = torch.view_as_real(xc * freqs).reshape(shape)
    return xo.to(x.dtype)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("freqs_rank", [2, 3])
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
def test_complex_rope_npu_parity(
    shape: tuple[int, ...],
    freqs_rank: int,
    dtype: torch.dtype,
) -> None:
    from sglang.kernels.ops.diffusion.rope.complex_rope_npu_triton import (
        apply_complex_rope_npu,
        can_use_complex_rope_npu,
    )

    dev = torch.device("npu")
    torch.manual_seed(42)
    x = torch.randn(shape, device=dev, dtype=dtype)
    t_dim = shape[0] if len(shape) == 3 else shape[1]
    d_dim = shape[-1]
    ang = torch.randn((t_dim, d_dim // 2), device=dev, dtype=torch.float32)
    cf = torch.complex(torch.cos(ang), torch.sin(ang))
    if freqs_rank == 3:
        cf = cf.unsqueeze(-2)
    cf = cf.contiguous()

    with torch.no_grad():
        assert can_use_complex_rope_npu(x, cf)
        got = apply_complex_rope_npu(x, cf)
        ref = _eager_complex_ref(x, cf)

    atol = 1e-5 if dtype == torch.float32 else 2e-3
    torch.testing.assert_close(got, ref, atol=atol, rtol=atol)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("cos_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "cos_shape",
    [
        (1, 64),
        (32, 64),
        (1, 1, 64),
        (1, 32, 64),
        (2, 1, 64),
        (2, 32, 64),
    ],
)
def test_complex_rope_from_cos_sin_npu_parity(
    cos_shape: tuple[int, ...],
    cos_dtype: torch.dtype,
    dtype: torch.dtype,
) -> None:
    from sglang.kernels.ops.diffusion.rope.complex_rope_npu_triton import (
        apply_complex_rope_from_cos_sin_npu,
        can_use_complex_rope_from_cos_sin_npu,
    )

    if dtype == torch.float16 and cos_dtype == torch.bfloat16:
        cos_dtype = torch.float16

    dev = torch.device("npu")
    torch.manual_seed(7)
    x = torch.randn((2, 32, 12, 128), device=dev, dtype=dtype)
    ang = torch.randn(cos_shape, device=dev, dtype=torch.float32)
    cos = torch.cos(ang).to(cos_dtype)
    sin = torch.sin(ang).to(cos_dtype)
    cf = torch.complex(cos.to(torch.float32), sin.to(torch.float32)).unsqueeze(-2)

    with torch.no_grad():
        assert can_use_complex_rope_from_cos_sin_npu(x, cos, sin)
        got = apply_complex_rope_from_cos_sin_npu(x, cos, sin)
        ref = _eager_complex_ref(x, cf)

    atol = 1e-5 if dtype == torch.float32 else 2e-3
    torch.testing.assert_close(got, ref, atol=atol, rtol=atol)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize(
    "cf_shape",
    [
        (1, 1, 64),
        (32, 1, 64),
        (1, 1, 1, 64),
        (1, 32, 1, 64),
        (2, 1, 1, 64),
        (2, 32, 1, 64),
    ],
)
def test_complex_rope_npu_broadcast_shapes(cf_shape: tuple[int, ...]) -> None:
    from sglang.kernels.ops.diffusion.rope.complex_rope_npu_triton import (
        apply_complex_rope_npu,
        can_use_complex_rope_npu,
    )

    dev = torch.device("npu")
    torch.manual_seed(9)
    x = torch.randn((2, 32, 12, 128), device=dev, dtype=torch.bfloat16)
    ang = torch.randn(cf_shape, device=dev, dtype=torch.float32)
    cf = torch.complex(torch.cos(ang), torch.sin(ang)).contiguous()

    with torch.no_grad():
        assert can_use_complex_rope_npu(x, cf)
        got = apply_complex_rope_npu(x, cf)
        ref = _eager_complex_ref(x, cf)

    torch.testing.assert_close(got, ref, atol=2e-3, rtol=2e-3)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_complex_rope_npu_long_sequence_grid_bound() -> None:
    from sglang.kernels.ops.diffusion.rope.complex_rope_npu_triton import (
        apply_complex_rope_npu,
        can_use_complex_rope_npu,
    )

    dev = torch.device("npu")
    torch.manual_seed(11)
    # T > 65535 exercises 1D grid chunking + int64 pointer widening on Ascend NPU.
    x = torch.randn((1, 70000, 4, 128), device=dev, dtype=torch.bfloat16)
    ang = torch.randn((70000, 1, 64), device=dev, dtype=torch.float32)
    cf = torch.complex(torch.cos(ang), torch.sin(ang)).contiguous()

    with torch.no_grad():
        assert can_use_complex_rope_npu(x, cf)
        got = apply_complex_rope_npu(x, cf)
        ref = _eager_complex_ref(x, cf)

    torch.testing.assert_close(got, ref, atol=2e-3, rtol=2e-3)


def test_complex_rope_npu_rejects_cpu() -> None:
    from sglang.kernels.ops.diffusion.rope.complex_rope_npu_triton import (
        can_use_complex_rope_from_cos_sin_npu,
        can_use_complex_rope_npu,
    )

    x = torch.randn((1, 8, 4, 64), dtype=torch.bfloat16)
    ang = torch.randn((8, 1, 32), dtype=torch.float32)
    cf = torch.complex(torch.cos(ang), torch.sin(ang)).contiguous()
    cos = torch.cos(ang.squeeze(1))
    sin = torch.sin(ang.squeeze(1))
    with torch.no_grad():
        assert not can_use_complex_rope_npu(x, cf)
        assert not can_use_complex_rope_from_cos_sin_npu(x, cos, sin)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_complex_rope_npu_guards_and_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    from sglang.kernels.ops.diffusion.rope.complex_rope_npu_triton import (
        MAX_FUSED_HEAD_SIZE,
        apply_complex_rope_from_cos_sin_npu,
        apply_complex_rope_npu,
        can_use_complex_rope_from_cos_sin_npu,
        can_use_complex_rope_npu,
    )

    def _complex_ones(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        return torch.complex(
            torch.ones(shape, device=device, dtype=torch.float32),
            torch.zeros(shape, device=device, dtype=torch.float32),
        ).contiguous()

    dev = torch.device("npu")
    x = torch.randn((1, 16, 8, 128), device=dev, dtype=torch.bfloat16)
    ang = torch.randn((16, 1, 64), device=dev, dtype=torch.float32)
    cf = torch.complex(torch.cos(ang), torch.sin(ang)).contiguous()
    cf64 = cf.to(torch.complex128)
    cos = torch.cos(ang.squeeze(1))
    sin = torch.sin(ang.squeeze(1))

    # Grad enabled -> False
    assert not can_use_complex_rope_npu(x, cf)
    assert not can_use_complex_rope_from_cos_sin_npu(x, cos, sin)

    with torch.no_grad():
        assert can_use_complex_rope_npu(x, cf)
        assert can_use_complex_rope_from_cos_sin_npu(x, cos, sin)
        # complex128 (FP64) -> rejected so FP64 models keep exact eager path
        assert not can_use_complex_rope_npu(x, cf64)
        # Non-contiguous x or truly non-contiguous freqs / cos / sin -> False
        assert not can_use_complex_rope_npu(x.transpose(1, 2), cf)
        cf_noncontig = _complex_ones((16, 2, 64), dev)[:, :1, :]
        assert not cf_noncontig.is_contiguous()
        assert not can_use_complex_rope_npu(x, cf_noncontig)
        cos_wide = torch.ones((16, 128), device=dev, dtype=torch.float32)
        assert not can_use_complex_rope_from_cos_sin_npu(
            x, cos_wide[:, ::2], cos_wide[:, ::2]
        )
        # Multi-head freqs (shape[1] != 1) -> False
        assert not can_use_complex_rope_npu(x, cf.expand(16, 8, 64).contiguous())
        # Odd head_size -> False
        x_odd = torch.randn((1, 4, 2, 63), device=dev, dtype=torch.bfloat16)
        assert not can_use_complex_rope_npu(x_odd, _complex_ones((4, 1, 31), dev))
        # Head size > MAX_FUSED_HEAD_SIZE -> False
        big_d = MAX_FUSED_HEAD_SIZE + 2
        x_big = torch.randn((1, 4, 2, big_d), device=dev, dtype=torch.bfloat16)
        cf_big = _complex_ones((4, 1, big_d // 2), dev)
        assert not can_use_complex_rope_npu(x_big, cf_big)
        # CPU tensors -> False
        assert not can_use_complex_rope_npu(x.cpu(), cf.cpu())

        # Empty tensors -> can_use False, direct apply returns empty_like
        for empty_shape in ((0, 16, 8, 128), (1, 0, 8, 128), (1, 16, 0, 128)):
            x_empty = torch.empty(empty_shape, device=dev, dtype=torch.bfloat16)
            t_empty = empty_shape[1]
            cf_empty = _complex_ones((t_empty, 1, 64), dev)
            c_empty = torch.ones((t_empty, 64), device=dev, dtype=torch.float32)
            assert not can_use_complex_rope_npu(x_empty, cf_empty)
            assert not can_use_complex_rope_from_cos_sin_npu(x_empty, c_empty, c_empty)
            out_e1 = apply_complex_rope_npu(x_empty, cf_empty)
            out_e2 = apply_complex_rope_from_cos_sin_npu(x_empty, c_empty, c_empty)
            assert out_e1.shape == empty_shape and out_e1.dtype == x_empty.dtype
            assert out_e2.shape == empty_shape and out_e2.dtype == x_empty.dtype

        # torch.compiler.is_compiling() -> False
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        assert not can_use_complex_rope_npu(x, cf)
        assert not can_use_complex_rope_from_cos_sin_npu(x, cos, sin)
        monkeypatch.undo()

        # DenoisingStage runs under npu bf16 autocast by default; FP32 complex RoPE
        # is unaffected by AMP and must stay enabled with matching output.
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            assert can_use_complex_rope_npu(x, cf)
            assert can_use_complex_rope_from_cos_sin_npu(x, cos, sin)
            torch.testing.assert_close(
                apply_complex_rope_npu(x, cf),
                _eager_complex_ref(x, cf),
                atol=2e-3,
                rtol=2e-3,
            )
            torch.testing.assert_close(
                apply_complex_rope_from_cos_sin_npu(x, cos, sin),
                _eager_complex_ref(x, cf),
                atol=2e-3,
                rtol=2e-3,
            )

    with pytest.raises(ValueError, match="Incompatible complex_freqs"):
        apply_complex_rope_npu(x, cf64)
    with pytest.raises(ValueError, match="same NPU device"):
        apply_complex_rope_npu(x.cpu(), cf.cpu())
    with pytest.raises(ValueError, match="Unsupported x.dtype"):
        apply_complex_rope_npu(x.to(torch.int32), cf)
    with pytest.raises(ValueError, match="Unsupported dtypes"):
        apply_complex_rope_from_cos_sin_npu(x.to(torch.int32), cos, sin)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_rotary_embedding_forward_npu_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    import sglang.kernels.ops.diffusion.rope.complex_rope_npu_triton as rope_npu
    import sglang.multimodal_gen.runtime.layers.rotary_embedding.base as rope_base

    dev = torch.device("npu")
    torch.manual_seed(17)

    complex_calls = 0
    cos_sin_calls = 0
    orig_complex = rope_npu.apply_complex_rope_npu
    orig_cos_sin = rope_npu.apply_complex_rope_from_cos_sin_npu

    def _count_complex(*args, **kwargs):
        nonlocal complex_calls
        complex_calls += 1
        return orig_complex(*args, **kwargs)

    def _count_cos_sin(*args, **kwargs):
        nonlocal cos_sin_calls
        cos_sin_calls += 1
        return orig_cos_sin(*args, **kwargs)

    monkeypatch.setattr(rope_base, "apply_complex_rope_npu", _count_complex)
    monkeypatch.setattr(
        rope_base, "apply_complex_rope_from_cos_sin_npu", _count_cos_sin
    )

    q = torch.randn((1, 32, 8, 128), device=dev, dtype=torch.bfloat16)
    k = torch.randn((1, 32, 8, 128), device=dev, dtype=torch.bfloat16)
    ang = torch.randn((32, 64), device=dev, dtype=torch.float32)
    cos, sin = torch.cos(ang), torch.sin(ang)
    cf = torch.complex(cos, sin).unsqueeze(-2).contiguous()

    # 1. complex_freqs path (float32) dispatches to apply_complex_rope_npu (Q & K)
    rope_f32 = rope_base.RotaryEmbedding(
        head_size=128,
        rotary_dim=128,
        is_neox_style=False,
        use_precomputed_cache=False,
        complex_dtype=torch.float32,
    )
    with torch.no_grad():
        q_out, k_out = rope_f32.forward_npu(query=q, key=k, complex_freqs=cf)
    assert complex_calls == 2
    assert cos_sin_calls == 0
    torch.testing.assert_close(q_out, _eager_complex_ref(q, cf), atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(k_out, _eager_complex_ref(k, cf), atol=2e-3, rtol=2e-3)

    # 2. (cos, sin) derivable path dispatches directly without torch.complex alloc
    with torch.no_grad():
        q_cs, k_cs = rope_f32.forward_npu(query=q, key=k, cos=cos, sin=sin)
    assert complex_calls == 2
    assert cos_sin_calls == 2
    torch.testing.assert_close(q_cs, _eager_complex_ref(q, cf), atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(k_cs, _eager_complex_ref(k, cf), atol=2e-3, rtol=2e-3)

    # 3. complex_dtype=torch.float64 stays on exact eager FP64 path
    rope_f64 = rope_base.RotaryEmbedding(
        head_size=128,
        rotary_dim=128,
        is_neox_style=False,
        use_precomputed_cache=False,
        complex_dtype=torch.float64,
    )
    cf64 = cf.to(torch.complex128)
    with torch.no_grad():
        _ = rope_f64.forward_npu(query=q, key=k, complex_freqs=cf64)
    assert complex_calls == 2
    assert cos_sin_calls == 2
