# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Ascend NPU Triton LayerNorm+modulate and gated resnorm kernels."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


def _fp64_ln_mod_ref(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    x64 = x.detach().cpu().to(torch.float64)
    s64 = scale.detach().cpu().to(torch.float64)
    if x64.ndim == 3 and s64.ndim == 2:
        s64 = s64.unsqueeze(1)
    y = F.layer_norm(x64, (x64.shape[-1],), eps=eps)
    out = y * (1.0 + s64)
    if shift is not None:
        b64 = shift.detach().cpu().to(torch.float64)
        if x64.ndim == 3 and b64.ndim == 2:
            b64 = b64.unsqueeze(1)
        out = out + b64
    return out.to(x.dtype)


def _fp64_gated_resnorm_ref(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    r64 = residual.detach().cpu().to(torch.float64)
    u64 = update.detach().cpu().to(torch.float64)
    g64 = gate.detach().cpu().to(torch.float64)
    if r64.ndim == 3 and g64.ndim == 2:
        g64 = g64.unsqueeze(1)
    res_new = r64 + u64 * g64
    out = _fp64_ln_mod_ref(res_new.to(torch.float64), scale, shift, eps)
    return out.to(residual.dtype), res_new.to(residual.dtype)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize(
    "shape,has_shift,mod_mode",
    [
        ((1, 1, 16), True, "3d"),
        ((1, 1, 2240), True, "3d"),
        ((1, 17, 3072), True, "3d"),
        ((2, 33, 3072), True, "chunked_2d"),
        ((1, 64, 4096), False, "3d"),
        ((2, 19, 4096), False, "broadcast_2d"),
        ((1, 64, 6144), True, "3d"),
        ((2, 15, 6144), True, "broadcast_3d"),
        ((1, 32, 6144), False, "1d"),
        ((1, 8, 8192), True, "3d"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_npu_layernorm_modulate_and_gated_resnorm_parity(
    shape: tuple[int, int, int],
    has_shift: bool,
    mod_mode: str,
    dtype: torch.dtype,
) -> None:
    from sglang.kernels.ops.diffusion.norm.layernorm_modulate_npu_triton import (
        npu_gated_resnorm,
        npu_layernorm_modulate,
    )

    dev = torch.device("npu")
    torch.manual_seed(42)
    B, S, D = shape
    x = torch.randn((B, S, D), device=dev, dtype=dtype)
    u = torch.randn((B, S, D), device=dev, dtype=dtype) * 0.5

    def _make_mod(scale_factor: float) -> torch.Tensor:
        if mod_mode == "3d":
            return torch.randn((B, 1, D), device=dev, dtype=dtype) * scale_factor
        if mod_mode == "chunked_2d":
            # Non-contiguous batch stride matching .chunk(6, dim=-1) on modulation outputs.
            packed = torch.randn((B, 6 * D), device=dev, dtype=dtype) * scale_factor
            return packed.chunk(6, dim=-1)[1]
        if mod_mode == "broadcast_2d":
            return torch.randn((1, D), device=dev, dtype=dtype) * scale_factor
        if mod_mode == "broadcast_3d":
            return torch.randn((1, 1, D), device=dev, dtype=dtype) * scale_factor
        return torch.randn((D,), device=dev, dtype=dtype) * scale_factor

    g = _make_mod(0.2)
    s = _make_mod(0.1)
    b = _make_mod(0.1) if has_shift else None
    eps = 1e-6

    atol, rtol = (
        (2e-2, 2e-2)
        if dtype == torch.bfloat16
        else (5e-3, 5e-3)
        if dtype == torch.float16
        else (2e-4, 2e-4)
    )

    with torch.no_grad():
        out_ln = npu_layernorm_modulate(x, s, b, eps)
        out_gr, res_gr = npu_gated_resnorm(x, u, g, s, b, eps, return_residual=True)
        out_gr_only = npu_gated_resnorm(x, u, g, s, b, eps, return_residual=False)

    ref_ln = _fp64_ln_mod_ref(x, s, b, eps)
    ref_gr, ref_res = _fp64_gated_resnorm_ref(x, u, g, s, b, eps)

    torch.testing.assert_close(out_ln.cpu(), ref_ln, atol=atol, rtol=rtol)
    torch.testing.assert_close(out_gr.cpu(), ref_gr, atol=atol, rtol=rtol)
    torch.testing.assert_close(res_gr.cpu(), ref_res, atol=atol, rtol=rtol)
    torch.testing.assert_close(out_gr_only.cpu(), ref_gr, atol=atol, rtol=rtol)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_npu_2pass_shifted_variance_large_mean_stability() -> None:
    from sglang.kernels.ops.diffusion.norm.layernorm_modulate_npu_triton import (
        npu_layernorm_modulate,
    )

    dev = torch.device("npu")
    torch.manual_seed(11)
    # Large constant offset stresses naive E[x^2] - E[x]^2 cancellation.
    for hidden in (3072, 6144):
        x = 500.0 + torch.randn((1, 16, hidden), device=dev, dtype=torch.float32) * 0.1
        s = torch.randn((1, 1, hidden), device=dev, dtype=torch.float32) * 0.05
        b = torch.randn((1, 1, hidden), device=dev, dtype=torch.float32) * 0.05
        with torch.no_grad():
            out = npu_layernorm_modulate(x, s, b, 1e-6)
        ref = _fp64_ln_mod_ref(x, s, b, 1e-6)
        torch.testing.assert_close(out.cpu(), ref, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_npu_2pass_gated_resnorm_low_variance_precision_consistency() -> None:
    from sglang.kernels.ops.diffusion.norm.layernorm_modulate_npu_triton import (
        npu_gated_resnorm,
    )

    dev = torch.device("npu")
    # Constant BF16 row where r + u * g differs from bf16(r + u * g):
    # Pass 1 and Pass 2 must normalize the identical FP32 residual (output == 0).
    for hidden in (4096, 6144):
        r = torch.ones((1, 4, hidden), device=dev, dtype=torch.bfloat16)
        u = torch.ones((1, 4, hidden), device=dev, dtype=torch.bfloat16)
        g = torch.full((1, 1, hidden), 2.0**-9, device=dev, dtype=torch.bfloat16)
        s = torch.zeros((1, 1, hidden), device=dev, dtype=torch.bfloat16)
        b = torch.zeros((1, 1, hidden), device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            o_res, _ = npu_gated_resnorm(r, u, g, s, b, 1e-6, return_residual=True)
            o_only = npu_gated_resnorm(r, u, g, s, b, 1e-6, return_residual=False)
        assert torch.equal(o_res, o_only)
        assert o_res.abs().max().item() == 0.0


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_npu_layernorm_modulate_long_sequence() -> None:
    from sglang.kernels.ops.diffusion.norm.layernorm_modulate_npu_triton import (
        npu_gated_resnorm,
    )

    dev = torch.device("npu")
    torch.manual_seed(7)
    # > 65535 rows tests int64 indexing and grid-stride looping.
    B, S, D = 1, 70000, 128
    x = torch.randn((B, S, D), device=dev, dtype=torch.bfloat16)
    u = torch.randn((B, S, D), device=dev, dtype=torch.bfloat16) * 0.2
    g = torch.randn((1, 1, D), device=dev, dtype=torch.bfloat16) * 0.1
    s = torch.randn((1, 1, D), device=dev, dtype=torch.bfloat16) * 0.1
    with torch.no_grad():
        out, res = npu_gated_resnorm(x, u, g, s, None, 1e-6)
    ref_o, ref_r = _fp64_gated_resnorm_ref(x, u, g, s, None, 1e-6)
    torch.testing.assert_close(out.cpu(), ref_o, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res.cpu(), ref_r, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_npu_layernorm_modulate_guards_and_autocast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang.kernels.ops.diffusion.norm.layernorm_modulate_npu_triton import (
        MAX_FUSED_HIDDEN,
        can_defer_npu_gated_residual,
        can_use_npu_gated_resnorm,
        can_use_npu_layernorm_modulate,
        npu_gated_resnorm,
        npu_layernorm_modulate,
    )

    dev = torch.device("npu")
    x6k = torch.randn((1, 16, 6144), device=dev, dtype=torch.bfloat16)
    u6k = torch.randn((1, 16, 6144), device=dev, dtype=torch.bfloat16)
    g6k = torch.randn((1, 1, 6144), device=dev, dtype=torch.bfloat16)
    s6k = torch.randn((1, 1, 6144), device=dev, dtype=torch.bfloat16)
    b6k = torch.randn((1, 1, 6144), device=dev, dtype=torch.bfloat16)

    # Active under default NPU BF16 autocast (kernel promotes internally to FP32).
    with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
        assert can_defer_npu_gated_residual(x6k, u6k, g6k)
        assert can_use_npu_gated_resnorm(x6k, u6k, g6k, s6k, b6k)
        assert can_use_npu_layernorm_modulate(x6k, s6k, b6k)
        out_amp, res_amp = npu_gated_resnorm(x6k, u6k, g6k, s6k, b6k, 1e-6)
        ref_o, ref_r = _fp64_gated_resnorm_ref(x6k, u6k, g6k, s6k, b6k, 1e-6)
        torch.testing.assert_close(out_amp.cpu(), ref_o, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(res_amp.cpu(), ref_r, atol=2e-2, rtol=2e-2)

    # Disabled under autograd.
    with torch.enable_grad():
        assert not can_defer_npu_gated_residual(x6k, u6k, g6k)
        assert not can_use_npu_layernorm_modulate(x6k, s6k, b6k)

    with torch.no_grad():
        # Disabled under torch.compile.
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        assert not can_use_npu_gated_resnorm(x6k, u6k, g6k, s6k, b6k)
        assert not can_use_npu_layernorm_modulate(x6k, s6k, b6k)
        monkeypatch.undo()

        # Standalone LN+modulate gated off for small 4k D<=4096 rows to avoid regression.
        x4k = torch.randn((1, 16, 4096), device=dev, dtype=torch.bfloat16)
        s4k = torch.randn((1, 1, 4096), device=dev, dtype=torch.bfloat16)
        assert not can_use_npu_layernorm_modulate(x4k, s4k, None)
        assert can_use_npu_gated_resnorm(x4k, x4k, s4k, s4k, None)

        # Standalone LN+modulate enabled for large seq (n_rows >= 8192) at D=4096.
        x4k_big = torch.randn((1, 8192, 4096), device=dev, dtype=torch.bfloat16)
        assert can_use_npu_layernorm_modulate(x4k_big, s4k, None)

        # Empty tensors handled cleanly.
        xe = torch.empty((1, 0, 4096), device=dev, dtype=torch.bfloat16)
        assert not can_use_npu_gated_resnorm(xe, xe, s4k, s4k, None)
        oe, re = npu_gated_resnorm(xe, xe, s4k, s4k, None, 1e-6)
        assert oe.shape == xe.shape and re.shape == xe.shape

        # Oversized hidden rejected.
        x_big = torch.randn(
            (1, 4, MAX_FUSED_HIDDEN + 64), device=dev, dtype=torch.bfloat16
        )
        s_big = torch.randn(
            (1, 1, MAX_FUSED_HIDDEN + 64), device=dev, dtype=torch.bfloat16
        )
        assert not can_use_npu_layernorm_modulate(x_big, s_big, None)

        # CPU tensors rejected.
        assert not can_use_npu_gated_resnorm(
            x6k.cpu(), u6k.cpu(), g6k.cpu(), s6k.cpu(), b6k.cpu()
        )

    with pytest.raises(ValueError, match="Unsupported hidden size"):
        npu_layernorm_modulate(x_big, s_big, None, 1e-6)
    with pytest.raises(ValueError, match="Expected NPU tensor"):
        npu_layernorm_modulate(x6k.cpu(), s6k.cpu(), None, 1e-6)

    # 2D input parity check
    with torch.no_grad():
        x2d = torch.randn((32, 6144), device=dev, dtype=torch.bfloat16)
        s1d = torch.randn((6144,), device=dev, dtype=torch.bfloat16) * 0.1
        b1d = torch.randn((6144,), device=dev, dtype=torch.bfloat16) * 0.1
        out2d = npu_layernorm_modulate(x2d, s1d, b1d, 1e-6)
        torch.testing.assert_close(
            out2d.cpu(), _fp64_ln_mod_ref(x2d, s1d, b1d, 1e-6), atol=2e-2, rtol=2e-2
        )


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_flux2_and_qwen21_quality_gated_npu_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch.nn as nn

    import sglang.multimodal_gen.runtime.models.dits.flux_2 as flux_2
    import sglang.multimodal_gen.runtime.models.dits.qwen_image21 as qwen21

    dev = torch.device("npu")
    torch.manual_seed(9)

    # --- FLUX.2 wiring: exact vs lossless + float16 non-deferral ---
    norm6k = nn.LayerNorm(6144, eps=1e-6, elementwise_affine=False).to(dev)
    x = torch.randn((1, 16, 6144), device=dev, dtype=torch.bfloat16)
    u = torch.randn((1, 16, 6144), device=dev, dtype=torch.bfloat16) * 0.3
    g = torch.randn((1, 1, 6144), device=dev, dtype=torch.bfloat16) * 0.2
    s = torch.randn((1, 1, 6144), device=dev, dtype=torch.bfloat16) * 0.1
    b = torch.randn((1, 1, 6144), device=dev, dtype=torch.bfloat16) * 0.1

    flux_calls = {"ln": 0, "gr": 0}
    orig_f_ln = flux_2.npu_layernorm_modulate
    orig_f_gr = flux_2.npu_gated_resnorm

    def _cnt_f_ln(*args, **kwargs):
        flux_calls["ln"] += 1
        return orig_f_ln(*args, **kwargs)

    def _cnt_f_gr(*args, **kwargs):
        flux_calls["gr"] += 1
        return orig_f_gr(*args, **kwargs)

    monkeypatch.setattr(flux_2, "npu_layernorm_modulate", _cnt_f_ln)
    monkeypatch.setattr(flux_2, "npu_gated_resnorm", _cnt_f_gr)

    with torch.no_grad():
        # quality="exact" -> request_allows_lossless() == False -> must NOT dispatch
        monkeypatch.setattr(flux_2, "request_allows_lossless", lambda: False)
        assert not flux_2._can_defer_npu(x, u, g)
        assert isinstance(flux_2._defer_gated_residual(x, u, g), torch.Tensor)
        _ = flux_2._flux2_norm_modulate(norm6k, x, s, b)
        _ = flux_2._flux2_gated_resnorm(norm6k, x, u, g, s, b)
        assert flux_calls == {"ln": 0, "gr": 0}

        # quality="lossless" -> request_allows_lossless() == True -> dispatches BF16, NOT FP16 defer
        monkeypatch.setattr(flux_2, "request_allows_lossless", lambda: True)
        assert flux_2._can_defer_npu(x, u, g)
        assert isinstance(flux_2._defer_gated_residual(x, u, g), tuple)
        assert not flux_2._can_defer_npu(x.half(), u.half(), g.half())
        assert isinstance(
            flux_2._defer_gated_residual(x.half(), u.half(), g.half()), torch.Tensor
        )
        # _try_flux2_norm_modulate_fp8 must return None on NPU (never BF16)
        assert (
            flux_2._try_flux2_norm_modulate_fp8(norm6k, x, s, b, None, enabled=True)
            is None
        )
        _ = flux_2._flux2_norm_modulate(norm6k, x, s, b)
        _ = flux_2._flux2_gated_resnorm(norm6k, x, u, g, s, b)
        assert flux_calls == {"ln": 1, "gr": 1}

    # --- Qwen-Image-2.1 wiring: exact vs lossless + block boundary deferral ---
    norm4k = nn.LayerNorm(4096, eps=1e-6, elementwise_affine=False).to(dev)
    x4 = torch.randn((1, 16, 4096), device=dev, dtype=torch.bfloat16)
    u4 = torch.randn((1, 16, 4096), device=dev, dtype=torch.bfloat16) * 0.3
    g4 = torch.randn((1, 1, 4096), device=dev, dtype=torch.bfloat16) * 0.2
    s4 = torch.randn((1, 1, 4096), device=dev, dtype=torch.bfloat16) * 0.1

    qwen_calls = {"gr": 0, "gr_out": 0}
    orig_q_gr = qwen21.npu_gated_resnorm

    def _cnt_q_gr(*args, **kwargs):
        if kwargs.get("return_residual", True):
            qwen_calls["gr"] += 1
        else:
            qwen_calls["gr_out"] += 1
        return orig_q_gr(*args, **kwargs)

    monkeypatch.setattr(qwen21, "_is_npu", True)
    monkeypatch.setattr(qwen21, "_is_cuda", False)
    monkeypatch.setattr(qwen21, "npu_gated_resnorm", _cnt_q_gr)

    with torch.no_grad():
        # Block boundary deferral enabled on NPU even when TP=2 (real QwenImage21OutputNorm)
        real_out_norm = qwen21.QwenImage21OutputNorm(16, 1e-6)
        monkeypatch.setattr(qwen21, "get_tp_world_size", lambda: 2)
        assert qwen21.QwenImage21Transformer2DModel._can_defer_block_boundary(
            [], real_out_norm
        )
        handle = real_out_norm.register_forward_hook(lambda _m, _i, o: o)
        try:
            assert not qwen21.QwenImage21Transformer2DModel._can_defer_block_boundary(
                [], real_out_norm
            )
        finally:
            handle.remove()

        # quality="exact" -> must NOT dispatch
        monkeypatch.setattr(qwen21, "request_allows_lossless", lambda: False)
        _ = qwen21.apply_gated_resnorm(x4, u4, g4, norm4k, s4)
        _ = qwen21.apply_gated_resnorm_output_only(x4, u4, g4, norm4k, s4)
        assert qwen_calls == {"gr": 0, "gr_out": 0}

        # quality="lossless" -> dispatches both full & output-only gated resnorm
        monkeypatch.setattr(qwen21, "request_allows_lossless", lambda: True)
        o_full, r_full = qwen21.apply_gated_resnorm(x4, u4, g4, norm4k, s4)
        o_only = qwen21.apply_gated_resnorm_output_only(x4, u4, g4, norm4k, s4)
        assert qwen_calls == {"gr": 1, "gr_out": 1}
        ref_o, ref_r = _fp64_gated_resnorm_ref(x4, u4, g4, s4, None, 1e-6)
        torch.testing.assert_close(o_full.cpu(), ref_o, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(r_full.cpu(), ref_r, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(o_only.cpu(), ref_o, atol=2e-2, rtol=2e-2)
