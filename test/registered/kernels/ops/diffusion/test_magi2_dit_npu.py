# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU parity and contract tests for MAGI-2 DiT Triton fast paths."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()
_NPU_ONLY = pytest.mark.skipif(not _HAS_NPU, reason="Requires Ascend NPU")


def _eager_swiglu7(
    x: torch.Tensor, *, alpha: float = 1.702, limit: float = 7.0
) -> torch.Tensor:
    gate, up = x.float().chunk(2, dim=-1)
    gate = gate.clamp(max=limit)
    return (gate * torch.sigmoid(alpha * gate) * (up.clamp(-limit, limit) + 1.0)).to(
        x.dtype
    )


def _eager_modality_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    ids: torch.Tensor | None,
    *,
    num_modality: int = 1,
    eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    dtype = out_dtype or x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    width = x.shape[-1]
    if num_modality == 1:
        return (xf * weight.float()).to(dtype)
    w = weight.float().view(num_modality, width)
    if ids.numel() == 1:
        return (xf * w[int(ids.item())]).to(dtype)
    gathered = w.index_select(0, ids)
    return (xf * gathered.reshape(-1, *(1,) * (x.dim() - 2), width)).to(dtype)


def _eager_mhc_pre_mix_rmsnorm(
    streams: torch.Tensor,
    pre_w: torch.Tensor,
    weight: torch.Tensor,
    ids: torch.Tensor | None,
    *,
    num_modality: int = 1,
    eps: float = 1e-6,
) -> torch.Tensor:
    pw = pre_w.float().reshape(streams.shape[0], 1, streams.shape[1])
    x = torch.bmm(pw, streams.float()).squeeze(1).to(streams.dtype)
    return _eager_modality_rmsnorm(
        x, weight, ids, num_modality=num_modality, eps=eps, out_dtype=streams.dtype
    )


def _eager_mhc_post_mix(
    streams: torch.Tensor,
    y: torch.Tensor,
    post_w: torch.Tensor,
    mix_w: torch.Tensor,
    *,
    add1: torch.Tensor | None = None,
    add2: torch.Tensor | None = None,
) -> torch.Tensor:
    y_eff = y
    if add1 is not None and add2 is not None:
        y_eff = (y.float() + (add1.float() + add2.float()).to(y.dtype).float()).to(
            y.dtype
        )
    s = streams.float()
    m = mix_w.float()
    p = post_w.float().unsqueeze(-1)
    return (torch.bmm(m, s) + p * y_eff.float().unsqueeze(1)).to(streams.dtype)


def test_diffusion_registry_magi2_npu_capabilities():
    import sglang.kernels.ops.diffusion  # noqa: F401
    from sglang.kernels.registry import registry
    from sglang.kernels.spec import CapabilityRequirement, KernelBackend

    for op_name in (
        "diffusion.magi2_modality_rmsnorm",
        "diffusion.magi2_mhc_post_mix",
        "diffusion.magi2_swiglu7_contiguous",
    ):
        spec = registry.get_backend(op_name, KernelBackend.TRITON)
        assert CapabilityRequirement.NPU in spec.capabilities, (op_name, spec)


@_NPU_ONLY
@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((2048, 32768), torch.bfloat16),
        ((512, 8192), torch.bfloat16),
        ((37, 150), torch.bfloat16),
        ((16, 8), torch.bfloat16),
        ((4, 64, 512), torch.float16),
        ((64, 32768), torch.float32),
        ((0, 512), torch.bfloat16),
    ],
)
def test_magi2_swiglu7_contiguous_npu_parity(shape, dtype):
    from sglang.kernels.ops.diffusion import magi2_swiglu7_contiguous

    torch.manual_seed(42)
    x = torch.randn(shape, device="npu", dtype=dtype) * 2.0
    ref = _eager_swiglu7(x)
    out = magi2_swiglu7_contiguous(x)
    assert out.shape == ref.shape and out.dtype == ref.dtype
    if x.numel() > 0:
        atol = 1e-2 if dtype == torch.bfloat16 else 2e-3
        rtol = 1e-2 if dtype == torch.bfloat16 else 2e-3
        torch.testing.assert_close(out.float(), ref.float(), atol=atol, rtol=rtol)


@_NPU_ONLY
def test_magi2_swiglu7_contiguous_npu_noncontiguous():
    from sglang.kernels.ops.diffusion import magi2_swiglu7_contiguous

    torch.manual_seed(42)
    x = torch.randn(256, 64, device="npu", dtype=torch.bfloat16).transpose(0, 1)
    assert not x.is_contiguous()
    ref = _eager_swiglu7(x)
    out = magi2_swiglu7_contiguous(x)
    torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=1e-2)


@_NPU_ONLY
@pytest.mark.parametrize(
    "shape,num_modality,scalar_ids,out_dtype",
    [
        ((1024, 6144), 1, False, torch.bfloat16),
        ((1024, 6144), 3, False, torch.bfloat16),
        ((1024, 6144), 3, True, torch.bfloat16),
        ((37, 1536), 3, False, torch.float32),
        ((512, 48, 128), 1, False, torch.bfloat16),
        ((512, 48, 128), 3, False, torch.float32),
        ((512, 48, 128), 3, True, torch.bfloat16),
        ((37, 12, 96), 3, False, torch.bfloat16),
        ((16, 4, 8), 3, False, torch.bfloat16),
        ((0, 6144), 1, False, torch.bfloat16),
    ],
)
def test_magi2_modality_rmsnorm_npu_parity(shape, num_modality, scalar_ids, out_dtype):
    from sglang.kernels.ops.diffusion import magi2_modality_rmsnorm

    torch.manual_seed(42)
    x = torch.randn(shape, device="npu", dtype=torch.bfloat16)
    width = shape[-1]
    weight = (
        torch.randn(num_modality * width, device="npu", dtype=torch.float32) * 0.5 + 1.0
    )
    ids = None
    if num_modality > 1:
        if scalar_ids:
            ids = torch.tensor([1], device="npu", dtype=torch.int64)
        else:
            ids = torch.randint(
                0, num_modality, (shape[0],), device="npu", dtype=torch.int64
            )

    ref = _eager_modality_rmsnorm(
        x, weight, ids, num_modality=num_modality, eps=1e-6, out_dtype=out_dtype
    )
    out = magi2_modality_rmsnorm(
        x, weight, ids, num_modality=num_modality, eps=1e-6, out_dtype=out_dtype
    )
    assert out.shape == ref.shape and out.dtype == ref.dtype
    if x.numel() > 0:
        atol = 4e-2 if out_dtype == torch.bfloat16 else 2e-3
        rtol = 1e-2 if out_dtype == torch.bfloat16 else 2e-3
        torch.testing.assert_close(out.float(), ref.float(), atol=atol, rtol=rtol)


@_NPU_ONLY
def test_magi2_modality_rmsnorm_npu_noncontiguous_3d_slice():
    from sglang.kernels.ops.diffusion import magi2_modality_rmsnorm

    torch.manual_seed(42)
    qkv = torch.randn(256, 64, 128, device="npu", dtype=torch.bfloat16)
    q = qkv[:, :48, :]
    assert q.stride(-1) == 1 and not q.is_contiguous()
    w = torch.randn(3 * 128, device="npu", dtype=torch.float32) * 0.5 + 1.0
    ids = torch.randint(0, 3, (256,), device="npu", dtype=torch.int64)

    ref = _eager_modality_rmsnorm(
        q, w, ids, num_modality=3, eps=1e-6, out_dtype=torch.float32
    )
    out = magi2_modality_rmsnorm(
        q, w, ids, num_modality=3, eps=1e-6, out_dtype=torch.float32
    )
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-3, rtol=2e-3)


@_NPU_ONLY
@pytest.mark.parametrize(
    "tokens,num_stream,hidden,num_modality,scalar_ids",
    [
        (1024, 4, 6144, 1, False),
        (1024, 4, 6144, 3, False),
        (1024, 4, 6144, 3, True),
        (37, 4, 3000, 3, False),
        (16, 4, 8, 1, False),
        (16, 2, 512, 1, False),
        (0, 4, 6144, 1, False),
        (16, 4, 0, 1, False),
    ],
)
def test_magi2_mhc_pre_mix_rmsnorm_npu_parity(
    tokens, num_stream, hidden, num_modality, scalar_ids
):
    from sglang.kernels.ops.diffusion.modulate.magi2_mhc_triton import (
        _launch_pre_mix_1d,
        magi2_mhc_pre_mix_rmsnorm_npu,
    )

    torch.manual_seed(42)
    streams = torch.randn(
        tokens, num_stream, hidden, device="npu", dtype=torch.bfloat16
    )
    pre_w = torch.rand(tokens, 1, num_stream, device="npu", dtype=torch.float32)
    weight = (
        torch.randn(num_modality * hidden, device="npu", dtype=torch.float32) * 0.5
        + 1.0
    )
    ids = None
    if num_modality > 1:
        if scalar_ids:
            ids = torch.tensor([2], device="npu", dtype=torch.int64)
        else:
            ids = torch.randint(
                0, num_modality, (tokens,), device="npu", dtype=torch.int64
            )

    ref = (
        _eager_mhc_pre_mix_rmsnorm(
            streams, pre_w, weight, ids, num_modality=num_modality, eps=1e-6
        )
        if tokens > 0 and hidden > 0
        else torch.empty((tokens, hidden), device="npu", dtype=torch.bfloat16)
    )
    out = magi2_mhc_pre_mix_rmsnorm_npu(
        streams, pre_w, weight, ids, num_modality=num_modality, eps=1e-6
    )
    assert out.shape == ref.shape and out.dtype == ref.dtype
    x_out = torch.empty((tokens, hidden), device="npu", dtype=torch.bfloat16)
    _launch_pre_mix_1d(streams, pre_w, x_out)
    if tokens > 0 and hidden > 0:
        torch.testing.assert_close(out.float(), ref.float(), atol=4e-2, rtol=1e-2)
        ref_pre = torch.bmm(pre_w, streams.float()).squeeze(1).to(torch.bfloat16)
        torch.testing.assert_close(x_out.float(), ref_pre.float(), atol=2e-2, rtol=1e-2)


@_NPU_ONLY
@pytest.mark.parametrize(
    "tokens,num_stream,hidden,with_addends,inplace",
    [
        (1024, 4, 6144, False, False),
        (1024, 4, 6144, True, True),
        (37, 4, 3000, True, False),
        (16, 2, 512, False, False),
        (0, 4, 6144, False, False),
        (16, 4, 0, False, False),
    ],
)
def test_magi2_mhc_post_mix_npu_parity(
    tokens, num_stream, hidden, with_addends, inplace
):
    from sglang.kernels.ops.diffusion import magi2_mhc_post_mix

    torch.manual_seed(42)
    streams = torch.randn(
        tokens, num_stream, hidden, device="npu", dtype=torch.bfloat16
    )
    y = torch.randn(tokens, hidden, device="npu", dtype=torch.bfloat16)
    post_w = torch.rand(tokens, num_stream, device="npu", dtype=torch.bfloat16) * 2.0
    mix_w = torch.softmax(
        torch.randn(tokens, num_stream, num_stream, device="npu", dtype=torch.float32),
        dim=-1,
    ).to(torch.bfloat16)
    add1 = torch.randn_like(y) if with_addends else None
    add2 = torch.randn_like(y) if with_addends else None

    s_in = streams.clone() if inplace else streams
    out = magi2_mhc_post_mix(
        s_in, y, post_w, mix_w, inplace=inplace, add1=add1, add2=add2
    )
    if inplace and tokens > 0 and hidden > 0:
        assert out.data_ptr() == s_in.data_ptr()
    if tokens > 0 and hidden > 0:
        ref = _eager_mhc_post_mix(streams, y, post_w, mix_w, add1=add1, add2=add2)
        torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=1e-2)


@_NPU_ONLY
def test_magi2_dit_npu_dispatch_and_fallbacks():
    from sglang.multimodal_gen.runtime.models.dits import magi2_base, magi2_layers

    torch.manual_seed(42)
    norm = magi2_layers.Magi2ModalityRMSNorm(128, num_modality=3).to("npu")
    ids_npu = torch.randint(0, 3, (16,), device="npu", dtype=torch.int64)

    # Enable quality gate so guards are genuinely exercised (non-vacuous).
    with (
        patch.object(magi2_base, "request_allows", return_value=True),
        patch.object(magi2_layers, "request_allows", return_value=True),
    ):
        # 1. Inference mode dispatches to NPU Triton and matches eager.
        with torch.no_grad():
            x_sw = torch.randn(16, 256, device="npu", dtype=torch.bfloat16)
            torch.testing.assert_close(
                magi2_base._swiglu(x_sw).float(),
                _eager_swiglu7(x_sw).float(),
                atol=1e-2,
                rtol=1e-2,
            )
            x_n = torch.randn(16, 128, device="npu", dtype=torch.bfloat16)
            ref_n = _eager_modality_rmsnorm(x_n, norm.weight, ids_npu, num_modality=3)
            torch.testing.assert_close(
                magi2_base._pre_norm(norm, x_n, ids_npu).float(),
                ref_n.float(),
                atol=4e-2,
                rtol=1e-2,
            )
            torch.testing.assert_close(
                norm(x_n, ids_npu).float(), ref_n.float(), atol=4e-2, rtol=1e-2
            )

        # 2. Autograd enabled bypasses Triton and produces finite gradients.
        x_g = torch.randn(
            16, 256, device="npu", dtype=torch.bfloat16, requires_grad=True
        )
        with patch(
            "sglang.kernels.ops.diffusion.magi2_swiglu7_contiguous",
            side_effect=AssertionError("must not run Triton with grad enabled"),
        ):
            magi2_base._swiglu(x_g).sum().backward()
        assert x_g.grad is not None and torch.isfinite(x_g.grad).all()

        xn_g = torch.randn(
            16, 128, device="npu", dtype=torch.bfloat16, requires_grad=True
        )
        with patch(
            "sglang.kernels.ops.diffusion.magi2_modality_rmsnorm",
            side_effect=AssertionError("must not run Triton with grad enabled"),
        ):
            magi2_base._pre_norm(norm, xn_g, ids_npu).sum().backward()
        assert xn_g.grad is not None and torch.isfinite(xn_g.grad).all()

        # 3. _HyperConnection bypasses triton_mix when grad is enabled or compiling.
        hc = magi2_base._HyperConnection(
            SimpleNamespace(num_stream=4, hidden_size=6144), modalities=1
        ).to("npu")
        nn.init.zeros_(hc.proj.weight)
        nn.init.zeros_(hc.bias)

        class _IdBranch(nn.Module):
            def forward(self, x, ids):
                return x

        streams_g = torch.randn(
            4, 4, 6144, device="npu", dtype=torch.bfloat16, requires_grad=True
        )
        with patch(
            "sglang.kernels.ops.diffusion.modulate.magi2_mhc_triton.magi2_mhc_post_mix",
            side_effect=AssertionError("must not run mHC Triton with grad enabled"),
        ):
            out_hc = hc(streams_g, None, _IdBranch())
            out_hc.sum().backward()
        assert streams_g.grad is not None and torch.isfinite(streams_g.grad).all()

        # 4. torch.compiler.is_compiling() bypasses all NPU Triton fast paths.
        with (
            torch.no_grad(),
            patch("torch.compiler.is_compiling", return_value=True),
            patch(
                "sglang.kernels.ops.diffusion.magi2_swiglu7_contiguous",
                side_effect=AssertionError("must not run SwiGLU Triton when compiling"),
            ),
            patch(
                "sglang.kernels.ops.diffusion.magi2_modality_rmsnorm",
                side_effect=AssertionError(
                    "must not run RMSNorm Triton when compiling"
                ),
            ),
            patch(
                "sglang.kernels.ops.diffusion.modulate.magi2_mhc_triton.magi2_mhc_post_mix",
                side_effect=AssertionError("must not run mHC Triton when compiling"),
            ),
        ):
            _ = magi2_base._swiglu(x_sw)
            _ = magi2_base._pre_norm(norm, x_n, ids_npu)
            _ = norm(x_n, ids_npu)
            _ = hc(streams_g.detach(), None, _IdBranch())


@_NPU_ONLY
def test_npu_fractal_nz_kernel_safety():
    """FRACTAL_NZ (format 29) inputs must not be silently misindexed as row-major ND."""
    import torch_npu

    from sglang.kernels.ops.diffusion.activation.magi2_swiglu7_triton import (
        magi2_swiglu7_contiguous,
    )
    from sglang.kernels.ops.diffusion.modulate.magi2_mhc_triton import (
        magi2_mhc_post_mix,
        magi2_mhc_pre_mix_rmsnorm_npu,
    )
    from sglang.kernels.ops.diffusion.norm.magi2_modality_rmsnorm_triton import (
        magi2_modality_rmsnorm,
    )

    torch.manual_seed(17)
    x_sw = torch.randn(16, 64, device="npu", dtype=torch.bfloat16)
    x_sw_nz = torch_npu.npu_format_cast(x_sw, 29)
    ref_sw = _eager_swiglu7(x_sw)
    torch.testing.assert_close(
        magi2_swiglu7_contiguous(x_sw_nz).float(),
        ref_sw.float(),
        atol=2e-2,
        rtol=1e-2,
    )

    x_n = torch.randn(16, 64, device="npu", dtype=torch.bfloat16)
    x_n_nz = torch_npu.npu_format_cast(x_n, 29)
    w_n = torch.randn(64, device="npu", dtype=torch.bfloat16)
    ref_n = _eager_modality_rmsnorm(x_n, w_n, None, num_modality=1, eps=1e-6)
    torch.testing.assert_close(
        magi2_modality_rmsnorm(x_n_nz, w_n, None, num_modality=1, eps=1e-6).float(),
        ref_n.float(),
        atol=3e-2,
        rtol=1e-2,
    )

    streams = torch.randn(16, 4, 64, device="npu", dtype=torch.bfloat16)
    streams_nz = torch_npu.npu_format_cast(streams, 29)
    pre_w = torch.randn(16, 4, device="npu", dtype=torch.float32)
    post_w = torch.randn(16, 4, device="npu", dtype=torch.float32)
    mix_w = torch.randn(16, 4, 4, device="npu", dtype=torch.float32)
    y = torch.randn(16, 64, device="npu", dtype=torch.bfloat16)
    y_nz = torch_npu.npu_format_cast(y, 29)
    ref_pre = _eager_mhc_pre_mix_rmsnorm(
        streams, pre_w, w_n, None, num_modality=1, eps=1e-6
    )
    torch.testing.assert_close(
        magi2_mhc_pre_mix_rmsnorm_npu(
            streams_nz, pre_w, w_n, None, num_modality=1
        ).float(),
        ref_pre.float(),
        atol=3e-2,
        rtol=1e-2,
    )
    ref_post = _eager_mhc_post_mix(streams, y, post_w, mix_w)
    torch.testing.assert_close(
        magi2_mhc_post_mix(streams_nz, y_nz, post_w, mix_w, inplace=False).float(),
        ref_post.float(),
        atol=3e-2,
        rtol=1e-2,
    )
    streams_ip = torch_npu.npu_format_cast(streams.clone(), 29)
    if int(torch_npu.get_npu_format(streams_ip)) != 2:
        with pytest.raises(ValueError, match="plain ND"):
            magi2_mhc_post_mix(streams_ip, y_nz, post_w, mix_w, inplace=True)
    else:
        out_ip = magi2_mhc_post_mix(streams_ip, y_nz, post_w, mix_w, inplace=True)
        assert out_ip.data_ptr() == streams_ip.data_ptr()
        torch.testing.assert_close(
            out_ip.float(), ref_post.float(), atol=3e-2, rtol=1e-2
        )


@_NPU_ONLY
def test_npu_fractal_nz_model_guards():
    """Model-level NPU guards must reject FRACTAL_NZ inputs instead of launching Triton."""
    import torch_npu

    from sglang.multimodal_gen.runtime.models.dits import magi2_base
    from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
        Magi2ModalityRMSNorm,
    )

    torch.manual_seed(17)
    x_sw = torch.randn(16, 64, device="npu", dtype=torch.bfloat16)
    x_sw_nz = torch_npu.npu_format_cast(x_sw, 29)
    ref_sw = _eager_swiglu7(x_sw)
    x_n = torch.randn(16, 64, device="npu", dtype=torch.bfloat16)
    x_n_nz = torch_npu.npu_format_cast(x_n, 29)
    w_n = torch.randn(64, device="npu", dtype=torch.bfloat16)
    ref_n = _eager_modality_rmsnorm(x_n, w_n, None, num_modality=1, eps=1e-6)

    norm = Magi2ModalityRMSNorm(64, num_modality=1).to("npu", dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(w_n)
    with (
        torch.no_grad(),
        patch.object(magi2_base, "request_allows", return_value=True),
        patch(
            "sglang.multimodal_gen.runtime.models.dits.magi2_layers.request_allows",
            return_value=True,
        ),
        patch(
            "sglang.kernels.ops.diffusion.magi2_swiglu7_contiguous",
            side_effect=AssertionError("FRACTAL_NZ must bypass SwiGLU Triton"),
        ),
        patch(
            "sglang.kernels.ops.diffusion.magi2_modality_rmsnorm",
            side_effect=AssertionError("FRACTAL_NZ must bypass RMSNorm Triton"),
        ),
    ):
        if int(torch_npu.get_npu_format(x_sw_nz)) != 2:
            torch.testing.assert_close(
                magi2_base._swiglu(x_sw_nz).float(),
                ref_sw.float(),
                atol=2e-2,
                rtol=1e-2,
            )
            torch.testing.assert_close(
                magi2_base._pre_norm(norm, x_n_nz, None).float(),
                ref_n.float(),
                atol=3e-2,
                rtol=1e-2,
            )
            torch.testing.assert_close(
                norm(x_n_nz, None).float(),
                ref_n.float(),
                atol=3e-2,
                rtol=1e-2,
            )
        # Always verify non-ND format guard explicitly even when internal formats are off.
        with patch.object(torch_npu, "get_npu_format", return_value=29):
            torch.testing.assert_close(
                magi2_base._swiglu(x_sw).float(),
                ref_sw.float(),
                atol=2e-2,
                rtol=1e-2,
            )
            torch.testing.assert_close(
                magi2_base._pre_norm(norm, x_n, None).float(),
                ref_n.float(),
                atol=3e-2,
                rtol=1e-2,
            )
            torch.testing.assert_close(
                norm(x_n, None).float(),
                ref_n.float(),
                atol=3e-2,
                rtol=1e-2,
            )
