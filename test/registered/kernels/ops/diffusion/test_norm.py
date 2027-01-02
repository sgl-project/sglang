"""``diffusion.norm``: GroupNorm / RMSNorm / LayerNorm and their fused epilogues.

This domain has the most implementations of any in the package (see the
selection matrix in ``sglang/kernels/ops/diffusion/README.md``), so the suite
is organized by *kernel*, and each section states which oracle it is held to:

- ``triton_group_norm_silu`` / ``apply_group_norm_silu`` -> ``F.group_norm`` +
  ``F.silu`` with a per-dtype tolerance (fp32 statistics, different reduction).
- the two-pass channels-last GroupNorm -> same oracle, plus its support
  predicates (the kernels raise on an unsupported input rather than returning
  ``None``).
- ``rmsnorm_scale`` / ``rmsnorm_tanh_residual`` -> a bf16-native reference that
  reproduces Z-Image's own norm, with a tolerance for Triton's exp-based tanh.
- the CuTe-DSL fused norm+scale/shift -> an fp32 reference chain.

The FlyDSL norms live in ``test_norm_flydsl.py``: they are ROCm gfx950-only,
so they run on a CI lane this file does not, and keeping them here dragged the
CUDA-only CuTe-DSL cases onto the AMD runner.

The *bit-exact* norms (``fused_rmsnorm_scale_shift_bitexact``,
``fused_layernorm_modulate``, ``zimage_qk_rmsnorm_native``) are exercised
through their model wrappers in ``test_model_fast_paths.py``, where the live
eager chain they must reproduce is available.
"""

import sys
from contextlib import nullcontext

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from sglang.kernels.ops.diffusion import (
    apply_group_norm_silu,
    bias_residual_add,
    can_use_bias_residual_add,
    can_use_channel_rmsnorm_finish_silu,
    can_use_channel_rmsnorm_silu_nhwc,
    can_use_group_norm_silu_4d,
    can_use_wan_rmsnorm_silu,
    channel_rmsnorm_finish_silu,
    channel_rmsnorm_silu_nhwc,
    group_norm_silu_4d,
    rmsnorm_scale,
    rmsnorm_tanh_residual,
    triton_group_norm_silu,
    wan_rmsnorm_silu,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DEVICE = "cuda"
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
EPS = 1e-5


def _tol(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-5, 1e-5
    if dtype == torch.bfloat16:
        return 7e-2, 2e-2
    return 3e-3, 3e-3


@pytest.fixture(autouse=True)
def cuda_setup():
    torch.cuda.manual_seed(0)


def _cl3d(shape, dtype):
    return torch.randn(shape, device=DEVICE, dtype=dtype).contiguous(
        memory_format=torch.channels_last_3d
    )


@pytest.mark.parametrize("batch,heads", [(1, 32), (1, 8), (2, 8)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_one_pass_rmsnorm_packed_heads(batch, heads, dtype):
    from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm

    packed = torch.randn(batch, 33, 48, 128, device=DEVICE, dtype=dtype)
    start = 0 if heads == 32 else 32
    x = packed[:, :, start : start + heads]
    norm = RMSNorm(128, eps=1e-6).to(device=DEVICE, dtype=dtype)
    with torch.no_grad():
        norm.weight.normal_()
        expected = norm(x.contiguous().reshape(-1, 128)).view_as(x)
        actual = norm(x)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_one_pass_rmsnorm_with_batch_padding():
    from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm

    packed = torch.randn(2, 35, 48, 128, device=DEVICE, dtype=torch.bfloat16)
    x = packed[:, 1:34, 32:40]
    norm = RMSNorm(128, eps=1e-6).to(device=DEVICE, dtype=x.dtype)
    with torch.no_grad():
        expected = norm(x.contiguous()).view_as(x)
        actual = norm(x)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_one_pass_rmsnorm_packed_fake_layout():
    from torch._subclasses.fake_tensor import FakeTensorMode

    from sglang.kernels.ops.diffusion import triton_one_pass_rms_norm

    with FakeTensorMode():
        packed = torch.empty(2, 17, 48, 128, device=DEVICE, dtype=torch.bfloat16)
        x = packed[:, :, 32:40]
        weight = torch.ones(128, device=DEVICE, dtype=x.dtype)
        result = triton_one_pass_rms_norm(x, weight)
        assert result.shape == x.shape
        assert result.is_contiguous()


# ---------------------------------------------------------------------------
# GroupNorm + SiLU
# ---------------------------------------------------------------------------

GN_CASES = [
    pytest.param((2, 64, 32, 32), 32, id="image_2d"),
    pytest.param((1, 64, 4, 16, 16), 32, id="video_3d"),
    pytest.param((4, 128), 32, id="token_2d"),
]


def _gn_silu_reference(x, weight, bias, num_groups, eps=EPS):
    return F.silu(F.group_norm(x, num_groups, weight=weight, bias=bias, eps=eps))


def _stable_gn_silu_reference(x, weight, bias, num_groups, eps=EPS):
    """Centered fp64 GroupNorm + SiLU.

    ``F.group_norm`` with fp32 affine params is itself off by ~1e-2 on constant
    and large-offset inputs, so it cannot gate those cases.
    """
    xf = x.double()
    n, channels = xf.shape[:2]
    grouped = xf.reshape(n, num_groups, -1)
    mean = grouped.mean(dim=-1, keepdim=True)
    var = (grouped - mean).square().mean(dim=-1, keepdim=True).clamp_min(0)
    y = ((grouped - mean) * torch.rsqrt(var + eps)).reshape_as(xf)
    view = (1, channels) + (1,) * (xf.ndim - 2)
    y = y * weight.double().view(view) + bias.double().view(view)
    return F.silu(y).to(x.dtype)


@torch.no_grad()
@pytest.mark.parametrize("shape,num_groups", GN_CASES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_triton_group_norm_silu(shape, num_groups, dtype):
    channels = shape[1]
    x = torch.randn(shape, device=DEVICE, dtype=dtype)
    weight = torch.randn(channels, device=DEVICE, dtype=dtype)
    bias = torch.randn(channels, device=DEVICE, dtype=dtype)

    atol, rtol = _tol(dtype)
    torch.testing.assert_close(
        triton_group_norm_silu(x, weight, bias, num_groups=num_groups),
        _gn_silu_reference(x, weight, bias, num_groups),
        atol=atol,
        rtol=rtol,
    )


@torch.no_grad()
def test_triton_group_norm_silu_large_tile_bf16():
    # A tile large enough to force the chunked launch path (128 channels over
    # 20x256x256), which the small cases above never reach.
    shape, num_groups = (1, 128, 20, 256, 256), 32
    x = torch.randn(shape, device=DEVICE, dtype=torch.bfloat16)
    weight = torch.randn(shape[1], device=DEVICE, dtype=torch.bfloat16)
    bias = torch.randn(shape[1], device=DEVICE, dtype=torch.bfloat16)

    atol, rtol = _tol(torch.bfloat16)
    torch.testing.assert_close(
        triton_group_norm_silu(x, weight, bias, num_groups=num_groups),
        _gn_silu_reference(x, weight, bias, num_groups),
        atol=atol,
        rtol=rtol,
    )


@torch.no_grad()
@pytest.mark.parametrize(
    "shape,num_groups,kind",
    [
        ((1, 1, 17), 1, "constant"),
        ((1, 1, 65), 1, "constant"),
        ((1, 1, 127), 1, "constant"),
        ((1, 1, 256), 1, "shifted"),
        ((2, 8, 17), 4, "shifted"),
        ((1, 1, 1 << 18), 1, "constant"),
        ((1, 1, 1 << 18), 1, "shifted"),
    ],
)
def test_triton_group_norm_silu_constant_and_large_offset(shape, num_groups, kind):
    # group_size >= 2**18 takes the chunked stats path; smaller shapes take
    # the single kernel. Both used to NaN or drift by O(1) here.
    channels = shape[1]
    if kind == "constant":
        x = torch.full(shape, 12345.6, device=DEVICE, dtype=torch.float32)
    else:
        numel = 1
        for dim in shape:
            numel *= dim
        x = (10000.0 + 0.01 * torch.sin(torch.arange(numel, device=DEVICE))).reshape(
            shape
        )
    weight = torch.randn(channels, device=DEVICE, dtype=torch.float32)
    bias = torch.randn(channels, device=DEVICE, dtype=torch.float32)

    actual = triton_group_norm_silu(x, weight, bias, num_groups=num_groups)
    assert torch.isfinite(actual).all()
    atol, rtol = _tol(torch.float32)
    torch.testing.assert_close(
        actual,
        _stable_gn_silu_reference(x, weight, bias, num_groups),
        atol=atol,
        rtol=rtol,
    )


@torch.no_grad()
@pytest.mark.parametrize("shape,num_groups", GN_CASES[:2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_apply_group_norm_silu_module_wrapper(shape, num_groups, dtype):
    # The nn.Module-taking wrapper must match the eager module pair it stands
    # in for, including its own guard set (affine=True, non-inplace SiLU).
    norm = nn.GroupNorm(num_groups, shape[1], eps=EPS, affine=True).to(
        device=DEVICE, dtype=dtype
    )
    activation = nn.SiLU()
    x = torch.randn(shape, device=DEVICE, dtype=dtype)

    atol, rtol = _tol(dtype)
    torch.testing.assert_close(
        apply_group_norm_silu(x, norm, activation),
        activation(norm(x)),
        atol=atol,
        rtol=rtol,
    )


@torch.no_grad()
def test_group_norm_silu_4d_channels_last_and_guards():
    gn = nn.GroupNorm(32, 128, eps=1e-6).to(DEVICE, torch.bfloat16)
    x = torch.randn(1, 128, 64, 64, device=DEVICE, dtype=torch.bfloat16).to(
        memory_format=torch.channels_last
    )
    assert can_use_group_norm_silu_4d(x, gn.weight, gn.bias, 32)
    out = group_norm_silu_4d(x, gn.weight, gn.bias, 32, 1e-6)
    assert out.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(out.float(), F.silu(gn(x)).float(), atol=0.06, rtol=0)

    # Guards: the kernel exists only for channels_last inputs with device-side
    # affine params and a non-empty spatial extent.
    rejected = [
        (x.contiguous(), gn.weight, gn.bias),  # contiguous (NCHW) layout
        (x, gn.weight.cpu(), gn.bias),  # host-side affine
        (x[..., :0, :], gn.weight, gn.bias),  # empty spatial extent
    ]
    for args in rejected:
        assert not can_use_group_norm_silu_4d(*args, 32)


# ---------------------------------------------------------------------------
# BF16-native RMSNorm fusions (Z-Image / Ideogram)
# ---------------------------------------------------------------------------


def _native_bf16_rmsnorm(x, weight):
    """Z-Image's own norm: every step materialized in bf16, no fp32 carry."""
    square = (x * x).to(torch.bfloat16)
    mean_square = square.mean(dim=-1, keepdim=True).to(torch.bfloat16)
    rstd = torch.rsqrt((mean_square + EPS).to(torch.bfloat16).float()).to(
        torch.bfloat16
    )
    return ((x * rstd).to(torch.bfloat16) * weight).to(torch.bfloat16)


@pytest.mark.parametrize("shape", [(1, 32, 2560), (2, 17, 256)])
def test_rmsnorm_scale_matches_native_bf16(shape):
    batch, _, dim = shape
    x = torch.randn(shape, device=DEVICE, dtype=torch.bfloat16)
    weight = torch.randn(dim, device=DEVICE, dtype=torch.bfloat16)
    scale = torch.randn(batch, 1, dim, device=DEVICE, dtype=torch.bfloat16)

    actual = rmsnorm_scale(x, weight, scale, EPS)
    assert actual is not None
    torch.testing.assert_close(
        actual,
        (_native_bf16_rmsnorm(x, weight) * scale).to(torch.bfloat16),
        atol=2e-2,
        rtol=2e-2,
    )


@pytest.mark.parametrize("shape", [(1, 32, 2560), (2, 17, 256)])
def test_rmsnorm_tanh_residual_matches_native_bf16(shape):
    batch, _, dim = shape
    x = torch.randn(shape, device=DEVICE, dtype=torch.bfloat16)
    gate = torch.randn(batch, 1, dim, device=DEVICE, dtype=torch.bfloat16)
    residual = torch.randn(shape, device=DEVICE, dtype=torch.bfloat16)
    weight = torch.randn(dim, device=DEVICE, dtype=torch.bfloat16)

    actual = rmsnorm_tanh_residual(x, gate, residual, weight, EPS)
    norm = _native_bf16_rmsnorm(x, weight)
    gated = (torch.tanh(gate.float()).to(torch.bfloat16) * norm).to(torch.bfloat16)

    assert actual is not None
    # Triton's exp-based tanh can differ slightly from torch.tanh in bf16.
    torch.testing.assert_close(
        actual, (residual + gated).to(torch.bfloat16), atol=4e-2, rtol=2e-2
    )


@pytest.mark.parametrize("on_host", [True, False])
def test_native_bf16_rmsnorm_rejects_unsupported_inputs(on_host):
    # Host tensors and a hidden size past the kernel limit are both outside
    # the contract; these entry points signal that by returning None (they
    # are internal fast-path probes, not public predicate+kernel pairs).
    device = "cpu" if on_host else DEVICE
    dim = 16 if on_host else 8448
    x = torch.randn(2, 3, dim, dtype=torch.bfloat16, device=device)
    weight = torch.randn(dim, dtype=torch.bfloat16, device=device)
    modulation = torch.randn(2, 1, dim, dtype=torch.bfloat16, device=device)
    residual = torch.randn_like(x)

    assert rmsnorm_scale(x, weight, modulation, EPS) is None
    assert rmsnorm_tanh_residual(x, modulation, residual, weight, EPS) is None
    if on_host:
        # Mismatched trailing dims are rejected too.
        assert rmsnorm_scale(x, weight[:-1], modulation, EPS) is None
        assert (
            rmsnorm_tanh_residual(x, modulation, residual[..., :-1], weight, EPS)
            is None
        )


def _fp64_rmsnorm(x, weight):
    x = x.double()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * weight.double()


def _rms_error(actual, reference):
    return (actual.double() - reference).pow(2).mean().sqrt().item()


def test_rmsnorm_fp32_math_is_closer_to_fp64_than_the_eager_chain():
    # lossless admission: no less accurate than F.rms_norm + BF16 modulation
    shape = batch, _, dim = (2, 257, 4608)
    x = (torch.randn(shape, device=DEVICE) * 3).bfloat16()
    weight = (1 + 0.2 * torch.randn(dim, device=DEVICE)).bfloat16()
    weight2 = (1 + 0.2 * torch.randn(dim, device=DEVICE)).bfloat16()
    scale = (0.3 * torch.randn(batch, 1, dim, device=DEVICE)).bfloat16()
    gate = torch.randn(batch, 1, dim, device=DEVICE).bfloat16()
    residual = (torch.randn(shape, device=DEVICE) * 5).bfloat16()

    reference = _fp64_rmsnorm(x, weight) * (1 + scale.double())
    eager = F.rms_norm(x, (dim,), weight, EPS) * (1 + scale)
    fused = rmsnorm_scale(x, weight, scale, EPS, fp32_math=True)
    assert _rms_error(fused, reference) <= _rms_error(eager, reference)

    reference = residual.double() + torch.tanh(gate.double()) * _fp64_rmsnorm(x, weight)
    eager = residual + torch.tanh(gate) * F.rms_norm(x, (dim,), weight, EPS)
    y, z = rmsnorm_tanh_residual(
        x, gate, residual, weight, EPS, weight2, scale, fp32_math=True
    )
    assert _rms_error(y, reference) <= _rms_error(eager, reference)
    assert torch.equal(
        y, rmsnorm_tanh_residual(x, gate, residual, weight, EPS, fp32_math=True)
    )
    # the next norm reads the stored BF16 residual stream, as the reference does
    reference = _fp64_rmsnorm(y, weight2) * (1 + scale.double())
    eager = F.rms_norm(y, (dim,), weight2, EPS) * (1 + scale)
    assert _rms_error(z, reference) <= _rms_error(eager, reference)


# ---------------------------------------------------------------------------
# Wan VAE channels_last_3d RMSNorm + SiLU
# ---------------------------------------------------------------------------


@torch.no_grad()
@pytest.mark.parametrize(
    "x_dtype,affine_dtype,atol,rtol",
    [
        (torch.float32, torch.float32, 1e-5, 1e-5),  # FastWan2.2 fp32 decode
        (torch.bfloat16, torch.float32, 1.5e-1, 3e-2),  # Wan2.1 bf16 autocast
    ],
)
def test_wan_rmsnorm_silu_numerics(x_dtype, affine_dtype, atol, rtol):
    x = _cl3d((1, 96, 3, 10, 14), x_dtype)
    gamma = torch.randn((96, 1, 1, 1), device=DEVICE, dtype=affine_dtype)
    for bias in (None, torch.randn_like(gamma)):
        expected = F.silu(
            F.normalize(x, dim=1) * 96**0.5 * gamma + (0 if bias is None else bias)
        )
        actual = wan_rmsnorm_silu(x, gamma, bias)
        assert actual.dtype == expected.dtype
        # The kernel must preserve the channels_last_3d layout; a relayout
        # here would undo the reason the decoder runs in that format.
        assert actual.stride() == x.stride()
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


@torch.no_grad()
@pytest.mark.parametrize(
    "shape", [(1, 96, 2, 37, 53), (2, 384, 1, 9, 13), (1, 1024, 1, 5, 7)]
)
def test_wan_rmsnorm_silu_multirow_tiles_cover_ragged_rows(shape):
    # Row counts that are not multiples of the per-program tile, at the three
    # tile configurations the channel count selects (32 / 8 / 4 rows).
    x = _cl3d(shape, torch.bfloat16)
    c = shape[1]
    gamma = torch.randn((c, 1, 1, 1), device=DEVICE, dtype=torch.float32)
    expected = F.silu(F.normalize(x, dim=1) * c**0.5 * gamma)
    actual = wan_rmsnorm_silu(x, gamma)
    assert actual.stride() == x.stride()
    torch.testing.assert_close(actual, expected, atol=1.5e-1, rtol=3e-2)


@torch.no_grad()
@pytest.mark.parametrize(
    "x_dtype,bias_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float32),
    ],
)
def test_wan_rmsnorm_silu_conv_bias_fold_is_exact(x_dtype, bias_dtype):
    # Folding the preceding conv's bias must reproduce aten's add_ (fp32 add,
    # one rounding to x.dtype) so the kernel sees exactly the biased tensor.
    x = _cl3d((1, 96, 2, 10, 14), x_dtype)
    gamma = torch.randn((96, 1, 1, 1), device=DEVICE, dtype=torch.float32)
    conv_bias = torch.randn(96, device=DEVICE, dtype=bias_dtype)
    biased = x.clone().add_(conv_bias.to(x_dtype).view(1, 96, 1, 1, 1))
    assert can_use_wan_rmsnorm_silu(x, gamma, None, conv_bias)
    folded = wan_rmsnorm_silu(x, gamma, conv_bias=conv_bias)
    assert torch.equal(folded, wan_rmsnorm_silu(biased, gamma))


@torch.no_grad()
def test_wan_rmsnorm_silu_rejects_empty_input():
    x = torch.empty(1, 96, 0, 2, 2, device=DEVICE, dtype=torch.bfloat16).to(
        memory_format=torch.channels_last_3d
    )
    gamma = torch.ones(96, 1, 1, 1, device=DEVICE, dtype=torch.bfloat16)
    assert not can_use_wan_rmsnorm_silu(x, gamma, None)


@torch.no_grad()
def test_wan_rmsnorm_silu_rejects_non_dense_channel_rows():
    # C=1 can report channels_last_3d compatibility while retaining NCTHW
    # strides. The flat-row kernel requires stride(C)=1 and must fall back.
    x = torch.randn(1, 1, 2, 3, 4, device=DEVICE, dtype=torch.bfloat16)
    assert x.is_contiguous(memory_format=torch.channels_last_3d)
    assert x.stride(1) != 1
    gamma = torch.ones(1, 1, 1, 1, device=DEVICE, dtype=torch.float32)
    assert not can_use_wan_rmsnorm_silu(x, gamma, None)


# ---------------------------------------------------------------------------
# CuTe-DSL fused (residual +) norm + scale/shift
# ---------------------------------------------------------------------------

SHAPE_MAP = {
    "1": lambda B, S, F_, D: (1,),
    "D": lambda B, S, F_, D: (D,),
    "1D": lambda B, S, F_, D: (1, D),
    "BD": lambda B, S, F_, D: (B, D),
    "11D": lambda B, S, F_, D: (1, 1, D),
    "B1D": lambda B, S, F_, D: (B, 1, D),
    "1SD": lambda B, S, F_, D: (1, S, D),
    "BSD": lambda B, S, F_, D: (B, S, D),
    "BF1D": lambda B, S, F_, D: (B, F_, 1, D),
}
# (B, S, F, D)
CUTE_SHAPES = [
    (1, 115200, 1, 3072),  # HunyuanVideo
    (1, 32760, 1, 1536),  # Wan
    (1, 6, 1, 3072),  # Qwen-Image
    (1, 1024, 8, 3072),
    (4, 512, 16, 3072),
]
NORM_TYPES = ["layer", "rms"]
AFFINE_MODES = ["D", "NAT"]
INDEX_MODES = ["BSD", "1", "1SD", "BD", "B1D", "D", "1D", "11D", "BF1D"]


def _import_cutedsl():
    """Import the CuTe-DSL entry points, skipping when the backend is absent.

    This file is registered on the AMD lane for its FlyDSL section, but the
    CuTe-DSL norms need cuda-python and CUTLASS, which the ROCm image does not
    ship.  Guarded per test rather than by dropping this file from the AMD
    lane, so the Triton and FlyDSL sections keep running there.
    """
    try:
        from sglang.kernels.ops.diffusion import (
            fused_norm_scale_shift,
            fused_scale_residual_norm_scale_shift,
        )
    except ImportError as exc:  # pragma: no cover - platform-dependent
        pytest.skip(f"CuTe-DSL backend unavailable: {exc}")
    return fused_norm_scale_shift, fused_scale_residual_norm_scale_shift


def _make_tensor(index_mode, shape, dtype):
    if index_mode == "NAT":
        return None
    return torch.randn(*SHAPE_MAP[index_mode](*shape), device=DEVICE, dtype=dtype)


def _apply_scale_shift(y, scale, shift):
    if scale.ndim == 4:
        num_frame = scale.shape[1]
        return rearrange(
            rearrange(y, "b (f l) d -> b f l d", f=num_frame) * (1 + scale) + shift,
            "b f l d -> b (f l) d",
        )
    scale = rearrange(scale, "b d -> b 1 d") if scale.ndim == 2 else scale
    shift = rearrange(shift, "b d -> b 1 d") if shift.ndim == 2 else shift
    return y * (1 + scale) + shift


def _cute_reference(residual, x, gate, weight, bias, scale, shift, norm_type, eps):
    """fp32 oracle for both variants; ``residual is None`` = no-residual form."""
    original_dtype = x.dtype
    residual, x, gate, weight, bias, scale, shift = (
        v.float() if isinstance(v, torch.Tensor) else v
        for v in (residual, x, gate, weight, bias, scale, shift)
    )
    residual_out = None
    if residual is not None:
        if isinstance(gate, int):
            x = residual + gate * x
        elif gate.ndim == 4:
            folded = rearrange(x, "b (f l) d -> b f l d", f=gate.shape[1])
            x = residual + rearrange(folded * gate, "b f l d -> b (f l) d")
        else:
            g = rearrange(gate, "b d -> b 1 d") if gate.ndim == 2 else gate
            x = residual + g * x
        residual_out = x.to(original_dtype)
    if norm_type == "layer":
        norm = torch.layer_norm(x, x.shape[-1:], eps=eps, weight=weight, bias=bias)
    else:
        norm = torch.rms_norm(x, x.shape[-1:], eps=eps, weight=weight)
    return _apply_scale_shift(norm, scale, shift).to(original_dtype), residual_out


@torch.no_grad()
def _run_cute(
    with_residual,
    shape=CUTE_SHAPES[0],
    dtype=DTYPES[0],
    affine_dtype=DTYPES[0],
    mod_dtype=DTYPES[0],
    norm_type=NORM_TYPES[0],
    affine_mode=AFFINE_MODES[0],
    gate_mode="B1D",
    index_mode="BSD",
    eps=EPS,
):
    fused_norm_scale_shift, fused_scale_residual_norm_scale_shift = _import_cutedsl()

    x = _make_tensor("BSD", shape, dtype)
    weight = _make_tensor(affine_mode, shape, affine_dtype)
    bias = _make_tensor(affine_mode, shape, affine_dtype)
    scale = _make_tensor(index_mode, shape, mod_dtype)
    shift = _make_tensor(index_mode, shape, mod_dtype)
    tol = 1e-5 if dtype == torch.float32 else 5e-2

    if with_residual:
        residual = _make_tensor("BSD", shape, dtype)
        gate = _make_tensor(gate_mode, shape, dtype)
        y, res = fused_scale_residual_norm_scale_shift(
            residual, x, gate, weight, bias, scale, shift, norm_type, eps
        )
        y_ref, res_ref = _cute_reference(
            residual, x, gate, weight, bias, scale, shift, norm_type, eps
        )
        torch.testing.assert_close(res, res_ref, atol=tol, rtol=tol)
    else:
        y = fused_norm_scale_shift(x, weight, bias, scale, shift, norm_type, eps)
        y_ref, _ = _cute_reference(
            None, x, None, weight, bias, scale, shift, norm_type, eps
        )
    torch.testing.assert_close(y, y_ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("norm_type", NORM_TYPES)
@pytest.mark.parametrize("shape", CUTE_SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_cutedsl_norm_scale_shift_shapes(with_residual, norm_type, shape, dtype):
    _run_cute(with_residual, shape=shape, dtype=dtype, norm_type=norm_type)


@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("norm_type", NORM_TYPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("operand", ["affine", "modulation"])
def test_cutedsl_norm_scale_shift_mixed_operand_dtypes(
    with_residual, norm_type, dtype, operand
):
    # The affine params and the modulation rows may each arrive in a dtype
    # other than the activation's; both combinations must dispatch.
    kwargs = {"affine_dtype" if operand == "affine" else "mod_dtype": dtype}
    _run_cute(with_residual, norm_type=norm_type, **kwargs)


@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("norm_type", NORM_TYPES)
@pytest.mark.parametrize("affine_mode", AFFINE_MODES)
def test_cutedsl_norm_scale_shift_affine_modes(with_residual, norm_type, affine_mode):
    _run_cute(with_residual, norm_type=norm_type, affine_mode=affine_mode)


@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("norm_type", NORM_TYPES)
@pytest.mark.parametrize("index_mode", INDEX_MODES)
def test_cutedsl_norm_scale_shift_index_modes(with_residual, norm_type, index_mode):
    _run_cute(with_residual, norm_type=norm_type, index_mode=index_mode)


@pytest.mark.parametrize("norm_type", NORM_TYPES)
@pytest.mark.parametrize("index_mode", INDEX_MODES)
def test_cutedsl_scale_residual_gate_index_modes(norm_type, index_mode):
    _run_cute(True, norm_type=norm_type, gate_mode=index_mode)


@pytest.mark.parametrize("norm_type", NORM_TYPES)
@pytest.mark.parametrize("with_residual", [False, True])
def test_cutedsl_norm_chunks_per_warp_keep_bits(monkeypatch, norm_type, with_residual):
    """A warp walking several 256-column chunks keeps the bits of one chunk per warp."""
    fused_norm_scale_shift, fused_scale_residual_norm_scale_shift = _import_cutedsl()
    from sglang.kernels.ops.diffusion.norm import scale_residual_norm_cutedsl

    B, S, D = 2, 300, 5120  # 20 chunks per row
    g = torch.Generator(device=DEVICE).manual_seed(0)
    x, residual = (
        torch.randn(B, S, D, generator=g, device=DEVICE).mul(4).bfloat16()
        for _ in range(2)
    )
    gate = torch.randn(B, 1, D, generator=g, device=DEVICE)
    weight, bias = (torch.randn(D, generator=g, device=DEVICE) for _ in range(2))
    scale, shift = (torch.randn(B, 1, D, generator=g, device=DEVICE) for _ in range(2))

    def run():
        if with_residual:
            return fused_scale_residual_norm_scale_shift(
                residual, x, gate, weight, bias, scale, shift, norm_type, EPS
            )
        return (fused_norm_scale_shift(x, weight, bias, scale, shift, norm_type, EPS),)

    outs = {}
    for chunks_per_warp in (1, 2, 4, 5):
        monkeypatch.setattr(
            scale_residual_norm_cutedsl,
            "_chunks_per_warp",
            lambda D, gated_affine, c=chunks_per_warp: c,
        )
        outs[chunks_per_warp] = run()
    for chunks_per_warp in (2, 4, 5):
        for out, ref in zip(outs[chunks_per_warp], outs[1]):
            assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


# -------------------------------------------------------------------------
# Qwen-Image 2.1 VAE -- bit-exact channel RMSNorm finish + SiLU (aten fp32 norm kept)
# -------------------------------------------------------------------------


def finish_silu_reference(x, gamma, scale):
    normalized = F.normalize(x.float(), dim=1).to(x.dtype)
    return F.silu(normalized * scale * gamma + 0.0)


def finish_silu_fused(x, gamma, scale):
    norm = x.float().norm(p=2, dim=1, keepdim=True)
    return channel_rmsnorm_finish_silu(x, norm, gamma, scale)


def assert_bits_equal(actual, expected):
    assert actual.dtype is expected.dtype and actual.shape == expected.shape
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize(
    "shape",
    [(1, 1152, 1, 64, 64), (1, 144, 1, 256, 256), (2, 288, 32, 32), (1, 4, 1, 8, 8)],
)
@pytest.mark.parametrize("amplitude", [1e-3, 1.0, 100.0])
@torch.no_grad()
def test_channel_rmsnorm_finish_silu_matches_eager(shape, amplitude):
    torch.manual_seed(0)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * amplitude
    gamma_shape = (shape[1],) + (1,) * (len(shape) - 2)
    gamma = (1 + 0.1 * torch.randn(gamma_shape, device="cuda")).to(torch.bfloat16)
    scale = shape[1] ** 0.5
    assert can_use_channel_rmsnorm_finish_silu(x, gamma)
    assert_bits_equal(
        finish_silu_fused(x, gamma, scale), finish_silu_reference(x, gamma, scale)
    )


@torch.no_grad()
def test_channel_rmsnorm_finish_silu_keeps_eager_signs():
    x = torch.zeros(1, 16, 1, 8, 8, device="cuda", dtype=torch.bfloat16)
    x[0, :8] = -torch.rand(8, 1, 8, 8, device="cuda").to(torch.bfloat16)
    gamma = -torch.ones(16, 1, 1, 1, device="cuda", dtype=torch.bfloat16)
    assert_bits_equal(
        finish_silu_fused(x, gamma, 4.0), finish_silu_reference(x, gamma, 4.0)
    )


@torch.no_grad()
def test_channel_rmsnorm_finish_silu_predicates():
    x = torch.randn(1, 16, 1, 8, 8, device="cuda", dtype=torch.bfloat16)
    gamma = torch.ones(16, 1, 1, 1, device="cuda", dtype=torch.bfloat16)
    assert can_use_channel_rmsnorm_finish_silu(x, gamma)
    assert not can_use_channel_rmsnorm_finish_silu(x.float(), gamma.float())
    assert not can_use_channel_rmsnorm_finish_silu(x.transpose(1, 2), gamma)
    assert not can_use_channel_rmsnorm_finish_silu(x[..., :3], gamma)
    assert not can_use_channel_rmsnorm_finish_silu(x, gamma.view(16))
    assert not can_use_channel_rmsnorm_finish_silu(x, gamma.float())
    assert not can_use_channel_rmsnorm_finish_silu(x.cpu(), gamma.cpu())


# -------------------------------------------------------------------------
# Qwen-Image 2.1 VAE -- channels_last lane-group channel RMSNorm + SiLU (quality-gated)
# -------------------------------------------------------------------------


def nhwc_reference(x, gamma, scale):
    normalized = F.normalize(x.float(), dim=1).to(x.dtype)
    return F.silu(normalized * scale * gamma + 0.0)


def channels_last(x):
    fmt = torch.channels_last if x.ndim == 4 else torch.channels_last_3d
    return x.contiguous(memory_format=fmt)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1152, 1, 64, 64),  # 8-wide loads, 32 lanes per pixel
        (1, 144, 1, 128, 128),  # 8-wide loads, 4 lanes per pixel, ragged last load
        (2, 288, 32, 32),  # 8 lanes per pixel
        (1, 6, 8, 8),  # 2-wide loads, one lane per pixel
        (1, 20, 1, 8, 8),  # 4-wide loads
        (1, 16, 1, 5, 5),  # pixel count not a multiple of the rows per warp
    ],
)
@pytest.mark.parametrize("amplitude", [1e-3, 1.0, 100.0])
@pytest.mark.parametrize("with_bias", [False, True])
@torch.no_grad()
def test_channel_rmsnorm_silu_nhwc_close_and_layout_preserved(
    shape, amplitude, with_bias
):
    torch.manual_seed(0)
    x = channels_last(
        torch.randn(shape, device="cuda", dtype=torch.bfloat16) * amplitude
    )
    gamma_shape = (shape[1],) + (1,) * (len(shape) - 2)
    gamma = (1 + 0.1 * torch.randn(gamma_shape, device="cuda")).to(torch.bfloat16)
    bias = None
    x_ref = x
    if with_bias:
        bias = (0.1 * amplitude * torch.randn(gamma_shape, device="cuda")).to(x.dtype)
        # the eager chain adds the conv bias in bf16 before the norm
        x_ref = x + bias
    scale = shape[1] ** 0.5
    assert can_use_channel_rmsnorm_silu_nhwc(x, gamma, bias)
    out = channel_rmsnorm_silu_nhwc(x, gamma, scale, bias)
    assert out.stride() == x.stride()
    expected = nhwc_reference(x_ref, gamma, scale)
    # Only the reduction order differs from aten's: the norm may move by one
    # ulp, which the four bf16 rounding steps of the tail can turn into two
    # ulps of the output (2^-5 relative), and the vast majority of elements
    # stay bit-identical.
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=2.0**-5)
    assert (out.view(torch.int16) == expected.view(torch.int16)).float().mean() > 0.95


@torch.no_grad()
def test_channel_rmsnorm_silu_nhwc_predicates():
    x = torch.randn(1, 16, 1, 8, 8, device="cuda", dtype=torch.bfloat16)
    gamma = torch.ones(16, 1, 1, 1, device="cuda", dtype=torch.bfloat16)
    assert not can_use_channel_rmsnorm_silu_nhwc(x, gamma)  # NCDHW contiguous
    xl = channels_last(x)
    assert can_use_channel_rmsnorm_silu_nhwc(xl, gamma)
    odd = channels_last(torch.randn(1, 15, 8, 8, device="cuda", dtype=torch.bfloat16))
    assert not can_use_channel_rmsnorm_silu_nhwc(
        odd, torch.ones(15, 1, 1, device="cuda", dtype=torch.bfloat16)
    )
    assert not can_use_channel_rmsnorm_silu_nhwc(xl.float(), gamma.float())
    assert not can_use_channel_rmsnorm_silu_nhwc(xl, gamma.view(16))
    assert not can_use_channel_rmsnorm_silu_nhwc(xl, gamma, gamma.view(16))
    assert not can_use_channel_rmsnorm_silu_nhwc(xl, gamma, gamma.float())


# -------------------------------------------------------------------------
# Qwen-Image 2.1 VAE -- bit-exact conv bias + residual add (the residual block tail)
# -------------------------------------------------------------------------


def bias_residual_reference(y, bias, h):
    return (y + bias.view(1, -1, *([1] * (y.ndim - 2)))) + h


def to_layout(x, layout):
    if layout == "nchw":
        return x.contiguous()
    fmt = torch.channels_last if x.ndim == 4 else torch.channels_last_3d
    return x.contiguous(memory_format=fmt)


@pytest.mark.parametrize(
    "shape", [(1, 144, 1, 32, 32), (2, 288, 16, 16), (1, 8, 1, 8, 8), (1, 1152, 4, 4)]
)
@pytest.mark.parametrize("layout", ["nchw", "nhwc"])
@pytest.mark.parametrize("amplitude", [1e-3, 1.0, 100.0])
@torch.no_grad()
def test_bias_residual_add_bit_exact_and_layout_preserved(shape, layout, amplitude):
    torch.manual_seed(0)
    y = to_layout(
        torch.randn(shape, device="cuda", dtype=torch.bfloat16) * amplitude, layout
    )
    h = to_layout(
        torch.randn(shape, device="cuda", dtype=torch.bfloat16) * amplitude, layout
    )
    bias = (torch.randn(shape[1], device="cuda") * amplitude).to(torch.bfloat16)
    assert can_use_bias_residual_add(y, bias, h)
    out = bias_residual_add(y, bias, h)
    assert out.stride() == y.stride()
    assert torch.equal(out, bias_residual_reference(y, bias, h))


@torch.no_grad()
def test_bias_residual_add_predicates():
    y = torch.randn(1, 16, 1, 8, 8, device="cuda", dtype=torch.bfloat16)
    h = torch.randn_like(y)
    bias = torch.randn(16, device="cuda", dtype=torch.bfloat16)
    assert can_use_bias_residual_add(y, bias, h)
    yl = y.contiguous(memory_format=torch.channels_last_3d)
    assert not can_use_bias_residual_add(yl, bias, h)  # strides differ
    assert can_use_bias_residual_add(
        yl, bias, h.contiguous(memory_format=torch.channels_last_3d)
    )
    assert not can_use_bias_residual_add(y.float(), bias.float(), h.float())
    assert not can_use_bias_residual_add(y, bias[:8], h)
    odd = torch.randn(1, 6, 1, 8, 8, device="cuda", dtype=torch.bfloat16)
    assert can_use_bias_residual_add(
        odd, bias[:6], torch.randn_like(odd)
    )  # spatial % 8 == 0
    oddl = odd.contiguous(memory_format=torch.channels_last_3d)
    assert not can_use_bias_residual_add(oddl, bias[:6], oddl.clone())  # C % 8 != 0
    narrow = torch.randn(1, 16, 1, 3, 3, device="cuda", dtype=torch.bfloat16)
    assert not can_use_bias_residual_add(narrow, bias, torch.randn_like(narrow))


# MOSSImage and Ming-Image keep the ATen FP32 mean and round before gamma.
@torch.no_grad()
@pytest.mark.parametrize(
    "shape,eps",
    [
        ((1, 6620, 3072), 1e-6),
        ((1, 4109, 24, 128), 1e-6),
        ((2, 65, 3072), 1e-6),
        ((1, 13, 128), 1e-6),
        ((1, 4416, 3840), 1e-5),
        ((1, 7040, 4096), 1e-6),
        ((1, 4416, 30, 128), 1e-5),
    ],
)
@pytest.mark.parametrize("varying_exponent", [False, True])
def test_rmsnorm_cast_before_weight_bitexact(shape, eps, varying_exponent):
    from sglang.kernels.ops.diffusion import (
        can_use_rmsnorm_cast_before_weight,
        rmsnorm_cast_before_weight_bitexact,
    )

    x = torch.randn(shape, device=DEVICE, dtype=torch.bfloat16)
    if varying_exponent:
        # Mixed magnitudes expose reduction-order differences hidden by
        # ordinary BF16 normal samples.
        exponents = torch.randint(-12, 12, shape, device=DEVICE).float()
        x = (x.float() * torch.exp2(exponents)).to(x.dtype)
    weight = torch.randn(shape[-1], device=DEVICE, dtype=x.dtype)
    expected = (
        x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    ).to(x.dtype) * weight
    assert can_use_rmsnorm_cast_before_weight(device=x.device, dtype=x.dtype, eps=eps)
    assert torch.equal(rmsnorm_cast_before_weight_bitexact(x, weight, eps), expected)


@torch.no_grad()
def test_rmsnorm_cast_before_weight_extreme_values():
    from sglang.kernels.ops.diffusion import rmsnorm_cast_before_weight_bitexact

    # Every BF16 encoding, including signed zero, subnormals, infinities and
    # NaNs. Isolate each value in a row so non-finite statistics do not hide
    # the finite/subnormal cases. Also exercise every encoding as gamma.
    values = (
        torch.arange(65536, device=DEVICE, dtype=torch.int32)
        .to(torch.int16)
        .view(torch.bfloat16)
    )
    x = values[:, None].expand(-1, 128).contiguous()
    for inputs, weight in [
        (x, torch.ones(128, device=DEVICE, dtype=x.dtype)),
        (torch.randn(2, 65536, device=DEVICE, dtype=x.dtype), values),
    ]:
        expected = (
            inputs.float()
            * torch.rsqrt(inputs.float().square().mean(-1, keepdim=True) + 1e-6)
        ).to(inputs.dtype) * weight
        actual = rmsnorm_cast_before_weight_bitexact(inputs, weight)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        finite = torch.isfinite(expected)
        assert torch.equal(
            actual.view(torch.int16)[finite], expected.view(torch.int16)[finite]
        )


@torch.no_grad()
@pytest.mark.parametrize(
    "dim,eps",
    [
        (128, 1e-6),
        (256, 1e-6),
        (3072, 1e-6),
        (128, 1e-5),
        (2560, 1e-5),
        (3840, 1e-5),
        (4096, 1e-6),
    ],
)
@pytest.mark.parametrize("rows", [1, 15, 16, 17])
def test_rmsnorm_cast_before_weight_reduction_boundaries(dim, eps, rows):
    from sglang.kernels.ops.diffusion import rmsnorm_cast_before_weight_bitexact

    # Nonzero, unaligned storage offsets remain contiguous; the reference
    # casts to a freshly aligned FP32 buffer before its reduction.
    x = torch.randn(rows * dim + 1, device=DEVICE, dtype=torch.bfloat16)[1:].view(
        rows, dim
    )
    weight = torch.randn(dim + 1, device=DEVICE, dtype=x.dtype)[1:]
    x.mul_(
        torch.exp2(torch.randint(-12, 12, x.shape, device=DEVICE).float()).to(x.dtype)
    )
    expected = (
        x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    ).to(x.dtype) * weight
    assert torch.equal(rmsnorm_cast_before_weight_bitexact(x, weight, eps), expected)


@pytest.mark.skipif(torch.version.hip is not None, reason="Requires CUDA PTX")
@pytest.mark.parametrize(
    "batch,seq,heads,packed",
    [(1, 1, 16, False), (1, 17, 4, True), (2, 2000, 16, False)],
)
@pytest.mark.parametrize("amplitude", [1.0, 1e-38, 1e19])
def test_head128_mean_square_exact(batch, seq, heads, packed, amplitude):
    from sglang.kernels.ops.diffusion.norm.rmsnorm_cast_before_weight_bitexact import (
        rmsnorm_mean_square_bitexact,
    )

    x = (
        torch.randn(batch, seq, 3 if packed else 1, heads, 128, device="cuda")
        * amplitude
    ).bfloat16()
    x = x[:, :, 1 if packed else 0]
    expected = x.float().square().mean(-1, keepdim=True)
    assert torch.equal(rmsnorm_mean_square_bitexact(x), expected)


@pytest.mark.skipif(torch.version.hip is not None, reason="Requires CUDA PTX")
@pytest.mark.parametrize("width", [64, 128, 4096])
def test_mean_square_capture_replay_and_compile(width):
    from sglang.kernels.ops.diffusion import rmsnorm_mean_square_bitexact

    x = torch.randn(1, 31, 4, 128, device="cuda", dtype=torch.bfloat16)
    if width == 64:
        x = x[..., 64:]
    elif width == 4096:
        x = torch.randn(17, width, device=DEVICE, dtype=torch.bfloat16)
    rmsnorm_mean_square_bitexact(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = rmsnorm_mean_square_bitexact(x)
    compiled = torch.compile(rmsnorm_mean_square_bitexact, fullgraph=True)
    for amplitude in (1.0, 1000.0):
        x.normal_().mul_(amplitude)
        graph.replay()
        expected = x.float().square().mean(-1, keepdim=True)
        assert torch.equal(captured, expected)
        assert torch.equal(compiled(x), expected)


@pytest.mark.skipif(torch.version.hip is not None, reason="Requires CUDA PTX")
@pytest.mark.parametrize("layout", ["head64", "first_half", "second_half", "width4096"])
@pytest.mark.parametrize("amplitude", [1.0, 1e-38, 1e19])
def test_vae_mean_square_reduction_and_offsets(layout, amplitude):
    from sglang.kernels.ops.diffusion import rmsnorm_mean_square_bitexact

    if layout == "width4096":
        x = torch.randn(17 * 4096 + 1, device=DEVICE, dtype=torch.bfloat16)[1:].view(
            17, 4096
        )
    else:
        width = 64 if layout == "head64" else 128
        shape = (1, 2, 8, width) if layout == "first_half" else (2, 17, 8, width)
        x = torch.randn(shape, device=DEVICE, dtype=torch.bfloat16)
        if layout != "head64":
            x = x[..., :64] if layout == "first_half" else x[..., 64:]
    x.mul_(amplitude)
    expected = x.float().square().mean(-1, keepdim=True)
    assert torch.equal(rmsnorm_mean_square_bitexact(x), expected)


@pytest.mark.skipif(torch.version.hip is not None, reason="Requires CUDA PTX")
def test_vae_mean_square_rejects_other_reduction_layouts():
    from sglang.kernels.ops.diffusion import (
        can_use_rmsnorm_mean_square,
        rmsnorm_mean_square_bitexact,
    )

    for x in (
        torch.empty(15, 4096, device=DEVICE, dtype=torch.bfloat16),
        torch.empty(17, 8192, device=DEVICE, dtype=torch.bfloat16)[:, ::2],
        torch.empty(2, 19, 8, 128, device=DEVICE, dtype=torch.bfloat16)[
            :, 1:-1, :, 64:
        ],
    ):
        assert not can_use_rmsnorm_mean_square(x)
        with pytest.raises(ValueError, match="Unsupported ordered mean-square"):
            rmsnorm_mean_square_bitexact(x)


@pytest.mark.skipif(torch.version.hip is not None, reason="Requires CUDA PTX")
@pytest.mark.parametrize("tokens,heads", [(2, 8), (27, 32), (1014, 8)])
@pytest.mark.parametrize("packed", [1, 3])
def test_head_rmsnorm_fp32_bitexact(tokens, heads, packed):
    from sglang.kernels.ops.diffusion.norm.head_rmsnorm_fp32_bitexact import (
        head_rmsnorm_fp32_bitexact,
    )

    qkv = torch.randn(tokens, heads, packed, 128, device=DEVICE, dtype=torch.bfloat16)
    x = qkv[:, :, -1].transpose(0, 1).unsqueeze(0)
    powers = torch.randint(-36, 37, x.shape, device=DEVICE)
    x.copy_(torch.ldexp(x.float(), powers))
    weight = torch.randn(128, device=DEVICE, dtype=x.dtype)
    expected = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    expected = expected * weight.float()
    actual = head_rmsnorm_fp32_bitexact(x, weight)
    assert actual.dtype == torch.float32 and actual.stride() == expected.stride()
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.skipif(torch.version.hip is not None, reason="Requires CUDA PTX")
def test_head_rmsnorm_fp32_requires_token_major_heads():
    from sglang.kernels.ops.diffusion.norm.head_rmsnorm_fp32_bitexact import (
        can_use_head_rmsnorm_fp32,
        head_rmsnorm_fp32_bitexact,
    )

    x = torch.empty(17, 8, 128, device=DEVICE, dtype=torch.bfloat16).transpose(0, 1)[
        None
    ]
    weight = torch.ones(128, device=DEVICE, dtype=x.dtype)
    for value, scale in (
        (x.contiguous(), weight),
        (x[:, :1, :1], weight),
        (x[..., ::2], weight[::2]),
        (x, weight.float()),
    ):
        assert not can_use_head_rmsnorm_fp32(value, scale)
        with pytest.raises(ValueError, match="Unsupported head RMSNorm"):
            head_rmsnorm_fp32_bitexact(value, scale)


@pytest.mark.skipif(torch.version.hip is not None, reason="Requires CUDA PTX")
@pytest.mark.parametrize("rows", [16, 27, 1014])
def test_rmsnorm_indexed_scale_bitexact(rows):
    from sglang.kernels.ops.diffusion.norm.rmsnorm_indexed_scale_bitexact import (
        rmsnorm_indexed_scale_bitexact,
    )

    # A storage offset and a sliced modulation table exercise both pointer strides.
    x = torch.randn(rows * 4096 + 1, device=DEVICE, dtype=torch.bfloat16)[1:].view(
        1, rows, 4096
    )
    powers = torch.randint(-24, 25, x.shape, device=DEVICE)
    x.copy_(torch.ldexp(x.float(), powers))
    residual = torch.randn_like(x)
    table = torch.randn(2, 4, 4096, device=DEVICE)[:, 2]
    index = torch.arange(rows, device=DEVICE) % 3 == 1
    norm = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    for selector, scale in ((None, table[1]), (index, table)):
        weight = scale if selector is None else scale[selector.long()]
        delta = (norm * weight).bfloat16()
        for skip in (None, residual):
            expected = delta if skip is None else skip + delta
            actual = rmsnorm_indexed_scale_bitexact(x, scale, selector, skip)
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(torch.version.hip is not None, reason="Requires CUDA PTX")
def test_rmsnorm_indexed_scale_rejects_unsupported_layouts():
    from sglang.kernels.ops.diffusion.norm.rmsnorm_indexed_scale_bitexact import (
        can_use_rmsnorm_indexed_scale,
        rmsnorm_indexed_scale_bitexact,
    )

    x = torch.zeros(1, 17, 4096, dtype=torch.bfloat16, device=DEVICE)
    weight = torch.ones(4096, device=DEVICE)
    table = torch.stack((weight, weight))
    mask = torch.ones(17, dtype=torch.bool, device=DEVICE)
    for inputs in (
        (x[:, :15], weight, None, None),
        (x[:, :, ::2], weight[::2], None, None),
        (x, weight.bfloat16(), None, None),
        (x, table, mask.long(), None),
        (x, table, mask[:-1], None),
        (x, table, mask, x[:, :1]),
        (x, table, mask, x.float()),
    ):
        assert not can_use_rmsnorm_indexed_scale(*inputs)
        with pytest.raises(ValueError, match="Unsupported indexed RMSNorm"):
            rmsnorm_indexed_scale_bitexact(*inputs)


def _moss_image_norm_eager(x, weight):
    normalized = x.float() * torch.rsqrt(
        x.float().square().mean(-1, keepdim=True) + 1e-6
    )
    return normalized.to(x.dtype) * weight


@pytest.mark.skipif(torch.version.hip is not None, reason="Requires CUDA PTX")
@pytest.mark.parametrize("epilogue", ["modulate", "rope", "rope_packed"])
@pytest.mark.parametrize("batch,seq", [(1, 16), (2, 17), (1, 3643)])
@pytest.mark.parametrize("amplitude", [1.0, 1e-38, 1e19])
def test_moss_image_norm_epilogues_exact(epilogue, batch, seq, amplitude):
    from sglang.kernels.ops.diffusion import (
        rmsnorm_cast_before_weight_modulate_bitexact,
        rmsnorm_cast_before_weight_rope_bitexact,
    )

    torch.manual_seed(0)
    shape = (batch, seq, 3072) if epilogue == "modulate" else (batch, seq, 24, 128)
    if epilogue == "rope_packed":
        shape = (batch, seq, 3, 24, 128)
    x = (torch.randn(shape, device="cuda") * amplitude).bfloat16()
    if epilogue == "rope_packed":
        x = x[:, :, 1]
    weight = torch.randn(shape[-1], device="cuda", dtype=torch.bfloat16)
    norm = _moss_image_norm_eager(x, weight)
    if epilogue == "modulate":
        scale = torch.randn(batch, 3072, device="cuda", dtype=torch.bfloat16)
        shift = torch.zeros_like(scale)
        expected = norm * (1 + scale[:, None]) + shift[:, None]
        actual = rmsnorm_cast_before_weight_modulate_bitexact(x, weight, scale, shift)
    else:
        cos = torch.randn(batch * seq, 128, device="cuda", dtype=torch.bfloat16)
        sin = torch.randn_like(cos)
        lo, hi = norm.chunk(2, -1)
        expected = norm * cos.view(batch, seq, 1, 128) + torch.cat(
            (-hi, lo), -1
        ) * sin.view(batch, seq, 1, 128)
        actual = rmsnorm_cast_before_weight_rope_bitexact(x, weight, cos, sin)
    assert torch.equal(actual, expected)


@pytest.mark.skipif(torch.version.hip is not None, reason="Requires CUDA PTX")
def test_moss_image_norm_modulate_batched_views():
    from sglang.kernels.ops.diffusion import (
        rmsnorm_cast_before_weight_modulate_bitexact,
    )

    x = torch.randn(4, 17, 3072, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(3072, device="cuda", dtype=torch.bfloat16)
    modulation = torch.randn(4, 6, 3072, device="cuda", dtype=torch.bfloat16)
    shift, scale = modulation[:, 0], modulation[:, 1]
    expected = _moss_image_norm_eager(x, weight) * (1 + scale[:, None]) + shift[:, None]
    assert torch.equal(
        rmsnorm_cast_before_weight_modulate_bitexact(x, weight, scale, shift), expected
    )


@pytest.mark.skipif(torch.version.hip is not None, reason="Requires CUDA PTX")
@pytest.mark.parametrize("epilogue", ["modulate", "rope"])
def test_moss_image_norm_epilogue_guards(epilogue):
    from sglang.kernels.ops.diffusion import (
        can_use_rmsnorm_cast_before_weight_modulate,
        can_use_rmsnorm_cast_before_weight_rope,
    )

    if epilogue == "modulate":
        x = torch.randn(1, 15, 3072, device="cuda", dtype=torch.bfloat16)
        predicate = can_use_rmsnorm_cast_before_weight_modulate
    else:
        x = torch.randn(1, 1, 8, 128, device="cuda", dtype=torch.bfloat16)
        predicate = can_use_rmsnorm_cast_before_weight_rope
    assert not predicate(
        device=x.device, dtype=x.dtype, dim=x.shape[-1], rows=x.numel() // x.shape[-1]
    )


def _aten_rms_norm():
    # The diffusion worker keeps F.rms_norm on ATen, whose sum order the kernels copy;
    # torch 2.15 otherwise routes it to QuACK on SM90/SM100/SM12x.
    try:
        from torch.backends import python_native
    except ImportError:
        return nullcontext()
    return python_native.operations_disabled("_fused_rms_norm")


@pytest.mark.skipif(torch.version.hip is not None, reason="Requires CUDA PTX")
@pytest.mark.parametrize("rows", [1, 27, 4113])
def test_rms_norm_scale_bitexact(rows):
    from sglang.kernels.ops.diffusion.norm.rms_norm_scale_bitexact import (
        rms_norm_scale_bitexact,
    )

    # Wide exponents, a zero row and overflowing squares stress the sum order.
    x = torch.randn(rows, 4096, device=DEVICE, dtype=torch.bfloat16)
    powers = torch.randint(-24, 25, x.shape, device=DEVICE)
    x.copy_(torch.ldexp(x.float(), powers))
    x[0, :3] = torch.tensor([1e30, -1e-30, 0.0])
    if rows > 1:
        x[-1] = 0
    scale = (1 + torch.randn(4096, device=DEVICE)).bfloat16()
    residual = torch.randn_like(x)
    with _aten_rms_norm():
        delta = F.rms_norm(x.float(), (4096,), None, eps=1e-6).to(x.dtype) * scale
    for skip in (None, residual):
        expected = delta if skip is None else skip + delta
        actual = rms_norm_scale_bitexact(x, scale, skip)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(torch.version.hip is not None, reason="Requires CUDA PTX")
def test_rms_norm_scale_rejects_unsupported_layouts():
    from sglang.kernels.ops.diffusion.norm.rms_norm_scale_bitexact import (
        can_use_rms_norm_scale,
    )

    x = torch.zeros(17, 4096, dtype=torch.bfloat16, device=DEVICE)
    scale = torch.ones(4096, dtype=torch.bfloat16, device=DEVICE)
    assert can_use_rms_norm_scale(x, scale, x)
    for inputs in (
        (x[:, ::2], scale[::2]),
        (x, scale.float()),
        (x, scale.expand(2, 4096)),
        (x.t().contiguous().t(), scale),
        (x, scale, x.float()),
    ):
        assert not can_use_rms_norm_scale(*inputs)


@pytest.mark.skipif(torch.version.hip is not None, reason="Requires CUDA PTX")
@pytest.mark.parametrize("tokens", [1, 7, 4113])
def test_qkv_head_rmsnorm_bitexact(tokens):
    from sglang.kernels.ops.diffusion.norm.qkv_head_rmsnorm_bitexact import (
        qkv_head_rmsnorm_bitexact,
    )

    qkv = torch.randn(tokens, 32, 3, 128, device=DEVICE, dtype=torch.bfloat16)
    powers = torch.randint(-20, 21, qkv.shape, device=DEVICE)
    qkv.copy_(torch.ldexp(qkv.float(), powers))
    qkv[0, 0, :2] = 0
    q_weight, k_weight = (1 + 0.3 * torch.randn(2, 128, device=DEVICE)).bfloat16()
    q, k, v = qkv.unbind(-2)
    with _aten_rms_norm():
        expected = (
            F.rms_norm(q.float(), (128,), q_weight.float(), eps=1e-6).bfloat16(),
            F.rms_norm(k.float(), (128,), k_weight.float(), eps=1e-6).bfloat16(),
            v,
        )
    actual = qkv_head_rmsnorm_bitexact(qkv, q_weight, k_weight)
    for a, b in zip(actual, expected):
        assert a.is_contiguous()
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
