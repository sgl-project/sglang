"""The residual add + Gemma RMSNorm that writes MXFP8
(``SGLANG_MINIMAX_M3_DEP_NORM_MXFP8``) against the two launches it replaces.

For every row count the kernel must leave the residual ``gemma_fused_add_rmsnorm``
leaves and return the E4M3 values and UE8M0 scales ``mxfp8_quantize`` gives for
that kernel's BF16 norm, bit for bit, the 128-row scale padding included. The
same holds for every row width (``SGLANG_MINIMAX_M3_DEP_NORM_THREADS_PER_ROW``),
and for the BF16 norm those widths write in place of the stock kernel. One SM100
GPU, no model.
"""

from __future__ import annotations

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

H = 6144
EPS = 1e-6
# One row, both rows of a CTA, an odd tail, each scale row group (32, 64, 96)
# a full 128-row scale tile, and two and three tiles.
ROWS = [1, 2, 3, 8, 31, 32, 33, 64, 65, 97, 127, 128, 129, 192, 300, 384]
# FlashInfer's own geometry, then one row per CTA.
WIDTHS = [0, 128, 256]

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10),
    reason="needs an SM100 GPU",
)


def _inputs(rows: int, seed: int, spread: float):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=g, device="cuda", dtype=torch.float32)

    # Per-column magnitudes over several binades, so scale groups differ.
    mag = torch.exp2(rand(1, H) * spread)
    x = (rand(rows, H) * mag).to(torch.bfloat16)
    residual = (rand(rows, H) * mag * 3.0).to(torch.bfloat16)
    weight = (rand(H) * 0.2).to(torch.bfloat16)
    return x, residual, weight


def _stock(x, residual, weight):
    from sgl_kernel import gemma_fused_add_rmsnorm

    from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

    x, residual = x.clone(), residual.clone()
    gemma_fused_add_rmsnorm(x, residual, weight, EPS)
    q, scales = flashinfer_mxfp8_quantize(x, is_sf_swizzled_layout=True, alignment=32)
    return residual, q, scales


def _fused(x, residual, weight, early_release=False, width=0):
    from sglang.kernels.ops.layernorm.add_rmsnorm_mxfp8_cute import add_rmsnorm_mxfp8

    x_in, residual = x.clone(), residual.clone()
    q, scales = add_rmsnorm_mxfp8(
        x_in,
        residual,
        weight,
        EPS,
        weight_bias=1.0,
        early_release=early_release,
        threads_per_row=width,
    )
    assert torch.equal(x_in.view(torch.int16), x.view(torch.int16)), "x was written"
    return residual, q, scales


def _u8(t):
    return t.contiguous().view(torch.uint8).reshape(-1)


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("spread", [0.0, 3.0])
def test_matches_stock(rows: int, spread: float, width: int):
    for seed in range(3):
        x, residual, weight = _inputs(rows, 1000 * rows + seed, spread)
        want_res, want_q, want_sf = _stock(x, residual, weight)
        got_res, got_q, got_sf = _fused(
            x, residual, weight, early_release=seed == 2, width=width
        )
        assert torch.equal(_u8(got_res), _u8(want_res)), "residual"
        assert torch.equal(_u8(got_q), _u8(want_q)), "E4M3 values"
        assert _u8(got_sf).numel() == _u8(want_sf).numel(), "scale bytes"
        assert torch.equal(_u8(got_sf), _u8(want_sf)), "UE8M0 scales"


@pytest.mark.parametrize("rows", [1, 5, 128])
def test_zero_and_tiny_groups(rows: int):
    """All-zero groups (scale 0) and subnormal-range groups keep the bytes."""
    x, residual, weight = _inputs(rows, 7 + rows, 0.0)
    x[:, :64] = 0
    residual[:, :64] = 0
    x[:, 64:128] = 0
    residual[:, 64:128] *= 1e-30
    want = _stock(x, residual, weight)
    got = _fused(x, residual, weight)
    for name, a, b in zip(("residual", "values", "scales"), got, want):
        assert torch.equal(_u8(a), _u8(b)), name


def test_row_view_and_dirty_scales():
    """A whole-row view of a larger buffer, and a scale buffer that held data."""
    x, residual, weight = _inputs(40, 99, 2.0)
    # Fill the allocator's next blocks so stale bytes would show in the padding.
    junk = [torch.full((192 * 128,), 0xAB, dtype=torch.uint8, device="cuda")]
    del junk
    want = _stock(x[8:19], residual[8:19], weight)
    got = _fused(x[8:19], residual[8:19], weight)
    for name, a, b in zip(("residual", "values", "scales"), got, want):
        assert torch.equal(_u8(a), _u8(b)), name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-x"]))


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("spread", [0.0, 3.0])
def test_bf16_norm_matches_stock(rows: int, spread: float, width: int):
    from sgl_kernel import gemma_fused_add_rmsnorm

    from sglang.kernels.ops.layernorm.add_rmsnorm_mxfp8_cute import add_rmsnorm

    for seed in range(3):
        x, residual, weight = _inputs(rows, 2000 * rows + seed, spread)
        want_x, want_res = x.clone(), residual.clone()
        gemma_fused_add_rmsnorm(want_x, want_res, weight, EPS)
        got_x, got_res = x.clone(), residual.clone()
        add_rmsnorm(got_x, got_res, weight, EPS, weight_bias=1.0, threads_per_row=width)
        assert torch.equal(_u8(got_res), _u8(want_res)), "residual"
        assert torch.equal(_u8(got_x), _u8(want_x)), "norm"


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("rows", [1, 2, 33, 96, 128, 129, 144, 192, 256, 384])
@pytest.mark.parametrize("spread", [0.0, 3.0])
def test_shared_addend_matches_separate_add(rows: int, spread: float, width: int):
    """SGLANG_MINIMAX_M3_DEP_NORM_ADD_SHARED: one launch for
    ``bf16(x + shared) + residual`` gives the bytes of the BF16 add followed
    by the MXFP8-writing norm."""
    from sglang.kernels.ops.layernorm.add_rmsnorm_mxfp8_cute import add_rmsnorm_mxfp8

    for seed in range(3):
        x, residual, weight = _inputs(rows, 3000 * rows + seed, spread)
        shared, _, _ = _inputs(rows, 5000 * rows + seed, spread)
        if seed == 1:
            # Sums that round: addends many binades apart, and near-cancelling.
            shared = shared * 257.0
            shared[:, ::7] = -x[:, ::7] * 1.0078125
        want_res, want_q, want_sf = _stock(x + shared, residual, weight)
        x_in, shared_in, got_res = x.clone(), shared.clone(), residual.clone()
        got_q, got_sf = add_rmsnorm_mxfp8(
            x_in,
            got_res,
            weight,
            EPS,
            weight_bias=1.0,
            threads_per_row=width,
            shared=shared_in,
        )
        assert torch.equal(_u8(x_in), _u8(x)), "x was written"
        assert torch.equal(_u8(shared_in), _u8(shared)), "shared was written"
        assert torch.equal(_u8(got_res), _u8(want_res)), "residual"
        assert torch.equal(_u8(got_q), _u8(want_q)), "E4M3 values"
        assert torch.equal(_u8(got_sf), _u8(want_sf)), "UE8M0 scales"
