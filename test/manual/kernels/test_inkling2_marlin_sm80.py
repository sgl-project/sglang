"""Inkling-2 Marlin expert kernels on SM80 (A100).

Marlin GEMM is checked against a BF16 matmul of the same dequantized weights, for
the checkpoint's two expert formats (NVFP4 layers 0-19, MXFP8 layers 20-23) at
Inkling-2-Mini's expert shapes. route_metadata's CUDA kernel, which drops PDL below
SM90, must match its Triton twin exactly, and the FP32 e4m3 rounding the fake-quant
kernels use must match the FP8 cast. Not registered in CI: CI has no SM80 runner.
"""

import unittest
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.gemm import inkling2_marlin as marlin
from sglang.kernels.ops.moe import inkling2_route
from sglang.kernels.ops.moe.inkling2_dequant import (
    dequantize_mxfp8_experts,
    dequantize_nvfp4_experts,
)
from sglang.kernels.ops.moe.inkling2_moe import _e4m3_round
from sglang.test.test_utils import CustomTestCase

EXPERTS = 128
TOP_K = 8
HIDDEN = 2304
INTERMEDIATE = 1152
# (out_size, width) of w13 and w2.
EXPERT_SHAPES = ((2 * INTERMEDIATE, HIDDEN), (HIDDEN, INTERMEDIATE))
TOKENS = (1, 8, 64, 512)


def _is_sm80_or_newer() -> bool:
    return current_arch().is_sm_at_least(8)


def _nvfp4_experts(n, k, generator):
    weight = torch.randint(
        0, 256, (EXPERTS, n, k // 2), dtype=torch.uint8, generator=generator
    )
    scales = (torch.rand(EXPERTS, n, k // 16, generator=generator) * 4 + 0.25).to(
        torch.float8_e4m3fn
    )
    weight, scales = weight.cuda(), scales.cuda()
    # amax == denominator makes the outer scale 1, as Marlin's unit global scale does;
    # the model applies the outer scales after the GEMM.
    unit = torch.ones(EXPERTS, device="cuda")
    reference = dequantize_nvfp4_experts(weight, scales, unit, unit[:1], torch.bfloat16)
    return marlin.repack(weight, scales), reference


def _mxfp8_experts(n, k, generator):
    weight = torch.randn(EXPERTS, n, k, generator=generator).to(torch.float8_e4m3fn)
    scales = torch.randint(
        120, 131, (EXPERTS, n, k // 32), dtype=torch.uint8, generator=generator
    )
    weight, scales = weight.cuda(), scales.cuda()
    reference = dequantize_mxfp8_experts(weight, scales, torch.bfloat16)
    return marlin.repack_mxfp8(weight, scales), reference


def _routing(tokens, generator):
    ids = torch.stack(
        [torch.randperm(EXPERTS, generator=generator)[:TOP_K] for _ in range(tokens)]
    ).cuda()
    flat = ids.flatten()
    counts = torch.bincount(flat, minlength=EXPERTS).to(torch.int32)
    offsets = torch.zeros(EXPERTS + 1, dtype=torch.int32, device="cuda")
    offsets[1:] = torch.cumsum(counts, 0)
    dst2src = torch.sort(flat, stable=True)[1].to(torch.int32)
    return flat, counts, offsets, dst2src


def _reference_gemm(x, weights, flat):
    out = torch.empty(flat.numel(), weights.shape[1], device="cuda")
    for expert in flat.unique().tolist():
        rows = (flat == expert).nonzero().squeeze(1)
        out[rows] = x[rows // TOP_K].float() @ weights[expert].float().T
    return out


@unittest.skipIf(not _is_sm80_or_newer(), "needs an SM80+ GPU")
class TestInkling2MarlinSm80(CustomTestCase):
    def _check(self, make_experts):
        generator = torch.Generator().manual_seed(0)
        for out_size, width in EXPERT_SHAPES:
            packed, reference = make_experts(out_size, width, generator)
            for tokens in TOKENS:
                flat, counts, offsets, dst2src = _routing(tokens, generator)
                x = torch.randn(tokens, width, generator=generator).cuda()
                x = x.to(torch.bfloat16)
                routing = marlin.route(counts, offsets, tokens * TOP_K, tokens, dst2src)
                out = marlin.gemm(x, packed, out_size, routing, TOP_K).float()
                expected = _reference_gemm(x, reference, flat)
                err = (out - expected).abs().max().item() / expected.abs().max().item()
                # BF16 output rounding (2**-9 relative) and another K order;
                # the SM90 gemv-vs-gemm test bounds the same at 1e-2.
                self.assertLess(err, 1e-2, (out_size, width, tokens, err))

    def test_nvfp4_gemm_matches_dequantized_matmul(self):
        self._check(_nvfp4_experts)

    def test_mxfp8_gemm_matches_dequantized_matmul(self):
        self._check(_mxfp8_experts)

    def test_gemv_is_off_without_clusters(self):
        packed, _ = _nvfp4_experts(*EXPERT_SHAPES[0], torch.Generator().manual_seed(0))
        sm90 = current_arch().is_sm_at_least(9)
        self.assertIs(marlin.uses_gemv(packed, 1, EXPERTS), sm90)


@triton.jit
def _e4m3_round_kernel(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offsets, offsets < N)
    tl.store(Y + offsets, _e4m3_round(x), offsets < N)


def _e4m3_inputs():
    grid = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    grid = grid[grid.isfinite()].unique()
    ties = (grid[1:] + grid[:-1]) / 2
    nudged = torch.cat([ties.nextafter(ties - 1), ties.nextafter(ties + 1)])
    edges = torch.tensor(
        [0.0, -0.0, 2.0**-10, 3 * 2.0**-11, 447.0, 448.0, 460.0, 465.0, 1e30]
        + [float("inf"), float("-inf"), float("nan")]
    )
    rand = (
        torch.rand(1 << 16, generator=torch.Generator().manual_seed(0)) - 0.5
    ) * 1000
    values = torch.cat([grid, ties, nudged, edges, rand])
    return torch.cat([values, -values]).cuda()


@unittest.skipIf(not _is_sm80_or_newer(), "needs an SM80+ GPU")
class TestE4m3Round(CustomTestCase):
    def test_matches_saturating_fp8_cast(self):
        """FP32 e4m3 rounding stands in for the fp8e4nv cast Triton lacks on SM80;
        it must match torch's nearest-even cast after a clamp to +-448."""
        x = _e4m3_inputs()
        y = torch.empty_like(x)
        _e4m3_round_kernel[(triton.cdiv(x.numel(), 1024),)](x, y, x.numel(), 1024)
        want = x.clamp(-448, 448).to(torch.float8_e4m3fn).float()
        same = (y.view(torch.int32) == want.view(torch.int32)) | (
            y.isnan() & want.isnan()
        )
        bad = (~same).nonzero().squeeze(1)[:8]
        self.assertTrue(bool(same.all()), list(zip(x[bad].tolist(), y[bad].tolist())))


def _route_ids(tokens, layout, generator):
    if layout == "uniform":
        ids = torch.stack(
            [
                torch.randperm(EXPERTS, generator=generator)[:TOP_K]
                for _ in range(tokens)
            ]
        )
    elif layout == "skewed":
        ids = torch.stack([torch.arange(TOP_K) for _ in range(tokens)])
    else:
        assert layout == "sparse"
        ids = torch.stack(
            [
                torch.randperm(EXPERTS // 4, generator=generator)[:TOP_K] * 4
                for _ in range(tokens)
            ]
        )
    weights = torch.rand(tokens, TOP_K, generator=generator)
    return ids.flatten().int().cuda(), weights.flatten().cuda()


@unittest.skipIf(not _is_sm80_or_newer(), "needs an SM80+ GPU")
class TestInkling2RouteMetadata(CustomTestCase):
    def test_cuda_kernel_matches_triton(self):
        generator = torch.Generator().manual_seed(0)
        # ROUTE_CUDA_MIN_IDS < tokens * TOP_K <= ROUTE_MAX_IDS selects the CUDA kernel.
        for tokens in (65, 128, 256, 512):
            for layout in ("uniform", "skewed", "sparse"):
                ids, weights = _route_ids(tokens, layout, generator)
                cuda = inkling2_route.route_metadata(ids, weights, 0, EXPERTS, EXPERTS)
                with patch.object(inkling2_route, "ROUTE_CUDA_MIN_IDS", 1 << 30):
                    triton = inkling2_route.route_metadata(
                        ids, weights, 0, EXPERTS, EXPERTS
                    )
                for index, (got, want) in enumerate(zip(cuda, triton)):
                    self.assertTrue(torch.equal(got, want), (tokens, layout, index))


if __name__ == "__main__":
    unittest.main()
