"""Correctness tests for the SM120 FP8 block-128 GEMV (M=1)."""

from __future__ import annotations

import math
import sys

import pytest
import torch

from sglang.kernels.ops.gemm.sm120_fp8_block128_gemv import (
    sm120_fp8_block128_gemv,
    use_sm120_fp8_block128_gemv,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

if not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)):
    pytest.skip(
        "SM120 FP8 block-128 GEMV requires CUDA SM120", allow_module_level=True
    )

_BLOCK = 128
_FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
# Bounds of the research validation (1,270 cases on RTX 5090), applied to an
# fp64 reference rounded to bf16.
_RTOL = 0.01
_REL_L2_LIMIT = 1e-3

# Each shape pins one launch path of _config in sm120_fp8_block128_gemv.py:
# K is split into 8-group chunks when N >= 16384 or K >= 8192.
SHAPES = [
    pytest.param(6144, 4096, id="no-split-qwen3-8b-qkv"),
    pytest.param(4096, 4096, id="no-split-qwen3-8b-o"),
    pytest.param(24576, 4096, id="split-by-n-qwen3-8b-gate-up"),
    pytest.param(4096, 12288, id="split-by-k-qwen3-8b-down"),
    pytest.param(4096, 8320, id="split-partial-last-chunk"),
]

# outlier: one group's scale must not leak into its neighbours.
# zero: an unwritten or stale output shows up as non-zero.
# last-element-only: dropping the last group or lane gives 0 instead of the value.
ACTIVATIONS = ["random", "outlier", "zero", "last-element-only"]


def _make_weight(n: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn((n, k), generator=gen, dtype=torch.float32, device="cuda")
    blocks = w.view(n // _BLOCK, _BLOCK, k // _BLOCK, _BLOCK)
    ws = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-10) / _FP8_MAX
    wq = (
        (blocks / ws[:, None, :, None])
        .clamp(-_FP8_MAX, _FP8_MAX)
        .view(n, k)
        .to(torch.float8_e4m3fn)
    )
    return wq, ws.contiguous()


def _make_activation(
    kind: str, k: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((1, k), generator=gen, dtype=torch.float32, device="cuda")
    if kind == "outlier":
        x[0, 0] = 64
        x[0, -1] = -64
    elif kind == "zero":
        x.zero_()
    elif kind == "last-element-only":
        x.zero_()
        x[0, -1] = 1
    return sglang_per_token_group_quant_fp8(x.to(torch.bfloat16), _BLOCK)


def _reference(
    xq: torch.Tensor, xs: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor
) -> torch.Tensor:
    n, k = wq.shape
    x = xq.float().double().view(k // _BLOCK, _BLOCK) * xs.double().view(-1, 1)
    w = (
        wq.float().double().view(n // _BLOCK, _BLOCK, k // _BLOCK, _BLOCK)
        * ws.double()[:, None, :, None]
    )
    return (w.view(n, k) @ x.view(k)).view(1, n).to(torch.bfloat16)


def _run(
    xq: torch.Tensor, xs: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor
) -> torch.Tensor:
    # NaN-filled so a row the kernel never writes fails the comparison.
    out = torch.full(
        (1, wq.shape[0]), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    sm120_fp8_block128_gemv(xq, xs, wq, ws, out=out)
    return out


def _assert_matches_reference(actual: torch.Tensor, expected: torch.Tensor) -> None:
    actual = actual.float()
    expected = expected.float()
    ref_norm = torch.linalg.vector_norm(expected).item()
    torch.testing.assert_close(
        actual,
        expected,
        rtol=_RTOL,
        atol=1e-4 * ref_norm / math.sqrt(expected.numel()),
    )
    err_norm = torch.linalg.vector_norm(actual - expected).item()
    assert err_norm <= _REL_L2_LIMIT * ref_norm, (
        f"relative L2 error {err_norm / max(ref_norm, 1e-30):.3g} "
        f"exceeds {_REL_L2_LIMIT}"
    )


@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("n,k", SHAPES)
def test_matches_fp64_reference(n: int, k: int, activation: str):
    wq, ws = _make_weight(n, k, seed=0)
    xq, xs = _make_activation(activation, k, seed=1)
    _assert_matches_reference(_run(xq, xs, wq, ws), _reference(xq, xs, wq, ws))


def test_split_k_is_bitwise_deterministic():
    """Split-K sums in a fixed order: repeated calls match bit for bit."""
    n, k = 4096, 12288
    wq, ws = _make_weight(n, k, seed=0)
    xq, xs = _make_activation("random", k, seed=1)
    first = _run(xq, xs, wq, ws)
    for _ in range(4):
        assert torch.equal(_run(xq, xs, wq, ws), first)


def _empty_inputs(n: int, k: int, scale_n: int, scale_k: int):
    xq = torch.empty((1, k), dtype=torch.float8_e4m3fn, device="cuda")
    xs = torch.empty((1, scale_k), dtype=torch.float32, device="cuda")
    wq = torch.empty((n, k), dtype=torch.float8_e4m3fn, device="cuda")
    ws = torch.empty((scale_n, scale_k), dtype=torch.float32, device="cuda")
    return xq, xs, wq, ws


@pytest.mark.parametrize(
    "n,k,scale_n,scale_k,message",
    [
        pytest.param(4160, 4096, 33, 32, "N must be", id="n-not-multiple-of-128"),
        pytest.param(4096, 4160, 32, 33, "K must be", id="k-not-multiple-of-128"),
        pytest.param(4096, 4096, 33, 32, "weight scale must have", id="ws-rows"),
        pytest.param(4096, 4096, 32, 33, "scales must have K/128", id="scale-cols"),
    ],
)
def test_launcher_rejects_bad_shapes(
    n: int, k: int, scale_n: int, scale_k: int, message: str
):
    with pytest.raises(Exception, match=message):
        sm120_fp8_block128_gemv(*_empty_inputs(n, k, scale_n, scale_k))


def test_use_predicate_rejects_unsupported_calls():
    assert use_sm120_fp8_block128_gemv(1, 4096, 4096, (128, 128))
    assert not use_sm120_fp8_block128_gemv(2, 4096, 4096, (128, 128))
    assert not use_sm120_fp8_block128_gemv(1, 4096, 4096, (128, 64))
    assert not use_sm120_fp8_block128_gemv(1, 4160, 4096, (128, 128))
    assert not use_sm120_fp8_block128_gemv(1, 4096, 4160, (128, 128))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
