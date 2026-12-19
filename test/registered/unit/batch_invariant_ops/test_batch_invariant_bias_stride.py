"""Unit tests for strided 1D bias indexing in batch-invariant Triton matmul kernels."""

import sys

import pytest
import torch

from sglang.srt.batch_invariant_ops import (
    matmul_persistent,
    set_batch_invariant_mode,
)
from sglang.srt.batch_invariant_ops.batch_invariant_ops import (
    _matmul_persistent_triton,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-large")

_FP16_OPTIN_SMEM_BYTES = 106496
_SKIP_FP16_SMEM = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_properties(0).shared_memory_per_block_optin
    < _FP16_OPTIN_SMEM_BYTES,
    reason="requires >=106496B opt-in shared memory",
)
_DTYPES = [
    pytest.param(torch.float16, marks=_SKIP_FP16_SMEM),
    torch.bfloat16,
    torch.float32,
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("stride", [2, 16384])
def test_matmul_persistent_strided_bias(dtype, stride):
    """Non-contiguous 1D bias (stride=2 and stride=16384) matches exact reference."""
    torch.manual_seed(0)
    # Use non-multiple-of-8 N so FlashInfer/DeepGEMM cannot bypass matmul_kernel_persistent.
    M, K, N = 37, 128, 65
    dev = "cuda"

    a = torch.zeros((M, K), device=dev, dtype=dtype)
    b = torch.zeros((K, N), device=dev, dtype=dtype)

    # Fill interleaved backing storage with sentinel values in skipped slots so any
    # stride-1 assumption reads wrong elements.
    backing = torch.full((N * stride,), 63.03125, device=dev, dtype=dtype)
    expected_vals = torch.linspace(-2.0, 2.0, N, device=dev, dtype=dtype)
    backing[::stride] = expected_vals
    bias = backing[::stride]
    assert bias.shape == (N,)
    assert bias.stride(-1) == stride

    expected = expected_vals.unsqueeze(0).expand(M, N)

    out_triton = _matmul_persistent_triton(a, b, out_dtype=dtype, bias=bias)
    assert torch.equal(out_triton, expected), (
        f"_matmul_persistent_triton strided bias mismatch (dtype={dtype}, stride={stride}): "
        f"max_diff={(out_triton.float() - expected.float()).abs().max().item()}"
    )

    out = matmul_persistent(a, b, bias=bias)
    assert torch.equal(out, expected), (
        f"matmul_persistent strided bias mismatch (dtype={dtype}, stride={stride}): "
        f"max_diff={(out.float() - expected.float()).abs().max().item()}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
@pytest.mark.parametrize("dtype", _DTYPES)
def test_matmul_persistent_stride_zero_broadcast_bias(dtype):
    """Broadcast 1D bias with stride=0 via expand(N) reads only element 0."""
    # Use non-multiple-of-8 N so FlashInfer/DeepGEMM cannot bypass matmul_kernel_persistent.
    M, K, N = 37, 128, 65
    dev = "cuda"

    a = torch.zeros((M, K), device=dev, dtype=dtype)
    b = torch.zeros((K, N), device=dev, dtype=dtype)

    backing = torch.full((N,), 63.0, device=dev, dtype=dtype)
    backing[0] = 1.75
    bias = backing[:1].expand(N)
    assert bias.shape == (N,)
    assert bias.stride(-1) == 0

    expected = torch.full((M, N), 1.75, device=dev, dtype=dtype)

    out_triton = _matmul_persistent_triton(a, b, out_dtype=dtype, bias=bias)
    assert torch.equal(out_triton, expected), (
        f"_matmul_persistent_triton stride=0 bias mismatch (dtype={dtype}): "
        f"max_diff={(out_triton.float() - expected.float()).abs().max().item()}"
    )

    out = matmul_persistent(a, b, bias=bias)
    assert torch.equal(out, expected), (
        f"matmul_persistent stride=0 bias mismatch (dtype={dtype}): "
        f"max_diff={(out.float() - expected.float()).abs().max().item()}"
    )

    with set_batch_invariant_mode(True):
        out_addmm = torch.addmm(bias, a, b)
    assert torch.equal(out_addmm, expected), (
        f"torch.addmm stride=0 bias mismatch (dtype={dtype}): "
        f"max_diff={(out_addmm.float() - expected.float()).abs().max().item()}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_addmm_strided_bias_batch_invariance():
    """torch.addmm with non-contiguous stride-2 bias is accurate and batch-invariant."""
    torch.manual_seed(123)
    # Use non-multiple-of-8 N so addmm routes through matmul_kernel_persistent on Hopper.
    K, N = 256, 129
    dev = "cuda"
    a_full = torch.randn((129, K), device=dev, dtype=torch.bfloat16) * 0.25
    b = torch.randn((K, N), device=dev, dtype=torch.bfloat16) * 0.25
    backing = torch.randn((N * 2,), device=dev, dtype=torch.bfloat16)
    bias = backing[::2]
    assert bias.stride(-1) == 2

    with set_batch_invariant_mode(True):
        out_b1 = torch.addmm(bias, a_full[:1], b)
        out_b7 = torch.addmm(bias, a_full[:7], b)
        out_b129 = torch.addmm(bias, a_full[:129], b)

    assert torch.equal(out_b1[0], out_b7[0]), "B=1 vs B=7 diverged with strided bias"
    assert torch.equal(out_b1[0], out_b129[0]), (
        "B=1 vs B=129 diverged with strided bias"
    )

    ref = (a_full[:7].float() @ b.float() + bias.float()).to(torch.bfloat16)
    torch.testing.assert_close(out_b7, ref, rtol=1e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_addmm_singleton_bias_and_invalid_width():
    n = 65
    a = torch.zeros((3, 128), device="cuda")
    b = torch.zeros((128, n), device="cuda")
    raw = torch.arange(2 * n, device="cuda", dtype=a.dtype)
    bias = raw[1:2:2]
    expected = torch.addmm(bias, a, b)
    with set_batch_invariant_mode(True):
        actual = torch.addmm(bias, a, b)
    assert torch.equal(actual, expected)
    for invalid in (raw[:0], raw[:2]):
        with pytest.raises(RuntimeError, match="bias width"):
            _matmul_persistent_triton(a, b, out_dtype=a.dtype, bias=invalid)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
