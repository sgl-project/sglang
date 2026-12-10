# Adapted from https://github.com/flashinfer-ai/flashinfer/blob/4e8eb1879f9c3ba6d75511e5893183bf8f289a62/tests/test_activation.py

import sys

import pytest
import sgl_kernel
import torch


@pytest.mark.parametrize("dim", [128, 256, 512, 2048, 4096, 11008, 16384])
@pytest.mark.parametrize("batch_size", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("seq_len", [1, 2, 4, 8, 16, 32, 64, 128, 512])
def test_fused_silu_mul(dim, batch_size, seq_len):
    x = torch.randn(batch_size, seq_len, 2 * dim).to(0).to(torch.float16)
    y_ref = x[..., dim:] * torch.nn.functional.silu(x[..., :dim])
    y = sgl_kernel.silu_and_mul(x)
    torch.testing.assert_close(y_ref, y, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("dim", [128, 256, 512, 2048, 4096, 11008, 16384])
@pytest.mark.parametrize("batch_size", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("seq_len", [1, 2, 4, 8, 16, 32, 64, 128, 512])
def test_fused_gelu_tanh_mul(dim, batch_size, seq_len):
    x = torch.randn(batch_size, seq_len, 2 * dim).to(0).to(torch.float16)
    y_ref = x[..., dim:] * torch.nn.functional.gelu(x[..., :dim], approximate="tanh")
    y = sgl_kernel.gelu_tanh_and_mul(x)
    torch.testing.assert_close(y_ref, y, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("dim", [128, 256, 512, 2048, 4096, 11008, 16384])
@pytest.mark.parametrize("batch_size", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("seq_len", [1, 2, 4, 8, 16, 32, 64, 128, 512])
def test_fused_gelu_mul(dim, batch_size, seq_len):
    x = torch.randn(batch_size, seq_len, 2 * dim).to(0).to(torch.float16)
    y_ref = x[..., dim:] * torch.nn.functional.gelu(x[..., :dim], approximate="none")
    y = sgl_kernel.gelu_and_mul(x)
    torch.testing.assert_close(y_ref, y, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize(
    "op",
    [sgl_kernel.silu_and_mul, sgl_kernel.gelu_tanh_and_mul, sgl_kernel.gelu_and_mul],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_act_and_mul_rejects_unaligned_offset_view(op, dtype):
    """Unaligned contiguous offset views must raise before launching the kernel."""
    storage = torch.randn(4 * 256 + 1, device="cuda", dtype=dtype)
    unaligned_in = storage[1:].view(4, 256)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        op(unaligned_in)

    aligned_in = torch.randn(4, 256, device="cuda", dtype=dtype)
    out_storage = torch.empty(4 * 128 + 1, device="cuda", dtype=dtype)
    unaligned_out = out_storage[1:].view(4, 128)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        op(aligned_in, out=unaligned_out)

    # Subsequent unrelated CUDA work must succeed without sticky errors.
    assert (torch.ones(16, device="cuda") * 2).sum().item() == 32.0
    torch.cuda.synchronize()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
