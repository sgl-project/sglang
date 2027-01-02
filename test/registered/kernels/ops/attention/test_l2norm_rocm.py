import pytest
import torch

from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")


def _l2norm_ref(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "shape",
    [
        (16, 32, 64),
        (32, 16, 96),
        (64, 32, 128),
        (128, 8, 192),
        (16, 16, 256),
        (16, 8, 512),
        (32, 1024),
    ],
)
def test_l2norm_fwd_shapes_and_d96_split(dtype, shape):
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(shape, device="cuda", generator=gen, dtype=dtype)
    y = l2norm_fwd(x, eps=1e-6)
    ref = _l2norm_ref(x, eps=1e-6)
    atol = (
        1e-2 if dtype == torch.bfloat16 else (1e-3 if dtype == torch.float16 else 1e-5)
    )
    torch.testing.assert_close(y, ref, atol=atol, rtol=atol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_l2norm_fwd_empty_tensor():
    x = torch.empty((0, 32, 128), device="cuda", dtype=torch.bfloat16)
    y = l2norm_fwd(x, eps=1e-6)
    assert y.shape == x.shape and y.dtype == x.dtype


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_l2norm_fwd_kernel1_int64_offsets():
    """Verify D > 512 rows past 2^31 element offset do not overflow int32."""
    D = 1024
    rows_before = 2**31 // D  # 2,097,152 -> row 2,097,152 crosses 2^31
    tail = 64
    T = rows_before + tail
    need_bytes = T * D * 2 * 3
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < need_bytes:
        pytest.skip(f"Requires >= {need_bytes / 1e9:.1f} GB free VRAM")

    x = torch.zeros((T, D), device="cuda", dtype=torch.bfloat16)
    gen = torch.Generator(device="cuda").manual_seed(0)
    x[rows_before:] = torch.randn(
        (tail, D), device="cuda", generator=gen, dtype=torch.bfloat16
    )
    y = l2norm_fwd(x, eps=1e-6)
    y_ref = l2norm_fwd(x[rows_before:].contiguous(), eps=1e-6)
    torch.testing.assert_close(y[rows_before:], y_ref, atol=0, rtol=0)
