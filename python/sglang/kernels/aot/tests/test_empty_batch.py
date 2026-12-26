import pytest
import torch
from sgl_kernel import fp8_scaled_mm, int8_scaled_mm, moe_sum_reduce


@pytest.mark.parametrize(
    "op,dtype,num_scales",
    [
        (fp8_scaled_mm, torch.float8_e4m3fn, 0),
        (fp8_scaled_mm, torch.float8_e4m3fn, 1),
        (int8_scaled_mm, torch.int8, 0),
    ],
)
@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16])
def test_scaled_mm_empty_batch(op, dtype, num_scales, out_dtype):
    a = torch.empty((0, 128), dtype=dtype, device="cuda")
    b = torch.empty((256, 128), dtype=dtype, device="cuda").t()
    scales_a = torch.ones(num_scales, dtype=torch.float32, device="cuda")
    scales_b = torch.ones(256, dtype=torch.float32, device="cuda")

    out = op(a, b, scales_a, scales_b, out_dtype)
    assert out.shape == (0, 256)
    assert out.dtype == out_dtype
    assert out.device == a.device
    torch.cuda.synchronize()

    # Empty inputs still need a valid scale for every output column.
    with pytest.raises(RuntimeError, match="scales_b"):
        op(a, b, scales_a, scales_b[:-1], out_dtype)


def test_moe_sum_reduce_empty_batch():
    x = torch.empty((0, 4, 128), dtype=torch.bfloat16, device="cuda")
    out = x.new_empty((0, 128))
    moe_sum_reduce(x, out, 2.5)
    torch.cuda.synchronize()

    with pytest.raises(RuntimeError, match="hidden_dim mismatch"):
        moe_sum_reduce(x, x.new_empty((0, 64)), 2.5)
