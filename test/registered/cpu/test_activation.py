import sys

import pytest
import sgl_kernel  # noqa: F401
import torch

from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import GeluAndMul, SiluAndMul, precision

register_cpu_ci(est_time=9, suite="extra-test-cpu-intel")
register_cpu_ci(est_time=10, suite="extra-test-cpu-arm64")

torch.manual_seed(1234)

M = [1, 3, 128, 129, 257]
N = [22016, 22018]
DTYPES = [torch.float16, torch.bfloat16]


def _assert_close(ref_out, out):
    atol = rtol = precision[ref_out.dtype]
    torch.testing.assert_close(ref_out, out, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", N)
@pytest.mark.parametrize("m", M)
def test_activation(m, n, dtype):
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    x = torch.randn([m, n], dtype=dtype)
    _assert_close(SiluAndMul(x), torch.ops.sgl_kernel.silu_and_mul_cpu(x))

    x = torch.randn([m, n], dtype=dtype)
    _assert_close(
        GeluAndMul(x, approximate="none"), torch.ops.sgl_kernel.gelu_and_mul_cpu(x)
    )

    x = torch.randn([m, n], dtype=dtype)
    _assert_close(
        GeluAndMul(x, approximate="tanh"),
        torch.ops.sgl_kernel.gelu_tanh_and_mul_cpu(x),
    )


@pytest.mark.parametrize("gate_3d", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("head_dim", [256])
@pytest.mark.parametrize("num_heads", [16])
@pytest.mark.parametrize("m", [1, 17, 128])
def test_fused_sigmoid_mul(m, num_heads, head_dim, dtype, gate_3d):
    from sglang.srt.models.qwen3_5 import fused_sigmoid_mul

    x = torch.randn([m, num_heads * head_dim], dtype=dtype)
    if gate_3d:
        gate_storage = torch.randn([m, num_heads, head_dim * 2], dtype=dtype)
        gate = gate_storage[..., :head_dim]
        assert not gate.is_contiguous()
    else:
        gate = torch.randn_like(x)

    gate_ref = gate.reshape(m, -1) if gate_3d else gate

    x_inplace = x.clone()
    ref = x_inplace * torch.sigmoid(gate_ref)
    torch.ops.sgl_kernel.fused_sigmoid_mul_cpu(x_inplace, gate)
    _assert_close(ref, x_inplace)

    x_out_of_place = x.clone()
    out = fused_sigmoid_mul(x_out_of_place, gate, inplace=False)
    assert out.data_ptr() != x_out_of_place.data_ptr()
    assert out.data_ptr() != x.data_ptr()
    _assert_close(ref, out)
    _assert_close(x, x_out_of_place)

    x_wrapper_inplace = x.clone()
    out_inplace = fused_sigmoid_mul(x_wrapper_inplace, gate, inplace=True)
    assert out_inplace.data_ptr() == x_wrapper_inplace.data_ptr()
    _assert_close(ref, x_wrapper_inplace)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [64, 70, 2048])
@pytest.mark.parametrize("m", [1, 17])
def test_silu_and_mul_clamp(m, n, dtype):
    from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp

    limit = 10.0
    # Scale by 15 so gate > limit, gate < -limit, and |up| > limit are exercised.
    x = torch.randn([m, n], dtype=dtype) * 15.0
    d = n // 2
    gate, up = x[..., :d].float(), x[..., d:].float()
    ref = (
        torch.nn.functional.silu(gate.clamp(max=limit))
        * up.clamp(min=-limit, max=limit)
    ).to(dtype)

    out_op = torch.empty([m, d], dtype=dtype)
    torch.ops.sgl_kernel.silu_and_mul_clamp_cpu(x, out_op, limit)
    _assert_close(ref, out_op)

    out_wrapper = torch.empty([m, d], dtype=dtype)
    silu_and_mul_clamp(x, out_wrapper, limit)
    _assert_close(ref, out_wrapper)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(2, 0), (0, 8), (0, 0)])
def test_activation_empty_input(shape, dtype):
    x = torch.empty(shape, dtype=dtype)
    expected_shape = (*shape[:-1], shape[-1] // 2)

    for op in (
        torch.ops.sgl_kernel.silu_and_mul_cpu,
        torch.ops.sgl_kernel.gelu_and_mul_cpu,
        torch.ops.sgl_kernel.gelu_tanh_and_mul_cpu,
    ):
        out = op(x)
        assert out.shape == expected_shape
        assert out.dtype == dtype

    out_clamp = torch.empty(expected_shape, dtype=dtype)
    torch.ops.sgl_kernel.silu_and_mul_clamp_cpu(x, out_clamp, 10.0)
    assert out_clamp.shape == expected_shape
    assert out_clamp.dtype == dtype


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
