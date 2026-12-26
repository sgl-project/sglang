import sys

import pytest
import torch

from sglang.kernels.ops.quantization.mxfp8_quantize_swizzled import (
    _MAX_K_V8,
    _jit_module,
    can_use_mxfp8_quantize_swizzled,
    is_supported_arch,
    mxfp8_quantize_swizzled,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_supported_arch(),
    reason="Requires SM100/SM103",
)


@pytest.mark.parametrize("m,k", [(1, 128), (129, 6144), (512, 2048)])
def test_mxfp8_quantize_swizzled_parity_and_padding(m, k):
    from flashinfer import mxfp8_quantize as flashinfer_ref

    torch.manual_seed(247 + m)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    assert can_use_mxfp8_quantize_swizzled(x, True, 32)
    out = torch.empty((m, k), dtype=torch.float8_e4m3fn, device="cuda")
    scales = torch.full(
        (((m + 127) // 128) * 128 * (k // 32),), 0xA5, dtype=torch.uint8, device="cuda"
    )
    _jit_module(x.device).run(x, out, scales)
    q_ref, s_ref = flashinfer_ref(x, True, backend="cuda")
    assert torch.equal(out.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(scales, s_ref.view(torch.uint8).reshape(-1))


def test_edge_values_and_bounds_rejection():
    from flashinfer import mxfp8_quantize as flashinfer_ref

    x = torch.zeros((4, 1024), device="cuda", dtype=torch.bfloat16)
    x[0, 32:64] = torch.tensor(2**-130, dtype=torch.bfloat16)
    x[0, 64:96], x[0, 96:128], x[0, 128:160], x[1, :] = (
        float("inf"),
        -float("inf"),
        float("nan"),
        448.0,
    )
    q_got, s_got = mxfp8_quantize_swizzled(x)
    q_cuda, s_cuda = flashinfer_ref(x, True, backend="cuda")
    finite = torch.isfinite(x)
    assert torch.equal(s_got, s_cuda.view(torch.uint8).reshape(-1))
    assert torch.equal(
        q_got.view(torch.uint8)[finite], q_cuda.view(torch.uint8)[finite]
    )
    assert (q_got.view(torch.uint8)[~finite] == 0x7F).all()

    x_wide = torch.empty((1, _MAX_K_V8 + 128), device="cuda", dtype=torch.bfloat16)
    assert not can_use_mxfp8_quantize_swizzled(x_wide, True, 32)
    with pytest.raises(ValueError):
        mxfp8_quantize_swizzled(x_wide)
    out_s = torch.empty((1, 128), device="cuda", dtype=torch.float8_e4m3fn)
    with pytest.raises(RuntimeError):
        _jit_module(x.device).run(
            x[:1, :128].contiguous(),
            out_s,
            torch.empty((100,), device="cuda", dtype=torch.uint8),
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
