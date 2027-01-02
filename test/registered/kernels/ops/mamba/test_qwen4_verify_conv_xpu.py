import sys

import pytest
import torch

from sglang.kernels.ops.mamba.qwen4_short_conv import fused_qwen4_verify_conv
from sglang.test.ci.ci_register import register_xpu_ci

register_xpu_ci(est_time=20, suite="extra-test-1-gpu-xpu")

pytestmark = pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU required")


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_verify_conv_stable_intermediate_rows(monkeypatch, index_dtype, state_dtype):
    import sgl_kernel

    native = sgl_kernel.qwen4_verify_conv
    calls = []

    def traced(*args, **kwargs):
        calls.append(True)
        return native(*args, **kwargs)

    monkeypatch.setattr(sgl_kernel, "qwen4_verify_conv", traced)
    torch.manual_seed(7)
    requests, width, channels, history = 3, 3, 16, 2
    x = torch.randn(requests * width, channels, device="xpu", dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    weight = torch.randn(channels, 1, history + 1, device="xpu", dtype=x.dtype)
    state = torch.randn(
        6, history, channels, device="xpu", dtype=state_dtype
    ).transpose(1, 2)
    slots = torch.tensor([4, 0, 2], device="xpu", dtype=index_dtype)
    rows = torch.tensor([5, 0, 3], device="xpu", dtype=index_dtype)
    valid = torch.tensor(
        [True, True, True, True, False, False, False, False, False], device="xpu"
    )
    batch_cache = torch.full(
        (7, width, channels, history), -99, device="xpu", dtype=state_dtype
    )
    indexed_cache = torch.full_like(batch_cache, -99)
    args = (x, residual, weight, state, slots, valid, width, 1)

    expected = fused_qwen4_verify_conv(*args, batch_cache)
    actual = fused_qwen4_verify_conv(
        *args, indexed_cache, intermediate_state_indices=rows
    )
    assert calls == [True]
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.05)
    torch.testing.assert_close(indexed_cache[rows.long()], batch_cache[:requests])
    untouched = torch.tensor([1, 2, 4, 6], device="xpu")
    assert torch.all(indexed_cache[untouched] == -99)

    with pytest.raises(ValueError, match="invalid intermediate state indices"):
        fused_qwen4_verify_conv(
            *args, indexed_cache, intermediate_state_indices=rows.float()
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
