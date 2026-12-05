"""gemma_fused_add_rmsnorm_mxfp8 against its unfused chain: flashinfer.gemma_fused_add_rmsnorm, then
flashinfer.mxfp8_quantize(is_sf_swizzled_layout=True) of the bf16 norm. Codes, scales (padding included) and the
updated residual must match bit for bit."""

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

if not torch.cuda.is_available():
    pytest.skip("Requires a GPU.", allow_module_level=True)

from sglang.kernels.ops.layernorm.fused_add_rmsnorm_mxfp8 import (  # noqa: E402
    gemma_fused_add_rmsnorm_mxfp8,
    supports_fused_add_rmsnorm_mxfp8,
)

HIDDEN = 6144
EPS = 1e-6

if not supports_fused_add_rmsnorm_mxfp8(HIDDEN):
    pytest.skip(
        "needs SM100+ and the CuTe-DSL Gemma norm it copies", allow_module_level=True
    )


def _inputs(rows: int):
    g = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn(rows, HIDDEN, device="cuda", generator=g).bfloat16()
    residual = torch.randn(rows, HIDDEN, device="cuda", generator=g).bfloat16()
    weight = (0.1 * torch.randn(HIDDEN, device="cuda", generator=g)).bfloat16()
    x[torch.rand(rows, HIDDEN, device="cuda", generator=g) < 0.05] = 0.0
    return x, residual, weight


# a partial tile, exact tiles, and 2 tiles + a partial one at the 16k-row production prefill size
@pytest.mark.parametrize("rows", [1, 77, 128, 256, 16384 + 85])
def test_matches_the_unfused_norm_then_quant(rows):
    import flashinfer

    x, residual, weight = _inputs(rows)
    ref_x, ref_residual = x.clone(), residual.clone()
    flashinfer.gemma_fused_add_rmsnorm(ref_x, ref_residual, weight, EPS)
    ref_q, ref_s = flashinfer.mxfp8_quantize(ref_x, is_sf_swizzled_layout=True)

    got_residual = residual.clone()
    q, s = gemma_fused_add_rmsnorm_mxfp8(x.clone(), got_residual, weight, EPS)

    assert torch.equal(got_residual.view(torch.int16), ref_residual.view(torch.int16))
    assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8)), "codes differ"
    ref_s = ref_s.view(torch.uint8).reshape(-1)
    assert s.numel() == ref_s.numel(), (s.numel(), ref_s.numel())
    assert torch.equal(s, ref_s), f"{int((s != ref_s).sum())} scale bytes differ"


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
