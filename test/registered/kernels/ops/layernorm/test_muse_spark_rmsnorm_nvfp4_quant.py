"""Muse Spark RMSNorm + per-token NVFP4 quant: JIT kernel against the torch reference."""

import pytest
import torch

from sglang.kernels.ops.layernorm.muse_spark_rmsnorm_nvfp4_quant import (
    _FUSED_NORM_FP4_QUANT,
    fused_norm_fp4_quant_static,
    fused_norm_fp4_quant_static_early,
)
from sglang.kernels.spec import KernelBackend
from sglang.test.ci.ci_register import register_cuda_ci

# The SM100 pool has no single-GPU runner_config.
register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="cvt.e2m1x2 needs SM100+",
)


def _run(backend, x, weight, quantize, want_normed):
    return _FUSED_NORM_FP4_QUANT(
        x,
        weight,
        1e-6,
        1.0 / 2688.0,
        quantize=quantize,
        want_normed=want_normed,
        backend=backend,
    )


@pytest.mark.parametrize("num_tokens", [1, 33, 512])
@pytest.mark.parametrize("hidden_size", [4096, 8192])
@pytest.mark.parametrize("has_weight", [True, False])
@pytest.mark.parametrize(
    "quantize, want_normed", [(True, False), (True, True), (False, True)]
)
def test_rmsnorm_nvfp4_quant_matches_native(
    num_tokens, hidden_size, has_weight, quantize, want_normed
):
    torch.manual_seed(num_tokens + hidden_size)
    x = torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    x[0, :16] = 0  # an all-zero scale block
    weight = (
        1.0 + 0.1 * torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16)
        if has_weight
        else None
    )
    out = _run(KernelBackend.JIT, x, weight, quantize, want_normed)
    ref = _run(KernelBackend.TORCH, x, weight, quantize, want_normed)

    fp4, sf, scale, normed = out
    ref_fp4, ref_sf, ref_scale, ref_normed = ref
    if want_normed:
        torch.testing.assert_close(normed, ref_normed, rtol=1e-2, atol=1e-2)
    else:
        assert normed is None and ref_normed is None
    if not quantize:
        assert fp4 is None and ref_fp4 is None
        return
    torch.testing.assert_close(scale, ref_scale, rtol=1e-2, atol=0)
    # IEEE vs rcp.approx reciprocals: only values on a rounding boundary differ.
    assert (sf != ref_sf).float().mean().item() < 1e-3
    assert (fp4 != ref_fp4).float().mean().item() < 1e-3


@pytest.mark.parametrize("num_tokens", [1, 96, 512])
@pytest.mark.parametrize("gate_mode", [0, 1, 2])
def test_static_quant_early_writes_the_same_bytes(num_tokens, gate_mode):
    """The early trigger and its gate CTA must not change the quantized bytes; an
    already-satisfied gate must not time out."""
    hidden_size = 4096
    torch.manual_seed(num_tokens)
    x = torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    weight = 1.0 + 0.1 * torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16)
    scale = torch.full((1,), 1.0 / 2688.0, device="cuda")
    err = torch.zeros(4, dtype=torch.int32, device="cuda")
    gate = epoch = None
    if gate_mode == 1:
        epoch = torch.full((1,), -1, dtype=torch.int32, device="cuda")  # wraps to 1
        gate = torch.full((num_tokens * 8,), 1 << 32, dtype=torch.int64, device="cuda")
    elif gate_mode == 2:
        gate = torch.full(
            (4 + -(-num_tokens // 8) * 4,), 7, dtype=torch.int32, device="cuda"
        )
    fp4, sf = fused_norm_fp4_quant_static(x, weight, 1e-6, scale)
    early_fp4, early_sf = fused_norm_fp4_quant_static_early(
        x,
        weight,
        1e-6,
        scale,
        gate_mode=gate_mode,
        gate=gate,
        gate_epoch=epoch,
        gate_err=err,
    )
    assert torch.equal(early_fp4, fp4) and torch.equal(early_sf, sf)
    assert err.tolist() == [0, 0, 0, 0]


def test_static_quant_early_gate_times_out_and_counts():
    x = torch.randn(8, 4096, device="cuda", dtype=torch.bfloat16)
    scale = torch.full((1,), 1.0 / 2688.0, device="cuda")
    gate = torch.zeros(144, dtype=torch.int32, device="cuda")
    gate[0] = 1  # word 4.. never reach the step
    err = torch.zeros(4, dtype=torch.int32, device="cuda")
    fused_norm_fp4_quant_static_early(
        x, None, 1e-6, scale, gate_mode=2, gate=gate, gate_err=err
    )
    torch.cuda.synchronize()
    # One 8-row block: 4 waiting gate threads, one count each.
    assert err.tolist() == [0, 0, 4, 0]


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
