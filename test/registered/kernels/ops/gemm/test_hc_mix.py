import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm.hc_mix import (
    _FUSED_MIX_MAX_ROWS,
    fused_hc_mix,
    fused_hc_mix_supported,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

HC_COUNT = 4
HIDDEN_SIZE = 2560
LOWRANK = 320


def _reference_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    compute_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Mirrors GatedResidual._mix_compute in hyperconnection.py."""
    x = hyper_input_normed.to(compute_dtype)
    t = F.silu(F.linear(x, w_down.to(compute_dtype)) / hc)
    u = torch.sigmoid(F.linear(t, w_up.to(compute_dtype)))
    return (u.unflatten(-1, (hc, hs)) * x.unflatten(-1, (hc, hs))).mean(dim=-2)


def _make_inputs(num_tokens: int, dtype: torch.dtype):
    torch.manual_seed(0)
    x = torch.randn(num_tokens, HC_COUNT * HIDDEN_SIZE, dtype=dtype, device="cuda")
    w_down = (
        torch.randn(LOWRANK, HC_COUNT * HIDDEN_SIZE, dtype=dtype, device="cuda") * 0.02
    )
    w_up = (
        torch.randn(HC_COUNT * HIDDEN_SIZE, LOWRANK, dtype=dtype, device="cuda") * 0.02
    )
    return x, w_down, w_up


_TOLERANCES = {
    torch.bfloat16: dict(rtol=1e-2, atol=5e-3),
    torch.float16: dict(rtol=2e-3, atol=1e-3),
}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 4, 7, _FUSED_MIX_MAX_ROWS])
def test_fused_hc_mix_matches_reference(dtype, num_tokens):
    x, w_down, w_up = _make_inputs(num_tokens, dtype)
    assert fused_hc_mix_supported(x, w_down, w_up)
    out = fused_hc_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    ref = _reference_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    torch.testing.assert_close(out.to(torch.float64), ref, **_TOLERANCES[dtype])


def test_fused_hc_mix_no_less_accurate_than_eager():
    """The fused kernel (fp32 accumulation throughout) must not be farther
    from the fp64 reference than the eager bf16 chain it replaces."""
    x, w_down, w_up = _make_inputs(8, torch.bfloat16)
    ref = _reference_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    fused = fused_hc_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    eager = _reference_mix(
        x, w_down, w_up, HC_COUNT, HIDDEN_SIZE, compute_dtype=torch.bfloat16
    )
    fused_err = (fused.to(torch.float64) - ref).abs().max()
    eager_err = (eager.to(torch.float64) - ref).abs().max()
    assert fused_err <= eager_err * 1.5 + 1e-6


def test_fused_hc_mix_gate_rejects_prefill_rows():
    x, w_down, w_up = _make_inputs(_FUSED_MIX_MAX_ROWS + 1, torch.bfloat16)
    assert not fused_hc_mix_supported(x, w_down, w_up)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="hc_mix_splitk's split-K epilogue GEMMs are tcgen05 (sm_100 family) only",
)
@pytest.mark.parametrize("num_tokens", [1, 4, 16, 32])
def test_hc_mix_splitk_matches_reference_and_repeats_bitwise(num_tokens):
    """End-to-end values and run-to-run bits of ``hc_mix_splitk``.

    Not a race regression test: it repeats one input and reuses the scratch, so a stale partial would repeat too.
    """
    from sglang.kernels.ops.gemm.hc_mix_splitk import hc_mix, permute_pad_up_weight

    x, w_down, w_up = _make_inputs(num_tokens, torch.bfloat16)
    w_up_p = permute_pad_up_weight(w_up, HC_COUNT)
    out = hc_mix(x, w_down, w_up_p, HC_COUNT, HIDDEN_SIZE)
    ref = _reference_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    torch.testing.assert_close(
        out.to(torch.float64), ref, **_TOLERANCES[torch.bfloat16]
    )
    for _ in range(3):
        assert torch.equal(hc_mix(x, w_down, w_up_p, HC_COUNT, HIDDEN_SIZE), out)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="the split-K epilogue GEMM is tcgen05 (sm_100 family) only",
)
def test_splitk_dense_silu_serves_a_raised_max_m():
    """Above the default M bound only with a caller's ``max_m``."""
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
        SplitKTactic,
        run_splitk_dense_silu,
        validate_tactic,
    )

    m, n, k, scale = 64, LOWRANK, HC_COUNT * HIDDEN_SIZE, 1.0 / HC_COUNT
    x, w_down, _ = _make_inputs(m, torch.bfloat16)
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    tactic = SplitKTactic(mma_m=64, mma_n=16, split_k=8, ab_stages=8)
    with pytest.raises(ValueError, match="M <= 32"):
        validate_tactic(tactic, m, n, k)
    validate_tactic(tactic, m, n, k, max_m=m)
    with pytest.raises(ValueError, match="M <= 32"):
        run_splitk_dense_silu(x, w_down.T, out, True, tactic, scale)
    run_splitk_dense_silu(x, w_down.T, out, True, tactic, scale, max_m=m)
    ref = F.silu(scale * (x.to(torch.float64) @ w_down.T.to(torch.float64)))
    torch.testing.assert_close(
        out.to(torch.float64), ref, **_TOLERANCES[torch.bfloat16]
    )


def test_hc_mix_l2_tile_rows_scales_with_l2_cache():
    from unittest import mock

    from sglang.srt.layers.hyperconnection import _hc_mix_tile_rows

    x = torch.empty((8192, 4 * 2048), dtype=torch.bfloat16)
    with mock.patch(
        "sglang.srt.layers.hyperconnection._l2_cache_bytes",
        return_value=40 * 1024 * 1024,
    ):
        assert _hc_mix_tile_rows(x) == 512
    with mock.patch(
        "sglang.srt.layers.hyperconnection._l2_cache_bytes",
        return_value=64 * 1024 * 1024,
    ):
        assert _hc_mix_tile_rows(x) == 1024
    with mock.patch(
        "sglang.srt.layers.hyperconnection._l2_cache_bytes",
        return_value=128 * 1024 * 1024,
    ):
        assert _hc_mix_tile_rows(x) == 2048


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("num_tokens", [8192, 10000])
def test_hc_mix_l2_tiled_bit_exact_with_unsliced(num_tokens: int):
    from unittest import mock

    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

    torch.manual_seed(11)
    hc_count, hs, lowrank = 4, 2048, 256
    cfg = HyperConnectionConfig(
        hc_count=hc_count,
        hidden_size=hs,
        hc_lowrank=lowrank,
        params_dtype=torch.bfloat16,
        hc_per_branch_norm=True,
    )
    mod = GatedResidual(cfg, use_combine=False).cuda().bfloat16().eval()
    with torch.no_grad():
        mod.input_mix_weight_down.weight.normal_(0, 0.02)
        mod.input_mix_weight_up.weight.normal_(0, 0.02)
        x = torch.randn(num_tokens, hc_count * hs, dtype=torch.bfloat16, device="cuda")

        with mock.patch(
            "sglang.srt.layers.hyperconnection._hc_mix_tile_rows", return_value=0
        ):
            ref, _ = mod.mix(x)
        with mock.patch(
            "sglang.srt.layers.hyperconnection._hc_mix_tile_rows", return_value=2048
        ):
            tiled, _ = mod.mix(x)

    assert torch.equal(tiled, ref), "L2-tiled cuBLAS HC mix must be bit-identical"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
