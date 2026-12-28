"""SGLANG_OPT_NVFP4_CUTEDSL_LL_MAX_M must not change results: small-M W4A4
GEMMs routed to cutedsl_low_latency are bit-identical to the cute-dsl path."""

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
    pytest.skip("SM10x required", allow_module_level=True)

from flashinfer import fp4_quantize  # noqa: E402

from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.layers.quantization import fp4_utils  # noqa: E402
from sglang.srt.layers.quantization.modelopt_quant import fp4_gemm  # noqa: E402

FLOAT8_E4M3_MAX = 448.0
FLOAT4_E2M1_MAX = 6.0
# (N, K): GLM-5.3-Flash dense MLP gate_up / down at TP4 and TP8.
SHAPES = [(6144, 4096), (4096, 3072), (3072, 4096), (4096, 1536)]
MAX_M = 8


def _quantize(t: torch.Tensor):
    global_scale = (FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / t.float().abs().max()).view(1)
    t_fp4, t_sf = fp4_quantize(t, global_scale, 16, False, True)
    return t_fp4, t_sf, global_scale


@pytest.fixture(autouse=True)
def _cutedsl_backend(monkeypatch):
    monkeypatch.setattr(
        fp4_utils,
        "FP4_GEMM_RUNNER_BACKEND",
        fp4_utils.Fp4GemmRunnerBackend.FLASHINFER_CUTEDSL,
    )


@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("m", list(range(1, MAX_M + 1)))
def test_cutedsl_low_latency_matches_cutedsl(m, n, k):
    gen = torch.Generator(device="cuda").manual_seed(m * 131 + n + k)
    x = torch.randn(m, k, device="cuda", generator=gen).to(torch.bfloat16)
    w = (torch.randn(n, k, device="cuda", generator=gen) * 0.02).to(torch.bfloat16)
    x_fp4, x_sf, x_gs = _quantize(x)
    w_fp4, w_sf, w_gs = _quantize(w)
    alpha = (1.0 / (x_gs * w_gs)).float()

    def run():
        return fp4_gemm(x_fp4, w_fp4.T, x_sf, w_sf.T, alpha, torch.bfloat16, n)

    with envs.SGLANG_OPT_NVFP4_CUTEDSL_LL_MAX_M.override(0):
        ref = run()
    with envs.SGLANG_OPT_NVFP4_CUTEDSL_LL_MAX_M.override(MAX_M):
        out = run()
    torch.cuda.synchronize()
    assert torch.equal(out, ref)
