"""The Muse Spark TP4 QKV (+ output gate) projection [4608, 8192] under AITER on gfx950: at 129-256 rows
UnquantizedLinearMethod.apply runs it on hipBLASLt (torch) instead of AITER's tuned table, elsewhere the route is
main's. Both kernels read the same BF16 operands and round an FP32 sum once to BF16, in another summation order, so
inside the range each output is bounded against an FP64 reference, and outside it the bytes are main's.

One GPU: python3 -m pytest -q test/registered/unit/layers/quantization/test_unquant_hip_qkv_hipblaslt.py
"""

import sys

import pytest
import torch

from sglang.srt.layers.quantization import unquant, unquant_hip
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

N, K = 4608, 8192
# FP32 accumulation error allowed per output, as a share of sum |x| |w| (measured on MI355X: at most 2^-24.7 on
# either kernel; the worst-case bound for K = 8192 sequential FP32 adds is 2^-11)
ACC_ERROR = 2.0**-20

pytestmark = pytest.mark.skipif(
    not (is_hip() and torch.cuda.is_available() and is_gfx95_supported())
    or not unquant._use_aiter,
    # unquant reads SGLANG_USE_AITER at import; the AMD CI container sets it
    reason="gfx950 routing under SGLANG_USE_AITER=1",
)


@pytest.fixture(scope="module")
def layer():
    g = torch.Generator(device="cuda").manual_seed(0)
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(
        (torch.randn(N, K, device="cuda", generator=g) * 0.02).bfloat16(),
        requires_grad=False,
    )
    return module


def _apply(layer, x, monkeypatch, *, main_route: bool):
    """UnquantizedLinearMethod.apply and the GEMM entry it called: "hipblaslt" (F.linear) or "table"
    (tgemm.mm); ``main_route`` drops the QKV row range, as main has it."""
    rows = dict(unquant_hip._HIPBLASLT_ROWS)
    if main_route:
        del rows[(N, K)]
    calls = []

    def spy(name, fn):
        def wrapped(*args, **kwargs):
            calls.append(name)
            return fn(*args, **kwargs)

        return wrapped

    with monkeypatch.context() as patch:
        patch.setattr(unquant_hip, "_HIPBLASLT_ROWS", rows)
        patch.setattr(unquant.F, "linear", spy("hipblaslt", unquant.F.linear))
        patch.setattr(unquant.tgemm, "mm", spy("table", unquant.tgemm.mm))
        y = unquant.UnquantizedLinearMethod().apply(layer, x)
    return y, calls


def _half_ulp(y: torch.Tensor) -> torch.Tensor:
    """Half a BF16 ulp at |y|: the most one rounding to BF16 moves a value."""
    e = torch.frexp(y.double().abs().clamp_min(2.0**-126))[1]
    return torch.ldexp(torch.ones_like(y, dtype=torch.float64), e - 9)


@torch.no_grad()
@pytest.mark.parametrize("m", [129, 136, 160, 192, 256])
def test_hipblaslt_rows_within_rounding_of_main(layer, m, monkeypatch):
    assert unquant_hip.prefer_hipblaslt(m, N, K)
    x = torch.randn(
        m, K, device="cuda", generator=torch.Generator("cuda").manual_seed(m)
    ).bfloat16()
    w = layer.weight.double()
    exact = x.double() @ w.T
    allowed_acc = ACC_ERROR * (x.double().abs() @ w.abs().T)
    pr, pr_calls = _apply(layer, x, monkeypatch, main_route=False)
    main, main_calls = _apply(layer, x, monkeypatch, main_route=True)
    assert pr_calls == ["hipblaslt"] and main_calls == ["table"]
    for y in (pr, main):
        assert ((y.double() - exact).abs() <= _half_ulp(y) + allowed_acc).all()
    assert (
        (pr.double() - main.double()).abs()
        <= _half_ulp(pr) + _half_ulp(main) + 2 * allowed_acc
    ).all()


@torch.no_grad()
@pytest.mark.parametrize("m", [8, 128, 257, 320, 512])
def test_route_unchanged_outside_rows(layer, m, monkeypatch):
    assert not unquant_hip.prefer_hipblaslt(m, N, K)
    x = torch.randn(
        m, K, device="cuda", generator=torch.Generator("cuda").manual_seed(m)
    ).bfloat16()
    pr, pr_calls = _apply(layer, x, monkeypatch, main_route=False)
    main, main_calls = _apply(layer, x, monkeypatch, main_route=True)
    assert pr_calls == main_calls
    assert torch.equal(pr, main)


def test_kimi_rows_unchanged():
    # the Kimi-K3.1 TP8 shapes keep 129-512 rows
    for n, k in ((6016, 7168), (6144, 7168), (7168, 3584), (7168, 1536)):
        assert [
            unquant_hip.prefer_hipblaslt(m, n, k) for m in (128, 129, 512, 513)
        ] == [
            False,
            True,
            True,
            False,
        ]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
