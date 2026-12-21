"""The gfx1250 persistent norm-residual boundary kernel is bitwise the stock one-program-per-row launch.

Both boundaries of a Muse Spark layer as the ROCm model builds them (attention: unweighted post norm, with and
without the fp32 router copy; FFN: input-scale post norm with weight, fp32 or bf16 pre-norm input) at the SP prefill
widths, hidden 8192: output, new stream and router copy of ``fused_norm_residual_persist`` must equal the stock
``_fused_norm_residual_triton_kernel`` launch at the same resolved config bit for bit, and both must match the
op's torch reference within bf16 tolerance (the same rare rounding flips, elementwise). Shapes the persistent form does not serve must keep the stock launch.
"""

import pytest
import torch

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci

# No CI runner has a gfx1250 GPU: on the mi35x runner this file skips (like the other gfx1250-only tests under
# test/registered); run it by hand on a gfx1250 host.
register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

H = 8192


def _gfx1250() -> bool:
    if not is_hip() or not torch.cuda.is_available():
        return False
    return "gfx1250" in torch.cuda.get_device_properties(0).gcnArchName


pytestmark = pytest.mark.skipif(
    not _gfx1250(), reason="the persistent norm-residual kernel serves gfx1250 only"
)


def _modules():
    from sglang.srt.rocm_muse_spark import fused_norm_residual as fnr
    from sglang.srt.rocm_muse_spark import fused_norm_residual_persist as persist

    return fnr, persist


def _boundary(kind: str, layer_idx: int = 3, final: bool = False):
    """The op as ``MuseSpark1xDecoderLayer`` / ``MuseSpark1xModel`` build it (config eps, gain centers)."""
    from sglang.srt.rocm_muse_spark.fused_norm_residual import (
        FusedPostNormResidualPreNorm,
    )
    from sglang.srt.rocm_muse_spark.layers import (
        MuseSpark1xNormPreservingResidualConnection,
        MuseSpark1xRMSNorm,
        MuseSpark1xRMSNormWithInputScale,
    )

    post_norm_eps, rms_norm_eps = 1e-8, 1e-5
    if kind == "attn":
        post = MuseSpark1xRMSNorm(
            H,
            eps=post_norm_eps,
            has_weight=False,
            is_post_norm=True,
            zero_centered_gamma=True,
            post_norm_gain_center_type="one",
        )
        pre = MuseSpark1xRMSNorm(
            H,
            eps=rms_norm_eps,
            has_weight=True,
            zero_centered_gamma=True,
            residual_id=2 * layer_idx + 2,
        )
    else:
        post = MuseSpark1xRMSNormWithInputScale(
            H,
            eps=post_norm_eps,
            has_weight=True,
            is_post_norm=True,
            zero_centered_gamma=True,
            post_norm_gain_center_type="one",
            residual_id=2 * layer_idx + 1,
        )
        pre = (
            MuseSpark1xRMSNorm(
                H,
                eps=rms_norm_eps,
                has_weight=True,
                zero_centered_gamma=True,
                output_norm_gain_center_type="zero",
                residual_id=-1,
            )
            if final
            else MuseSpark1xRMSNorm(
                H,
                eps=rms_norm_eps,
                has_weight=True,
                zero_centered_gamma=True,
                residual_id=2 * (layer_idx + 1) + 1,
            )
        )
    gate = MuseSpark1xNormPreservingResidualConnection(H, temperature=0.3)
    g = torch.Generator(device="cuda").manual_seed(layer_idx)
    with torch.no_grad():
        for mod in (post, pre):
            if mod.weight is not None:
                mod.weight.copy_(0.1 * torch.randn(H, generator=g, device="cuda"))
        gate.gate.copy_(torch.randn(gate.gate.numel(), generator=g, device="cuda"))
    for mod in (post, gate, pre):
        mod.to("cuda")
    gate.precompute_coefficients()
    return FusedPostNormResidualPreNorm(post, gate, pre)


def _inputs(m: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    branch = (4 * torch.randn(m, H, generator=g, device="cuda")).to(torch.bfloat16)
    stream = 2 * torch.randn(m, H, generator=g, device="cuda")
    return stream, branch


def _stock(fnr, persist, monkeypatch, op, *args, **kwargs):
    """``forward_triton`` with the persistent form refused: the stock launch."""
    with monkeypatch.context() as mp:
        mp.setattr(persist, "serves", lambda *a, **k: False)
        return op.forward_triton(*args, **kwargs)


def _persistent(fnr, persist, monkeypatch, op, *args, **kwargs):
    """``forward_triton`` with the switch forced on; asserts the persistent launch ran."""
    calls = []
    launch = persist.forward

    def counting(*a, **k):
        calls.append(1)
        return launch(*a, **k)

    with monkeypatch.context() as mp:
        mp.setattr(persist, "_enabled", lambda: True)
        mp.setattr(persist, "forward", counting)
        res = op.forward_triton(*args, **kwargs)
    assert len(calls) == 1, "forward_triton did not take the persistent launch"
    return res


def _assert_bitwise(got, ref):
    assert len(got) == len(ref)
    for i, (x, y) in enumerate(zip(got, ref)):
        if x is None or y is None:
            assert x is None and y is None, f"output {i}: {x is None} vs {y is None}"
            continue
        assert x.dtype == y.dtype and x.shape == y.shape, f"output {i}"
        if not torch.equal(x, y):
            diff = (x.float() - y.float()).abs()
            pytest.fail(
                f"output {i} ({x.dtype}, {tuple(x.shape)}) is not bitwise the stock "
                f"kernel: {int((diff != 0).sum())} elements differ, max abs diff "
                f"{diff.max().item():.3e}"
            )


# (boundary, router_dtype, pre_norm_dtype): the attention boundary with / without the fp32 router copy, the FFN
# boundary with the fp32 pre-norm input and, as the last layer's, the bf16 one.
_CASES = [
    ("attn", None, None),
    ("attn", torch.float32, None),
    ("ffn", None, None),
    ("ffn", None, torch.bfloat16),
]


@pytest.mark.parametrize("rows", [2048, 16384])
@pytest.mark.parametrize("kind, router_dtype, pre_norm_dtype", _CASES)
def test_persistent_matches_stock_bitwise(
    monkeypatch, rows, kind, router_dtype, pre_norm_dtype
):
    fnr, persist = _modules()
    op = _boundary(kind, final=pre_norm_dtype is torch.bfloat16)
    stream, branch = _inputs(rows, rows)
    args = (stream, branch, torch.bfloat16, router_dtype)
    kwargs = {"pre_norm_dtype": pre_norm_dtype}
    ref = _stock(fnr, persist, monkeypatch, op, *args, **kwargs)
    got = _persistent(fnr, persist, monkeypatch, op, *args, **kwargs)
    _assert_bitwise(got, ref)


@pytest.mark.parametrize("rows", [2048, 16384])
@pytest.mark.parametrize("kind, router_dtype, pre_norm_dtype", _CASES)
def test_persistent_matches_torch_reference(
    monkeypatch, rows, kind, router_dtype, pre_norm_dtype
):
    fnr, persist = _modules()
    op = _boundary(kind, final=pre_norm_dtype is torch.bfloat16)
    stream, branch = _inputs(rows, rows + 1)
    args = (stream, branch, torch.bfloat16, router_dtype)
    kwargs = {"pre_norm_dtype": pre_norm_dtype}
    ref = op.forward_native(*args, **kwargs)
    stock = _stock(fnr, persist, monkeypatch, op, *args, **kwargs)
    got = _persistent(fnr, persist, monkeypatch, op, *args, **kwargs)
    assert len(got) == len(ref) == len(stock)
    for i, (g, s, r) in enumerate(zip(got, stock, ref)):
        if r is None:
            assert g is None and s is None, f"output {i}"
            continue
        g, s, r = g.float(), s.float(), r.float()
        # bf16-resolution tolerance: the outputs are bf16, or (the new stream) sums
        # of terms the kernel rounds to bf16 like the modules do, so a 1-ulp
        # rounding flip near a cancellation is a real but harmless difference.
        # Those flips must be the stock kernel's flips, elementwise, and rare.
        tol = 1e-2 + 2**-7 * r.abs()
        bad_got = (g - r).abs() > tol
        bad_stock = (s - r).abs() > tol
        assert torch.equal(bad_got, bad_stock), (
            f"output {i}: the persistent kernel differs from the torch reference at "
            f"{int(bad_got.sum())} elements, the stock kernel at {int(bad_stock.sum())}"
        )
        rate = bad_stock.float().mean().item()
        assert rate < 1e-3, f"output {i}: {rate:.2e} of the elements beyond tol"
        assert torch.isfinite(g).all(), f"output {i}: non-finite values"


def test_persistent_grid_and_odd_rows(monkeypatch):
    """Row counts that do not divide the persistent grid, around MIN_ROWS."""
    fnr, persist = _modules()
    op = _boundary("attn")
    for rows in (512, 513, 1000, 2047):
        stream, branch = _inputs(rows, rows)
        ref = _stock(fnr, persist, monkeypatch, op, stream, branch, torch.bfloat16)
        got = _persistent(fnr, persist, monkeypatch, op, stream, branch, torch.bfloat16)
        _assert_bitwise(got, ref)


def test_unserved_calls_keep_stock_launch(monkeypatch):
    """Rows below MIN_ROWS, the FP8 copy and a bf16 router copy refuse the persistent form."""
    fnr, persist = _modules()
    op = _boundary("ffn")
    monkeypatch.setattr(persist, "_enabled", lambda: True)
    monkeypatch.setattr(persist, "MIN_ROWS", 512)
    min_rows = 512
    assert persist.serves(op, min_rows, H, None, False)
    assert not persist.serves(op, min_rows - 1, H, None, False)
    assert not persist.serves(op, 2048, H, None, True)
    assert not persist.serves(op, 2048, H, torch.bfloat16, False)
    assert not persist.serves(op, 2048, H - 8, None, False)
    # The FP8 path still runs end to end through the stock kernel.
    stream, branch = _inputs(2048, 7)
    out = op.forward_triton(stream, branch, torch.bfloat16, fp8_out=True)
    assert len(out) == 5 and out[3].dtype == torch.float8_e4m3fn


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
