"""gfx950 split-K LM-head GEMV (``lmhead_splitk_fp32.gfx950_lmhead``, used for the Muse LM head and the DFlash candidate
projection at 1-64 rows): FP32 accumulation over every K split and the masked tail of an N that no power-of-two tile
divides (25256 columns per TP8 rank), against an FP32 reference, for each row bucket's config and both output dtypes;
and the shapes ``gfx950_applies`` must reject."""

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("gfx950 only", allow_module_level=True)

from sglang.kernels.ops.gemm.lmhead_splitk_fp32 import (  # noqa: E402
    gfx950_applies,
    gfx950_lmhead,
)

_N, _K = 25256, 8192


@pytest.mark.parametrize("rows", [1, 8, 16, 24, 32, 64])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_matches_fp32_reference(rows, out_dtype):
    g = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn(rows, _K, device="cuda", generator=g).bfloat16()
    w = (torch.randn(_N, _K, device="cuda", generator=g) * 0.02).bfloat16()
    assert gfx950_applies(x, w)
    y = gfx950_lmhead(x, w, out_dtype=out_dtype)
    ref = x.float() @ w.float().T
    assert y.dtype == out_dtype and y.shape == (rows, _N)
    tol = 1e-5 if out_dtype == torch.float32 else 4e-3
    assert ((y.float() - ref).norm() / ref.norm()).item() < tol
    # The last, partial column tile is written and not left uninitialized.
    assert torch.allclose(y[:, -8:].float(), ref[:, -8:], rtol=tol * 10, atol=tol * 10)


def test_rejects():
    w = torch.zeros(_N, _K, device="cuda", dtype=torch.bfloat16)
    assert not gfx950_applies(
        torch.zeros(65, _K, device="cuda", dtype=torch.bfloat16), w
    )
    assert not gfx950_applies(
        torch.zeros(8, _K, device="cuda", dtype=torch.float16), w.half()
    )
    assert not gfx950_applies(
        torch.zeros(8, 8000, device="cuda", dtype=torch.bfloat16),
        w[:, :8000].contiguous(),
    )


@pytest.mark.parametrize("n,k", [(1280, 8192), (1024, 40960), (256, 8192)])
@pytest.mark.parametrize("rows", [1, 3, 8, 13, 24, 33, 48])
def test_draft_splitk_matches_fp32_reference(n, k, rows):
    """The DFlash draft's decode GEMMs on their measured tiles (DRAFT_SPLITK), BF16 out, into a row block of a larger
    output (the fc writes straight into the column gather's staging view)."""
    from sglang.kernels.ops.gemm.lmhead_splitk_fp32 import (
        draft_splitk,
        draft_splitk_applies,
    )

    g = torch.Generator(device="cuda").manual_seed(rows + n)
    x = torch.randn(rows, k, device="cuda", generator=g).bfloat16()
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.02).bfloat16()
    assert draft_splitk_applies(x, w)
    big = torch.full((rows + 2, n), float("nan"), device="cuda", dtype=torch.bfloat16)
    y = draft_splitk(x, w, out=big[1 : rows + 1])
    assert y.data_ptr() == big[1].data_ptr()
    ref = x.float() @ w.float().T
    assert ((y.float() - ref).norm() / ref.norm()).item() < 4e-3
    assert big[0].isnan().all() and big[rows + 1].isnan().all()
    assert not draft_splitk_applies(
        torch.zeros(65, k, device="cuda", dtype=torch.bfloat16), w
    )
