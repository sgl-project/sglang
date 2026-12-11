"""gfx950 TLX FP8 GEMM (``gemm.tlx.mm_fp8``, the vendored ``tlx.ops.mm_fp8`` that replaces aiter's CK ``gemm_a8w8`` in
the FP8 prefill projections): ``(a @ b.T) * a_scale[:, None] * b_scale[None, :]`` to BF16 rounding of an FP32
reference, at the Muse TP8 prefill shards (QKV + gate, O, pooler, unpooler) and at row counts that are not a multiple of
256, which take the kernel's leftover-row paths (ride-along rows or a tail launch)."""

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd-mi35x")

if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("gfx950 only", allow_module_level=True)
pytest.importorskip("triton.language.extra.tlx")

from sglang.kernels.ops.gemm.tlx import mm_fp8, mm_fp8_supported  # noqa: E402

_F8 = torch.float8_e4m3fn


@pytest.mark.parametrize(
    "m,n,k",
    [
        (2048, 18432, 8192),
        (2048, 8192, 8192),
        (2048, 4096, 8192),
        (2048, 8192, 4096),
        (1100, 8192, 8192),
        (2055, 4096, 8192),
        (444, 8192, 4096),
    ],
)
def test_matches_fp32_reference(m, n, k):
    g = torch.Generator(device="cuda").manual_seed(m + n + k)
    a = (torch.randn(m, k, device="cuda", generator=g) * 2).to(_F8)
    b = (torch.randn(n, k, device="cuda", generator=g) * 2).to(_F8)
    sa = torch.rand(m, 1, device="cuda", generator=g) * 0.02 + 0.001
    sb = torch.rand(n, 1, device="cuda", generator=g) * 0.02 + 0.001
    assert mm_fp8_supported(a, b)
    out = mm_fp8(a, sa, b, sb)
    ref = (a.float() @ b.float().T) * sa * sb.T
    assert out.dtype == torch.bfloat16 and out.shape == (m, n)
    # BF16 output rounding: ~2^-9 relative per element, ~1.6e-3 relative L2 on these inputs.
    rel = ((out.float() - ref).norm() / ref.norm()).item()
    assert rel < 3e-3, rel
    assert not out.isnan().any()


def _small_m_cases():
    from sglang.kernels.ops.gemm.fp8_prefill_gemm import _TLX_SMALL_M

    cases, first = [], 129
    for (n, k), table in _TLX_SMALL_M.items():
        first = 129
        for last, tile in table:
            if tile is not None:
                cases.append((min(last, first + 37), n, k, tile))
            first = last + 1
    return cases


@pytest.mark.parametrize("m,n,k,tile", _small_m_cases())
def test_small_m_tiles_into_row_block(m, n, k, tile):
    """The measured simple-kernel tiles fp8_prefill_gemm uses below 1024 rows, written into a row block of a larger
    output (the Ulysses O projection's ``out``)."""
    from sglang.kernels.ops.gemm.tlx_mm_fp8 import Config

    g = torch.Generator(device="cuda").manual_seed(m + n + k)
    a = (torch.randn(m, k, device="cuda", generator=g) * 2).to(_F8)
    b = (torch.randn(n, k, device="cuda", generator=g) * 2).to(_F8)
    sa = torch.rand(m, device="cuda", generator=g) * 0.02 + 0.001
    sb = torch.rand(n, device="cuda", generator=g) * 0.02 + 0.001
    big = torch.full((m + 8, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    out = mm_fp8(a, sa, b, sb, out=big[4 : 4 + m], config=Config(*tile, 1))
    assert out.data_ptr() == big[4].data_ptr()
    ref = (a.float() @ b.float().T) * sa[:, None] * sb[None, :]
    rel = ((out.float() - ref).norm() / ref.norm()).item()
    assert rel < 3e-3, rel
    assert big[:4].isnan().all() and big[4 + m :].isnan().all()


def test_rejects_k_not_multiple_of_128():
    a = torch.zeros(256, 192, device="cuda").to(_F8)
    b = torch.zeros(256, 192, device="cuda").to(_F8)
    assert not mm_fp8_supported(a, b)
