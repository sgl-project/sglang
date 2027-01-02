"""Inkling2's extend short convolution on CUDA's tiled kernel (_sconv_prefill_kernel,
16 x 128 tiles, PDL where the arch supports it) against the row kernel, bitwise. The
residual epilogue is ROCm only: test_inkling2_sconv_tiled_rocm.py."""

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.inkling2_sconv import LENS, WIDTHS, check_against_row_kernel

# CUDA only: on ROCm this launch configuration (no SKIP_CACHE, 16 x 128) never runs.
register_cuda_ci(est_time=12, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")


@pytest.fixture(autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


@pytest.fixture
def sconv(monkeypatch):
    """The short-convolution module on CUDA's code path: as is on CUDA, emulated on
    ROCm (without PDL) for local runs."""
    from sglang.kernels.ops.mamba import inkling2_sconv as sconv

    if torch.version.hip is not None:
        monkeypatch.setattr(sconv, "_is_hip", False)
        monkeypatch.setattr(sconv, "is_arch_support_pdl", lambda: False)
    return sconv


@pytest.mark.parametrize("lens", LENS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("d, dynamic", WIDTHS)
def test_cuda_tiles_match_row_kernel(monkeypatch, sconv, lens, dtype, d, dynamic):
    """The tiled kernel at every batch size (below PREFILL_MIN_ROWS rows CUDA runs its
    JIT kernel instead) is bitwise the row kernel, with and without cached states."""
    if dynamic and dtype == torch.float32:
        pytest.skip("dynamic convolutions take BF16 inputs")
    monkeypatch.setattr(sconv, "PREFILL_MIN_ROWS", 0)
    check_against_row_kernel(sconv, lens, dtype, d, dynamic, epilogue=False)


@pytest.mark.parametrize("lens", [(8192, 8192), (6, 8, 30, 3, 2001)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("d, dynamic", WIDTHS)
def test_cuda_default_dispatch_matches_row_kernel(sconv, lens, dtype, d, dynamic):
    """short_convolution's own dispatch for extend batches of PREFILL_MIN_ROWS rows or
    more (the tiled kernel) is bitwise the row kernel."""
    if dynamic and dtype == torch.float32:
        pytest.skip("dynamic convolutions take BF16 inputs")
    assert sum(lens) >= sconv.PREFILL_MIN_ROWS
    check_against_row_kernel(sconv, lens, dtype, d, dynamic, epilogue=False)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
