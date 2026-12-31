"""Every row-major launch of bf16_tiled_small_m_gemm fits gfx942's 64 KB LDS: compiled
offline, no GPU needed. Muse Spark's default prefill graphs run these launches while the
server starts, so one that does not fit stops it before the first request."""

import inspect
import sys
from types import SimpleNamespace

import pytest
import torch
import triton
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from sglang.kernels.ops.gemm import bf16_tiled_small_m_gemm as gemm
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    "amd" not in backends, reason="Triton was built without the AMD backend"
)

LDS_BYTES = 64 * 1024


@pytest.fixture(autouse=True)
def gfx942(monkeypatch):
    monkeypatch.delenv("TRITON_HIP_USE_ASYNC_COPY", raising=False)
    arch = SimpleNamespace(hip=SimpleNamespace(gcn_arch="gfx942"))
    monkeypatch.setattr(gemm, "current_arch", lambda: arch)
    monkeypatch.setattr(gemm, "_rowmajor_stages", gemm._rowmajor_stages.__wrapped__)
    # Fake the device below lds_layout, in whichever module defines the helper.
    helper = inspect.getmodule(gemm.fit_num_stages)
    monkeypatch.setattr(helper, "_is_hip", True)
    monkeypatch.setattr(helper, "lds_layout", helper.lds_layout.__wrapped__)
    props = {"max_shared_mem": LDS_BYTES, "arch": "gfx942"}
    utils = SimpleNamespace(get_device_properties=lambda device: props)
    driver = SimpleNamespace(active=SimpleNamespace(utils=utils))
    monkeypatch.setattr(triton.runtime, "driver", driver)


def _lds_bytes(n, k, bm, stages):
    bn, bk, sk, warps, _ = gemm.ROW_MAJOR[(n, k, bm)]
    signature = {"X": "*bf16", "W": "*bf16", "P": "*bf16" if sk == 1 else "*fp32"}
    signature["M"] = "i32"
    constexprs = dict(N=n, K=k, BM=bm, BN=bn, BK=bk, SK=sk)
    constexprs["ROT"] = gemm.ROW_MAJOR_ROT.get((n, k, bm), 0)
    signature |= dict.fromkeys(constexprs, "constexpr")
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(3)}
    return triton.compile(
        ASTSource(gemm._rowmajor_partial, signature, constexprs, attrs),
        target=GPUTarget("hip", "gfx942", 64),
        options=dict(num_warps=warps, num_stages=stages, matrix_instr_nonkdim=16),
    ).metadata.shared


@pytest.mark.parametrize("launch", gemm.ROW_MAJOR, ids=str)
def test_launch_fits_gfx942_lds(launch):
    stages = gemm._rowmajor_stages(*launch, torch.device("cuda", 0))
    assert _lds_bytes(*launch, stages) <= LDS_BYTES


# The joint router / pooler at 33-128 rows, three stages in the table.
@pytest.mark.parametrize("bm", [64, 128])
def test_tuned_stages_overflow_gfx942_lds(bm):
    launch = (4608, 8192, bm)
    assert _lds_bytes(*launch, gemm.ROW_MAJOR[launch][4]) > LDS_BYTES


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
