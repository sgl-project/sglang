"""The prefill bf16x3 router kernel fits the LDS of every ROCm target it launches on:
compiled offline for gfx942 (64 KB) and gfx950 (160 KB), no GPU needed."""

import inspect
import sys
from types import SimpleNamespace

import pytest
import torch
import triton
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from sglang.kernels.ops.gemm import router_gemm_fp32 as router
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    "amd" not in backends, reason="Triton was built without the AMD backend"
)

LDS_BYTES = {"gfx942": 64 * 1024, "gfx950": 160 * 1024}
DEVICE = torch.device("cuda", 0)


@pytest.fixture
def arch(monkeypatch, request):
    monkeypatch.delenv("TRITON_HIP_USE_ASYNC_COPY", raising=False)
    # Fake the device below lds_layout, in whichever module defines the helper.
    helper = inspect.getmodule(router.fit_num_stages)
    monkeypatch.setattr(helper, "_is_hip", True)
    monkeypatch.setattr(helper, "lds_layout", helper.lds_layout.__wrapped__)
    props = {"max_shared_mem": LDS_BYTES[request.param], "arch": request.param}
    utils = SimpleNamespace(get_device_properties=lambda device: props)
    driver = SimpleNamespace(active=SimpleNamespace(utils=utils))
    monkeypatch.setattr(triton.runtime, "driver", driver)
    return request.param


def _compile_partial(arch, num_stages):
    bm, bn, bk, sk, warps, _ = router.PREFILL_BF16X3_CONFIG
    signature = {"X": "*bf16", "W3": "*bf16", "P": "*fp32", "M": "i32"}
    signature |= dict.fromkeys(
        ["N", "K", "BLOCK_M", "BLOCK_N", "BLOCK_K", "SPLIT_K"], "constexpr"
    )
    # Muse Spark's router: K=8192 hidden, N=256 experts.
    constexprs = {
        "N": 256,
        "K": 8192,
        "BLOCK_M": bm,
        "BLOCK_N": bn,
        "BLOCK_K": bk,
        "SPLIT_K": sk,
    }
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(3)}
    return triton.compile(
        ASTSource(router._router_partial_bf16x3, signature, constexprs, attrs),
        target=GPUTarget("hip", arch, 64),
        options={"num_warps": warps, "num_stages": num_stages},
    ).metadata.shared


@pytest.mark.parametrize("arch", list(LDS_BYTES), indirect=True)
def test_bf16x3_partial_fits_lds(arch):
    num_stages = router._bf16x3_stages(DEVICE)
    assert num_stages == (2 if arch == "gfx942" else 3)
    shared = _compile_partial(arch, num_stages)
    assert shared <= LDS_BYTES[arch], (num_stages, shared)


@pytest.mark.parametrize("arch", ["gfx942"], indirect=True)
def test_bf16x3_partial_overflows_gfx942_at_three_stages(arch):
    assert _compile_partial(arch, 3) > LDS_BYTES[arch]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
