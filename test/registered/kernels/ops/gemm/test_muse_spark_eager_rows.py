"""Muse Spark's small-row kernels on AMD GPUs: an eager prefill of a new row count compiles nothing, and gives the
outputs of the launch a captured graph replays, which has the row count compiled in.

One GPU: python3 -m pytest -q test/registered/kernels/ops/gemm/test_muse_spark_eager_rows.py
"""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    not (torch.version.hip and torch.cuda.is_available()), reason="needs an AMD GPU"
)

HIDDEN, POOLED, EXPERTS = 8192, 4096, 256


def _randn(*shape, dtype=torch.bfloat16, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed + sum(shape))
    return torch.randn(shape, device="cuda", dtype=torch.float32, generator=g).to(dtype)


def _joint_finish(m):
    from sglang.kernels.ops.moe.router_pooler_topk import _joint_finish

    partial = _randn(4, m, POOLED + 2 * EXPERTS, dtype=torch.float32)
    bias, norm = _randn(EXPERTS, dtype=torch.float32), _randn(POOLED)
    return lambda: _joint_finish(partial, 4, m, bias, norm, 1.7, 2.5, 1e-6, None)


def _router_pooler(m):
    from sglang.kernels.ops.moe.router_pooler_topk import router_pooler_topk

    x, router = _randn(m, HIDDEN), _randn(HIDDEN, EXPERTS, dtype=torch.float32)
    pooler, bias = _randn(POOLED, HIDDEN), _randn(EXPERTS, dtype=torch.float32)
    norm = _randn(POOLED)
    return lambda: router_pooler_topk(x, router, pooler, bias, norm, 0.02, 2.5, 1e-6)


def _unpool(m):
    from sglang.kernels.ops.gemm.unpool_gemm_norm_residual import (
        unpool_gemm_norm_residual,
    )

    x, weight = _randn(m, POOLED), _randn(HIDDEN, POOLED)
    stream = _randn(m, HIDDEN, dtype=torch.float32)
    post, pre = _randn(HIDDEN), _randn(HIDDEN, seed=1)
    alpha, beta = (_randn(HIDDEN, dtype=torch.float32, seed=s) for s in (2, 3))
    return lambda: unpool_gemm_norm_residual(
        x, weight, stream, post, pre, alpha, beta, 1e-6, 1e-6
    )


CASES = [
    (_joint_finish, (1, 3, 9, 16, 17, 31, 85, 128)),
    (_router_pooler, (1, 3, 8, 9, 15, 16)),
    (_unpool, (1, 3, 9, 16, 17, 31, 48, 64)),
]


def _variants():
    from sglang.kernels.ops.gemm import bf16_splitk_gemm, unpool_gemm_norm_residual
    from sglang.kernels.ops.moe import router_pooler_topk

    kernels = (
        bf16_splitk_gemm._dense_partial,
        unpool_gemm_norm_residual._unpool_reduce_boundary,
        router_pooler_topk._joint_epilogue,
        router_pooler_topk._route_preproject_epilogue,
    )
    device = torch.cuda.current_device()
    return [len(kernel.device_caches[device][0]) for kernel in kernels]


@pytest.mark.parametrize("case,rows", CASES)
def test_a_new_eager_row_count_does_not_compile_a_kernel(case, rows):
    case(rows[1])()
    built = _variants()
    for m in rows:
        case(m)()
    assert _variants() == built


@pytest.mark.parametrize("case,rows", CASES)
def test_eager_and_captured_launches_give_the_same_bits(case, rows):
    for m in rows:
        run = case(m)
        eager = run()
        before = _variants()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
        assert _variants() != before  # the row count was compiled in
        graph.replay()
        torch.cuda.synchronize()
        for name, a, b in zip(("first", "second", "third"), eager, captured):
            assert torch.equal(a, b), f"{name} output differs at {m} rows"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
