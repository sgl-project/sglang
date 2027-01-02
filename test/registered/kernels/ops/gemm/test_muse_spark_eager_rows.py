"""Muse Spark's small-row kernels on AMD GPUs: an eager prefill of a new row count does not rebuild them, and gives the
outputs of the launch a captured graph replays, which has the row count compiled in.

One GPU: python3 -m pytest -q test/registered/kernels/ops/gemm/test_muse_spark_eager_rows.py
"""

import sys
from collections import defaultdict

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


# (launch, row counts, how many of _kernels() it runs)
CASES = [
    (_joint_finish, (1, 3, 9, 16, 17, 31, 85, 128), 1),
    (_router_pooler, (1, 3, 8, 9, 15, 16), 2),
    (_router_pooler, (17, 25, 32, 48, 64), 1),  # the pooler GEMM is another kernel
    (_unpool, (1, 3, 9, 16, 17, 31, 48, 64), 2),
]


def _kernels():
    from sglang.kernels.ops.gemm import bf16_splitk_gemm, unpool_gemm_norm_residual
    from sglang.kernels.ops.moe import router_pooler_topk

    return (
        bf16_splitk_gemm._dense_partial,
        unpool_gemm_norm_residual._unpool_reduce_boundary,
        router_pooler_topk._joint_epilogue,
        router_pooler_topk._route_preproject_epilogue,
    )


@pytest.fixture(autouse=True)
def _no_built_kernels(monkeypatch):
    for kernel in _kernels():
        monkeypatch.setattr(kernel, "device_caches", defaultdict(kernel.create_binder))


def _num_built():
    # device_caches[device][0] holds the kernels Triton built for that device
    device = torch.cuda.current_device()
    return sum(len(kernel.device_caches[device][0]) for kernel in _kernels())


@pytest.mark.parametrize("case,rows,num_kernels", CASES)
def test_a_new_eager_row_count_does_not_compile_a_kernel(case, rows, num_kernels):
    case(rows[1])()
    assert _num_built() == num_kernels
    for m in rows:
        case(m)()
    assert _num_built() == num_kernels


@pytest.mark.parametrize("case,rows,num_kernels", CASES)
def test_eager_and_captured_launches_give_the_same_bits(case, rows, num_kernels):
    for m in rows:
        run = case(m)
        eager = run()
        before = _num_built()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
        # each kernel was built with the row count compiled in
        assert _num_built() == before + num_kernels
        graph.replay()
        torch.cuda.synchronize()
        for i, (a, b) in enumerate(zip(eager, captured, strict=True)):
            same = torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            assert same, f"output {i} differs at {m} rows"


@pytest.mark.parametrize(
    "case,m",
    [(_joint_finish, 16), (_router_pooler, 9), (_router_pooler, 25), (_unpool, 9)],
)
def test_a_compiled_launch_is_one_graph_from_warmup_to_capture(case, m):
    """--enable-torch-compile: two warmups and the capture run the compiled forward. It must trace without a graph
    break, and the capture must not compile it again."""
    compiled = []

    def backend(graph_module, example_inputs):
        compiled.append(graph_module)
        return graph_module

    torch.compiler.reset()
    launch = case(m)
    eager = launch()
    run = torch.compile(launch, backend=backend, fullgraph=True, dynamic=False)
    for _ in range(2):
        run()
    assert len(compiled) == 1
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    assert len(compiled) == 1
    graph.replay()
    torch.cuda.synchronize()
    for i, (a, b) in enumerate(zip(eager, captured, strict=True)):
        same = torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        assert same, f"output {i} differs"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
