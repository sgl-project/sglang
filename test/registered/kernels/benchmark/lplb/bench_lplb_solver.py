import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.lplb.cuda_solver import (
    count_local_logical_experts,
    solve_ipm,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)

# DSV4-Flash EP8 solve shape: 258 equality rows (num_logical + 1 slots per
# rank minus one free), 448 variables (7 replicas x 64 slots).
NC = 258
NV = 448
NUM_LOGICAL = 256


def _torch_count(counts, topk_ids, bound=None):
    # Pre-fusion composition this benchmark replaces: 8 torch ops.
    ids = topk_ids.to(torch.int64)
    if bound is not None:
        rows = torch.arange(ids.shape[0], dtype=bound.dtype, device=ids.device)
        ids = ids.masked_fill((rows >= bound).unsqueeze(1), -1)
    ids = torch.where(ids >= 0, ids, NUM_LOGICAL).reshape(-1)
    counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))


def _count_inputs(num_tokens):
    topk_ids = torch.randint(
        0, NUM_LOGICAL, (num_tokens, 8), dtype=torch.int32, device="cuda"
    )
    bound = torch.tensor(num_tokens, dtype=torch.int32, device="cuda")
    counts = torch.zeros(NUM_LOGICAL + 1, dtype=torch.int32, device="cuda")
    return counts, topk_ids, bound


@marker.parametrize("num_tokens", [16, 256, 2048, 16384], [256, 2048])
@marker.benchmark("impl", ["torch_chain", "fused"])
def benchmark(num_tokens: int, impl: str):
    counts, topk_ids, bound = _count_inputs(num_tokens)
    fn = _torch_count if impl == "torch_chain" else count_local_logical_experts
    return marker.do_bench(
        fn,
        input_args=(counts, topk_ids, bound),
        memory_args=None,
    )


def _ipm_inputs():
    A = torch.rand(NC, NV, dtype=torch.float32, device="cuda") + 0.1
    b = torch.full((NC,), 1.0, dtype=torch.float32, device="cuda")
    c = torch.rand(NV, dtype=torch.float32, device="cuda")
    result = torch.empty(NV, dtype=torch.float32, device="cuda")
    return A, b, c, result


@marker.parametrize("variant", ["solve_ipm"])
@marker.benchmark("impl", ["preallocated"])
def benchmark_solve_ipm(variant: str, impl: str):
    A, b, c, result = _ipm_inputs()
    return marker.do_bench(
        solve_ipm,
        input_args=(A, b, c),
        input_kwargs=dict(num_iters=5, result=result),
        memory_args=None,
    )


if __name__ == "__main__":
    benchmark.run()
    benchmark_solve_ipm.run()
