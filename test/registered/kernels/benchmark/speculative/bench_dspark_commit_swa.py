"""Compare warm DSpark SWA commit latency with and without slot specialization."""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.speculative.dspark.commit_swa import committed_swa_locations
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-b200"
)

# Odd widths can lose a vector store when the total slot count becomes dynamic.
# At width 6, batches 42 and 43 straddle the 256-slot block boundary.
CASES = [(3, 80), (5, 72)] + [
    (6, bs) for bs in (1, 2, 4, 8, 16, 32, 42, 43, 64, 72, 80, 96, 128, 256)
]


# Keep the original constexpr bound as a reference for the cost of a runtime mask.
@triton.jit
def _static_slots_kernel(
    LOC,
    MAP,
    LENS,
    OUT,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    MAP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(LENS + i // WIDTH, i < N, other=0)
    committed = (i < N) & (i % WIDTH < length)
    loc = tl.load(LOC + i, committed, other=0).to(tl.int64)
    loc = tl.where(loc < 0, loc + MAP_SIZE, loc)
    swa = tl.load(MAP + loc, committed, other=-1).to(tl.int32)
    tl.store(OUT + i, swa, i < N)


def _static_slots(loc, mapping, lens, width):
    out = torch.empty_like(loc, dtype=torch.int32)
    block = 256
    _static_slots_kernel[(triton.cdiv(loc.numel(), block),)](
        loc, mapping, lens, out, loc.numel(), width, mapping.numel(), block
    )
    return out


@marker.parametrize("width,bs", CASES)
@marker.benchmark("impl", ["static_slots", "dynamic_rows"], gate=["dynamic_rows"])
def benchmark(width: int, bs: int, impl: str):
    # Match the pool's int64 mapping, including the trailing entry for loc == -1.
    pool_size = 1 << 18
    mapping = torch.arange(pool_size + 1, dtype=torch.int64, device="cuda")
    mapping[-1] = -1
    gen = torch.Generator(device="cuda").manual_seed(0)
    starts = torch.randint(pool_size - width + 1, (bs, 1), device="cuda", generator=gen)
    loc = (starts + torch.arange(width, device="cuda")).flatten()
    lens = width - torch.arange(bs, device="cuda", dtype=torch.int32) % (width + 1)
    fn = _static_slots if impl == "static_slots" else committed_swa_locations
    return marker.do_bench(
        fn, input_args=(loc, mapping, lens, width), disable_log_bandwidth=True
    )


if __name__ == "__main__":
    benchmark.run()
