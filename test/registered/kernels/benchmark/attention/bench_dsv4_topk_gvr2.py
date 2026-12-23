"""DeepSeek-V4 C4 decode top-k (k = 512, paged, 1M-token score buffer, as CUDA
graph decode passes it): the v2 kernels with their per-step plan vs FlashInfer's
gvr_2. Re-tune ``select_topk_v2_gvr2`` with this, and check it on real indexer
scores: random scores understate gvr_2's sampling misses."""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.dsv4.topk import (
    plan_topk_v2,
    topk_transform_paged_v2,
    topk_v2_supports_gvr2,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="nightly", runner_config="4-gpu-b200")

PAGE_SIZE = 64
FULL_WIDTH = 262144


def make_inputs(rows: int, max_len: int, fill: float):
    gen = torch.Generator(device="cuda").manual_seed(rows * 7 + max_len)
    if fill >= 0.5:
        # lengths spread over [(2 * fill - 1) * max_len, max_len]: mean fill * max_len
        low = max(1, int((2 * fill - 1) * max_len))
        lens = torch.randint(low, max_len + 1, (rows,), generator=gen, device="cuda")
    else:
        # a few rows of max_len among rows of max_len / 16: mean about fill * max_len
        lens = torch.full((rows,), max(1, max_len // 16), device="cuda")
        lens[: max(1, round(rows * (fill - 1 / 16) / (15 / 16)))] = max_len
    lens = lens.int()
    scores = torch.randn(rows, FULL_WIDTH, generator=gen, device="cuda")
    page_table = torch.stack(
        [
            torch.randperm(FULL_WIDTH // PAGE_SIZE, generator=gen, device="cuda")
            for _ in range(rows)
        ]
    ).int()
    out = torch.empty(rows, 512, dtype=torch.int32, device="cuda")
    return scores, lens, page_table, out


@marker.parametrize("rows", [33, 34, 48, 64, 96, 128, 192, 256], [64, 128])
@marker.parametrize(
    "max_len", [4096, 8192, 16384, 32768, 65536, 131072, 262144], [131072]
)
@marker.parametrize("fill", [0.3, 0.5, 1.0], [1.0])
@marker.benchmark("impl", ["v2", "gvr2"])
def benchmark(rows: int, max_len: int, fill: float, impl: str):
    if impl == "gvr2" and not topk_v2_supports_gvr2():
        # use_gvr2 would run v2 here
        marker.skip("FlashInfer gvr_2 is unavailable (sm_100, _GVR2_MIN_FLASHINFER)")
    scores, lens, page_table, out = make_inputs(rows, max_len, fill)
    # decode builds the v2 plan once per step for every C4 layer
    plan = plan_topk_v2(lens) if impl == "v2" else None

    def fn(scores, lens, page_table, out):
        topk_transform_paged_v2(
            scores, lens, page_table, out, PAGE_SIZE, plan, use_gvr2=impl == "gvr2"
        )

    return marker.do_bench(
        fn,
        input_args=(scores, lens, page_table, out),
        memory_args=(scores[:, :max_len],),
        memory_output=(out,),
    )


if __name__ == "__main__":
    benchmark.run()
