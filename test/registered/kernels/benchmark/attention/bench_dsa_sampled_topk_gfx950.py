import torch
from sgl_kernel import fast_topk_transform_fused

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.dsa.sampled_topk_hip import (
    SAMPLED_TOPK_K,
    dsa_sampled_topk_transform_fused,
)
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


@marker.parametrize(
    "rows,cols", [(64, 65536), (1024, 65536), (2048, 163840)], [(1024, 65536)]
)
@marker.parametrize("chunk", [False, True])
@marker.benchmark("provider", ["sgl_kernel", "sampled"], gate=["sampled"])
def benchmark(rows: int, cols: int, chunk: bool, provider: str):
    gen = torch.Generator(device="cuda").manual_seed(7)
    i32 = dict(device="cuda", dtype=torch.int32)
    scores = torch.randn((rows, cols), generator=gen, device="cuda").mul_(0.25)
    scores[:, :256] += 3
    scores[:, -1024:] += 2
    lengths = torch.full((rows,), cols, **i32)
    table = torch.randperm(2 * cols, generator=gen, **i32).view(2, cols)
    row_to_batch = (torch.arange(rows, **i32) >= rows // 2).int()
    cu = torch.tensor([0, rows // 2, rows], **i32)
    unit_cu = torch.arange(rows + 1, **i32)

    def run(scores, lengths, table, row_to_batch, cu, unit_cu):
        if provider == "sampled":
            return dsa_sampled_topk_transform_fused(
                scores,
                lengths,
                table,
                None if chunk else cu,
                SAMPLED_TOPK_K,
                row_to_batch=row_to_batch if chunk else None,
            )
        return fast_topk_transform_fused(
            scores,
            lengths,
            table[row_to_batch] if chunk else table,
            unit_cu if chunk else cu,
            SAMPLED_TOPK_K,
        )

    return marker.do_bench(
        run,
        input_args=(scores, lengths, table, row_to_batch, cu, unit_cu),
    )


if __name__ == "__main__":
    benchmark.run()
