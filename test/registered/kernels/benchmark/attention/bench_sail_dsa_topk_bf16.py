import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.dsa.sail.topk import topk_prefill_bf16
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


def _sail(scores, starts, ends, table, out, cu_q):
    topk_prefill_bf16(scores, starts, ends, table, out, 64)


def _torch(scores, starts, ends, table, out, cu_q):
    # All benchmark rows have the same window starting at column 3.
    raw = scores[:, 3:].topk(out.shape[1], dim=-1).indices
    out.copy_(torch.gather(table, 1, raw // 64) * 64 + raw % 64)


def _aot(scores, starts, ends, table, out, cu_q):
    from sgl_kernel import fast_topk_transform_fused

    offsets = torch.arange(64, dtype=torch.int32, device=table.device)
    wide_table = (table[:, :, None] * 64 + offsets).flatten(1)
    out.copy_(
        fast_topk_transform_fused(
            scores.float(),
            ends - starts,
            wide_table,
            cu_q,
            out.shape[1],
            row_starts=starts,
        )
    )


_PROVIDERS = {"sail": _sail, "torch": _torch, "aot_fp32": _aot}


@marker.parametrize("rows", [1, 32, 128], [32])
@marker.parametrize("length", [16384, 32768, 65536], [32768])
@marker.parametrize("topk", [2048], [2048])
@marker.benchmark("provider", ["sail", "torch", "aot_fp32"])
def benchmark(rows, length, topk, provider):
    scores = torch.randn(rows, length + 3, dtype=torch.bfloat16, device="cuda")
    starts = torch.full((rows,), 3, dtype=torch.int32, device="cuda")
    ends = torch.full_like(starts, length + 3)
    pages = (length + 63) // 64
    table = torch.arange(rows * pages, dtype=torch.int32, device="cuda").reshape(
        rows, pages
    )
    out = torch.empty(rows, topk, dtype=torch.int32, device="cuda")
    cu_q = torch.arange(rows + 1, dtype=torch.int32, device="cuda")
    # Pass every input/output tensor explicitly so marker rotates all graph buffers.
    return marker.do_bench(
        _PROVIDERS[provider],
        input_args=(scores, starts, ends, table, out, cu_q),
        memory_output=None,
    )


if __name__ == "__main__":
    benchmark.run()
