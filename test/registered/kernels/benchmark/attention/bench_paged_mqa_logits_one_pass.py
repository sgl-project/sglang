"""Cold-L2 latency of the k-pool indexer's verify-row logits: DeepGEMM one row per request (the
default call), DeepGEMM with the request's rows as one next_n query, and the one-pass kernels.

Shapes: GLM-5.3 (32 index heads x 128, k-pool 4, 64-token pages), 6 verify rows (5 MTP steps);
``context_len`` is the pooled index length (a 2M-token context pools to 512k keys).
"""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=60, stage="base-b-kernel-benchmark", runner_config="1-gpu-b200"
)

HEADS, HEAD_DIM, PAGE, ROWS = 32, 128, 64, 6


def _inputs(context_len, batch):
    lens = [
        [context_len + 997 * b - ROWS + 1 + j for j in range(ROWS)]
        for b in range(batch)
    ]
    width = -(-max(r[-1] for r in lens) // PAGE) + 1
    num_pages = 2 * width * batch + 64
    kv = torch.empty(num_pages, PAGE * (HEAD_DIM + 4), dtype=torch.uint8, device="cuda")
    kv[:, : PAGE * HEAD_DIM] = (
        (torch.randn(num_pages, PAGE * HEAD_DIM, device="cuda") * 0.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    scales = torch.rand(num_pages, PAGE, device="cuda") + 0.5
    kv[:, PAGE * HEAD_DIM :] = scales.view(torch.uint8).view(num_pages, -1)
    perm = torch.randperm(num_pages, device="cuda").to(torch.int32)
    table = torch.stack([perm[b * width : (b + 1) * width] for b in range(batch)])
    q = torch.randn(batch, ROWS, HEADS, HEAD_DIM, device="cuda") * 0.5
    weights = torch.randn(batch * ROWS, HEADS, device="cuda")
    lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    kv = kv.view(num_pages, PAGE, 1, HEAD_DIM + 4)
    q = q.to(torch.float8_e4m3fn)
    return q, kv, weights, lens, table.contiguous(), width * PAGE


def measure(context_len, batch, provider):
    import deep_gemm

    from sglang.kernels.ops.attention.dsa.paged_mqa_logits_one_pass import (
        paged_mqa_logits_one_pass,
        paged_mqa_logits_one_pass_b1,
    )

    if provider == "one_pass_b1" and batch != 1:
        return None
    q, kv, weights, lens, table, max_len = _inputs(context_len, batch)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    if provider == "deepgemm_per_row":
        lens_1 = lens.view(-1, 1)
        meta = deep_gemm.get_paged_mqa_logits_metadata(lens_1, PAGE, sms)
        table_rows = table.repeat_interleave(ROWS, dim=0)
        q_rows = q.view(batch * ROWS, 1, HEADS, HEAD_DIM)
        fn = lambda q, kv, w: deep_gemm.fp8_paged_mqa_logits(
            q, kv, w, lens_1, table_rows, meta, max_len, clean_logits=False
        )
        args = (q_rows, kv, weights)
    else:
        meta = deep_gemm.get_paged_mqa_logits_metadata(lens, PAGE, sms)
        if provider == "deepgemm_next_n":
            fn = lambda q, kv, w: deep_gemm.fp8_paged_mqa_logits(
                q, kv, w, lens, table, meta, max_len, clean_logits=False
            )
        elif provider == "one_pass":
            fn = lambda q, kv, w: paged_mqa_logits_one_pass(
                q, kv, w, lens, table, meta, max_len
            )
        else:
            fn = lambda q, kv, w: paged_mqa_logits_one_pass_b1(
                q, kv, w, lens, table, max_len, prewait=False
            )
        args = (q, kv, weights)
    # Q, the index-K pool and the weights rotate: each layer reads its own pool once per step.
    return marker.do_bench(
        fn, input_args=args, graph_clone_args="all", disable_log_bandwidth=True
    )


@marker.parametrize(
    "context_len,batch",
    [(c, b) for c in (8192, 32768, 131072, 393216, 524288) for b in (1, 2)],
    [(32768, 1), (393216, 1)],
)
@marker.benchmark(
    "provider", ["deepgemm_per_row", "deepgemm_next_n", "one_pass", "one_pass_b1"]
)
def benchmark(context_len, batch, provider):
    return measure(context_len, batch, provider)


if __name__ == "__main__":
    benchmark.run()
