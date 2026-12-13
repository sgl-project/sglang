"""Benchmark: Triton decode and extend over each place a KV row can sit.

A static pool at page size 1 and 16, and the (page, token)-major columns of a
unified unit, take the kernels' flat path; the (page, layer)-major regions take
the paged one. Gated lines are the layouts that existed before paged views, so a
regression of today's pools shows there.
"""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(
    est_time=60, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
)
register_amd_ci(est_time=60, stage="base-a-jit-kernel-benchmark", runner_config="amd")

H_Q, H_KV, D, PAGE, MAX_KV_SPLITS = 32, 8, 128, 16, 16
ROW = H_KV * D
LAYOUTS = ["flat_p1", "flat_p16", "token_major", "layer_major"]
TODAY = ["flat_p1", "flat_p16", "token_major"]


def _kv_rows(tokens: int, layout: str):
    """``(k, v, page_size)``: the cache in ``layout``, values left unset."""
    pages = tokens // PAGE
    if layout in ("flat_p1", "flat_p16"):
        k = torch.empty(tokens, H_KV, D, dtype=torch.bfloat16, device="cuda")
        return k, torch.empty_like(k), 1 if layout == "flat_p1" else PAGE
    if layout == "token_major":
        entries = torch.empty(tokens, 2 * ROW + 32, dtype=torch.bfloat16, device="cuda")
        k = entries[:, :ROW].view(tokens, H_KV, D)
        return k, entries[:, ROW : 2 * ROW].view(tokens, H_KV, D), PAGE
    region = PAGE * ROW
    units = torch.empty(pages, 2 * region + 64, dtype=torch.bfloat16, device="cuda")
    shape = (pages, PAGE, H_KV, D)
    return (
        units[:, :region].view(shape),
        units[:, region : 2 * region].view(shape),
        PAGE,
    )


def _kv_indices(seq_lens: list[int]):
    """CSR rows of whole pages, each request's pages scattered over the pool."""
    total_pages = sum(seq_lens) // PAGE + 1
    page_ids = torch.randperm(total_pages - 1, device="cuda") + 1
    offsets = torch.arange(PAGE, device="cuda")
    rows = (page_ids[:, None] * PAGE + offsets).flatten()[: sum(seq_lens)]
    indptr = torch.zeros(len(seq_lens) + 1, dtype=torch.int32, device="cuda")
    indptr[1:] = torch.cumsum(torch.tensor(seq_lens, device="cuda"), 0)
    return indptr, rows.to(torch.int64), total_pages * PAGE


@marker.parametrize(
    "batch,seq",
    [(1, 4096), (1, 32768), (32, 4096), (32, 32768), (256, 4096)],
    [(1, 4096), (32, 4096)],
)
@marker.benchmark("layout", LAYOUTS, gate=TODAY)
def benchmark_decode(batch: int, seq: int, layout: str):
    kv_indptr, kv_indices, tokens = _kv_indices([seq] * batch)
    k, v, page_size = _kv_rows(tokens, layout)
    q = torch.randn(batch, H_Q, D, dtype=torch.bfloat16, device="cuda")
    o = torch.empty_like(q)
    logits = torch.empty(batch, H_Q, MAX_KV_SPLITS, D, device="cuda")
    lse = torch.empty(batch, H_Q, MAX_KV_SPLITS, device="cuda")
    splits = torch.full((batch,), MAX_KV_SPLITS, dtype=torch.int32, device="cuda")

    def decode(q, k, v, o):
        decode_attention_fwd(
            q, k, v, o, kv_indptr, kv_indices, logits, lse, splits,
            MAX_KV_SPLITS, D**-0.5, 1.0, 1.0, page_size=page_size,
        )  # fmt: skip

    return marker.do_bench(
        decode,
        input_args=(q, k, v, o),
        graph_clone_args=(0,),  # the cache is large; L2 cannot hold it
        disable_log_bandwidth=True,
    )


@marker.parametrize(
    "batch,prefix,extend",
    [(1, 4096, 512), (8, 4096, 512), (1, 32768, 2048)],
    [(1, 4096, 512)],
)
@marker.benchmark("layout", LAYOUTS, gate=TODAY)
def benchmark_extend(batch: int, prefix: int, extend: int, layout: str):
    kv_indptr, kv_indices, tokens = _kv_indices([prefix] * batch)
    k, v, page_size = _kv_rows(tokens, layout)
    num_extend = batch * extend
    qo_indptr = torch.arange(
        0, num_extend + 1, extend, dtype=torch.int32, device="cuda"
    )
    q = torch.randn(num_extend, H_Q, D, dtype=torch.bfloat16, device="cuda")
    k_extend = torch.randn(num_extend, H_KV, D, dtype=torch.bfloat16, device="cuda")
    v_extend = torch.randn_like(k_extend)
    o = torch.empty_like(q)

    def extend_fn(q, k_extend, v_extend, o, k, v):
        extend_attention_fwd(
            q, k_extend, v_extend, o, k, v, qo_indptr, kv_indptr, kv_indices,
            None, True, None, extend, 1.0, 1.0, page_size=page_size,
        )  # fmt: skip

    return marker.do_bench(
        extend_fn,
        input_args=(q, k_extend, v_extend, o, k, v),
        graph_clone_args=(0, 1, 2),
        disable_log_bandwidth=True,
    )


if __name__ == "__main__":
    benchmark_decode.run()
    benchmark_extend.run()
