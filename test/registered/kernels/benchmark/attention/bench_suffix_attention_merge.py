# SPDX-License-Identifier: Apache-2.0
"""Benchmark static-mask suffix attention merge with split-KV partials."""

import math

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention import suffix_attention_merge as sam_mod
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
)
register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-b200"
)


def _run_merge(q, k, v, mask, out, prefix_lse, out_p, lse_p, scale: float):
    return sam_mod.merge_static_mask_suffix_attention_in_place(
        q,
        k,
        v,
        mask,
        out,
        prefix_lse,
        scale,
        split_partials=(out_p, lse_p, None, False),
    )


def _run_triton(q, k, v, mask, out, prefix_lse, out_p, lse_p, scale: float):
    orig = sam_mod._is_sm100_cuda
    sam_mod._is_sm100_cuda = lambda: False
    try:
        return _run_merge(q, k, v, mask, out, prefix_lse, out_p, lse_p, scale)
    finally:
        sam_mod._is_sm100_cuda = orig


@marker.parametrize("batch_size", [1, 16, 64], [1, 16])
@marker.parametrize("w_req", [8, 16], [16])
@marker.benchmark("impl", ["fused", "triton"], gate=["fused"])
def benchmark(batch_size: int, w_req: int, impl: str):
    n_qh, n_kvh, hd, splits = 16, 4, 128, 4
    scale = 1.0 / math.sqrt(hd)
    q = torch.randn((batch_size * w_req, n_qh, hd), device="cuda", dtype=torch.bfloat16)
    k = torch.randn(
        (batch_size * w_req, n_kvh, hd), device="cuda", dtype=torch.bfloat16
    )
    v = torch.randn(
        (batch_size * w_req, n_kvh, hd), device="cuda", dtype=torch.bfloat16
    )
    mask = torch.tril(torch.ones((w_req, w_req), device="cuda", dtype=torch.bool))
    out = torch.empty_like(q)
    prefix_lse = torch.zeros(
        (batch_size, n_qh, w_req), device="cuda", dtype=torch.float32
    )
    out_p = torch.randn(
        (splits, batch_size, w_req, n_qh, hd), device="cuda", dtype=torch.bfloat16
    )
    lse_p = torch.zeros(
        (splits, batch_size, n_qh, w_req), device="cuda", dtype=torch.float32
    )
    fn = _run_merge if impl == "fused" else _run_triton
    return marker.do_bench(
        fn,
        input_args=(q, k, v, mask, out, prefix_lse, out_p, lse_p, scale),
        graph_clone_args=(0, 1, 2, 3, 4, 5, 6, 7),
        memory_args=(q, k, v, mask, out_p, lse_p),
    )


if __name__ == "__main__":
    benchmark.run()
