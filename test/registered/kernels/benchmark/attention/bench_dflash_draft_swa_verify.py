"""Benchmark: DFlash draft TARGET_VERIFY sliding-window attention.

``draft_swa_verify_fwd`` (split-KV, GQA-packed) vs ``extend_attention_fwd``,
the Triton backend path it replaces, on the window rail (P = min(seq, W)),
plus the one-launch ``fill_draft_verify_metadata`` on its own.
"""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.dflash_draft_swa_verify import draft_swa_verify_fwd
from sglang.kernels.ops.attention.dflash_draft_verify_metadata import (
    fill_draft_verify_metadata,
)
from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, stage="base-a-jit-kernel-benchmark", runner_config="amd")

HQ, HKV, D, L, WINDOW, PAGE = 4, 1, 128, 8, 4096, 64


def _inputs(batch, seq):
    t, p = batch * L, min(seq, WINDOW)
    qkv = torch.randn(t, (HQ + 2 * HKV) * D, device="cuda", dtype=torch.bfloat16)
    q, k, v = qkv.split([HQ * D, HKV * D, HKV * D], dim=-1)
    slots = batch * p
    kbuf = torch.randn(slots, HKV, D, device="cuda", dtype=torch.bfloat16)
    vbuf = torch.randn_like(kbuf)
    kv_indptr = torch.arange(0, (batch + 1) * p, p, dtype=torch.int32, device="cuda")
    kv_indices = torch.randperm(slots, device="cuda")
    qo_indptr = torch.arange(0, (batch + 1) * L, L, dtype=torch.int32, device="cuda")
    o = torch.empty(t, HQ, D, device="cuda", dtype=torch.bfloat16)
    q, k, v = q.view(t, HQ, D), k.view(t, HKV, D), v.view(t, HKV, D)
    return q, k, v, o, kbuf, vbuf, qo_indptr, kv_indptr, kv_indices


def _draft(q, k, v, o, kbuf, vbuf, qo, kvp, kvi):
    return draft_swa_verify_fwd(
        q, k, v, o, kbuf, vbuf, qo, kvp, kvi, L, D**-0.5, WINDOW
    )  # fmt: skip


def _extend(q, k, v, o, kbuf, vbuf, qo, kvp, kvi):
    extend_attention_fwd(
        q, k.contiguous(), v.contiguous(), o, kbuf, vbuf, qo, kvp, kvi, None,
        True, None, L, 1.0, 1.0, D**-0.5, sliding_window_size=WINDOW,
        page_size=PAGE,
    )  # fmt: skip
    return o


@marker.parametrize("seq", [512, 1024, 4096], [4096])
@marker.parametrize("batch", [1, 8, 32, 128], [1, 32])
@marker.benchmark("impl", ["draft", "extend"], gate=["draft"])
def benchmark(seq: int, batch: int, impl: str):
    fn = _draft if impl == "draft" else _extend
    args = _inputs(batch, seq)
    # Read-only q/k/v and the KV pool are cloned against L2 reuse; o is written.
    return marker.do_bench(fn, input_args=args, graph_clone_args=(0, 1, 2, 4, 5))


@marker.parametrize("seq", [1024, 4096, 90000], [4096])
@marker.parametrize("batch", [1, 8, 32, 128], [1, 32])
@marker.benchmark("impl", ["fused"])
def benchmark_metadata(seq: int, batch: int, impl: str):
    seq_lens = torch.full((batch,), seq, dtype=torch.int32, device="cuda")
    rpi = torch.randperm(batch, device="cuda")
    r2t = torch.randint(0, 10**6, (batch, seq), dtype=torch.int32, device="cuda")
    i64 = dict(dtype=torch.int64, device="cuda")
    i32 = dict(dtype=torch.int32, device="cuda")
    kwargs = dict(
        bs=batch,
        seq_lens=seq_lens,
        req_pool_indices=rpi,
        req_to_token=r2t,
        num_tokens_per_req=L,
        qo_indptr=torch.empty(batch + 1, **i64),
        kv_indptr=torch.empty(batch + 1, **i32),
        kv_indices=torch.empty(batch * seq, **i64),
        mask_indptr=torch.empty(batch + 1, **i64),
        window_size=WINDOW,
        window_kv_indptr=torch.empty(batch + 1, **i32),
        window_kv_indices=torch.empty(batch * min(seq, WINDOW), **i64),
        window_kv_offsets=torch.empty(batch, **i32),
    )
    return marker.do_bench(
        fill_draft_verify_metadata,
        input_kwargs=kwargs,
        graph_clone_kwargs=("seq_lens", "req_pool_indices", "req_to_token"),
        memory_output=None,
    )


if __name__ == "__main__":
    benchmark.run()
    benchmark_metadata.run()
