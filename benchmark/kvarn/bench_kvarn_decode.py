# SPDX-License-Identifier: Apache-2.0
"""Time one decode layer with a synthetic resident prefix and a KV write.

python benchmark/kvarn/bench_kvarn_decode.py --batch-size 1 4 --seq-len 2047 2048 --cuda-graph

Sequence lengths exclude the new token. Use G-1 to measure a page flush.
The dense Triton baseline uses the selected compute dtype. Both paths
reuse a fixed location and preallocated metadata for each iteration.
"""

import argparse
import itertools
import json
from types import SimpleNamespace

import torch
import triton

from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
from sglang.srt.layers.attention.kvarn_backend import KVarNAttnBackend
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kvarn_pool import KVarNLayout, KVarNPool, adaptive_kv_splits


def dense_decode(q, k, v, length, splits):
    batch, heads, dim = q.shape
    cache = torch.randn(2, batch * length, k.size(1), dim, device="cuda", dtype=q.dtype)
    indices = torch.arange(batch * length, device="cuda", dtype=torch.int32)
    ptr = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * length
    loc = ptr[1:].long() - 1
    counts = torch.full((batch,), splits, device="cuda", dtype=torch.int32)
    logits = torch.empty(batch, heads, splits, dim, device="cuda", dtype=torch.float32)
    lse = torch.empty(batch, heads, splits, device="cuda", dtype=torch.float32)
    out = torch.empty_like(q)
    keys, values = cache.unbind()

    def launch():
        keys.index_copy_(0, loc, k)
        values.index_copy_(0, loc, v)
        decode_attention_fwd(
            q,
            keys,
            values,
            out,
            ptr,
            indices,
            logits,
            lse,
            counts,
            splits,
            dim**-0.5,
            1.0,
            1.0,
        )
        return out

    return launch


def kvarn_decode(q, k, v, length, group, bits, splits, adaptive):
    batch, heads, dim = q.shape
    capacity = triton.cdiv(length, group) * group
    layout = KVarNLayout(
        1,
        k.size(1),
        heads,
        dim,
        batch,
        batch,
        bits,
        group=group,
        splits=splits,
        adaptive=adaptive,
    )
    pool = KVarNPool(
        batch * capacity,
        group,
        q.dtype,
        1,
        "cuda",
        layout=layout,
        head_num=k.size(1),
        head_dim=dim,
    )
    for buf in (*pool.keys, *pool.values):
        if buf.dtype == torch.uint8:
            buf.random_(0, 256)
        else:
            buf.uniform_(-0.5, 0.5)
    table = torch.arange(
        group, group + pool.size, device="cuda", dtype=torch.int32
    ).view(batch, capacity)
    # Reserve one FP16 sink for each already completed first page.
    if length > group:
        pool.sink_directory[:, :batch] = table[:, 0] // group
        pool.sink_directory[:, layout.sink_slots : layout.sink_slots + batch] = (
            torch.arange(1, batch + 1, device="cuda")
        )
    backend = KVarNAttnBackend(
        SimpleNamespace(
            token_to_kv_pool=pool, req_to_token_pool=SimpleNamespace(req_to_token=table)
        )
    )
    layer = SimpleNamespace(
        layer_id=0,
        attn_type=AttentionType.DECODER,
        scaling=dim**-0.5,
        is_cross_attention=False,
        sliding_window_size=-1,
        logit_cap=0,
    )
    fb = SimpleNamespace(
        req_pool_indices=torch.arange(batch, device="cuda"),
        seq_lens=torch.full((batch,), length, device="cuda", dtype=torch.int64),
        out_cache_loc=table[:, length - 1].long(),
    )

    def launch():
        return backend.forward_decode(q, k, v, layer, fb)

    return launch, layout.decode_splits(batch, backend.sm_count)


def measure(args, batch, prefix, group, bits):
    length = prefix + 1
    q, k, v = [
        torch.randn(
            batch, h, args.head_dim, device="cuda", dtype=getattr(torch, args.dtype)
        )
        for h in (args.query_heads, args.kv_heads, args.kv_heads)
    ]
    if group is None:
        splits = args.splits or 8
        launch = dense_decode(q, k, v, length, splits)
    else:
        splits = args.splits or adaptive_kv_splits(max(args.seq_len) + 1, group)
        launch, splits = kvarn_decode(
            q, k, v, length, group, bits, splits, args.splits is None
        )
    for _ in range(3):
        out = launch()
    if args.cuda_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = launch()
        graph.replay()
    if not torch.isfinite(out).all():
        raise RuntimeError("Non-finite decode output")
    ms = triton.testing.do_bench(
        graph.replay if args.cuda_graph else launch,
        warmup=args.warmup,
        rep=args.rep,
        return_mode="median",
    )
    return {
        "backend": "kvarn" if group else "triton",
        "dtype": args.dtype,
        "batch_size": batch,
        "seq_len": prefix,
        "group_size": group,
        "v_bits": bits,
        "head_dim": args.head_dim,
        "query_heads": args.query_heads,
        "kv_heads": args.kv_heads,
        "splits": splits,
        "page_flush": bool(group and length % group == 0),
        "cuda_graph": args.cuda_graph,
        "median_us": ms * 1000,
    }


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--backend", choices=["triton", "kvarn", "both"], default="both")
    p.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    p.add_argument("--batch-size", nargs="+", type=int, default=[1, 4, 16])
    p.add_argument(
        "--seq-len",
        nargs="+",
        type=int,
        default=[512, 2047, 2048, 8192],
        help="Cached prefix lengths",
    )
    p.add_argument(
        "--group-size", nargs="+", type=int, choices=[64, 128], default=[64, 128]
    )
    p.add_argument("--v-bits", nargs="+", type=int, choices=[2, 4], default=[4])
    p.add_argument("--head-dim", type=int, choices=[64, 128, 256], default=128)
    p.add_argument("--query-heads", type=int, default=12)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument(
        "--splits",
        type=int,
        choices=[1, 8, 16, 32, 64],
        help="Override adaptive KVarN splits and the dense default of 8",
    )
    p.add_argument("--cuda-graph", action="store_true")
    p.add_argument("--warmup", type=int, default=25, help="Warmup duration in ms")
    p.add_argument("--rep", type=int, default=100, help="Measurement duration in ms")
    args = p.parse_args()
    if (
        min(*args.batch_size, args.query_heads, args.kv_heads, args.rep) < 1
        or min(*args.seq_len, args.warmup) < 0
    ):
        p.error("Invalid batch size, head count, sequence length or duration")
    if args.query_heads % args.kv_heads or args.query_heads > 16 * args.kv_heads:
        p.error("Expected 1 to 16 query heads per KV head")
    torch.manual_seed(137)
    cases = []
    if args.backend != "kvarn":
        cases.append((None, None))
    if args.backend != "triton":
        cases.extend(itertools.product(args.group_size, args.v_bits))
    for batch, prefix, (group, bits) in itertools.product(
        args.batch_size, args.seq_len, cases
    ):
        print(json.dumps(measure(args, batch, prefix, group, bits)), flush=True)


if __name__ == "__main__":
    main()
