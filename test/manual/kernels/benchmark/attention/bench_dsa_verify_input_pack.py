"""Microbenchmark for ``dsa_verify_input_pack`` against the launches it replaces
in a PAGED target-verify layer before TileLang sparse MLA:

    transform_index_page_table_prefill(page_table_is_expanded=True)
    torch.cat((q_nope, q_rope))                          # --query-layout heads-first only
    torch.cat((table, table.new_full(..., -1)))          # pad to 64 columns
    q.to(kv.dtype)                                       # BF16 -> FP8

Defaults match GLM-5.3-Flash at TP4 with 6 draft tokens, including the layout
its absorbed query has in serving (``--query-layout heads-first``: a rows-first
view of a [heads, rows, dim] tensor, passed with a zero-width ``q_rope``, which
main concatenates first). ``--query-layout rows-first`` is a contiguous query
passed whole. Both arms run on the same inputs and are checked to be bitwise
identical before any timing.

* ``eager``: wall time per call, queue drained once per repeat.
* ``graph``: wall time of ``graph.replay()`` + synchronize for a CUDA graph
  holding ``--layers`` copies of the chain. Each replay carries a fixed cost
  that is not the chain's; ``floor`` is that cost measured on a one-launch
  graph. ``graph / layers`` therefore overstates a layer by about
  ``floor / layers``; ``saved/layer = (base - pack) / layers`` is free of it.

The two arms alternate within every repeat, and the order flips between
repeats, so drift does not land on one arm.

Run: ``python test/manual/kernels/benchmark/attention/bench_dsa_verify_input_pack.py``
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

from sglang.kernels.ops.attention.dsa.transform_index import (
    transform_index_page_table_prefill,
)
from sglang.kernels.ops.attention.dsa.verify_input_pack import (
    bf16_cast_table,
    dsa_verify_input_pack,
)

INDEX_BLOCK = 64


def _make_inputs(rows, heads, dim, topk, context, kv_slots, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(rows, heads, dim, device="cuda", generator=gen).to(torch.bfloat16)
    page_table = torch.randint(
        0, kv_slots, (rows, context), device="cuda", dtype=torch.int32, generator=gen
    )
    topk_indices = torch.full((rows, topk), -1, device="cuda", dtype=torch.int32)
    for r in range(rows):
        visible = max(context - rows + 1 + r, 1)
        count = min(visible, topk)
        topk_indices[r, :count] = torch.randperm(visible, device="cuda", generator=gen)[
            :count
        ].int()
    cu_seqlens_q = torch.arange(rows + 1, device="cuda", dtype=torch.int32)
    return q, topk_indices, page_table, cu_seqlens_q


def _separate_launches(
    q, topk_indices, page_table, cu_seqlens_q, extend_lens, dtype, q_rope=None
):
    """forward_extend's PAGED transform and, for a query passed in two parts,
    its concat; _forward_tilelang's padding and tilelang_sparse_fwd's query cast."""
    table = transform_index_page_table_prefill(
        page_table=page_table,
        topk_indices=topk_indices,
        extend_lens_cpu=extend_lens,
        page_size=1,
        output_num_tokens=q.shape[0],
        page_table_is_expanded=True,
        cu_seqlens_q=cu_seqlens_q,
    )
    padding = (-table.shape[-1]) % INDEX_BLOCK
    if padding:
        table = torch.cat(
            (table, table.new_full((*table.shape[:-1], padding), -1)), dim=-1
        )
    if q_rope is not None:
        q = torch.cat([q, q_rope], dim=-1)
    return q.to(dtype), table


def _bytes_equal(a, b):
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )
    )


def _time_us(fn, iters, sync_each):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
        if sync_each:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1e6


def _capture(fn, copies):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [fn() for _ in range(copies)]
    for _ in range(20):
        graph.replay()
    torch.cuda.synchronize()
    # the graph writes into these on every replay
    return graph, outputs


def _interleaved(arms, iters, repeats, sync_each):
    """{name: [µs per call, one per repeat]}, the arms alternating in a repeat
    and their order flipping between repeats."""
    samples = {name: [] for name in arms}
    names = list(arms)
    for repeat in range(repeats):
        for name in names if repeat % 2 == 0 else reversed(names):
            samples[name].append(_time_us(arms[name], iters, sync_each))
    return samples


def _summary(samples):
    return {
        "median_us": round(statistics.median(samples), 3),
        "min_us": round(min(samples), 3),
        "max_us": round(max(samples), 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--requests",
        type=int,
        nargs="+",
        # 48 / 56 bracket the dispatch's row cap at 6 draft tokens
        default=[1, 2, 3, 4, 8, 16, 32, 48, 56, 96],
    )
    parser.add_argument("--draft-tokens", type=int, default=6)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--topk", type=int, default=2051)
    parser.add_argument("--contexts", type=int, nargs="+", default=[8192, 70000])
    parser.add_argument("--kv-slots", type=int, default=1 << 20)
    parser.add_argument("--layers", type=int, default=11)
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--fp8-dtype", default="float8_e4m3fn")
    parser.add_argument(
        "--query-layout", choices=["heads-first", "rows-first"], default="heads-first"
    )
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "needs a GPU"
    dtype = getattr(torch, args.fp8_dtype)
    props = torch.cuda.get_device_properties(0)
    cast_table = bf16_cast_table("cuda", dtype)
    report = {
        "device": props.name,
        "gcn_arch": getattr(props, "gcnArchName", None),
        "torch": torch.__version__,
        "args": vars(args),
        "results": [],
    }

    # the fixed cost of a replay: a graph of one small launch
    scratch = torch.zeros(1, device="cuda")
    floor_graph, _ = _capture(lambda: scratch.add_(1), 1)

    for context in args.contexts:
        for requests in args.requests:
            rows = requests * args.draft_tokens
            q, topk_indices, page_table, cu_seqlens_q = _make_inputs(
                rows, args.heads, args.dim, args.topk, context, args.kv_slots, seed=rows
            )
            q_rope = None
            if args.query_layout == "heads-first":
                q = q.transpose(0, 1).contiguous().transpose(0, 1)
                q_rope = q.new_empty(rows, args.heads, 0)
            # the CUDA-graph metadata form: one extend length per row
            extend_lens = [1] * rows

            def base():
                return _separate_launches(
                    q,
                    topk_indices,
                    page_table,
                    cu_seqlens_q,
                    extend_lens,
                    dtype,
                    q_rope,
                )

            def pack():
                return dsa_verify_input_pack(
                    q, topk_indices, page_table, cu_seqlens_q, cast_table, dtype
                )

            for _ in range(20):  # compile and warm up
                want, got = base(), pack()
            torch.cuda.synchronize()
            assert _bytes_equal(got[0], want[0]) and _bytes_equal(got[1], want[1]), (
                f"the pack differs from the separate launches: {rows=} {context=}"
            )

            eager = _interleaved(
                {"base": base, "pack": pack}, args.iters, args.repeats, sync_each=False
            )
            base_graph, base_out = _capture(base, args.layers)
            pack_graph, pack_out = _capture(pack, args.layers)
            assert all(
                _bytes_equal(g[0], w[0]) and _bytes_equal(g[1], w[1])
                for g, w in zip(pack_out, base_out, strict=True)
            ), f"the replayed pack differs: {rows=} {context=}"
            graph = _interleaved(
                {
                    "base": base_graph.replay,
                    "pack": pack_graph.replay,
                    "floor": floor_graph.replay,
                },
                args.iters,
                args.repeats,
                sync_each=True,
            )
            saved = [
                (b - p) / args.layers
                for b, p in zip(graph["base"], graph["pack"], strict=True)
            ]

            row = {
                "requests": requests,
                "rows": rows,
                "context": context,
                "eager_base": _summary(eager["base"]),
                "eager_pack": _summary(eager["pack"]),
                "graph_base": _summary(graph["base"]),
                "graph_pack": _summary(graph["pack"]),
                "graph_floor": _summary(graph["floor"]),
                "saved_per_layer": _summary(saved),
            }
            report["results"].append(row)
            print(
                f"requests={requests:<3d} rows={rows:<4d} ctx={context:<7d} "
                f"eager {row['eager_base']['median_us']:8.2f} -> "
                f"{row['eager_pack']['median_us']:8.2f} us   "
                f"graph({args.layers}) {row['graph_base']['median_us']:9.2f} -> "
                f"{row['graph_pack']['median_us']:9.2f} us "
                f"(floor {row['graph_floor']['median_us']:.2f})   "
                f"saved/layer {row['saved_per_layer']['median_us']:7.2f} us",
                flush=True,
            )
            del base_graph, pack_graph, base_out, pack_out

    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
