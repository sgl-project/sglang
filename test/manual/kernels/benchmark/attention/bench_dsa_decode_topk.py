"""Benchmark the gfx950 DSA indexer's decode / verify scoring and top-2048 selection.

Run it with PYTHONPATH pointing at the tree under test, with --baseline on a tree
that predates the FP4 selector; it times what the DCP1 dispatch of that tree runs.
  fp4_topk: FlyDSL's FP4 logits then sgl_kernel's fast_topk_transform_fused (baseline);
            also FlyDSL + paged v2 with compact pages and its production plan;
            otherwise both FP4 paths on every case either can take: the scorer +
            selector (fp4_paged_mqa_topk) and FlyDSL's logits + topk_from_logits,
            with "dispatched" naming the one fp4_topk_paged picks (neither below
            its width floor). Every variant times the same seeded inputs.
  fp8_topk: the FP8 indexer's logits + histogram launch and topk_transform, which the
            FP4 selector must leave alone.
One JSON line per case and variant. hot = one buffer set; cold = a distinct set per
call (queries, index K, block and slot tables, scratch) and a 512 MiB flush before
each replay.

    PYTHONPATH=python python test/manual/kernels/benchmark/attention/bench_dsa_decode_topk.py
"""

import argparse
import json
import statistics

import torch

CALLS = 10
REPLAYS = 7
FLUSH_BYTES = 512 << 20


def graph_us(build, call, cold):
    sets = [build() for _ in range(CALLS if cold else 1)]
    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda") if cold else None

    def body():
        for i in range(CALLS):
            call(sets[i % len(sets)])

    body()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(REPLAYS):
        if cold:
            flush.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0 / CALLS)
    return statistics.median(times)


TOPK = 2048
PAGE = 64
HEADS = 32
KEY_BYTES = 4096


def emit(bench, case, variant, build, call):
    result = {"bench": bench, **case, "variant": variant}
    for label, cold in (("hot_us", False), ("cold_us", True)):
        result[label] = round(graph_us(build, call, cold), 3)
    print(json.dumps(result), flush=True)


def fp8_index_pages(count, generator):
    """FP8 index-K pages in the pool's layout: PAGE * 128 payload bytes, then one
    positive FP32 scale a token."""
    from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype

    payload = torch.randn(count, PAGE * 128, device="cuda", generator=generator).to(
        fp8_dtype
    )
    scales = torch.rand(count, PAGE, device="cuda", generator=generator) + 0.5
    return torch.cat([payload.view(torch.uint8), scales.view(torch.uint8)], dim=1).view(
        fp8_dtype
    )


def bench_fp8():
    from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader
    from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype

    _, _, logits_mod, topk_mod = loader.modules()
    stride = topk_mod.hist_stride()
    for rows, ctx in ((8, 2048), (8, 8192), (48, 8192), (8, 32768)):
        generator = torch.Generator(device="cuda").manual_seed(rows + ctx)
        pages = ctx // PAGE
        lens = torch.full((rows,), ctx, dtype=torch.int32, device="cuda")
        cap = max(TOPK, ctx)

        def build():
            return {
                "table": torch.randperm(
                    rows * pages, device="cuda", generator=generator
                )
                .to(torch.int32)
                .view(rows, pages),
                "q": torch.randn(
                    rows, HEADS, 128, device="cuda", generator=generator
                ).to(fp8_dtype),
                "kv": fp8_index_pages(rows * pages, generator),
                "gate": torch.rand(rows, HEADS, device="cuda", generator=generator),
                "logits": torch.empty(rows, ctx, device="cuda"),
                "ghist": torch.zeros(rows, stride, dtype=torch.int32, device="cuda"),
                "cursor": torch.zeros(rows, 32, dtype=torch.int32, device="cuda"),
                "idx": torch.empty(rows, cap, dtype=torch.int32, device="cuda"),
                "val": torch.empty(rows, cap, device="cuda"),
                "out": torch.empty(rows, TOPK, dtype=torch.int32, device="cuda"),
            }

        def call(c):
            logits_mod.logits_hist(
                c["q"],
                c["kv"],
                c["gate"],
                lens,
                c["table"],
                c["logits"],
                c["ghist"],
                loader.LOGITS_BLOCKS_PER_ROW,
                0,  # the per-row logits kernel, as the dispatch passes
            )
            topk_mod.topk_transform(
                c["logits"],
                lens,
                c["table"],
                c["out"],
                c["ghist"],
                c["cursor"],
                c["idx"],
                c["val"],
                loader.TOPK_G,
                PAGE,
            )

        emit("fp8_topk", {"rows": rows, "ctx": ctx}, "logits+topk", build, call)


# (rows a request, each request's context, the graph's context width or 0 for the
# rows' own). Tables are at least 65536 keys wide, fp4_topk_paged's lower limit,
# except the crossover cases at the end.
FP4_CASES = (
    (1, [100_000], 0),
    (8, [100_000], 0),
    (1, [8_000], 1 << 20),
    (8, [8_000], 1 << 20),
    (8, [3_000], 1 << 16),
    (1, [100_000], 1 << 20),
    (8, [100_000], 1 << 20),
    (8, [366_000], 0),
    (8, [1 << 20], 0),
    (1, [100_000] * 4, 0),
    (1, [100_000] * 16, 0),
    (8, [100_000] * 2, 0),
    (8, [100_000] * 4, 0),
    (4, [100_000] * 4, 0),
    (8, [300_000, 70_000, 2_000, 2_051], 0),
    (1, [1 << 20, 2_000, 2_000, 2_000], 0),
    # Crossover with the width: 30144, 60160 and 65536 columns. The first two are
    # below fp4_topk_paged's lower limit, so they are timed here but never taken.
    (1, [30_000], 0),
    (8, [30_000], 0),
    (1, [30_000] * 16, 0),
    (8, [30_000] * 4, 0),
    (8, [60_000], 0),
    (1, [60_000] * 16, 0),
    (8, [60_000] * 4, 0),
    (8, [65_400], 0),
    (1, [65_400] * 16, 0),
    (8, [65_400] * 4, 0),
)


def bench_fp4(baseline: bool):
    from sgl_kernel import fast_topk_transform_fused

    from sglang.kernels.ops.attention.dsa import fp4_index_hip
    from sglang.kernels.ops.attention.dsv4.topk import (
        plan_topk_v2,
        topk_transform_paged_v2,
    )

    if not baseline:
        from sglang.kernels.ops.attention.dsa.hip_gfx950 import fp4_logits, topk
        from sglang.test.kernels.dsa_topk_select import assert_topk_set

    for rows_per_seq, seq_lens, graph_ctx in FP4_CASES:
        seqs = len(seq_lens)
        rows = seqs * rows_per_seq
        cols = -(-max(graph_ctx, *seq_lens) // PAGE) + 2
        width = cols * PAGE
        total = seqs * cols + 3
        cap = max(width, TOPK)
        g = torch.Generator(device="cuda")
        # fp4_topk_paged's width and row limits, then fp4_decode_scored_topk's shape gate
        taken = width >= 65536 and rows <= 32
        scored = seqs == 1 and rows_per_seq == 1

        def rand_bytes(*shape, low=0, high=256):
            return torch.randint(
                low, high, shape, dtype=torch.uint8, device="cuda", generator=g
            )

        starts = torch.arange(
            0, rows + 1, rows_per_seq, dtype=torch.int32, device="cuda"
        )
        lens = torch.tensor(
            [n - rows_per_seq + 1 + i for n in seq_lens for i in range(rows_per_seq)],
            dtype=torch.int32,
            device="cuda",
        )
        plan = plan_topk_v2(lens)
        unit_starts = torch.arange(rows + 1, dtype=torch.int32, device="cuda")
        case = {
            "rows_per_seq": rows_per_seq,
            "seq_lens": seq_lens,
            "graph_ctx": graph_ctx,
        }

        def build(stride=0):
            perm = torch.randperm(total, device="cuda", generator=g)[: seqs * cols]
            pages = torch.randperm(seqs * cols, device="cuda", generator=g)
            pages = pages.to(torch.int32).view(seqs, cols)
            slots = (
                pages.unsqueeze(-1) * PAGE
                + torch.arange(PAGE, dtype=torch.int32, device="cuda")
            ).view(seqs, width)
            return {
                "slots": slots.repeat_interleave(rows_per_seq, dim=0).contiguous(),
                "real_pages": pages.repeat_interleave(rows_per_seq, dim=0).contiguous(),
                "plan": plan.clone(),
                "out": torch.empty(rows, TOPK, dtype=torch.int32, device="cuda"),
                "query": fp4_index_hip.Fp4IndexQuery(
                    payload=rand_bytes(rows, HEADS, 64),
                    scale=rand_bytes(rows, 1, 4, 16, 4, low=118, high=131),
                ),
                "weights": torch.randn(rows, HEADS, device="cuda", generator=g) * 0.05,
                "payload": rand_bytes(total, KEY_BYTES),
                "scale": rand_bytes(total, 256, low=118, high=131),
                "tables": perm.view(seqs, cols).to(torch.int32),
                "ghist": torch.zeros(rows, stride, dtype=torch.int32, device="cuda"),
                "cursor": torch.zeros(rows, 32, dtype=torch.int32, device="cuda"),
                "idx": torch.empty(rows, cap, dtype=torch.int32, device="cuda"),
                "val": torch.empty(rows, cap, device="cuda"),
            }

        def fresh(stride=0):
            # every variant, on either tree, times the same inputs
            g.manual_seed(rows + width)
            return lambda: build(stride)

        def flydsl(c):
            return fp4_index_hip.fp4_paged_mqa_logits(
                c["query"],
                c["weights"],
                c["payload"],
                c["scale"],
                c["tables"],
                starts,
                lens,
                width,
            )

        def fast_topk(c):
            # as metadata.topk_transform: a slot-table row and a unit-step cu_seqlens_q
            # for every query row
            return fast_topk_transform_fused(
                score=flydsl(c),
                lengths=lens,
                page_table_size_1=c["slots"],
                cu_seqlens_q=unit_starts,
                topk=TOPK,
                row_starts=None,
            )

        def scorer_selector(c):
            return fp4_logits.fp4_paged_mqa_topk(
                c["query"],
                c["weights"],
                c["payload"],
                c["scale"],
                c["tables"],
                starts,
                lens,
                width,
                c["slots"],
                c["ghist"],
                c["cursor"],
                c["idx"],
                c["val"],
            )

        def v2_topk(c):
            topk_transform_paged_v2(
                flydsl(c), lens, c["real_pages"], c["out"], PAGE, c["plan"]
            )
            return c["out"]

        def logits_selector(c):
            return topk.topk_from_logits(
                flydsl(c),
                lens,
                c["slots"],
                c["ghist"],
                c["cursor"],
                c["idx"],
                c["val"],
                # fp4_decode_topk's blocks a row
                64 if rows <= 8 else (32 if rows <= 16 else 16),
            )

        checks = []
        if not baseline:
            checks.extend(((fast_topk, 0), (v2_topk, 0)))
            checks.append((logits_selector, topk.hist_stride()))
            if rows_per_seq in (1, 4, 8):
                checks.append((scorer_selector, fp4_logits.hist_stride()))
        for implementation, stride in checks:
            inputs = fresh(stride)()
            reference = flydsl(inputs)
            output = implementation(inputs)
            for row in range(rows):
                assert_topk_set(
                    reference[row : row + 1],
                    lens[row : row + 1],
                    inputs["slots"][row : row + 1],
                    output[row : row + 1],
                )

        emit("fp4_topk", case, "flydsl+fast_topk", fresh(), fast_topk)
        emit("fp4_topk", case, "flydsl+v2", fresh(), v2_topk)
        if baseline:
            continue
        if rows_per_seq in (1, 4, 8):
            emit(
                "fp4_topk",
                {**case, "dispatched": taken and scored},
                "scorer+selector",
                fresh(fp4_logits.hist_stride()),
                scorer_selector,
            )
        emit(
            "fp4_topk",
            {**case, "dispatched": taken and not scored},
            "flydsl+selector",
            fresh(topk.hist_stride()),
            logits_selector,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="time the path a tree without the FP4 selector runs",
    )
    args = parser.parse_args()
    bench_fp4(args.baseline)
    bench_fp8()


if __name__ == "__main__":
    main()
