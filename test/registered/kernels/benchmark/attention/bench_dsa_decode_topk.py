"""Benchmark the gfx950 DSA indexer's decode / verify scoring and top-2048 selection.

Run it with PYTHONPATH pointing at the tree under test; it times what that tree has.
  fp8_topk: the FP8 indexer's logits + histogram launch and topk_transform, on every tree
            (the selector kernel is shared by FP4 and FP8, so this is its FP8 caller).
  fp4_topk: FlyDSL's FP4 logits then sgl_kernel's fast_topk_transform_fused (the path
            fp4_topk_paged takes without the selector), and where it exists the one
            fp4_paged_mqa_topk scorer + selector.
One JSON line per case; hot = one L2-resident buffer set, cold = distinct per-call
buffers and a 512 MiB flush before each replay (the KV pages are shared by all calls).

    PYTHONPATH=python python test/registered/kernels/benchmark/attention/bench_dsa_decode_topk.py
"""

import json
import statistics
import sys

import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=120, stage="base-a-jit-kernel-benchmark", runner_config="amd")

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


def bench_fp8():
    from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader
    from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype

    _, _, logits_mod, topk_mod = loader.modules()
    stride = topk_mod.hist_stride()
    for rows, ctx in (
        (8, 2048),
        (8, 4096),
        (8, 8192),
        (48, 8192),
        (8, 32768),
        (16, 131072),
    ):
        pages = ctx // PAGE
        kv = torch.randn(rows * pages, PAGE * 132, device="cuda").to(fp8_dtype)
        table = torch.arange(rows * pages, dtype=torch.int32, device="cuda").view(
            rows, pages
        )
        lens = torch.full((rows,), ctx, dtype=torch.int32, device="cuda")
        cap = max(TOPK, ctx)

        def build():
            return {
                "q": torch.randn(rows, HEADS, 128, device="cuda").to(fp8_dtype),
                "gate": torch.rand(rows, HEADS, device="cuda"),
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
                kv,
                c["gate"],
                lens,
                table,
                c["logits"],
                c["ghist"],
                loader.LOGITS_BLOCKS_PER_ROW,
            )
            topk_mod.topk_transform(
                c["logits"],
                lens,
                table,
                c["out"],
                c["ghist"],
                c["cursor"],
                c["idx"],
                c["val"],
                loader.TOPK_G,
                PAGE,
            )

        emit("fp8_topk", {"rows": rows, "ctx": ctx}, "logits+topk", build, call)


def bench_fp4():
    from sgl_kernel import fast_topk_transform_fused

    from sglang.kernels.ops.attention.dsa import fp4_index_hip

    try:
        from sglang.kernels.ops.attention.dsa.hip_gfx950 import fp4_logits
    except ImportError:
        fp4_logits = None

    for rows_per_seq, seq_lens in (
        (1, [100_000] * 16),
        (4, [100_000] * 4),
        (8, [366_000]),
        (8, [1 << 20]),
        (4, [1_500] * 4),
        (8, [300_000, 70_000, 2_000, 2_051]),
    ):
        seqs = len(seq_lens)
        rows = seqs * rows_per_seq
        cols = -(-max(seq_lens) // PAGE) + 2
        width = cols * PAGE
        total = seqs * cols + 3
        g = torch.Generator(device="cuda").manual_seed(rows + width)

        def rand_bytes(*shape, low=0, high=256):
            return torch.randint(
                low, high, shape, dtype=torch.uint8, device="cuda", generator=g
            )

        payload = rand_bytes(total, KEY_BYTES)
        scale = rand_bytes(total, 256, low=118, high=131)
        perm = torch.randperm(total, device="cuda", generator=g)[: seqs * cols]
        tables = perm.view(seqs, cols).to(torch.int32)
        starts = torch.arange(
            0, rows + 1, rows_per_seq, dtype=torch.int32, device="cuda"
        )
        lens = torch.tensor(
            [n - rows_per_seq + 1 + i for n in seq_lens for i in range(rows_per_seq)],
            dtype=torch.int32,
            device="cuda",
        )
        slots = torch.randperm(seqs * width, device="cuda", generator=g)
        slots = slots.to(torch.int32).view(seqs, width)
        per_row_slots = slots.repeat_interleave(rows_per_seq, dim=0).contiguous()
        cap = max(min(width, per_row_slots.shape[1]), TOPK)
        stride = fp4_logits.hist_stride() if fp4_logits else 0
        case = {"rows_per_seq": rows_per_seq, "seq_lens": seq_lens}

        def build():
            return {
                "query": fp4_index_hip.Fp4IndexQuery(
                    payload=rand_bytes(rows, HEADS, 64),
                    scale=rand_bytes(rows, 1, 4, 16, 4, low=118, high=131),
                ),
                "weights": torch.randn(rows, HEADS, device="cuda", generator=g) * 0.05,
                "ghist": torch.zeros(rows, stride, dtype=torch.int32, device="cuda"),
                "cursor": torch.zeros(rows, 32, dtype=torch.int32, device="cuda"),
                "idx": torch.empty(rows, cap, dtype=torch.int32, device="cuda"),
                "val": torch.empty(rows, cap, device="cuda"),
            }

        def unfused(c):
            logits = fp4_index_hip.fp4_paged_mqa_logits(
                c["query"], c["weights"], payload, scale, tables, starts, lens, width
            )
            fast_topk_transform_fused(
                score=logits,
                lengths=lens,
                page_table_size_1=slots,
                cu_seqlens_q=starts,
                topk=TOPK,
                row_starts=None,
            )

        emit("fp4_topk", case, "flydsl+fast_topk", build, unfused)
        if fp4_logits is not None:

            def selector(c):
                fp4_logits.fp4_paged_mqa_topk(
                    c["query"],
                    c["weights"],
                    payload,
                    scale,
                    tables,
                    starts,
                    lens,
                    width,
                    per_row_slots,
                    c["ghist"],
                    c["cursor"],
                    c["idx"],
                    c["val"],
                )

            emit("fp4_topk", case, "scorer+selector", build, selector)


def main():
    bench_fp8()
    bench_fp4()


if __name__ == "__main__":
    sys.exit(main())
