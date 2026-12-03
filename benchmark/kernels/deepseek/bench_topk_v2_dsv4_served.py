"""DeepSeek-V4 indexer top-512 (topk_v2 JIT kernel) at served batch shapes.

Times ``topk_transform_paged_v2`` as the indexer calls it (fp32 logits, page
size 64, k = 512, a plan from ``plan_topk_v2``), HIP/CUDA-graph captured, and
checks every case against ``torch.topk`` first (same value multiset per row).

Decode cases: DeepSeek-V4.1-Flash requests with 6 verify rows each (DSpark), row
j of a request with context c scoring c - 5 + j keys. Prefill cases: 16k-token
extend chunks, row j of a request with prefix p scoring (p + j + 1) // 4
compressed keys, cut to one 2 GB logits chunk as the indexer does.

    python3 benchmark/kernels/deepseek/bench_topk_v2_dsv4_served.py

Each timing is the median of 20 replays of a graph of 10 calls rotating over up
to 4 logits buffers (so L2 does not keep one warm), measured twice and averaged.
"""

import argparse

import torch

from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2, topk_transform_paged_v2

K, PAGE = 512, 64
ROWS_PER_REQUEST = 6
LOGITS_BUDGET = 2048 * 2**20 // 4  # fp32 elements in one indexer logits chunk

DECODE = {
    "decode-bs7-a": [61208, 226612, 64649, 114538, 158754, 97224, 34076],
    "decode-bs7-b": [108174, 98560, 75626, 596266, 81035, 488312, 270606],
    "decode-bs8-a": [54813, 100322, 75303, 146127, 123646, 161446, 59556, 62892],
    "decode-bs8-b": [48364, 72458, 180074, 135244, 62158, 146372, 278396, 32768],
    "decode-bs5-a": [24620, 54246, 87861, 639986, 91361],
    "decode-bs5-b": [82982, 45562, 87861, 35487, 174132],
    "decode-bs6-a": [147306, 142150, 128391, 670146, 20382, 77022],
    "decode-bs6-b": [56832, 134378, 49126, 559233, 268586, 164703],
}
PREFILL = {  # (prefix, extend) per request
    "prefill-1req-a": [(100481, 16384)],
    "prefill-1req-b": [(483542, 16384)],
    "prefill-8req": list(
        zip(
            [11273, 108288, 71680, 227328, 79360, 202496, 232960, 327424],
            [9109, 1412, 2299, 392, 344, 1821, 526, 297],
        )
    ),
    "prefill-6req": list(
        zip(
            [98724, 145152, 39680, 161536, 257792, 140800],
            [7168, 152, 631, 1155, 1544, 5004],
        )
    ),
}


def cases():
    for name, ctxs in DECODE.items():
        lens = [
            c - ROWS_PER_REQUEST + 1 + j for c in ctxs for j in range(ROWS_PER_REQUEST)
        ]
        yield name, lens
    for name, reqs in PREFILL.items():
        lens = [max(1, (p + j + 1) // 4) for p, e in reqs for j in range(e)]
        rows = min(len(lens), LOGITS_BUDGET // ((max(lens) + 63) // 64 * 64))
        yield name, lens[len(lens) - rows :]


def time_graph(fns, calls=10, trials=20):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for fn in fns:
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for i in range(calls):
            fns[i % len(fns)]()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(trials):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0 / calls)
    return sorted(times)[trials // 2]


def run_case(lens, bufs):
    dev = "cuda"
    rows, width = len(lens), (max(lens) + 63) // 64 * 64
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(1234 + rows + width)
    nbuf = max(1, min(bufs, int(2.2e9 // (rows * width * 4))))
    logits = [
        torch.randn((rows, width), generator=gen, device=dev) for _ in range(nbuf)
    ]
    pages = torch.randint(
        0, 1 << 20, (rows, width // PAGE), generator=gen, device=dev
    ).int()
    plan = plan_topk_v2(seq_lens)
    out = [torch.empty((rows, K), dtype=torch.int32, device=dev) for _ in range(nbuf)]
    raw = [torch.empty((rows, K), dtype=torch.int32, device=dev) for _ in range(nbuf)]

    def call(i):
        return lambda: topk_transform_paged_v2(
            logits[i], seq_lens, pages, out[i], PAGE, plan, raw[i]
        )

    call(0)()
    masked = logits[0].masked_fill(
        torch.arange(width, device=dev)[None] >= seq_lens[:, None], float("-inf")
    )
    want = masked.topk(K, dim=1).values
    got = torch.gather(masked, 1, raw[0].clamp(min=0).long())
    got = got.masked_fill(raw[0] < 0, float("-inf")).sort(dim=1, descending=True)
    assert torch.equal(got.values, want), "top-k values differ from torch.topk"
    fns = [call(i) for i in range(nbuf)]
    return rows, (time_graph(fns) + time_graph(fns)) / 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bufs", type=int, default=4)
    args = parser.parse_args()
    print(f"{torch.cuda.get_device_name(0)}, k={K}")
    print(f"{'case':<16} {'rows':>6} {'longest':>8} {'us':>9}")
    for name, lens in cases():
        rows, us = run_case(lens, args.bufs)
        print(f"{name:<16} {rows:>6} {max(lens):>8} {us:>9.1f}")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
