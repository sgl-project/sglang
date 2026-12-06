"""Cold-L2 HC mix comparison: python test/manual/kernels/bench_hc_mix_sm120.py.

Rotating independent weights exceed three L2 capacities. Compare the original
persistent launch, the public facade, and the existing torch.compile chain in
interleaved CUDA-graph samples. Run without other workloads for stable results.
"""

import json
import statistics

import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm.hc_mix import (
    _get_counters,
    _hc_mix_persistent_kernel,
    fused_hc_mix,
)


def original(x, down, up):
    rows = x.shape[0]
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    partials = torch.empty((16, 320), device=x.device, dtype=torch.float32)
    out = torch.empty((rows, 2560), device=x.device, dtype=x.dtype)
    _hc_mix_persistent_kernel[(sms,)](
        x,
        down,
        up,
        partials,
        out,
        _get_counters(x.device),
        10240,
        320,
        2560,
        rows,
        sms,
        0.25,
        ROWS=16,
        HC=4,
        BLOCK_N=32,
        BLOCK_K=256,
        BLOCK_J=32,
        BLOCK_R=64,
        num_warps=8,
    )
    return out


@torch.compile
def compiled(x, down, up):
    t = F.silu(F.linear(x, down) / 4)
    gates = torch.sigmoid(F.linear(t, up))
    return (gates.unflatten(-1, (4, 2560)) * x.unflatten(-1, (4, 2560))).mean(-2)


def measure(graph, replays=20):
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / replays


def main():
    torch.manual_seed(42)
    props = torch.cuda.get_device_properties(0)
    assert props.major == 12, "This benchmark targets SM120"
    copies = max(32, (3 * props.L2_cache_size) // (2 * 320 * 10240 * 2) + 1)
    weights = [
        (
            torch.randn(320, 10240, device="cuda", dtype=torch.bfloat16) * 0.02,
            torch.randn(10240, 320, device="cuda", dtype=torch.bfloat16) * 0.02,
        )
        for _ in range(copies)
    ]
    report = {
        "device": props.name,
        "sms": props.multi_processor_count,
        "torch": torch.__version__,
        "l2_bytes": props.L2_cache_size,
        "weight_bytes": copies * 2 * 320 * 10240 * 2,
        "copies": copies,
        "results": [],
    }
    functions = {
        "original": original,
        "optimized": lambda x, d, u: fused_hc_mix(x, d, u, 4, 2560),
        "torch_compile": compiled,
    }
    for rows in (1, 4, 8, 16):
        inputs = [
            torch.randn(rows, 10240, device="cuda", dtype=torch.bfloat16)
            for _ in weights
        ]
        graphs = {}
        for name, fn in functions.items():
            for x, (d, u) in zip(inputs, weights):
                fn(x, d, u)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = [fn(x, d, u) for x, (d, u) in zip(inputs, weights)]
            graphs[name] = (graph, outputs)
            graph.replay()
            for x, (d, u), out in zip(inputs, weights, outputs):
                ref = F.silu(F.linear(x.double(), d.double()) / 4)
                ref = (
                    torch.sigmoid(F.linear(ref, u.double())).unflatten(-1, (4, 2560))
                    * x.double().unflatten(-1, (4, 2560))
                ).mean(-2)
                torch.testing.assert_close(out.double(), ref, rtol=1e-2, atol=5e-3)
        samples = {name: [] for name in functions}
        names = list(functions)
        for trial in range(9):
            order = names[trial % 3 :] + names[: trial % 3]
            if trial % 2:
                order.reverse()
            for name in order:
                samples[name].append(measure(graphs[name][0]) / copies)
        result = {
            "rows": rows,
            "samples_us": samples,
            "median_us": {name: statistics.median(v) for name, v in samples.items()},
        }
        report["results"].append(result)
        print(json.dumps(result), flush=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
