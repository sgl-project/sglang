"""Graph microbenchmark: three standalone DSA front launches vs one fused launch."""

import statistics

import torch

from sglang.kernels.ops.attention.dsa.dsa_fused_front_mxfp4 import (
    Mxfp4DsMlaRows,
    dsa_fused_front_mxfp4,
)
from sglang.kernels.ops.attention.dsa.head_gate import indexer_q_quant_head_gate
from sglang.kernels.ops.attention.dsa.index_k_norm_store import index_k_norm_store
from sglang.kernels.ops.kvcache.dsa_quant_mxfp4 import set_mla_kv_buffer_mxfp4
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(
    est_time=20,
    stage="base-a-jit-kernel-benchmark",
    runner_config="amd",
    disabled="manual microbenchmark",
)


def _capture(fn, steps):
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        for _ in range(steps):
            result = fn()
    return graph, result


def _graph_us(graph, steps, repeats=5):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(repeats):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / steps)
    return samples


def _case(tokens, context):
    bf16 = dict(device="cuda", dtype=torch.bfloat16)
    heads = 32
    q = torch.randn(tokens, heads, 128, **bf16)
    k, g = torch.randn(tokens, 128 + heads, **bf16).split((128, heads), dim=-1)
    nope = torch.randn(tokens, 1, 512, **bf16)
    pe = torch.randn(tokens, 1, 576, **bf16)[..., 512:]
    # One new token per request, scattered near the ends of the contexts.
    loc = torch.arange(1, tokens + 1, device="cuda") * context - 1
    cap = tokens * context
    index_bytes = torch.full(
        (cap // 64, 64, 132), 0xA5, device="cuda", dtype=torch.uint8
    )
    index = index_bytes.view(torch.float8_e4m3fn)
    ref_index_bytes = index_bytes.clone()
    ref_index = ref_index_bytes.view(torch.float8_e4m3fn)
    kv = torch.full((cap, 1, 400), 0xA5, device="cuda", dtype=torch.uint8)
    ref_kv = kv.clone()
    nw = torch.randn(128, device="cuda")
    nb = torch.randn_like(nw)
    rows = Mxfp4DsMlaRows(nope, pe, kv, loc)
    softmax, eps, fmt = 128**-0.5, 1e-5, "ue8m0"

    def baseline():
        result = indexer_q_quant_head_gate(q, g, softmax, fmt)
        index_k_norm_store(k, nw, nb, eps, ref_index, loc)
        set_mla_kv_buffer_mxfp4(ref_kv, loc, nope, pe)
        return result

    def fused():
        return dsa_fused_front_mxfp4(q, g, k, nw, nb, eps, index, rows, softmax, fmt)

    def check_bytes(fused_result, baseline_result):
        byte_diffs = sum(
            (a.view(torch.uint8) != b.view(torch.uint8)).count_nonzero().item()
            for a, b in zip(
                (*fused_result, index_bytes, kv),
                (*baseline_result, ref_index_bytes, ref_kv),
            )
        )
        assert byte_diffs == 0, (tokens, context, byte_diffs)
        return byte_diffs

    check_bytes(fused(), baseline())
    steps = 128
    base_graph, base_result = _capture(baseline, steps)
    fused_graph, fused_result = _capture(fused, steps)
    # Ensure the post-timing comparison checks replay writes, not eager data.
    for cache in (index_bytes, ref_index_bytes, kv, ref_kv):
        cache.fill_(0xA5)
    base_samples = _graph_us(base_graph, steps)
    fused_samples = _graph_us(fused_graph, steps)
    base_samples += _graph_us(base_graph, steps)
    byte_diffs = check_bytes(fused_result, base_result)
    return base_samples, fused_samples, byte_diffs


def main():
    assert is_gfx95_supported(), "requires gfx950"
    torch.manual_seed(91)
    print(torch.cuda.get_device_name(), flush=True)
    print(
        f"{'M':>4} {'context':>8} {'baseline µs [min,max]':>26} "
        f"{'fused µs [min,max]':>26} {'speedup':>8} {'byte_diffs':>12}",
        flush=True,
    )
    for tokens in (6, 12, 24, 48):
        for context in (2048, 32768):
            base_samples, fused_samples, diffs = _case(tokens, context)
            base = statistics.median(base_samples)
            fused = statistics.median(fused_samples)
            base_stats = f"{base:.3f} [{min(base_samples):.3f},{max(base_samples):.3f}]"
            fused_stats = (
                f"{fused:.3f} [{min(fused_samples):.3f},{max(fused_samples):.3f}]"
            )
            print(
                f"{tokens:4d} {context:8d} {base_stats:>26} {fused_stats:>26} "
                f"{base / fused:7.2f}x {diffs:12d}",
                flush=True,
            )


if __name__ == "__main__":
    main()
