"""A/B of `SPLITK_SHAPES` (smallm_fp8_blockscale_gfx950) on the GLM-5 block-FP8 decode linears.

Times `aiter_w8a8_block_fp8_linear` without split-K (aiter quant +
CK / tuned Triton) against the split-K table on gfx950, and reports each side's max
relative error against an fp32 reference on the same operands. The timed HIP graph rotates
over enough weight copies (> 2x the 256 MB MALL) that every call reads its weight from HBM.

  SGLANG_USE_AITER=1 python bench_smallm_fp8_blockscale_splitk.py [--shapes "2624,6144;128,6144"]
"""

import argparse
import os
from unittest.mock import patch

os.environ.setdefault("SGLANG_USE_AITER", "1")

import torch  # noqa: E402
from aiter.ops.shuffle import shuffle_weight  # noqa: E402

from sglang.kernels.ops.gemm import smallm_fp8_blockscale_gfx950 as smallm  # noqa: E402
from sglang.srt.layers.quantization import fp8_utils  # noqa: E402

FP8 = torch.float8_e4m3fn
# (N, K, producer-quantized input): fused_qkv_a, indexer wk, q_b TP8, o_proj TP8,
# dense gate_up / down TP8, shared down TP8, o_proj / q_b DEP8, shared gate_up DEP8
SHAPES = [
    (2624, 6144, False),
    (128, 6144, False),
    (2048, 2048, True),
    (6144, 2048, True),
    (3072, 6144, False),
    (6144, 1536, True),
    (6144, 256, True),
    (6144, 16384, True),
    (16384, 2048, True),
    (512, 6144, False),
]
ROW_COUNTS = (1, 4, 8, 16, 32, 64, 128)
WEIGHT_ROTATION_BYTES = 768e6  # 3x the MALL


def make_weights(n, k, copies):
    """A block-FP8 weight and its scale, plus `copies` shuffled copies for cold reads."""
    padded_n = (n + 127) // 128 * 128
    weight = torch.randn(padded_n, k, device="cuda") * 0.02
    blocks = weight.view(padded_n // 128, 128, k // 128, 128)
    scale = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-10) / 448.0
    quantized = (blocks / scale[:, None, :, None]).view(padded_n, k)[:n].to(FP8)
    shuffled = shuffle_weight(quantized, layout=(16, 16))
    weights, scales = [], []
    for _ in range(copies):
        copy = shuffled.clone()
        copy.is_shuffled = True
        weights.append(copy)
        scales.append(scale.clone())
    return quantized, scale, weights, scales


def reference_gemm(x, weight, weight_scale):
    xq, xs = fp8_utils.aiter_per1x128_quant(x, quant_dtype=FP8, transpose_scale=False)
    m, k = xq.shape
    n = weight.shape[0]
    x_deq = (xq.float().view(m, k // 128, 128) * xs.float()[:, :, None]).view(m, k)
    w_scale = weight_scale.repeat_interleave(128, 0)[:n, :, None]
    w_deq = weight.float().view(n, k // 128, 128) * w_scale
    return x_deq @ w_deq.view(n, k).t()


def graph_us_per_call(calls, iters=200, reps=5):
    """Median per-call time of one HIP graph that cycles through `calls`."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for call in calls:
            call()
            call()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(iters):
            calls[i % len(calls)]()
    graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e3 / iters)
    return sorted(times)[reps // 2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shapes", help='";"-separated "N,K" pairs (default: all)')
    args = parser.parse_args()
    selected = args.shapes.split(";") if args.shapes else None
    linear = fp8_utils.aiter_w8a8_block_fp8_linear
    for n, k, prequant in SHAPES:
        if selected and f"{n},{k}" not in selected:
            continue
        copies = max(2, int(WEIGHT_ROTATION_BYTES // (n * k)) + 1)
        weight, weight_scale, weights, scales = make_weights(n, k, copies)
        for m in ROW_COUNTS:
            group_gain = torch.rand(m, k // 128, 1, device="cuda")
            group_gain = group_gain.repeat_interleave(128, 1).view(m, k)
            x = (torch.randn(m, k, device="cuda") * group_gain * 4).bfloat16()
            ref = reference_gemm(x, weight, weight_scale)
            if prequant:
                # the fused producer writes a transposed scale at M >= 2
                xq, xs = fp8_utils.aiter_per1x128_quant(
                    x, quant_dtype=FP8, transpose_scale=m >= 2
                )
                if m >= 2:
                    xs = fp8_utils.view_aiter_fused_rms_transposed_fp8_scale(xs)
                calls = [
                    lambda i=i: linear(
                        xq, weights[i], [128, 128], scales[i], input_scale=xs
                    )
                    for i in range(copies)
                ]
            else:
                calls = [
                    lambda i=i: linear(x, weights[i], [128, 128], scales[i])
                    for i in range(copies)
                ]

            def measure():
                out = calls[0]()
                torch.cuda.synchronize()
                max_rel = ((out.float() - ref).abs().max() / ref.abs().max()).item()
                return graph_us_per_call(calls), max_rel

            with patch.object(smallm, "try_splitk_fp8_bs_linear", return_value=None):
                base_us, base_err = measure()
            splitk_us, splitk_err = measure()
            print(
                f"N={n:5d} K={k:5d} M={m:3d} prequant={int(prequant)} "
                f"base {base_us:6.2f}us splitk {splitk_us:6.2f}us "
                f"x{base_us / splitk_us:.2f}  "
                f"maxrel base {base_err:.2e} splitk {splitk_err:.2e}",
                flush=True,
            )
        weights.clear()
        scales.clear()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
