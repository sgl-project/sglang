"""Sweep the launch of the XPU wo_a front end (inverse RoPE + MXFP8 quantize):
heads per program x num_warps, at the DeepSeek-V4.1-Flash TP4 prefill shape.

    python benchmark/kernels/deepseek/benchmark_wo_a_xpu.py --tokens 32768
"""

import argparse

import torch
import triton

from sglang.kernels.ops.attention.dsv4.wo_a_xpu import (
    inv_rope_mxfp8_quantize_grouped,
)

HEAD_DIM, ROPE_DIM = 512, 64


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=32768)
    # TP4: 16 heads per rank in 2 groups of 8.
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--heads-per-group", type=int, default=8)
    args = parser.parse_args()

    k = args.heads_per_group * HEAD_DIM
    o = torch.randn(args.tokens, args.groups, k, device="xpu").bfloat16()
    freqs_cis = torch.polar(
        torch.ones(args.tokens, ROPE_DIM // 2),
        torch.randn(args.tokens, ROPE_DIM // 2),
    ).to("xpu")
    positions = torch.arange(args.tokens, device="xpu")
    # Read bf16 o, write e4m3 codes and one e8m0 scale per 32 values.
    moved = o.numel() * (2 + 1 + 1 / 32)

    print(f"{'heads/prog':>10} {'warps':>5} {'ms':>8} {'TB/s':>6}")
    for heads_per_program in (1, 2, 4, 8):
        if args.heads_per_group % heads_per_program:
            continue
        for num_warps in (1, 2, 4, 8, 16):
            ms = triton.testing.do_bench(
                lambda: inv_rope_mxfp8_quantize_grouped(
                    o,
                    freqs_cis,
                    positions,
                    head_dim=HEAD_DIM,
                    rope_dim=ROPE_DIM,
                    heads_per_program=heads_per_program,
                    num_warps=num_warps,
                )
            )
            tbps = moved / (ms * 1e-3) / 1e12
            print(f"{heads_per_program:>10} {num_warps:>5} {ms:>8.3f} {tbps:>6.2f}")


if __name__ == "__main__":
    main()
