"""Reproducible Cold-L2 rotating-ring CUDA Graph benchmark for SM90 block-32x32 FP8 GEMM.

Compares ``fp8_block32_sm90_gemm`` against the upstream Triton path
(``w8a8_block_fp8_matmul_triton`` with the SM90 fast path disabled), BF16
``F.linear``, and (when available) DeepGEMM block-32x32 on an SM90 GPU.

Usage:
    python test/manual/kernels/bench_fp8_block32_sm90.py
    python test/manual/kernels/bench_fp8_block32_sm90.py --ms 1,16,64,512,2048,4096,8192,16384
    python test/manual/kernels/bench_fp8_block32_sm90.py --with-deepgemm
    python test/manual/kernels/bench_fp8_block32_sm90.py --with-linear --ue8m0
"""

from __future__ import annotations

import argparse
import math
import statistics
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.gemm import fp8_kernel
from sglang.kernels.ops.gemm.fp8_block32_sm90 import fp8_block32_sm90_gemm

DEFAULT_SHAPES: list[tuple[int, int]] = [
    (576, 5120),
    (512, 5120),
    (1792, 5120),
    (1856, 5120),
    (3200, 5120),
    (4096, 1280),
    (5120, 288),
    (5120, 1024),
    (4096, 4096),
]


def _quantize_act_block32(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    blocks = x.float().view(m, k // 32, 32)
    scale = (blocks.abs().amax(dim=-1).clamp(min=1e-10) / 448.0).contiguous()
    q = (
        (blocks / scale.unsqueeze(-1))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(m, k)
        .contiguous()
    )
    return q, scale


def _quantize_weight_block32(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = w.shape
    blocks = w.float().view(n // 32, 32, k // 32, 32)
    scale = (blocks.abs().amax(dim=(1, 3)).clamp(min=1e-10) / 448.0).contiguous()
    q = (
        (blocks / scale[:, None, :, None])
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(n, k)
        .contiguous()
    )
    return q, scale


def _bench_cold_l2_graph(
    call_slot,
    ring_len: int,
    stream: torch.cuda.Stream,
    *,
    warmup: int = 5,
    iters: int = 20,
) -> float:
    steps = ring_len if ring_len >= 16 else ring_len * math.ceil(16 / ring_len)
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        for i in range(min(steps, 4)):
            call_slot(i % ring_len)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for i in range(steps):
                call_slot(i % ring_len)
        stream.synchronize()
        for _ in range(warmup):
            graph.replay()
        stream.synchronize()
        times_ms = []
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            graph.replay()
            end.record(stream)
            end.synchronize()
            times_ms.append(start.elapsed_time(end))
    del graph
    return statistics.median(times_ms) * 1000.0 / steps


def _parse_shapes(raw: str) -> list[tuple[int, int]]:
    if not raw:
        return DEFAULT_SHAPES
    out = []
    for item in raw.split(","):
        n_s, k_s = item.strip().lower().split("x")
        out.append((int(n_s), int(k_s)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shapes",
        default="",
        help="Comma-separated NxK list (default: 9 representative block-32 shapes).",
    )
    parser.add_argument(
        "--ms",
        default="1,4,8,16,32,64,128,512,2048",
        help="Comma-separated batch sizes M.",
    )
    parser.add_argument(
        "--ring-mb",
        type=int,
        default=160,
        help="Minimum rotating FP8 weight ring footprint in MB for Cold-L2.",
    )
    parser.add_argument(
        "--with-deepgemm",
        action="store_true",
        help="Also benchmark DeepGEMM block-32x32 (requires ENABLE_JIT_DEEPGEMM).",
    )
    parser.add_argument(
        "--with-linear",
        action="store_true",
        help=(
            "Also benchmark end-to-end deepgemm_w8a8_block_fp8_linear_with_fallback "
            "(BF16 -> quant -> GEMM -> BF16) comparing DeepGEMM vs H20 Hybrid."
        ),
    )
    parser.add_argument(
        "--ue8m0",
        action="store_true",
        help="Use UE8M0 activation scales in --with-linear mode (default: FP32).",
    )
    args = parser.parse_args()

    arch = current_arch()
    if not arch.is_sm(9, 0):
        raise SystemExit(f"Requires an NVIDIA SM90 GPU, got {arch}")

    shapes = _parse_shapes(args.shapes)
    for n, k in shapes:
        if n <= 0 or n % 64 != 0 or k <= 0 or k % 32 != 0:
            raise SystemExit(
                f"Unsupported shape {n}x{k}: fp8_block32_sm90_gemm requires "
                f"N>0 multiple of 64 and K>0 multiple of 32"
            )
    ms = [int(v.strip()) for v in args.ms.split(",") if v.strip()]
    min_ring_bytes = args.ring_mb * 1024 * 1024
    max_ring_slots = 128
    stream = torch.cuda.Stream()

    dg_wrapper = None
    fp8_utils = None
    if args.with_deepgemm or args.with_linear:
        from sglang.srt.layers import deep_gemm_wrapper

        if not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
            raise SystemExit(
                "--with-deepgemm/--with-linear requested but ENABLE_JIT_DEEPGEMM=False"
            )
        if args.with_deepgemm:
            dg_wrapper = deep_gemm_wrapper
        if args.with_linear:
            from sglang.srt.layers.quantization import fp8_utils as _fp8_utils

            fp8_utils = _fp8_utils

    print(
        f"Rotating-Ring CUDA Graph Bench | {arch.name} "
        f"| SMs={arch.num_sms} | target ring={args.ring_mb} MiB "
        f"(cap={max_ring_slots} slots)"
    )
    hdr = (
        f"{'Shape(N,K)':<13} | {'RingMB':>6} | {'M':>5} | {'BaseTr(us)':>10} | "
        f"{'Ours(us)':>9} | {'vsBase':>7} | {'BF16(us)':>9} | {'vsBF16':>7}"
    )
    if dg_wrapper is not None:
        hdr += f" | {'DG(us)':>9} | {'vsDG':>7}"
    if fp8_utils is not None:
        scale_tag = "UE8" if args.ue8m0 else "F32"
        hdr += f" | {f'LinDG-{scale_tag}':>10} | {f'LinHy-{scale_tag}':>10} | {'LinSpd':>7}"
    print(hdr)
    print("-" * len(hdr))

    for n, k in shapes:
        ring_len = max(2, min(max_ring_slots, math.ceil(min_ring_bytes / (n * k))))
        actual_ring_mb = (ring_len * n * k) / (1024 * 1024)
        if actual_ring_mb < args.ring_mb:
            print(
                f"[warn] {n}x{k}: capped at {ring_len} slots "
                f"({actual_ring_mb:.1f} MiB < target {args.ring_mb} MiB; L2 may stay warm)"
            )
        b_ring, bs_ring, w_bf16_ring = [], [], []
        for slot in range(ring_len):
            g = torch.Generator(device="cuda").manual_seed(100 + slot)
            w = (
                torch.randn((n, k), device="cuda", dtype=torch.bfloat16, generator=g)
                * 0.5
            )
            b_q, b_s = _quantize_weight_block32(w)
            b_ring.append(b_q)
            bs_ring.append(b_s)
            w_bf16_ring.append(w)

        for m in ms:
            g = torch.Generator(device="cuda").manual_seed(42 + m)
            a_bf16 = (
                torch.randn((m, k), device="cuda", dtype=torch.bfloat16, generator=g)
                * 0.5
            )
            a_q, a_s = _quantize_act_block32(a_bf16)
            out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
            # Validate inputs and output contract once before timing with validate=False.
            fp8_block32_sm90_gemm(
                a_q, b_ring[0], a_s, bs_ring[0], out=out, validate=True
            )

            with patch.object(
                fp8_kernel, "use_fp8_block32_sm90_gemm", return_value=False
            ):
                us_base = _bench_cold_l2_graph(
                    lambda s: fp8_kernel.w8a8_block_fp8_matmul_triton(
                        a_q, b_ring[s], a_s, bs_ring[s], [32, 32], torch.bfloat16
                    ),
                    ring_len,
                    stream,
                )
            us_ours = _bench_cold_l2_graph(
                lambda s: fp8_block32_sm90_gemm(
                    a_q, b_ring[s], a_s, bs_ring[s], out=out, validate=False
                ),
                ring_len,
                stream,
            )
            us_bf16 = _bench_cold_l2_graph(
                lambda s: F.linear(a_bf16, w_bf16_ring[s]), ring_len, stream
            )
            row = (
                f"{f'{n}x{k}':<13} | {actual_ring_mb:>6.1f} | {m:>5} | {us_base:>10.2f} | "
                f"{us_ours:>9.2f} | {us_base / us_ours:>6.2f}x | {us_bf16:>9.2f} | "
                f"{us_bf16 / us_ours:>6.2f}x"
            )
            if dg_wrapper is not None:
                a_s_tma = dg_wrapper.get_mn_major_tma_aligned_tensor(a_s)
                us_dg = _bench_cold_l2_graph(
                    lambda s: fp8_kernel.w8a8_block_fp8_matmul_deepgemm(
                        a_q,
                        b_ring[s],
                        a_s_tma,
                        bs_ring[s],
                        [32, 32],
                        torch.bfloat16,
                        output=out,
                    ),
                    ring_len,
                    stream,
                )
                row += f" | {us_dg:>9.2f} | {us_dg / us_ours:>6.2f}x"
            if fp8_utils is not None:
                us_lin_dg = _bench_cold_l2_graph(
                    lambda s: fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback(
                        a_bf16,
                        b_ring[s],
                        [32, 32],
                        bs_ring[s],
                        act_scale_ue8m0=args.ue8m0,
                        output=out,
                        enable_h20_block32_hybrid=False,
                    ),
                    ring_len,
                    stream,
                )
                us_lin_hy = _bench_cold_l2_graph(
                    lambda s: fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback(
                        a_bf16,
                        b_ring[s],
                        [32, 32],
                        bs_ring[s],
                        act_scale_ue8m0=args.ue8m0,
                        output=out,
                        enable_h20_block32_hybrid=True,
                    ),
                    ring_len,
                    stream,
                )
                row += (
                    f" | {us_lin_dg:>10.2f} | {us_lin_hy:>10.2f} | "
                    f"{us_lin_dg / us_lin_hy:>6.2f}x"
                )
            print(row)

        b_ring.clear()
        bs_ring.clear()
        w_bf16_ring.clear()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
