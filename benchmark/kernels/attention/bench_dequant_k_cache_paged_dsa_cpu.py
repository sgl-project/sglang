import argparse
import time

import sgl_kernel  # noqa: F401
import torch


def dequantize_k_cache_paged_dsa_torch(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    dim_quant = quant_k_cache.shape[-1]
    dim_nope, dim_rope = None, None
    for candidate_rope in (0, 64):
        scaled = (dim_quant - 2 * candidate_rope) * group_size
        if scaled > 0 and scaled % (group_size + 4) == 0:
            candidate_nope = scaled // (group_size + 4)
            if candidate_nope > 0 and candidate_nope % group_size == 0:
                dim_nope, dim_rope = candidate_nope, candidate_rope
                break
    assert dim_nope is not None

    num_tiles = dim_nope // group_size
    idx = page_table_1_flattened.to(torch.long)
    if quant_k_cache.ndim == 4:
        block_size = quant_k_cache.shape[1]
        page_idx = torch.div(idx, block_size, rounding_mode="floor")
        row_idx = idx % block_size
        gathered = quant_k_cache[page_idx, row_idx, 0]
    else:
        gathered = quant_k_cache.reshape(-1, dim_quant)[idx]

    nope_q = gathered[:, :dim_nope].to(torch.float32).view(-1, num_tiles, group_size)
    nope_s = (
        gathered[:, dim_nope : dim_nope + num_tiles * 4]
        .contiguous()
        .view(torch.float32)
        .unsqueeze(-1)
    )
    nope_bf16 = (nope_q * nope_s).to(torch.bfloat16).view(-1, dim_nope)
    if dim_rope > 0:
        rope_bf16 = (
            gathered[:, dim_nope + num_tiles * 4 :].contiguous().view(torch.bfloat16)
        )
        out = torch.cat([nope_bf16, rope_bf16], dim=-1)
    else:
        out = nope_bf16
    return out.unsqueeze(1)


def make_packed_kv(
    pool_tokens: int, d_nope: int, d_rope: int, group_size: int = 128
) -> torch.Tensor:
    num_tiles = d_nope // group_size
    dim_quant = d_nope + num_tiles * 4 + d_rope * 2
    packed_u8 = torch.empty((pool_tokens, dim_quant), dtype=torch.uint8)
    # Valid finite FP8 E4M3 payloads + positive FP32 scales + BF16 RoPE
    nope_fp8 = (
        torch.randn(pool_tokens, d_nope, dtype=torch.float32)
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    scales = torch.rand(pool_tokens, num_tiles, dtype=torch.float32) * 0.5 + 0.01
    packed_u8[:, :d_nope] = nope_fp8.view(torch.uint8)
    packed_u8[:, d_nope : d_nope + num_tiles * 4] = scales.view(torch.uint8)
    if d_rope > 0:
        rope = torch.randn(pool_tokens, d_rope, dtype=torch.bfloat16)
        packed_u8[:, d_nope + num_tiles * 4 :] = rope.view(torch.uint8)
    return packed_u8.view(torch.float8_e4m3fn).unsqueeze(1)


def bench_callable(fn, args_ring, warmup: int, iters: int) -> float:
    ring_len = len(args_ring)
    for i in range(warmup):
        fn(*args_ring[i % ring_len])
    times = []
    for i in range(iters):
        a = args_ring[(warmup + i) % ring_len]
        t0 = time.perf_counter()
        fn(*a)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e6)
    times.sort()
    return times[len(times) // 2]


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark dequantize_k_cache_paged_dsa_cpu vs PyTorch native."
    )
    parser.add_argument("--pool-tokens", type=int, default=65536)
    parser.add_argument("--cold-mb", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--pattern", choices=["random", "sequential"], default="random")
    args = parser.parse_args()

    configs = [
        ("GLM5-Next 256+0 (264B)", 256, 0),
        ("NoPE-512  512+0 (528B)", 512, 0),
        ("DSV3.2   512+64 (656B)", 512, 64),
    ]
    token_counts = [16, 128, 512, 2048, 8192, 32768]

    print(
        f"Threads: {torch.get_num_threads()} | pool_tokens={args.pool_tokens} | "
        f"pattern={args.pattern} | cold_target={args.cold_mb} MB"
    )
    print(
        f"{'Config':<24} {'Tokens':>7} {'CPU (us)':>10} {'Torch (us)':>11} "
        f"{'Speedup':>9} {'BW (GB/s)':>10}"
    )
    print("-" * 77)

    for label, d_nope, d_rope in configs:
        dim_quant = d_nope + (d_nope // 128) * 4 + d_rope * 2
        pool_bytes = args.pool_tokens * dim_quant
        num_copies = max(1, (args.cold_mb * 1024 * 1024 + pool_bytes - 1) // pool_bytes)
        kv_pools = [
            make_packed_kv(args.pool_tokens, d_nope, d_rope) for _ in range(num_copies)
        ]

        for num_tokens in token_counts:
            if args.pattern == "random":
                page_tables = [
                    torch.randint(0, args.pool_tokens, (num_tokens,), dtype=torch.int32)
                    for _ in range(num_copies)
                ]
            else:
                base = torch.arange(num_tokens, dtype=torch.int32) % args.pool_tokens
                page_tables = [base.clone() for _ in range(num_copies)]

            # Bit-exactness verification
            out_cpu = torch.ops.sgl_kernel.dequantize_k_cache_paged_dsa_cpu(
                kv_pools[0], page_tables[0], 128
            )
            out_ref = dequantize_k_cache_paged_dsa_torch(
                kv_pools[0], page_tables[0], 128
            )
            torch.testing.assert_close(out_cpu, out_ref, rtol=0, atol=0)

            ring = [(kv_pools[i], page_tables[i], 128) for i in range(num_copies)]
            t_cpu = bench_callable(
                torch.ops.sgl_kernel.dequantize_k_cache_paged_dsa_cpu,
                ring,
                args.warmup,
                args.iters,
            )
            t_torch = bench_callable(
                dequantize_k_cache_paged_dsa_torch,
                ring,
                max(2, args.warmup // 2),
                max(10, args.iters // 2),
            )

            total_bytes = num_tokens * (dim_quant + 2 * (d_nope + d_rope) + 4)
            bw_gbs = (total_bytes / 1e9) / (t_cpu * 1e-6)
            speedup = t_torch / t_cpu
            print(
                f"{label:<24} {num_tokens:>7d} {t_cpu:>10.2f} {t_torch:>11.2f} "
                f"{speedup:>8.2f}x {bw_gbs:>10.1f}"
            )


if __name__ == "__main__":
    main()
