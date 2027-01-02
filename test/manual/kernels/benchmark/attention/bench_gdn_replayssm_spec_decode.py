"""Microbenchmark for the verify of one GDN ReplaySSM spec-decode step with a 16-bit
checkpoint (``--mamba-ssm-dtype bfloat16``): ``gdn_replayssm_spec_decode`` of every
GDN layer, with an empty history. Defaults match a GDN model with 16 key and 48 value
heads of 128 and 36 GDN layers at TP1, and MTP with 4 draft tokens and the default
ring of 16.

The pools are sized as a server with ``--max-running-requests 128`` allocates
them (640 state slots, a ring row per request plus one), and q/k/v are views
of one conv output, as in the backend. Sizes matter on AMD: Triton compiles a
pointer whose tensor storage is under 2 GiB with 32-bit offsets.

Run: ``python test/manual/kernels/benchmark/attention/bench_gdn_replayssm_spec_decode.py``
"""

from __future__ import annotations

import argparse

import torch
import triton

from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
    gdn_replayssm_spec_decode,
)


def _median_us(fn):
    # do_bench_cudagraph runs fn on a side stream that does not wait for the
    # kernels that wrote the inputs.
    torch.cuda.synchronize()
    return triton.testing.do_bench_cudagraph(fn, rep=100, return_mode="median") * 1e3


def _make_pool(args, device):
    NL, H, HV, K, V, L = args.num_layers, args.h, args.hv, args.k, args.v, args.ring_len
    ring = (NL, args.ring_rows)

    def bf16(*shape):
        return torch.empty(*shape, device=device, dtype=torch.bfloat16)

    # The verify reads no ring rows while the history is empty.
    return dict(
        state=bf16(NL, args.num_slots, HV, V, K).normal_(0, 0.1),
        d=bf16(*ring, HV, L, V),
        rawv=bf16(*ring, HV, L, V),
        k_ring=bf16(*ring, H, L, K),
        rawk=bf16(*ring, H, L, K),
        g=torch.empty(*ring, HV, L, device=device),
    )


def _bench_bs(args, pool, bs, device):
    NL, H, HV, K, V = args.num_layers, args.h, args.hv, args.k, args.v
    L, D = args.ring_len, args.draft_tokens
    T = bs * D
    gen = torch.Generator(device=device).manual_seed(bs)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device=device, generator=gen).to(dtype)

    def pick(n):
        return torch.randperm(n, device=device, generator=gen)[:bs].to(torch.int32)

    state, d, rawv = pool["state"], pool["d"], pool["rawv"]
    k_ring, rawk, g = pool["k_ring"], pool["rawk"], pool["g"]
    slots, rows = pick(args.num_slots), pick(args.ring_rows)
    mixed_qkv = rand(T, 2 * H * K + HV * V)
    q, k, v = torch.split(mixed_qkv, [H * K, H * K, HV * V], dim=-1)
    q, k, v = q.view(T, H, K), k.view(T, H, K), v.view(T, HV, V)
    a, b = rand(T, HV), rand(T, HV)
    A_log, dt_bias = rand(HV, dtype=torch.float32), rand(HV, dtype=torch.float32)
    query_start_loc = torch.arange(0, T + 1, D, device=device, dtype=torch.int32)
    out = torch.empty(T, HV, V, device=device, dtype=torch.bfloat16)
    write_pos = torch.zeros(args.ring_rows, device=device, dtype=torch.int32)
    cache_base = torch.randint(
        0, L, (args.ring_rows,), device=device, generator=gen, dtype=torch.int32
    )
    is_flush = torch.zeros(args.ring_rows, device=device, dtype=torch.int8)

    def verify():
        for layer in range(NL):
            gdn_replayssm_spec_decode(
                q=q,
                k=k,
                v=v,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                checkpoint_state=state[layer],
                d_cache=d[layer],
                k_cache=k_ring[layer],
                g_cache=g[layer],
                rawv_cache=rawv[layer],
                rawk_cache=rawk[layer],
                beta_cache=None,
                out=out,
                query_start_loc=query_start_loc,
                ssm_state_indices=slots,
                replay_indices=rows,
                write_pos=write_pos,
                cache_base=cache_base,
                is_flush=is_flush,
                max_cache_len=L,
                max_spec_len=D,
                null_block_id=-1,
                launch_mode="verify",
            )

    return _median_us(verify)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-layers", type=int, default=36)
    parser.add_argument("--h", type=int, default=16)
    parser.add_argument("--hv", type=int, default=48)
    parser.add_argument("--k", type=int, default=128)
    parser.add_argument("--v", type=int, default=128)
    parser.add_argument("--ring-len", type=int, default=16)
    parser.add_argument("--draft-tokens", type=int, default=4)
    parser.add_argument("--num-slots", type=int, default=640)
    parser.add_argument("--ring-rows", type=int, default=129)
    parser.add_argument(
        "--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 24, 32, 48, 64]
    )
    args = parser.parse_args()

    pool = _make_pool(args, "cuda")
    print(
        f"config: layers={args.num_layers} H={args.h} HV={args.hv} K={args.k} "
        f"V={args.v} ring_len={args.ring_len} draft_tokens={args.draft_tokens} "
        f"slots={args.num_slots} ring_rows={args.ring_rows}"
    )
    print(f"{'bs':>4} {'verify us':>10}")
    for bs in args.batch_sizes:
        print(f"{bs:>4} {_bench_bs(args, pool, bs, 'cuda'):>10.1f}")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
