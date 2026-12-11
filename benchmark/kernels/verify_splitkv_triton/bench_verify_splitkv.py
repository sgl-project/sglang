"""Micro-benchmark: split-KV EAGLE-verify kernel vs extend_attention_fwd.

Times ``verify_splitkv_fwd`` against the baseline ``extend_attention_fwd`` on
the verify shape (a few draft-token queries over a long prefix KV) across
context lengths and head dims, and reports the per-kernel latency, the speedup,
and the achieved KV-read bandwidth. Model-independent (head_dim is just a shape
parameter).

NOTE: this benchmark targets AMD MI35x (gfx950) and MI300X (gfx942), where the
verify kernel's block configs and CDNA-only Triton launch hints (waves_per_eu,
matrix_instr_nonkdim) are tuned. On gfx942 the backend uses the kernel only with
SGLANG_ROCM_GFX942_SPLITKV_VERIFY=1. GPU + Triton required.

    python3 benchmark/kernels/verify_splitkv_triton/bench_verify_splitkv.py
    # Gemma 4 31B global layers (head_dim 512, scaling 1.0) on MI300X:
    python3 benchmark/kernels/verify_splitkv_triton/bench_verify_splitkv.py \
        --h-q 32 --h-kv 4 --head-dim 512 --sm-scale 1.0 --bs 1 6 12 \
        --ctx 8192 32768 65536 --kv-dtype bf16 fp8
"""

import argparse
import itertools

import torch
import triton

from sglang.kernels.ops.attention.extend_attention import (
    extend_attention_fwd,
)
from sglang.kernels.ops.attention.verify_splitkv import verify_splitkv_fwd
from sglang.srt.utils import is_gfx95_supported, is_gfx942_supported


def build_inputs(
    prefix_len,
    l_ext,
    h_q,
    h_kv,
    head_dim,
    v_head_dim,
    dtype,
    device,
    bs=1,
    kv_dtype=None,
):
    """``bs`` verify-shaped sequences, each with ``prefix_len`` prefix keys and
    ``l_ext`` draft-token queries; the prefix cache is optionally stored in
    ``kv_dtype`` (e.g. fp8)."""
    total_prefix = bs * prefix_len
    k_buffer = torch.randn(total_prefix, h_kv, head_dim, dtype=dtype, device=device)
    v_buffer = torch.randn(total_prefix, h_kv, v_head_dim, dtype=dtype, device=device)
    if kv_dtype is not None:
        k_buffer, v_buffer = k_buffer.to(kv_dtype), v_buffer.to(kv_dtype)
    kv_indptr = torch.arange(
        0, total_prefix + 1, prefix_len, dtype=torch.int32, device=device
    )
    # kv_indices is int64 in production (TritonAttnBackend allocates int64).
    kv_indices = torch.arange(total_prefix, dtype=torch.int64, device=device)
    n = bs * l_ext
    q = torch.randn(n, h_q, head_dim, dtype=dtype, device=device)
    k = torch.randn(n, h_kv, head_dim, dtype=dtype, device=device)
    v = torch.randn(n, h_kv, v_head_dim, dtype=dtype, device=device)
    qo_indptr = torch.arange(0, n + 1, l_ext, dtype=torch.int32, device=device)
    return q, k, v, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices, l_ext


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l-ext", type=int, default=4, help="draft tokens per seq")
    ap.add_argument("--h-q", type=int, default=16)
    ap.add_argument("--h-kv", type=int, default=2)
    ap.add_argument("--head-dim", type=int, default=256)
    ap.add_argument(
        "--sm-scale", type=float, default=None, help="default 1/sqrt(head_dim)"
    )
    ap.add_argument("--bs", type=int, nargs="+", default=[1])
    ap.add_argument(
        "--ctx", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384]
    )
    ap.add_argument("--kv-dtype", nargs="+", choices=["bf16", "fp8"], default=["bf16"])
    args = ap.parse_args()

    if not (is_gfx95_supported() or is_gfx942_supported()):
        raise SystemExit(
            "This benchmark is for AMD MI35x (gfx950) and MI300X (gfx942): the "
            "verify kernel's block configs and CDNA launch hints are tuned there, "
            "so results on other hardware are not representative."
        )

    if not torch.cuda.is_available():
        raise SystemExit("GPU required")
    device, dtype = "cuda", torch.bfloat16
    hd, vhd = args.head_dim, args.head_dim
    sm_scale = args.sm_scale if args.sm_scale is not None else 1.0 / (hd**0.5)
    fp8 = torch.float8_e4m3fnuz if is_gfx942_supported() else torch.float8_e4m3fn

    print(
        f"verify-split-KV vs extend_attention_fwd  "
        f"(l_ext={args.l_ext}, H_Q={args.h_q}, H_KV={args.h_kv}, head_dim={hd}, "
        f"sm_scale={sm_scale:g})\n"
    )
    print(
        f"{'kv':>5} {'bs':>4} {'ctx':>8} {'extend(ms)':>12} {'splitkv(ms)':>12} "
        f"{'speedup':>9} {'splitkv GB/s':>13}"
    )
    for kv_name, bs, ctx in itertools.product(args.kv_dtype, args.bs, args.ctx):
        kv_dtype = fp8 if kv_name == "fp8" else None
        elt = torch.tensor([], dtype=kv_dtype or dtype).element_size()
        kv_bytes_per_tok = 2 * args.h_kv * hd * elt
        q, k, v, kb, vb, qo, kvp, kvi, mle = build_inputs(
            ctx, args.l_ext, args.h_q, args.h_kv, hd, vhd, dtype, device, bs, kv_dtype
        )
        o = torch.empty(q.shape[0], args.h_q, vhd, dtype=dtype, device=device)

        def run_extend():
            extend_attention_fwd(
                q,
                k,
                v,
                o,
                kb,
                vb,
                qo,
                kvp,
                kvi,
                None,
                True,
                None,
                mle,
                1.0,
                1.0,
                sm_scale=sm_scale,
            )

        def run_split():
            verify_splitkv_fwd(
                q,
                k,
                v,
                o,
                kb,
                vb,
                qo,
                kvp,
                kvi,
                None,
                True,
                None,
                mle,
                1.0,
                1.0,
                sm_scale=sm_scale,
            )

        # Ensure the split-KV path actually handled this shape before timing it
        # (verify_splitkv_fwd returns False + no-ops on unsupported cases).
        assert verify_splitkv_fwd(
            q,
            k,
            v,
            o,
            kb,
            vb,
            qo,
            kvp,
            kvi,
            None,
            True,
            None,
            mle,
            1.0,
            1.0,
            sm_scale=sm_scale,
        ), "verify_splitkv_fwd did not handle the verify shape"

        t_ext = triton.testing.do_bench(run_extend)
        t_spl = triton.testing.do_bench(run_split)
        kv_bytes = int(kv_bytes_per_tok) * ctx * bs
        gbs = kv_bytes / (t_spl * 1e-3) / 1e9
        print(
            f"{kv_name:>5} {bs:>4} {ctx:>8} {t_ext:>12.3f} {t_spl:>12.3f} "
            f"{t_ext / t_spl:>8.2f}x {gbs:>12.0f}"
        )


if __name__ == "__main__":
    main()
