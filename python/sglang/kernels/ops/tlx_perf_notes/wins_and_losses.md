# Where TLX wins and loses against the kernels it replaces (Muse Spark, MI355X, 2026-12-09)

Ratios are TLX time / alternative time, so below 1.00 means TLX is faster.

**Configuration:**
- uTLX: the local `triton-utlx-rocm 3.9.0.post7+attnparity` build (triton-ext `plotfi/utlx-attn-parity`), unless a
  row says post6.
- Microbenchmarks: one GPU, CUDA-graph replay. Server numbers: TP8 with the TLX flags on.

The per-kernel notes beside this file have the details; `TODO.md` lists the follow-ups.

## Where TLX is worse

| Case | TLX / alternative | Why, and status |
|---|---|---|
| **Verify attention, graph replay, 2+ requests at 32K+ context** | **1.03-1.21** vs FlyDSL `muse_verify_fly`; 1.21 at 2 x 131K and 2 x 190K, 1.20 at 4 x 32K | The vendored decode kernel splits 256 keys over 4 warps, so every tile pays 20 barriers plus LDS round trips for the cross-warp max/sum. Its split count is a power of two. TODO items 4-6. [`paged_attn_verify_vs_flydsl.md`] |
| Verify attention, cold L2, 4 x 131K | 1.06 vs FlyDSL | Grid quantization: about 512 programs on 256 CUs. TODO item 5. |
| **Prefill attention** (`muse_extend_tlx`) | **1.05-1.11** vs FlyDSL `muse_extend_fly`; 1.11-1.23 on uTLX post6 | 36 VGPRs spill at 3 waves, LDS bank conflicts, page ids loaded per lane. Down from 1.25-1.46. TODO item 1. [`paged_attn_prefill_vs_flydsl.md`] |
| Joint (router/pooler) split-K main loop | 1.02-1.05 vs the Triton loop; 1.06 in the server (21.5 vs 20.2-20.3 us) | About 1 us per launch, cause unknown. TODO item 13. [`splitk_loop_vs_triton.md`] |
| One-stage all-reduce at 192 KiB and above | slower than aiter | Not used: `SGLANG_TLX_ALLREDUCE_MAX_BYTES` = 128 KiB keeps aiter for larger sizes. A zero-copy two-stage needs graph-buffer registration (TODO item 12). [`allreduce_vs_aiter.md`] |
| Two-stage all-reduce with copy-in, 128 KiB | 7.5 vs 7.05 us (aiter) | Not used; the one-stage kernel wins at this size. |
| Vendored `tlx.ops` `paged_attention_prefill` (BF16 Q) | about 4.5 vs FlyDSL | Not used; the FP8 `muse_extend_tlx` replaced it. |
| `tlx.ops` paged decode auto plan for 8 query tokens (LDS path) | 1.2-2.5 vs FlyDSL | Not used; `muse_verify_tlx` forces the direct-KV plan. |

## Where TLX is better

| Case | TLX / alternative |
|---|---|
| **All-reduce, 64 KiB** (MoE output) | **0.62**: 5.1 vs 8.2 us, aiter `ar_ll_gfx9` (TP8, slowest rank) |
| All-reduce, 128 KiB (o_proj output) | 0.91: 6.45 vs 7.05 us, aiter `cross_device_reduce_2stage` |
| **Verify attention, one request, any context** (graph replay) | **0.80-1.02** vs FlyDSL |
| Verify attention, cold L2, 1 x 190K | **0.73**: 28.9 vs 39.4 us |
| Verify attention, cold L2, 8 x 131K | 0.92: 102.7 vs 111.3 us |
| Verify attention, cold L2, 8 x 32K | 0.96: 32.1 vs 33.4 us |
| **Verify attention in the server, per full-layer call** | **0.92**: 39.4 vs 42.6 us (partition 28.3 + reduce 4.8 + a separate 6.3 us norm-gate launch, against FlyDSL 37.8 + fused reduce/norm-gate) |
| **Prefill attention vs the Triton-family alternative** (Gluon `muse_extend_gluon`) | **0.71-0.84**: 486 vs 682 us at prefix 0, 10.45 vs 12.49 ms at prefix 168K |
| QKV split-K main loop | 0.98-1.00 vs the Triton loop (m = 8: 0.983, m = 16: 0.997); server parity, 11.85 vs 11.8-11.9 us |
| Fused norm (one spot check, 12/04) | 4.9 vs 8.9 us, Triton `_fused_norm_residual` |

## Caveats

- **Kernel wins vs end-to-end.** The all-reduce wins do not show up in step time. Each call's duration is dominated
  by waiting for the slowest rank (about 165 us per call either way).
- **The collective stalls are not TLX-specific.** They hit TLX, aiter and NCCL collectives, and even compute
  kernels: a 1.1 s `_moe_gemm_kernel` in the 12/09 profile. Kernel comparisons here exclude them. TODO item 8.
- **Not compared yet.** The TLX mm GEMM, MoE, boundary norm and router GEMM have no A/B against a Triton, FlyDSL or
  aiter version. They are about 18% of GPU time without stalls. TODO item 21.
