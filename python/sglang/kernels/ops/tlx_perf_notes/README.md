# TLX performance notes (Muse Spark, MI355X / gfx950)

This directory is SGLang's own (not vendored from fbtriton). It records each place where a TLX kernel used by Muse
Spark was measured against the kernel it replaces or competes with: plain Triton, FlyDSL, or aiter HIP. Each note
covers what the gap is, why it exists, and what closes it.

The TLX here is **uTLX**, the triton-ext plugin (`triton-utlx-rocm`; post6 until 12/09, now the local `3.9.0.post7+attnparity` build) on stock triton-rocm 3.9, not a
build of Meta's fbtriton fork. Several gaps come from uTLX features that are stubs. `utlx_from_fbtriton.md` lists
what to port from fbtriton to close them.

## Status (2026-12-09)

Ratios are TLX time ÷ baseline time, so below 1.00 means TLX is faster.

| TLX kernel | Baseline | Microbenchmark | In the server | Verdict | Note |
|---|---|---|---|---|---|
| Fused QKV split-K main loop (`tlx_splitk_partial`) | Triton loop (`triton_splitk_partial`) | 0.98-1.04 | 11.85 vs 11.8-11.9 us | **parity** | `splitk_loop_vs_triton.md` |
| Fused router/pooler (joint) split-K main loop | Triton loop | 1.02-1.05 | 21.5 vs 20.2-20.3 us (1.06) | small gap, about 1 us | `splitk_loop_vs_triton.md` |
| One-stage all-reduce, up to 128 KiB (`_one_stage_kernel`) | aiter `ar_ll_gfx9` / `cross_device_reduce_2stage` | 0.62 at 64 KiB, 0.91 at 128 KiB | kernel faster; step time unchanged | **ahead** (kernel) | `allreduce_vs_aiter.md` |
| Full-layer verify (`muse_verify_tlx` on `tlx.ops` paged_attn decode) | FlyDSL `muse_verify_fly` | 0.80-1.20 | 39.4 vs 42.6 us per layer (0.92) | **ahead** in the server | `paged_attn_verify_vs_flydsl.md` |
| Full-layer prefill (`muse_extend_tlx`, FP8 Q/K/P/V) | FlyDSL `muse_extend_fly` | **1.05-1.10** with uTLX `plotfi/utlx-attn-parity` (1.10-1.22 on uTLX post6; 1.25-1.46 before) | 4.95 vs ~4.5 ms per 16K chunk (~1.10; 12/09 profile) | **near parity** | `paged_attn_prefill_vs_flydsl.md` |
| Prefill on vendored `tlx.ops` `paged_attention_prefill` (BF16 Q) | FlyDSL `muse_extend_fly` | about 4.5 | not run | not usable | `paged_attn_prefill_vs_flydsl.md` |

## Server profile, 12/09 (`muse-prof/shahnameh_full_run_bad_new_12_8_2_flydsl_parity`)

TLX attention (extend + verify), TLX all-reduce, TLX boundary norm and TLX router GEMM, on uTLX
`3.9.0.post7+attnparity`. One 183,774-token request with 2,000 completion tokens; GPU time summed over 8 ranks.

The run hit the collective stalls (`TODO.md` item 8): calls over 10 ms made up 139 s of the 274 s. The right-hand
column removes them.

| Category | Distinct kernels | Launches | GPU time | GPU time, stalls removed |
|---|---|---|---|---|
| TLX | 17 (10.5%) | 4,404,495 (65.9%) | 229.2 s (83.7%) | 97.2 s (74.5%) |
| Triton | 43 (26.5%) | 1,424,631 (21.3%) | 10.1 s (3.7%) | 10.1 s (7.7%) |
| Gluon | 1 (0.6%) | 4,416 (0.1%) | 0.9 s (0.3%) | 0.9 s (0.7%) |
| **Triton family** | **61 (37.7%)** | **5,833,542 (87.3%)** | **240.2 s (87.8%)** | **108.2 s (83.0%)** |
| aiter comm (HIP) | 4 (2.5%) | 30,504 (0.5%) | 14.3 s (5.2%) | 3.0 s (2.3%) |
| RCCL | 1 (0.6%) | 23,400 (0.4%) | 9.8 s (3.6%) | 9.8 s (7.5%) |
| CK | 3 (1.9%) | 22,816 (0.3%) | 3.9 s (1.4%) | 3.9 s (3.0%) |
| ATen | 71 (43.8%) | 472,960 (7.1%) | 2.8 s (1.0%) | 2.8 s (2.1%) |
| hipBLASLt | 15 (9.3%) | 48,000 (0.7%) | 1.5 s (0.5%) | 1.5 s (1.2%) |
| HIP runtime copies | 3 (1.9%) | 184,280 (2.8%) | 0.9 s (0.3%) | 0.9 s (0.7%) |
| FlyDSL | 1 (0.6%) | 28,880 (0.4%) | 0.1 s (0.0%) | 0.1 s (0.1%) |
| sgl-kernel (HIP) | 2 (1.2%) | 29,360 (0.4%) | 0.1 s (0.0%) | 0.1 s (0.1%) |
| aiter (HIP) | 1 (0.6%) | 11,648 (0.2%) | 0.1 s (0.0%) | 0.1 s (0.1%) |

Classification:
- **TLX** includes the Triton split-K kernels whose main loop is TLX (`_qkv_fused_kernel`, `_joint_fused_kernel`).
- **Triton** includes the inventory's "triton?" kernels (checked by definition site) and three inductor kernels.
- **FlyDSL** is aiter's `comm_fused_moe` `_reduce`.

## Not compared here

These TLX kernels also run in Muse Spark but were not A/B-tested against a Triton or FlyDSL version in this work:
- the `tlx.ops` mm GEMM (`SGLANG_USE_TLX_GEMM`);
- MoE;
- the boundary norm;
- the router GEMM.

The one earlier spot check had the TLX norm at 4.9 us against Triton `_fused_norm_residual` at 8.9 us.

## Answer to "is TLX at parity?"

Mostly yes. Prefill attention is the exception.
- The split-K loops are at parity (QKV) or within about 1 us (joint).
- The all-reduce and verify kernels are already faster than what they replace.
- Prefill was 1.25-1.46x FlyDSL. Update (2026-12-09, later): with the triton-ext branch `plotfi/utlx-attn-parity`
  (wave-local `warp_any`, see `utlx_from_fbtriton.md`) the kernel runs a lazy rescale at 3 waves / SIMD and is
  1.05-1.10x FlyDSL (installed in sglang-utlx39-venv on 12/09). On uTLX post6 it falls back to the CTA-wide vote at 2 waves: 1.10-1.22x.
- Verify's graph-replay gap (1.03-1.21x at 2+ requests and 32K+) is unchanged: it is the vendored decode kernel's
  design, not a uTLX stub.

Open work is collected in `TODO.md`; a one-page summary of where TLX wins and loses is `wins_and_losses.md`.

## Shared tooling notes

- **rocprofv3 crashes once libtriton loads** (`llvm::SmallPtrSetImpl::makeIterator`). For hardware counters:
  - load FlyDSL kernels without importing triton (stub the `aiter` packages and import the module by path);
  - launch cached TLX HSACOs through `hipModuleLaunchKernel`.
- **Import order:** import FlyDSL modules before uTLX. Otherwise FlyDSL's MLIR GPU-launch translation asserts (`SelectObjectAttr.cpp`).
- **Timing method:** CUDA-graph replay, with L2 flushed or cold weights where noted.
