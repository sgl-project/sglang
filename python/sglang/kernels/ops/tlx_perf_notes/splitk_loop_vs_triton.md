# Fused split-K main loop: TLX vs Triton

**Kernels.** `_qkv_fused_kernel` (`kernels/ops/attention/qkv_proj_qk_norm_rope_cache_fused.py`) and
`_joint_fused_kernel` (`kernels/ops/moe/joint_router_pooler_topk_fused.py`). Each fuses a split-K GEMM with its
epilogue.

**Main loop.** `SGLANG_USE_TLX_SPLITK_LOOP` (default on) selects between two loops that produce identical bits:
- `tlx_splitk_partial`, in `kernels/ops/gemm/tlx_splitk.py`;
- `triton_splitk_partial`, in `kernels/ops/gemm/splitk_tile.py`.

The Triton loop is plain `tl.load` + `tl.dot`. The TLX loop is a hand-written pipeline: NB LDS buffers filled by
direct-to-LDS `buffer_load_to_local`, async commit/wait groups, and `num_stages=1`.

## Shape of the work

Each program computes a 16 x 64 partial over a K slice of 1024.
- That is 8-16 K tiles and 32 MFMAs (16x16x32 bf16) per warp in total.
- So there are only 2-4 MFMAs per K tile per warp.
- Any per-tile synchronization or bookkeeping is large relative to the math.

## The gap (before 99d7b40290): 1.035-1.087x Triton

The original loop came from the `tlx.ops` matmul kernel, where large tiles hide this overhead. Here it cost three
things on every K tile.
1. **Two workgroup barriers.**
   - One read-after-write barrier, after the async wait.
   - One write-after-read barrier, before refilling the buffer that was just read.
   - The unrolled form still had 29 barriers for 32 MFMAs.
2. **About 25 SALU per iteration** for `kt % NB` indices and refill offsets, because the loop stayed rolled.
3. **No scheduling across iterations**, since barriers sat inside a rolled loop.

Triton's AMD backend instead fully unrolled the 8-tile loop: 32 MFMAs in straight-line code, about 9 barriers,
constant indices. Both loops use the same `buffer_load ... lds` copies and move the same bytes.

## Fix (99d7b40290, in PR #55498)

`tlx_splitk_partial` changed in three ways:
1. **Full unroll** with `tl.static_range`.
2. **Lagged refill.** Iteration `kt` refills the buffer of tile `kt - 1`. That buffer was read before the previous
   barrier, so the write-after-read barrier goes away.
3. **Exact wait depth:** `async_load_wait_group(min(NB - 2, KT - 2 - kt))`.

The results stay bitwise equal: 84 tests in `test/registered/kernels/ops/gemm/test_muse_spark_fused_splitk.py`.

| Kernel (shipped config) | Before | After |
|---|---|---|
| QKV m=8 | 1.035 | **0.983** |
| QKV m=16 | 1.037 | **0.997** |
| QKV m=32 | 1.056 | 1.037 |
| joint m=8 | 1.087 | 1.052 |
| joint m=16 | 1.051 | 1.022 |

Server, average per launch over 8 TP ranks:

| Kernel | TLX | Triton |
|---|---|---|
| QKV | 11.85 us | 11.8-11.9 us |
| joint | 21.5 us | 20.2-20.3 us |

## Ruled out

| Hypothesis | Evidence | Verdict |
|---|---|---|
| LDS bank conflicts | TLX had 296k-590k conflicts per dispatch, Triton about 0. The cause is reusing the `tlx.ops` mm swizzle bases (`_wg_swizzled_offset_bases`), which are not conflict-free for 16-row tiles. Fixing the A tile cut LDS-active cycles to Triton's level. | No wall-time change. The loop is HBM-bound. |
| Fixing the B tile's layout as well | The weight loads became uncoalesced | 18-37% slower |
| Memory traffic | DRAM, L2 and atomic counters identical | Not the cause |
| Tile size | BK 128/256 for joint: 1.11-1.22x | Not the cause; the shipped configs are the best |

## Remaining gap: joint, about 0.5-1 us (2-6%)

Cause not yet found. Leads:
- the joint kernel's LDS conflicts, which don't depend on the operand layout;
- its A loads compiling to `buffer_load_dword`;
- BK 64 vs Triton's BK 128 instruction schedule.

Nothing from fbtriton is needed for this loop. All three fixes were in the TLX source.

## Reproduce

- `python test/manual/kernels/bench_muse_spark_fused_splitk.py`
- Server A/B: `SGLANG_USE_TLX_SPLITK_LOOP=0|1`.
