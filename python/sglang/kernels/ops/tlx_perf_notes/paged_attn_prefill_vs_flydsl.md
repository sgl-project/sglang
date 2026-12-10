# Full-layer prefill (extend) attention: TLX vs FlyDSL

**TLX kernel.** `kernels/ops/attention/muse_extend_tlx.py`, a TLX port of `muse_extend_gluon.py`.
- FP8 Q x K and FP8 P x V on the 32x32x64 f8f6f4 MFMA, via `tl.dot_scaled` on pinned `amd_mfma_layout` operands.
- The row sum is taken on the matrix core (ones @ P), as FlyDSL does.
- Flag: `SGLANG_ROCM_MUSE_EXTEND_TLX` (default off), full layers only.

**Baseline.** FlyDSL `muse_extend_fly` (`kernels/ops/attention/muse_extend_flydsl.py`).

**Muse shape.** One request, a 16384-token chunk after a cached prefix of 0-168K, 2 KV heads, GQA 8, D64, page 16.

## Update (2026-12-09, later): 1.05-1.10x FlyDSL

triton-ext branch `plotfi/utlx-attn-parity` (commit c534852) adds a wave-local `tlx.warp_any`. `muse_extend_tlx.py`
now uses it, plus the cheap fixes below.

| Prefix | FlyDSL | TLX now | Ratio |
|---|---|---|---|
| 0 | 461 us | 486 us | 1.05 |
| 16K | 1227 us | 1351 us | 1.10 |
| 64K | 4050 us | 4472 us | 1.10 |
| 128K | 7614 us | 8335 us | 1.09 |
| 168K | 9610 us | 10464 us | 1.09 |

Accuracy is unchanged (rel-L2 equal to FlyDSL's).

What each step bought, measured on the A/B harness (TLX / FlyDSL):

| Configuration | Ratio |
|---|---|
| Kernel before this work | 1.31-1.42 |
| + longest-first grid | 1.30-1.32 |
| + lazy rescale on the wave-local `warp_any` (vote on the tile max; the 64-compare form spills) | 1.25-1.27 |
| + `llvm_fn_attrs` `amdgpu-agpr-alloc=0,0` (removes about 100 `v_accvgpr` moves per tile) | 1.10-1.16 |
| + `l_fresh` row sum + 3 waves / SIMD (36 VGPRs spill, still faster) | 1.06-1.15 |

Without the wave-local vote (uTLX post6), turning AGPRs off and running 3 waves spills badly. There the kernel
keeps the eager rescale at 2 waves: 1.14-1.29x.

Tried, with no gain:
- `amd_sched_barrier` fences around the exps and before the V reads (now real, not no-ops): the register count is
  unchanged.
- Swizzled K/V LDS layouts, now kept by triton-ext #199: 16/2/4 is neutral; 16/1/4 and 16/1/8 are 3-4% slower.

**What is left.**
- The 36 spilled VGPRs at 3 waves.
- LDS bank conflicts.
- Per-lane page-id gathers.

FlyDSL's own time varies by about 5% between runs at 64K, which is about the size of the remaining gap at some
prefixes.

## Why the server prefill got 12% faster (12/08 vs 12/09 profiles)

**What changed between the two runs.** Same 183,774-token request, same TP8 server flags.
- 12/08: the old `muse_extend_tlx.py` on uTLX post6.
- 12/09: the new kernel on uTLX `3.9.0.post7+attnparity`.

**Server result.**
- `_muse_extend_tlx_kernel`: 5601 -> 4948 us per call on rank 0, -11.7%; 1075 -> 950 ms per request.
- By chunk (16 full layers each): 0.81x on chunk 0 (prefix 0), 0.87-0.89x on every chunk from 16K to 176K, and
  0.94x on the final 3.5K-token chunk.

**Attribution.** `utlx-attn-parity/ext_var.py` + `ab2.py`, one GPU, 16K chunk, adding each change in turn:

| Step | Prefix 0 | 80K | 160K | Registers |
|---|---|---|---|---|
| Old kernel | 670 | 6515 | 12232 | 128 V + 109 A, 2 waves |
| + longest-first grid | 604 (-10%) | 6319 (-3%) | 12107 (-1%) | same |
| + lazy rescale (wave-local `warp_any`) | 597 (-1%) | 6056 (-4%) | 11786 (-3%) | 128 V + 120 A |
| + `l_fresh` row sum | 532 (-11%) | 5593 (-8%) | 10601 (-10%) | 128 V + 110 A, SGPR spills gone |
| + AGPRs off | 516 (-3%) | 5476 (-2%) | 10377 (-2%) | 226 V + 0 A |
| + 3 waves / SIMD (shipped) | 495 (-4%) | 5417 (-1%) | 10237 (-1%) | 168 V, 36 spilled |

Taking one change out of the shipped kernel instead:
- **Grid order:** costs +15% at prefix 0 and nothing at 80K-160K.
- **`l_fresh`:** costs +8-11% everywhere.

**Why: the hot loop, per 128-key tile** (interior, unmasked loop of the dumped ISA):

| Step | Instructions | VALU | `v_accvgpr` moves | `v_pk_*` |
|---|---|---|---|---|
| Old kernel | 414 | 332 | 46 | 54 |
| + lazy rescale | 401 | 314 | **103** | 28 |
| + `l_fresh` | **321** | 236 | 21 | 28 |
| + AGPRs off | 293 | 208 | 0 | 32 |
| + 3 waves | 295 | 209 | 0 | 32 |

- **Lazy rescale alone saves little.** It takes the 24 rescale multiplies (`acc` and the 16-register `l`
  accumulator) off the common path. But the two accumulators now merge across a branch while living in AGPRs, and
  the AGPR copies more than double.
- **`l_fresh` is what makes it pay.** The ones-MFMA lands in a fresh zero accumulator each tile and only one value
  per column is carried. The 16-register carried accumulator and most of the copies disappear: -80 instructions per
  tile. Before the lazy rescale, `l_fresh` was worth only 1-2%; the two need each other.
- **AGPRs off** removes the remaining 21 copies.
- **3 waves / SIMD** leaves the hot loop the same; its spills sit outside the loop, and the extra wave hides
  latency.
- **The longest-first grid** changes no instructions. It moves the long causal blocks out of the tail of the
  launch, which matters only when the chunk is a large share of the context.

**What the plugin contributes.** The old kernel runs the same on post6 and on the new build (668 vs 670 us at prefix
0, 12,219 vs 12,232 us at 160K), so the newer triton-ext base commits (#198, #199) change nothing here. The new
plugin's part is the wave-local vote, plus being able to afford 3 waves.

**On post6,** the same source falls back to the CTA-wide vote at 2 waves: 1.10-1.22x FlyDSL. Lazy rescale with the
CTA-wide vote beats the eager rescale there too (5920 vs 6090 us at 80K, 11,256 vs 11,897 us at 160K), so the kernel
always uses lazy rescale now.

**Open question.** The benchmark gain at 80K-160K is 15-17%, the server's 12%. A contiguous block table is ruled
out: random and contiguous pages give the same times. See `TODO.md` item 2.

## Measurements before this work

- **Accuracy:** TLX agrees with FlyDSL to about 2e-5 rel-L2.
- **Microbenchmark:** TLX/FlyDSL is 1.25-1.46x per chunk (graph replay). The 2026-12-09 rerun:
  - prefix 0: 657 vs 456 us (1.44x);
  - prefix 64K: 5210 vs 3581 us (1.46x).
- **Server:** 5.6 vs 4.5 ms per chunk, about +1.7 s of GPU time per 184K-token request.

The vendored `tlx.ops` `paged_attention_prefill` (`kernels/ops/attention/tlx_paged_attn_prefill.py`) is not a candidate:
- It takes BF16 Q only, so the FP8 query must be dequantized and both products run at the BF16 MFMA rate.
- It is about 4.5x FlyDSL at every prefix: 2083 vs 455 us at prefix 0, 43.5 vs 9.5 ms at 168K.
- It is more accurate (rel-L2 2e-3 vs 2.4e-2 against fp32), but too slow.

## Hardware counters (prefix 64K + 16K chunk)

| Counter | FlyDSL | TLX | TLX / FlyDSL |
|---|---|---|---|
| busy cycles | 2.21e8 | 2.86e8 | 1.30 |
| VALU instructions | 8.69e8 | 1.28e9 | **1.47** |
| VALU active cycles | 1.37e9 | 1.74e9 | 1.27 |
| transcendental (exp) | 3.03e8 | 3.07e8 | 1.01 |
| MFMA instructions / busy | 4.72e7 / 3.02e9 | same | 1.00 |
| LDS bank-conflict cycles | 1.51e8 | 6.05e8 | **4.00** |
| LDS active / LDS wait | 4.5e8 / 3.7e7 | 9.1e8 / 1.46e8 | 2.0 / 3.9 |
| VMEM instructions | 2.85e7 | 3.91e7 | 1.37 |
| SALU instructions | 1.87e8 | 1.06e8 | 0.57 |

## Interior loop, per 128-key tile per wave

| | FlyDSL | TLX |
|---|---|---|
| Instructions | about 265 | about 342 |
| VALU-type | about 168 | about 258 |
| Rescale (`v_pk_mul` on acc + l, alpha exp) | 0 (out of line, rare) | 24 + 1 |
| `v_accvgpr` copies | 0 | about 35 |
| Page-id loads | 2 (wave-uniform) | 4 (per lane), plus 64-bit address math and masks |
| Registers | 156 VGPR | 128 VGPR + 110 AGPR = 238, 10 SGPR spills |
| Waves per SIMD | 3 | 2 |

Both kernels do the same matrix-core work. TLX loses on VALU count, LDS bank conflicts and occupancy.

## Causes, ranked, with measurements

1. **Grid order.** FlyDSL launches the longest causal blocks first; TLX launches the shortest first, so the long blocks
   form the tail.
   - Reversing the q-block index is 10-14% faster at prefix 0-16K and neutral at long prefixes.
   - **Free; not yet applied to `muse_extend_tlx.py`.**
2. **Rescale on every tile.**
   - FlyDSL rescales only when a score exceeds the running max. A ballot makes the branch wave-uniform, and
     `llvm.expect` moves the rescale block out of line.
   - uTLX can only express a program-wide `if`, which needs a cross-warp reduction plus a barrier. That measured 4-18%
     slower than always rescaling.
   - Ceiling: freezing the max (timing only, wrong numerics) gains 8-9%.
   - **Needs fbtriton** `warp_predicate(wave_uniform=True)` / `warp_any`.
3. **Register pressure: 238 vs 156 registers, so 2 vs 3 waves.**
   - Where the extra registers go:
     - LLVM hoists every K/V LDS read early, while FlyDSL fences its phases with `sched_barrier`;
     - the carried 16-register `l` accumulator;
     - Q^T duplicated across AGPRs;
     - per-lane page and pointer vectors;
     - index vectors spilled to AGPRs.
   - `amdgpu-agpr-alloc=0` gains 0-3%. `mfma_vgpr_form` changes nothing.
   - `waves_per_eu=3` spills 221 registers and runs 3.3x slower.
   - Taking the row sum from a fresh MFMA (`l_fresh`) is worth 1-2%.
   - **Needs fbtriton** register-class placement, `rematerialized_range` and scheduling barriers.
4. **LDS bank conflicts: 4x the cycles.**
   - TLX's K/V tiles are unswizzled. uTLX's `local_alloc` silently ignores a `swizzled_shared_layout_encoding`.
   - FlyDSL XOR-swizzles 16-byte chunks by row (chunk bit 0 ^= r1, bit 1 ^= r2 ^ r3), so both its `ds_read_b128` K reads
     and its `ds_read_b64_tr_b8` V reads are conflict-free.
   - Tried:
     - **Exact FlyDSL swizzle** as a `shared_linear` layout: the layout builds, but the direct-to-LDS copy then needs a
       per-lane XOR'd pointer layout, which upstream rejects ("register, lane, and block bases must move in at most
       one dimension").
     - **Padded layouts:** [1024:+16] is neutral; [256:+16] drops to dword copies and is 15-20% slower.
     - **Passing standard swizzled layouts through** (uTLX `local_alloc` patched to pin them, 2026-12-09): vec 16,
       perPhase 1-2, maxPhase 4 compile and stay correct. The copies stay `buffer_load ... lds`, but with 5x the
       address permutes (20 vs 4). The result is 5-10% slower (prefix 0: 694-703 vs 657 us; 64K: 5559-5717 vs
       5210 us). Bank-conflict counters for these variants were not collected.
   - Getting FlyDSL's result needs the swizzle applied as uniform per-page address math, not as per-lane permutes.
5. **Scheduling.**
   - FlyDSL builds each phase explicitly:
     - `sched_barrier` fences, with all 32 `pk_fma` exponent arguments formed before the exps;
     - explicit `vmcnt`, plus a bare `s_barrier` instead of a fence;
     - per-LDS-stage alias scopes;
     - a 2x unroll with static stage offsets.
   - uTLX's `amd_sched_barrier` and `amd_iglp_opt` emit nothing. Not separately quantified.
6. **Minor: page addressing.**
   - TLX gathers page ids per lane (VMEM 1.37x), with 64-bit address multiplies and masks: about 20 VALU per tile.
   - FlyDSL uses scalar per-page buffer descriptors, which is where its extra SALU comes from.
   - Needs `assume_uniform` (`v_readfirstlane`) to keep page ids in SGPRs.

## What closes it

| Step | Where | Expected |
|---|---|---|
| Longest-first grid + `l_fresh` | `muse_extend_tlx.py`, works in uTLX today | 1.30-1.45x down to 1.26-1.32x (measured) |
| Wave-uniform lazy rescale | port `warp_predicate` / `warp_vote` to uTLX | up to 8-9% |
| Sched barriers, register-class hints, `rematerialized_range` | port to uTLX | the 2-vs-3-wave and VALU gap; unmeasured |
| Uniform page-id loads | port `assume_uniform` | a few % |
| LDS swizzle without per-lane permutes | backend change (fbtriton support unverified) | most of the 4x conflict cycles |

None of the ablations changed which configuration is best: knob sweeps over tile 64/128/256, waves_per_eu 1-3 and
4/8 warps all came back to tile 128, waves_per_eu 2, 4 warps.

## Reproduce

Out-of-tree scripts:
- `bench_extend.py`: timing.
- `var_tlx.py` + `ab.py` (+ `ab_swz.py` for the swizzle patch): ablations.
- `prof_direct.py` + `fly_noimport.py`: counters.
- `isa_loops.py`: per-loop instruction mix.

Server A/B: `SGLANG_ROCM_MUSE_EXTEND_TLX=0|1`.
