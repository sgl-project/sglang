# What to port from fbtriton into uTLX

## Background

uTLX (triton-ext `extensions/utlx`, shipped as `triton-utlx-rocm`) provides the TLX language on stock Triton. Its
`utlx_plugin/amd_ops.py` reimplements Meta's AMD-only TLX builtins with upstream ops. The module docstring says the
results are the same but "the scheduling these ops ask for is lost". The measurements in this directory show where
that loss costs time.

## Paths

- **fbtriton:** `facebookexperimental/triton`, read at `3b41e4ff41`.
- **uTLX:**
  - Python: `utlx_plugin/` in the wheel.
  - Native op and pass table: `uTLXPlugin.cpp` / `ops/NewOps.cpp` in triton-ext. Ops are registered as `utlx_<name>`
    builder methods.

## Status (2026-12-09, later)

Items 1, 2 and 5 are ported on triton-ext branch `plotfi/utlx-attn-parity` (commit c534852, wheel
`triton_utlx_rocm-3.9.0.post7+attnparity`):
- **Item 1, the vote:** `tlx.wave_vote` is a new op with a ballot lowering after the AMD to-LLVM conversion.
  `warp_any` / `warp_all` use it, and `warp_predicate` becomes a branch inactive waves skip.
- **Item 1, `ttg.warp_predicate`:** not ported as an op; the Python builtin emits the branch directly.
- **Item 2:** rocdl `sched.barrier`, `sched.group.barrier` and `iglp.opt`.
- **Item 5:** `assume_uniform` is `rocdl.readfirstlane`.

The prefill kernel went from 1.31-1.46x to 1.05-1.10x FlyDSL. Item 6 landed upstream as triton-ext #199. Items 3
and 4 (register placement, `rematerialized_range`) remain; `llvm_fn_attrs` AGPR-off covered the prefill kernel's
need for item 3.

## Ranking

By measured or expected effect on the Muse Spark kernels; the cheapest item is listed first where impact is unknown.

| # | Feature | fbtriton | uTLX today | Unlocks | Effort |
|---|---|---|---|---|---|
| 1 | Wave-uniform predication | `ttg.warp_predicate`, `ttg.warp_vote` | select over the whole body; CTA-wide `tl.max` vote | lazy rescale: prefill up to 8-9%, verify | large |
| 2 | Scheduling hints | `rocdl.sched.barrier`, `sched.group.barrier`, `iglp.opt` | no-ops | phase fencing; less LDS-read hoisting and register pressure | **small** |
| 3 | Register-class control | `amdgpu.register_resident`, `register_class_anchor`, `scheduled_mfma`, `mfma_commit` | validated, then dropped | about 35 `v_accvgpr` copies per tile; 238-register footprint | medium |
| 4 | CSE-resistant index ranges | `amdgpu.rematerialized_range` | `tl.arange` | index vectors no longer spilled to AGPRs | small-medium |
| 5 | Wave-uniform scalars | `amdgpu.assume_uniform` (`v_readfirstlane`) | returns the input | page ids and base pointers in SGPRs | small |
| 6 | Honor the given shared layout | `local_alloc` pins any layout | pins only padded / `shared_linear` | intent preserved; not a speedup by itself here | small (Python) |

### 1. Wave-uniform predication (`warp_predicate`, `warp_any`)

**Why.** FlyDSL skips the softmax rescale unless some lane's max grew. A ballot makes the branch wave-uniform, so each
wave skips the block on its own.
- uTLX's `warp_predicate` (`amd_ops.py`) computes the body on every lane and selects the result, so the rescale
  always runs.
- uTLX's `warp_any` is `tl.max(pred) != 0` over the whole CTA. That is a cross-warp LDS reduction plus a barrier.
- Using that program-wide vote as an `if` measured 4-18% slower than always rescaling.
- The ceiling for skipping the rescale is 8-9% of prefill. Verify has the same pattern.

**fbtriton pieces.**
- Ops: `include/triton/Dialect/TritonGPU/IR/TritonGPUOps.td`:
  - `TTG_WarpPredicateOp` (line 997), with `ttg.predicate_yield`;
  - `TTG_WarpVoteOp` (line 1145).
- Verifiers: `lib/Dialect/TritonGPU/IR/Ops.cpp` (`WarpVoteOp::verify`, line 2332).
- Lowering:
  - `warp_vote`: `lib/Conversion/TritonGPUToLLVM/SPMDOpToLLVM.cpp` (`WarpVoteOpConversion`, line 30).
  - `warp_predicate` on AMD: `third_party/amd/lib/TritonAMDGPUToLLVM/ConvertWarpSpecializeToLLVM.cpp`
    (`lowerOneWarpPredicate`, line 175; `lowerWarpPredicateOps`, line 375).
  - Legality: `TritonGPUToLLVM.cpp:225-248`. Consumers: `MemoryOpToLLVM.cpp:1044`.
- Layout handling through the region: `lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp` (about 66
  references), TLX `PropagateLayout.cpp` / `Fixup.cpp`. Also `Membar.cpp` and `TritonToTritonGPUPass.cpp`.
- Frontend: `third_party/tlx/language/tlx/utility.py:195`, `warp_ops.py:26`. Builder: `triton_tlx.cc`
  (`create_warp_vote` line 1130, `create_warp_predicate_op` line 1755).

**Porting notes.** This is the largest port.
- A plugin cannot add ops to the TTG dialect, so uTLX would define both ops in its own dialect. It would need:
  - a lowering pass;
  - stock layout-conversion removal and Membar to treat the region as opaque, or teaching them about it.
- A smaller first step: a wave-level `warp_any` that lowers to an AMD ballot (`llvm.amdgcn.ballot`) and returns a
  per-wave-uniform `i1`, then an `scf.if` on it.
  - uTLX already registers `utlx_vote_ballot_sync`, as `ttng.vote_ballot_sync` (NVIDIA). Whether it lowers on AMD
    has not been checked.
  - The difficulty is that stock Triton treats an `scf.if` condition as program-uniform. The body must not contain
    layout conversions that insert barriers. That holds for the rescale (an elementwise multiply).

**Validate.** Port, then rerun the `RESCALE=2` ablation in the prefill A/B with the real primitive.

### 2. Scheduling hints (`amd_sched_barrier`, `amd_sched_group_barrier`, `amd_iglp_opt`)

**Why.** FlyDSL fences each phase of its loop (LDS reads, exponent math, exps, MFMAs). Without fences LLVM hoists every
K/V LDS read to the top of the iteration, which raises live registers and contributes to TLX's 2-vs-3-wave occupancy.
Variants 2/3 of `iglp_opt` interleave the exp unit with MFMAs for attention. In uTLX all three emit nothing
(`amd_ops.py:420`, `:434`). The HIP option `schedule_hint` also has no effect.

**fbtriton pieces.** The builder creates the ROCDL ops directly, with no dialect or pass work:
`third_party/tlx/dialect/triton_tlx.cc:1105-1119`
- `ROCDL::SchedBarrier(mask)`;
- `ROCDL::SchedGroupBarrier(mask, size, groupId)`;
- `ROCDL::IglpOpt(variant)`.

Optional: `TritonAMDGPUSchedGroupBarrierScheduler` (`third_party/amd/include/TritonAMDGPUTransforms/Passes.td:520`).
It annotates TTGIR ops with their final machine-instruction class and count, so group sizes stay correct after
lowering.

**Porting notes.** Stock libtriton already registers the ROCDL dialect (`rocdl.sched.barrier`, `rocdl.iglp.opt` and
`rocdl.sched.group.barrier` are in `libtriton.so`), and stock Gluon emits `create_amd_sched_barrier`. So this is:
- three `utlx_amd_*` entries in the uTLX op table;
- replacing the two no-op bodies in `amd_ops.py`.

Check that the ops keep their position through TTGIR passes, as they do in Gluon. **The cheapest item here; do it first.**

**Validate.** Add fences to `muse_extend_tlx.py` matching FlyDSL's phases. Compare VGPR+AGPR count and occupancy, then
time.

### 3. Register-class control (`amd_register_resident`, `amd_register_class_anchor`, `amd_scheduled_mfma` / `amd_dot`, `amd_mfma_commit`)

**Why.** TLX prefill keeps MFMA operands and results in AGPRs, so each tile has about 35 `v_accvgpr` copies.
- Q^T is copied between AGPRs every iteration, and index vectors spill to AGPRs.
- Total: 128 VGPR + 110 AGPR = 238, so 2 waves; FlyDSL uses 156 VGPR and gets 3 waves.
- `amdgpu-agpr-alloc=0` (all VGPR) gains only 0-3%, so the fix is placement, not a global switch.

**fbtriton pieces.**
- Ops: `third_party/amd/include/Dialect/TritonAMDGPU/IR/TritonAMDGPUOps.td`: `RegisterResidentOp` (line 1160),
  `RegisterClassAnchorOp` (line 1193), `ScheduledMfmaOp`, `MfmaCommitOp`.
- Lowering: `third_party/amd/lib/TritonAMDGPUToLLVM/DotOpToLLVM.cpp`, `DotOpToLLVM/MFMA.cpp`,
  `TritonGPUToLLVM.cpp`.
- Builder: `triton_tlx.cc:231-300`. Frontend: `third_party/tlx/language/tlx/mma_ops.py:128` and onward.

**Porting notes.** These are amdgpu-dialect ops that stock Triton does not have, and `scheduled_mfma` needs its own
MFMA lowering. Port `register_resident` and `register_class_anchor` first (tied inline-asm constraints); the MFMA
ops after.

### 4. `rematerialized_range`

**Why.** `tl.arange` results get CSE'd and kept live across the loop. In TLX prefill they end up spilled to AGPRs.
fbtriton's op keeps copies with distinct identities apart, so each range is recomputed next to its use.

**fbtriton pieces.** `amdgpu::RematerializedRangeOp`, built at `triton_tlx.cc` around line 220. Frontend in
`mma_ops.py`.

### 5. `assume_uniform`

**Why.** TLX loads page ids per lane: 4 loads per tile plus 64-bit address math and masks, about 20 VALU per tile, and
VMEM is 1.37x FlyDSL's. FlyDSL keeps page ids wave-uniform in scalar buffer descriptors.

**fbtriton pieces.** `amdgpu::AssumeUniformOp` (`TritonAMDGPUOps.td`), lowered to `v_readfirstlane` in
`third_party/amd/lib/TritonAMDGPUToLLVM/SPMDOpToLLVM.cpp:69`. Builder: `triton_tlx.cc:1935`. Also handled in
`third_party/amd/lib/Analysis/AxisInfoExt.cpp`.

**Porting notes.** One op and one lowering pattern.

### 6. Honor `swizzled_shared_layout_encoding` in `local_alloc`

**Why.** uTLX `local_alloc` (`utlx_plugin/mem_ops.py`) pins only padded and `shared_linear` encodings. It silently
drops a swizzled one and lets its layout pass choose. fbtriton's `local_alloc` (`third_party/tlx/language/tlx/mem_ops.py:437`)
uses the layout it is given.

**Measured (2026-12-09).** Routing swizzled encodings through uTLX's `_local_alloc_pinned` is a three-line Python
change.
- It compiles for the prefill K/V buffers and stays correct.
- The copies remain direct-to-LDS, with the swizzle applied as per-lane address permutes.
- It is 5-10% slower for this kernel.

So port it for faithfulness, and to stop silently ignoring user input. It does not by itself recover FlyDSL's
conflict-free LDS. That also needs the swizzle folded into uniform per-page address math. Whether fbtriton's AMD
backend accepts the exact FlyDSL XOR pattern for direct-to-LDS copies has not been verified; upstream rejects it.

## Not needed from fbtriton

- **Split-K loop:** the gap was loop structure, fixed in the TLX source (`splitk_loop_vs_triton.md`).
- **All-reduce:** already faster than aiter at its sizes (`allreduce_vs_aiter.md`).
- **Verify norm-gate and grid sizing:** SGLang-side changes (`paged_attn_verify_vs_flydsl.md`).

## Already-known functional gaps (not performance)

These are tracked separately in the uTLX gaps work; listed so this page is complete:
- `tlx.dot_scaled` is missing. Kernels here use `tl.dot_scaled` with pinned MFMA layouts instead.
- `amd_packed_dot2`, for BF16 GEMV.
- `local_slice` with runtime offsets.
- The `amd_mfma_layout(tiles_per_warp=)` keyword.
- fbtriton's `JITFunction.c_cache` fast-launch cache.

**`moe_routing` check.** Upstream `tlx.ops.moe_routing` is not vendored. Its `tl.where` on a `require_layout` tensor
failed `arith.select` verification on 3.9.0.post4 (uTLX gap G2, fixed in triton-ext). Recheck it on the installed
post6 before vendoring.
