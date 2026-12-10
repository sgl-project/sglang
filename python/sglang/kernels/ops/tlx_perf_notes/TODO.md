# Open items: TLX for Muse Spark on MI355X (as of 2026-12-09)

Ordered by expected payoff within each section. Evidence for each item is in the note named in brackets.

## Not committed or pushed yet

- **sglang worktree (`plotfi/muse-fused-splitk-tlx`), uncommitted:**
  - `kernels/ops/attention/muse_extend_tlx.py`: lazy rescale, longest-first grid, `l_fresh`, AGPRs off, 3 waves.
  - `muse_verify_tlx.py`.
  - The vendored `ops/attention/tlx_paged_attn_decode.py` and `tlx_paged_attn_prefill.py`.
  - The `kernels/README.md` TLX table rows and `ops/tlx_perf_notes/`.
  - The `environ.py` flags and the `aiter_backend.py` wiring, including the new "Muse extend TLX" log line.
  - Never commit the shadow-debug files or `python/pyproject.toml` (see the handoff README).
- **triton-ext `plotfi/utlx-attn-parity`:** commit c534852 is local only.
  - Open a PR against triton-lang/triton-ext.
  - Publish a real `triton-utlx-rocm` post release; the venv runs the local `3.9.0.post7+attnparity` wheel.
- **PR #55498:** the description does not mention the attention work yet.

## Attention

1. **Prefill, the remaining 1.05-1.10x gap** [`paged_attn_prefill_vs_flydsl.md`]:
   - 36 VGPRs spill at 3 waves / SIMD. They are outside the hot loop, but they still cost scratch traffic.
   - LDS bank conflicts: 4x FlyDSL's cycles before this work; not re-measured since.
   - Page ids are gathered per lane (4 loads per tile, plus 64-bit address math). The fix is one scalar load per page
     with `tlx.assume_uniform`, and one direct-to-LDS copy per page, as FlyDSL does.
   - Re-collect the hardware counters for the new kernel (`prof_direct.py` flow).
2. **Prefill, server vs benchmark.** The kernel change bought 12% in the server but 15-17% in the benchmark at the
   same prefixes. Contiguous vs random pages is ruled out.
   - Likely cause: the lazy rescale fires more often on real Q/K (recency bias) than on Gaussian test data.
   - To test: count rescales on captured real activations.
3. **Sliding-window layers are still off TLX.** Gluon `_muse_extend_kernel` (0.3% of GPU time), plus Triton
   `_swa_verify_partials` and `_reduce_norm_gate` (1.2%).
   - `muse_extend_tlx` supports windows (tested), but `aiter_backend.py` routes only full layers to it.
   - Evaluate it on sliding layers.
4. **Verify, fused norm-gate.** Pass `out_gate` to the TLX decode phase 2. That drops the separate
   `_rms_norm_gate_fwd` launch (6.2 us per call, ~12K calls per rank per request).
   [`paged_attn_verify_vs_flydsl.md`]
5. **Verify, grid size.** Use non-power-of-two splits sized to a multiple of the CU count, as FlyDSL's `work_splits`
   does. 512 programs quantize badly at 4 x 131K.
6. **Verify, a Muse-specific TLX kernel** to close the 1.03-1.21x graph-replay gap at 2+ requests and 32K+:
   - one wave per KV head, transposed form;
   - lazy rescale on the wave-local `tlx.warp_any`;
   - no cross-warp barriers in the loop.
7. **Test criterion.** `tlx_ports/attention/test_extend_tlx.py` compares the window case against Gluon at 1e-3. That
   case has never met it, because the matrix-core row sum differs from Gluon's VALU sum by ~1e-2, while TLX is the more
   accurate of the two. Compare against the fp32 reference instead.
   - The first case's fp32 reference needs 16 GB, so it OOMs while a server holds the GPUs.

## Collectives (8.8% of GPU time in the 12/09 profile) [`allreduce_vs_aiter.md`]

8. **Collective stalls.** About 70 calls per rank of 10 ms-2.2 s took 139 s of the 274 s summed GPU time.
   - They hit the TLX all-reduce, aiter's all-gather, and once each `_moe_gemm_kernel` (1.1 s) and
     `_qkv_fused_kernel` (0.2 s). So the cause is system or driver level, not the collective protocol.
   - Leads: dynolog's RDC sampling, the amdgpu "queue evicted" messages (handoff README 6b).
   - Also: the trace analyzer should count `_one_stage_kernel` as a collective.
9. **Done for sequence-parallel prefill, no end-to-end gain:** `SGLANG_USE_TLX_SP_COLLECTIVES` (off by default)
   moves the Ulysses all-to-alls, the expert-output reduce-scatters and the small token-shard all-gathers to new
   `tlx.ops` collectives (facebookexperimental/triton#5744). They need triton-lang/triton-ext#201 under uTLX.
   - The kernels are 0.48-0.88x RCCL at TP8.
   - Time to first token is unchanged: the collectives mostly wait on rank skew. See `sp_collectives_vs_rccl.md`.
   - Still open: the decode-time aiter all-gathers (bf16 and f32) outside sequence parallelism, and a push-based
     large all-gather.
10. **(Covered by item 9: these were Ulysses all-to-alls, not all-gathers.) Replace the NCCL prefill all-gathers** (`reg_all_gather_into_tensor`: ~2.9K calls and 1.2 s per rank per 184K
    request, about a quarter of the prefill window). These are MB-sized, so they need large IPC staging buffers or
    aiter-style registered inputs.
11. **Vendor fbtriton's newer `collectives/`:**
    - `fused/all_reduce_norm_residual_norm`: the decode all-reduce plus the norm that follows it. That norm is ~98K
      `_tlx_kernel` launches per rank today.
    - `fused/mm_all_reduce_norm_residual_norm` and `fused/moe_finalize_sharded`.
    - The newer `collectives/all_reduce`, with timeouts and error reporting.
12. **All-reduce above 128 KiB:** a zero-copy two-stage kernel needs graph-buffer registration (a device pointer table
    filled after capture).

## Split-K

13. **Joint kernel:** still ~1 us (2-6%) behind the Triton loop; cause unknown. [`splitk_loop_vs_triton.md`]
14. **Decision:** keep `SGLANG_USE_TLX_SPLITK_LOOP` on by default, then take PR #55498 out of draft.

## Kernels outside the Triton family (12/09 profile, with stalls removed)

15. **RCCL, 7.5%:** item 10.
16. **CK, 3.0%:** `kernel_gemm_xdl_cshuffle_v3_multi_d`, reached through aiter's mxscale preshuffle GEMM (MXFP4).
    Candidate: fbtriton `tlx.ops` `mm_mxfp`, once uTLX has `tlx.dot_scaled` (item 22).
17. **aiter comm, 2.3%:** item 9.
18. **ATen, 2.1%:** top-k (`mbtopk`), copies, layer norm, mostly on the DFlash draft path.
19. **hipBLASLt, 1.2%:** linears not routed to the TLX GEMM, from the draft model and prefill.
20. **FlyDSL, 0.1%:** `_reduce` in aiter `comm_fused_moe`.
21. **Not yet A/B'd against a Triton or FlyDSL version:** the TLX mm GEMM, MoE, boundary norm and router GEMM.

## uTLX (triton-ext)

22. **Functional gaps** that block more `tlx.ops` kernels:
    - `tlx.dot_scaled`;
    - `amd_packed_dot2`;
    - `local_slice` with runtime offsets;
    - the `amd_mfma_layout(tiles_per_warp=)` keyword;
    - fbtriton's `JITFunction.c_cache` fast-launch cache.
23. **Register control:** `amd_register_resident` / `amd_register_class_anchor`, `amd_scheduled_mfma` /
    `amd_mfma_commit`, and `rematerialized_range` are still stubs. [`utlx_from_fbtriton.md` items 3-4]
24. **`warp_predicate`** is built as an `scf.if` in Python. fbtriton's `ttg.warp_predicate` is a real op with an
    EXEC-mask lowering, which also covers per-lane bodies without selects.
25. **Wave-vote hint:** an `llvm.expect`-style option on `tlx.warp_any`, so a rare branch is placed out of line
    (FlyDSL does this for its rescale).
26. **Swizzle:** a swizzled direct-to-LDS copy that applies the swizzle as uniform per-page address math rather than
    per-lane permutes. That would make FlyDSL's conflict-free K/V layout expressible.

## Measurement hygiene

27. **Clean profile:** get one without stalls (a second request on the same server) for an overall comparison against
    the 12/04 Triton baseline.
28. **Analyzer labels:**
    - Triton kernels with a TLX main loop (`_qkv_fused_kernel`, `_joint_fused_kernel`) are labelled "triton" or
      "triton?".
    - `_muse_extend_tlx_kernel` is labelled "triton", and Gluon `_muse_extend_kernel` is labelled "triton".
    - Trace kernel names are mangled (`_ZN5aiter13allgather_vec...`), unlike the inventory CSV's.
