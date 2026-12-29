# Upstream provenance

This directory is a copy of `flash_attn/cute` (FlashAttention-4, CuTe DSL) from
https://github.com/Dao-AILab/flash-attention.

| | |
|---|---|
| Upstream tag | `fa4-v4.0.0.beta43` |
| Upstream commit | `c3d14b2d2a112236824c13106848dbfb73d10087` |
| Carried ahead of the tag | `9e034d47` (FA PR 3359, on upstream main after beta43, in no tag yet): its `interface.py` forward hunks, see below |
| Previous base | `fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a` (2026-06-10, one commit after `fa4-v4.0.0.beta17`), never synced before |

## What is copied

40 of the 58 upstream `.py` files: the 29 that SGLang already had plus 11 that
`interface.py` needs for its forward imports to resolve (`config.py`, `compat.py`,
the decode and 1-CTA MLA kernels, `flash_bwd_preprocess.py` for the `PackGQA`
enum, ...).
Not copied because nothing imports them: `autotune.py`, `bench_utils.py`,
`benchmark.py`, `benchmark_flash_attention_fp8.py`, `blockscaled_utils.py`,
`compute_block_sparsity.py`, `sm90_config_search.py`, `cache_utils.py`.
Not copied because SGLang is forward-only (see the lazy import in `interface.py`):
`flash_bwd.py`, `flash_bwd_sm90.py`, `flash_bwd_sm100.py`, `flash_bwd_sm120.py`,
`flash_bwd_postprocess.py`, `flash_bwd_mla_sm100.py`,
`flash_bwd_mla_dq_dqv_sm100.py`, `flash_bwd_mla_dq_dqv_sm100_h64.py`,
`flash_bwd_mla_dk_sm100.py`, `bwd_accum_tile.py`.
`sm100_hd256_2cta_fmha_forward.py` is gone because upstream deleted it (hd256 is
served by the generic SM100 forward).

The copied files are upstream's with the import path rewritten:

```
sed -E 's/^(\s*)(from|import) flash_attn\.cute\b/\1\2 sglang.kernels.ops.attention.flash_attn.cute/'
```

Reversing that `sed` gives the upstream bytes, except for the local changes listed
below; any difference not listed there is a mistake.

## SGLang-only files

`batch_invariance.py`, `flash_fwd_sm100_bias_decode.py`.

Removed with the copy: `shearing_bias.py` and `cu_blocks_kernels.py`, the sheared-bias path of the
old `interface.py`. Nothing in this directory imports them; they remain, unchanged, in the frozen
pre-sync copy below.

## Local changes to copied files

| File | Change | Why |
|---|---|---|
| `interface.py` | `get_jit_cache` comes from `sglang.kernels.jit.cute_aot_cache` instead of `cache_utils.py`; `_get_jit_cache` alias | Compiled kernels go to SGLang's persistent JIT cache (`SGLANG_CUTE_AOT_CACHE_DIR`) |
| `interface.py` | The 11 backward kernel names resolve on first use (`_LazyBackward`) instead of at import | The backward files are not vendored; calling a backward entry raises `ImportError` |
| `interface.py` | The forward hunks of upstream commit `9e034d47` (FA PR 3359), verbatim: the compile key uses the cached `fwd_codegen_config`, which also clears `use_dynamic_varlen`; `.detach()` only for tensors that require grad | Per-call host time (about 20 us per call on B300). Drop this row at the next sync to a tag that contains `9e034d47` |
| `pyproject.toml` | Dependency pins are SGLang's (`nvidia-cutlass-dsl[cu13]==4.8.0`, `quack-kernels==0.6.5`, `apache-tvm-ffi>=0.1.11,<0.2`) | Upstream only gives lower bounds (4.6.2 / 0.5.3); SGLang tests one pinned set |
| `flash_fwd_mla_sm100.py`, `interface.py` | `forward_gqa` entry and optional `mValue` argument: P @ V reads a value tensor separate from the score latent; the interface passes `mValue` to the 2CTA MLA kernel at compile and at call | `flash_attn_gqa_512` (hd512 GQA with K != V); upstream has hd512 only with K = V. A kernel loaded from the persistent cache needs every argument |
| `block_info.py`, `flash_fwd_sm100.py`, `interface.py` | Batch-invariant mode: `BlockInfo.batch_invariant` (in the compile key) for the generic SM100 forward; the selector is asked for the standard kernel (no SwapAB), for no 2CTA in the generic forward, and for the 2CTA MLA kernel; an open split count becomes one split | Deterministic inference, see below |
| `flash_fwd_sm100.py` | Pass `ex2_emu_freq=0` to `softmax.apply_exp2_convert` when `mask_fn is not None` | Keep hardware `exp2` on masked boundary K-blocks (matches pre-sync SGLang behavior and preserves SM100 diffusion consistency without latency regression) |
| `flash_fwd_combine.py`, `interface.py` | `use_pdl` argument around the two `griddepcontrol_wait` calls, compiled from `is_arch_support_pdl()` | Devices without programmatic dependent launch |
| `block_sparse_utils.py` | Mask-only block lists (no full-block list) in the SM90 sparse forward | Upstream needs a full-block list |
| `flash_fwd_sm90.py`, `flash_fwd.py`, `pack_gqa.py`, `config.py`, `interface.py` | SM90 split-KV: per-split block range, FP32 partials (`PackGQA.store_O_splitkv` for packed GQA) merged by the combine kernel; explicit splits with block sparsity, `seqlen_k_per_split` or caller-built scheduler metadata are rejected | Upstream SM90 has one split |
| `flash_fwd_sm90.py`, `config.py`, `interface.py` | SM90 head_dim 512 (two MMA warpgroups along N, 64x64 tile, one K/V stage); automatic split count with a conservative decode policy | Upstream SM90 stops at head_dim 256 and keeps one split |
| `flash_fwd_sm90.py`, `flash_fwd.py`, `named_barrier.py`, `utils.py`, `interface.py` | SM90 FP8 e4m3 K/V with FP16 / BF16 Q at head_dim 256 / 512: tiles staged in FP8 and cast to FP16 in the kernel | Upstream needs one dtype for q, k, v; SM90 has no FP8 MMA path here |
| `tile_scheduler.py`, `flash_fwd_sm90.py`, `flash_fwd_combine.py`, `interface.py` | SM90 CompactWide Split-KV: `CompactTileScheduler`, pre-planned `(begin, end)` KV ranges in `FlashAttentionForwardSm90`, and `per_token` direct-grid combine (zero-fill 0-split padded tokens, fast 1-split copy) | Length-aware Split-KV for padded and ragged SM90 target-verify CUDA graphs |

### Batch-invariant mode

Deterministic inference (`set_batch_invariant`) needs the bits of a query row to depend on
that row and its keys only. On this base three selector choices break that, and the mode
turns each of them off:

- SwapAB decode kernel for single-row decode (rounds differently from the standard kernel);
- 2CTA to 1CTA switch of the head_dim 256 forward past one wave of SMs;
- 2CTA to 1CTA switch of the MLA kernels past one wave of SMs.

Not covered by the mode: an explicit config; an explicit split count above one (the count is
then fixed, yet with `num_splits=4` a batch-64 row differs from the same row alone by 1.2e-4 on
SM100); direct MLA 1CTA calls (`FLASH_ATTENTION_MLA_1CTA`, FP8 inputs, descales or an explicit
split pick a count that follows the batch); and scheduler metadata built by the caller
(`get_scheduler_metadata`, `num_splits_dynamic_ptr`). An open split count (`num_splits < 1`, no
config, no `qv`) becomes one split in the mode, since the automatic count follows the batch.
Test: `test_flash_attention_4_batch_invariance.py`.

## Frozen pre-sync copy (`../cute_legacy`, `../../flash_attention_v4_legacy.py`)

`flash_attn/cute_legacy` (35 files, 33 of them Python) is this directory as it was before the
sync, SGLang main f78d9ce123; `flash_attention_v4_legacy.py` is main's
wrapper. Both are unchanged except for the import paths (`flash_attn.cute_legacy`,
`flash_attention_v4_legacy`); the copy imports `batch_invariance` from this directory, so the mode
is shared. The copy is never synced with upstream and keeps main's kernels: the MXFP8
block-scaled forward and the sheared relative-bias path (`shearing_bias.py`,
`cu_blocks_kernels.py`, the bias stage in `flash_fwd_sm100.py` / `flash_fwd_sm90.py`). The only
edits allowed in it are those a new CuTe DSL version needs to import and compile it, and fixes
main makes to the same pre-sync code after the freeze. Those so far:

- SGLang PR 55118 (SM120 relative-bias tile of `tile_m` rows for ldmatrix), which main made in
  both copies.
- SGLang PR 53808 (varlen split-KV combine grid bounded by `max_seqlen_q`), which main made in
  this directory's pre-sync combine. It goes into the copy because SM12x runs the copy and
  `fa4_sm120/runtime.py` passes the bound to its combine. This directory's synced combine does
  not need it: its varlen tile scheduler sizes the grid from total_q, not batch * total_q, so it
  takes no `max_seqlen_q`, and `test_split_kv_combine_query_bound` calls it without one.

Routing rule, in `flash_attn_varlen_func` of `flash_attention_v4.py`, before any beta43 handling.
"Rows" is `max_seqlen_q` when given (the copy uses it, dense q too), else `q.shape[1]` for dense
q, read as a host int; varlen q with `max_seqlen_q=None` counts as more than one. A CUDA-tensor
`max_seqlen_q` is not read on the host (that would sync): without block scales such a `rel_bias`
call stays on this directory's forward. "The sheared kernel takes it" (`_legacy_rel_bias_ok`):
SM90 with 96 < head_dim <= 128, or SM100 / SM110; head_dim == head_dim_v; extent (less 256 if
pre-sheared) a positive multiple of 128; causal, no left window, or a window of exactly the
extent; `pack_gqa=False` or a GQA group that divides 128 (`pack_gqa` unset packs every group
above 1).

0. SM12x (major 12), any call: the copy, unchanged (also `flash_attn_with_kvcache`); the rules
   below apply to the other architectures.
1. Any of `sfq / sfk / sfv`: the call goes to the copy; `max_seqlen_q` must then be a host int
   (the copy does host arithmetic on it), and a CUDA tensor raises `ValueError`. A `rel_bias`
   goes with it as the sheared bias (main's route) when the sheared kernel takes it, except where
   that kernel cannot launch (`_sheared_scales_overflow`): on SM100 / SM110 with a float32
   `out`, `num_splits <= 1` and rows times the GQA group above 56 (whatever `pack_gqa` is; varlen
   q without a hint counts total_q), the bias tile reaches 64 rows. At head_dim 128, MXFP8
   Q / K / V and a 16-bit bias the kernel then needs 250880 > 232448 bytes of shared memory
   (main included), measured on SM100 and SM103: 56 launches, 60 does not. The rule applies the
   same cutoff to every other layout, conservatively; SM110 is assumed, not measured. There,
   and where the sheared kernel does not take it, the `rel_bias` is a `score_mod` on the copy's
   block-scaled forward. With a 16-bit `out` or none (the served path), every call the sheared
   kernel takes gets the sheared bias. An open split count (`num_splits` 0 / -1) with a float32
   `out` is counted as one split, so a call the copy would split may take the slower `score_mod`
   (float32 `out` only; never the served path).
2. `rel_bias`, no `qv`, rows != 1 (prefill / extend), or any rows on SM90: the copy, when the
   sheared kernel takes it. SM100 / SM110 decode stays on this directory's forward (SwapAB where
   it serves the call); SM90 has no SwapAB, so its decode keeps main's kernel.
3. Everything else, and `rel_bias` calls the sheared kernel does not take, runs on this
   directory's forward (`rel_bias` as a `score_mod`).

Only where `rel_bias` becomes a `score_mod` (rule 1's exception, rule 3), pre-sheared bias or
`rel_bias` with `score_mod` / `aux_tensors` raises `NotImplementedError`, `rel_bias` with a
non-zero `softcap` raises `ValueError`, and `rel_bias_prep_cache` is unused; the sheared copy runs
`rel_bias` with `softcap` as main does. `rel_bias` with `qv` (MLA) raises `ValueError` on every
route. On the SM100 family, `rel_bias` decode leaves `pack_gqa` to FA4 (see below) on major 10
only; SM110 decode keeps the callers' `pack_gqa`.

On that route an open split count (`num_splits < 1`, no `qv`) becomes one split in
batch-invariant mode, as it does here. On the SM100 family prefill / extend and decode of the
same sequence run on two kernel families; `test_flash_attention_4_legacy_route.py` checks that
the decode row matches the all-prefill row within the FP32 tolerance.

Remove the copy, the legacy wrapper and the rule when all hold: block scales are served by this
directory's forward at main's speed (the MXFP8 V rewrite); relative-bias prefill is served by it at
main's speed (the staged bias band in upstream FA4, or an equivalent); and
`test_flash_attention_4_legacy_route.py`, with its route assertions moved to the remaining
routes, passes with the copy removed.

## Changes outside the copied files

In `flash_attention_v4.py` (the SGLang wrapper), not in this directory:

- Calls with MXFP8 block scales, relative-bias prefill / extend the old kernel takes, and on
  SM90 relative-bias decode, go to the frozen pre-sync copy (rule above).
- Every other `rel_bias` call is served through `score_mod` / `aux_tensors`; pre-sheared bias
  outside the copy raises `NotImplementedError`.
- An FP32 `out` for 16-bit inputs is filled by a cast of the 16-bit result.
- Split decode calls that SwapAB cannot serve pass `disable_scheduler_metadata`.
- Opt-in SM90 CompactWide verify calls pass `compact_plan` (and optional `max_seqlen_k`) through `flash_attn_with_kvcache` / `flash_attn_varlen_func` to the synced SM90 forward without forcing `return_softmax_lse=True`.
- Relative-bias decode on SM100 / SM103 (major 10), outside batch-invariant mode, leaves
  `pack_gqa` to FA4 for an explicit `pack_gqa=False`: the SwapAB kernel where it accepts the
  call, otherwise the standard kernel, which FA4 may run with packed GQA.
- The frozen copy imports the `fa4_sm120` bridge, as main does, and `fa4_sm120` imports the
  copy's classes (the synced base classes no longer take its constructor arguments). This
  directory's interface does not call the bridge, so on SM12x every call of the wrapper
  (`flash_attn_varlen_func`, `flash_attn_with_kvcache`) goes to the copy,
  `flash_attention_v4_sm120.py` calls the copy's forward, and the callers of the public varlen
  function outside the wrapper (Inkling2 vision, the QSA fallback) take it from the wrapper's
  `interface_flash_attn_varlen_func`, the copy's on SM12x: SM12x runs the `fa4_sm120` kernels as
  on main.

## Lines changed per copied file

Lines starting with `>` (added) and `<` (removed) in the output of `diff`, run in this
directory against an upstream checkout at c3d14b2d2a (`$UP`) after reversing the `sed` above:

```
sed -E 's/^(\s*)(from|import) sglang\.kernels\.ops\.attention\.flash_attn\.cute\b/\1\2 flash_attn.cute/' "$f" \
  | diff "$UP/flash_attn/cute/$f" - | grep -c '^>'
```

| File | Lines + / - |
|---|---|
| `interface.py` | 279 / 46 |
| `flash_fwd_sm90.py` | 868 / 101 |
| `flash_fwd.py` | 76 / 26 |
| `config.py` | 63 / 7 |
| `tile_scheduler.py` | 42 / 0 |
| `flash_fwd_combine.py` | 39 / 7 |
| `block_sparse_utils.py` | 34 / 2 |
| `flash_fwd_mla_sm100.py` | 34 / 6 |
| `pack_gqa.py` | 30 / 0 |
| `utils.py` | 30 / 0 |
| `named_barrier.py` | 9 / 0 |
| `block_info.py` | 6 / 0 |
| `flash_fwd_sm100.py` | 4 / 1 |
| `pyproject.toml` | 3 / 3 |
