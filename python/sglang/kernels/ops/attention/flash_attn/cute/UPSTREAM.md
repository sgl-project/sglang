# Upstream provenance

This directory is a copy of `flash_attn/cute` (FlashAttention-4, CuTe DSL) from
https://github.com/Dao-AILab/flash-attention.

| | |
|---|---|
| Upstream tag | `fa4-v4.0.0.beta43` |
| Upstream commit | `c3d14b2d2a112236824c13106848dbfb73d10087` |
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
old `interface.py`. Nothing imports them after the copy.

## Local changes to copied files

| File | Change | Why |
|---|---|---|
| `interface.py` | `get_jit_cache` comes from `sglang.kernels.jit.cute_aot_cache` instead of `cache_utils.py`; `_get_jit_cache` alias | Compiled kernels go to SGLang's persistent JIT cache (`SGLANG_CUTE_AOT_CACHE_DIR`) |
| `interface.py` | The 11 backward kernel names resolve on first use (`_LazyBackward`) instead of at import | The backward files are not vendored; calling a backward entry raises `ImportError` |
| `pyproject.toml` | Dependency pins are SGLang's (`nvidia-cutlass-dsl[cu13]==4.8.0`, `quack-kernels==0.6.5`, `apache-tvm-ffi>=0.1.11,<0.2`) | Upstream only gives lower bounds (4.6.2 / 0.5.3); SGLang tests one pinned set |
| `flash_fwd_mla_sm100.py`, `interface.py` | `forward_gqa` entry and optional `mValue` argument: P @ V reads a value tensor separate from the score latent; the interface passes `mValue` to the 2CTA MLA kernel at compile and at call | `flash_attn_gqa_512` (hd512 GQA with K != V); upstream has hd512 only with K = V. A kernel loaded from the persistent cache needs every argument |
| `block_info.py`, `flash_fwd_sm100.py`, `interface.py` | Batch-invariant mode: `BlockInfo.batch_invariant` (in the compile key) for the generic SM100 forward; the selector is asked for the standard kernel (no SwapAB), for no 2CTA in the generic forward, and for the 2CTA MLA kernel; an open split count becomes one split | Deterministic inference, see below |
| `flash_fwd_combine.py`, `interface.py` | `use_pdl` argument around the two `griddepcontrol_wait` calls, compiled from `is_arch_support_pdl()` | Devices without programmatic dependent launch |
| `block_sparse_utils.py` | Mask-only block lists (no full-block list) in the SM90 sparse forward | Upstream needs a full-block list |
| `flash_fwd_sm90.py`, `flash_fwd.py`, `pack_gqa.py`, `config.py`, `interface.py` | SM90 split-KV: per-split block range, FP32 partials (`PackGQA.store_O_splitkv` for packed GQA) merged by the combine kernel; explicit splits with block sparsity, `seqlen_k_per_split` or caller-built scheduler metadata are rejected | Upstream SM90 has one split |
| `flash_fwd_sm90.py`, `config.py`, `interface.py` | SM90 head_dim 512 (two MMA warpgroups along N, 64x64 tile, one K/V stage); automatic split count with a conservative decode policy | Upstream SM90 stops at head_dim 256 and keeps one split |
| `flash_fwd_sm90.py`, `flash_fwd.py`, `named_barrier.py`, `utils.py`, `interface.py` | SM90 FP8 e4m3 K/V with FP16 / BF16 Q at head_dim 256 / 512: tiles staged in FP8 and cast to FP16 in the kernel | Upstream needs one dtype for q, k, v; SM90 has no FP8 MMA path here |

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

## Changes outside the copied files

In `flash_attention_v4.py` (the SGLang wrapper), not in this directory:

- `rel_bias` is served through `score_mod` / `aux_tensors`; pre-sheared bias raises `NotImplementedError`.
- MXFP8 block scales (`sfq / sfk / sfv`) raise `NotImplementedError`.
- An FP32 `out` for 16-bit inputs is filled by a cast of the 16-bit result.
