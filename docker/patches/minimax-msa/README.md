# MiniMax MSA patches

Patches for `MiniMax-AI/MSA` at the commit `docker/Dockerfile.cu134` pins
(`MSA_COMMIT=1e7bf76f26a5f53cfc2d4d297e1ec2e40955e431`). `docker/Dockerfile.cu134` applies
both, in the order below, between their before/after manifests.

## fmha-early-release.patch

The Q8KV4 decode FMHA calls `cudaTriggerProgrammaticLaunchCompletion()` right after its
prologue barrier, so the PDL-launched o_proj that follows starts its weight loads while
the attention mainloop runs; only its activation loads wait for this grid.

## q8kv4-prefill-heads-per-kv.patch

Lets the Q8KV4 prefill attention kernel be built for 8 Q heads per KV head as well as 16,
so a rank holding 8 Q heads per KV head (MiniMax-M3.1-Flash at TP8: 8 Q heads, 1 KV head)
prefills from the packed NVFP4 cache. `MSAV1PrefillPlan` detects the patched wrapper
(its `q_heads_per_kv` argument) and uses the 8-head kernel at that ratio. Without the
patch, or if the 8-head kernel fails to build, it logs one warning and keeps the
dequantize + Q8K8 path. The 16-head path is unchanged.

- The ratio is a build parameter (`-DMSA_PREFILL_Q_HEADS_PER_KV`, default 16) and a wrapper
  argument (`BatchPrefillWithPagedKVCacheWrapper(q_heads_per_kv=16)`). The 16-head build
  keeps its JIT variant name and call signature; its JIT cache entry is rebuilt once
  because the source digest changes.
- The epilogue no longer assumes a warp's 32 output rows span exactly two tokens
  (`store_partial_output`): they span `32 / kQHeadsPerKv`. Changing only the ratio
  constants compiles and runs but writes wrong output for most rows.

Apply and verify from the MSA checkout (use `patch`, not `git apply`: the repo's
whitespace hook strips the blank context lines' leading space, which `patch` accepts):

```bash
sha256sum -c /path/to/q8kv4-prefill-heads-per-kv.before.sha256
patch -p1 < /path/to/q8kv4-prefill-heads-per-kv.patch
sha256sum -c /path/to/q8kv4-prefill-heads-per-kv.after.sha256
```

`test/registered/kernels/ops/attention/test_minimax_m31_prefill_half_heads.py` checks the
8-head build bit for bit against the Q8K8 path.
