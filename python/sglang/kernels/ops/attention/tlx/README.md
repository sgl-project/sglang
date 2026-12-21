# uTLX attention on gfx1250

This experimental backend uses the uTLX extension to Triton for explicit TDM
loads and shared-memory synchronization. It requires an AMD gfx1250 GPU and a
compatible `utlx_plugin` build with `tdm_async_load`, `tdm_async_wait`,
`workgroup_barrier`, and `local_reinterpret`. For ROCm 10.1 on gfx1250,
build `docker/rocm.Dockerfile` with `GPU_ARCH=gfx1250-rocm1010` and
`BUILD_UTLX=1`. This selects triton-ext `782a4ba77` by default.
Importing the SGLang kernel registry does not import the optional plugin.

## Interface

`paged.unified_attention` computes causal or noncausal D64/D128 attention with
GQA ratios 1/2/4/8/16, ragged queries, page sizes 16/64/128, and a left window.
Q and KV may use FP8 e4m3fn with scalar FP32 descales; output is FP16/BF16.
It reads page tables and sequence lengths on the device during graph replay.

The kernel packs query heads sharing one KV head, overlaps page loads with
attention computation, and splits underfilled launches across KV segments.
Split counts scale with the device's CU count. The caller owns valid page
tables, monotonic query offsets and cache writes. Long D64 queries with GQA
ratio 8 load several pages per compute tile through indexed views of the same
shared allocation; this requires `local_reinterpret` support.

Batch sizes and page-table strides can vary within a compiled launch
configuration. Triton compiles on first use of a new tile or split
configuration, and a changed KV pool size creates a new specialization.

## SGLang integration

Select `--attention-backend tlx` to run the AITER backend's unified-attention
calls (extend, decode, target verification and draft extend) on the paged
implementation. The adapter inherits AITER's cache writes, metadata
construction and graph lifecycle. Calls outside the kernel's contract, such as
attention softcapping, delegate to AITER with a one-time warning.

For BF16 queries with head dimension 64, GQA 8, and a compatible 16- or
64-token KV page layout, the backend tries `gfx1250_prefill.paged_prefill`
and `gfx1250_decode.paged_decode`. The latter handles decode and fixed
7- or 8-query speculative verification. Other supported shapes use
`paged.unified_attention`. The dispatch log identifies the selected kernel.

`SGLANG_TLX_PHASES` selects the phases eligible to run on uTLX. The phases
are `decode` (decode and speculative verification),
`prefill_window` (sliding-window prefill), `prefill_short` and `prefill_long`
(full-attention prefill below and from 1024 query tokens). The default,
`decode,prefill_window,prefill_short`, keeps long full-attention prefill on
AITER, which was faster at the measured Muse Spark TP8 shapes on gfx1250.

The adapter enables AITER's unified-attention path even on models without a
sliding-window KV pool. Excluded phases and unsupported calls that reach
unified dispatch run AITER's Triton unified kernel. Inherited AITER fast
paths can also serve excluded phases. An empty `SGLANG_TLX_PHASES` disables
uTLX dispatch while retaining unified-attention routing. Plain
`--attention-backend aiter` can select CK batch prefill and paged-ragged
decode on dense models.

The backend needs `--page-size` 16, 64 or 128 (other values default to 16) and
the AITER runtime. It does not support MLA, the vectorized 5D AITER KV layout
or deterministic inference. It is not a draft backend: speculative decoding
needs an explicit `--speculative-draft-attention-backend`, such as `triton`
for DFlash2. A model monokernel that bypasses the attention backend also
bypasses this integration.

Muse Spark MXFP4 with DFlash2 at TP8 on gfx1250 matches AITER's GSM8K accuracy
with this backend. Kernel latencies vary by shape; the default phases route
each one to the faster kernel measured at Muse Spark's TP8 shapes.

## Validation

With SGLang and the compatible uTLX extension installed, run on an idle gfx1250
GPU:

```bash
python -m pytest -q \
  test/manual/kernels/attention/test_tlx_paged_attention.py \
  test/manual/kernels/attention/test_tlx_gfx1250_prefill.py \
  test/manual/kernels/attention/test_tlx_gfx1250_decode.py \
  test/manual/kernels/attention/test_tlx_backend.py
```

The tests use independent FP64 references, nonunit quantization scales,
shuffled page tables, cache-tail canaries, graph replays and the real SGLang
forward methods.

These are manual tests because the repository does not currently provide a
gfx1250 GPU runner. They are not claimed as automated GPU CI coverage.
