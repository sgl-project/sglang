# Faster multi-item scoring on Hopper

`--enable-mis` now selects the faster Gated Delta Network (GDN) prefill path by
default on compatible Hopper GPUs. No extra opt-in is needed. The automatic
selection covers the measured configuration: FP16 activations, an FP32
recurrent-state pool with 16 local value heads, and 128-wide key and value heads.
Unsupported configurations retain their normal backend; deterministic inference
and an explicit `--linear-attn-prefill-backend triton` keep the Triton recurrence.
Full attention, candidate visibility, model weights, and scoring APIs are unchanged.

## What changed and why it helps

- **Build metadata once per batch.** The FlashInfer full-attention path uses a
  linear scan of the delimiter positions. GDN builds chunk offsets and indices
  from lengths already available on the host. This avoids reading GPU launch
  metadata back to the CPU before the first GDN layer can proceed.
- **Read candidate convolution windows directly.** The Hopper kernel reads
  from the original projection and the tail of the shared query. It launches
  only valid tiles and no longer gathers candidate inputs or clones a separate
  convolution cache for each sibling. It preserves the original state-cache
  rounding when reading that query history.
- **Use the fused Hopper GDN recurrence.** The query writes its recurrent state
  once. Each candidate reads the shared state by index and skips the final
  state write, so candidates neither copy the state nor overwrite one another.

## Measured impact

Synthetic Qwen3.5-0.8B scoring replay, FP16, 50 candidates and about 5,100
tokens per request, three CUDA MPS replicas on one H200, 180 offered req/s.
These are completed requests per second, not offered load. The baseline ran for
75 seconds and the two implementation variants ran for 60 seconds each.

| Variant | Completed req/s | p99 latency |
|---|---:|---:|
| Triton baseline | 60.26 | 1.80 s |
| Gather-free convolution with Triton recurrence | 62.99 (+4.5%) | 1.70 s |
| Gather-free convolution with Hopper FlashInfer recurrence | 72.15 (+19.7%) | 1.51 s |

The Triton variant matched the sampled warmup scores bit-for-bit. FlashInfer
changes floating-point accumulation: the maximum sampled absolute score
difference was 0.00270. The top candidate and top-10 membership were unchanged
in the sampled runs, but some lower-ranked candidates moved. Use the explicit
Triton override when exact score parity matters.

An experimental stack reached 78.74 req/s. Its fused MLP, score-row pruning,
scatter/RMSNorm fusion, and MPS thread cap are not part of this default. The
published backend changes do not alter the replica count or require an MPS
tuning change. Neither variant reached the 2x throughput target.

## QKVZ projection and convolution experiment

The [manual benchmark](test/manual/kernels/gemm/bench_mis_qkvz_conv.py) compares
the current cuBLAS FP16 QKVZ projection plus gather-free convolution against a
Triton kernel that projects and convolves in one tile. It writes compact
convolved Q/K/V rows and the original-order Z rows, without storing the raw
Q/K/V matrix. Each tile reprojects up to three history rows, and the first
tile of a candidate rounds shared-query history through BF16 as the cache
does. B/A gating and downstream QKV preparation are unchanged.

In the recorded three-replica H200 profile of the experimental stack, the
`[M, 1024] @ [1024, 8192]` QKVZ projections accounted for 81.89 ms (15.4%)
and convolution kernels for another 45.42 ms (8.5%) of summed GPU kernel
time. The profiled batches had roughly 25,000 tokens. These are component
times, not end-to-end speedup estimates. The fused prototype trades memory
traffic for additional tensor-core work: at five requests, its tile sweep
issues 1.26–1.35× as many projected rows after including halos and tail padding.

```bash
# Check the host model of the tile schedule against dense projection and
# independent candidate convolutions (no GPU needed).
python test/manual/kernels/gemm/bench_mis_qkvz_conv.py --check-cpu

# Test parity and time projection alone and both projection-to-convolution
# paths over the same Hopper inputs with cold L2.
CUDA_VISIBLE_DEVICES=0 python test/manual/kernels/gemm/bench_mis_qkvz_conv.py \
  --batch 1 2 3 5
```

The CPU checks cover empty and short queries, sibling isolation, and ragged
tile tails. The prototype is not dispatched during serving.
