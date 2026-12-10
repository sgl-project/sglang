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
