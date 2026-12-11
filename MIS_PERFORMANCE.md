# Faster multi-item scoring on Hopper

`--enable-mis` uses gather-free branch convolution and the fused FP16
gate/up projection plus SwiGLU on eligible Hopper Qwen3.5-0.8B workloads. The
default Gated Delta Network (GDN) recurrence remains Triton to preserve
candidate order. Full attention, candidate visibility, model weights, and
scoring APIs are unchanged. Other models, shapes and precision modes retain
their normal implementations.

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
- **Fuse the gate/up projection and SwiGLU.** The Triton kernel applies SwiGLU
  inside the GEMM epilogue for large unquantized FP16 MIS prefills (at least
  1,024 rows, with TP=1 and deterministic inference off). It preserves the
  FP16 rounding boundary before the gate and avoids materializing the
  intermediate activations.

## Measured impact

Synthetic Qwen3.5-0.8B scoring replay: FP16, 50 candidates and about 5,100 tokens
per request, three CUDA MPS replicas on one H200, and 180 offered req/s.
Throughput counts completed requests. The two 60-second runs used identical
traffic and MPS settings.

| Variant | Completed req/s | p99 |
|---|---:|---:|
| Original Triton MIS baseline | 60.33 | 1.77 s |
| Ranking-preserving default | 64.48 (+6.9%) | 1.68 s |

A separate serving trace confirmed both kernels dispatched: 18 gather-free
convolutions and 24 fused SwiGLU GEMMs for one 50-candidate request.

### Ranking parity

The branch was checked against the original Triton baseline on 128 seeded
requests in waves of 1, 3 and 5. Ranking compares the full list by descending
positive-label score, with ties broken by input order. Score closeness counts
both label scores within `atol=1e-4, rtol=1e-3` of the baseline.

| Variant | Requests with changed order | Scores within tolerance |
|---|---:|---:|
| Gather-free convolution | 0 / 128 | 100%, bit-identical |
| Gather-free convolution + Triton SwiGLU GEMM (default) | 0 / 128 | 100%, bit-identical |
| Final MLP on score rows only | 47 / 128 | 98.23% |
| Indexed FlashInfer GDN recurrence | 106 / 128 | 71.67% |
| 78.74 req/s experimental stack | 110 / 128 | 71.94% |

Final-score-row pruning and the experimental stack are not enabled. The
indexed FlashInfer recurrence remains available via
`--linear-attn-prefill-backend flashinfer`, but it is not selected
automatically for MIS. The runtime does not set an MPS thread cap.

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
tile tails. On H200, all 16 batch/tile combinations matched both outputs
bit-for-bit, but the best fused latency was slower at every batch size:

| Requests | Tokens | cuBLAS + convolution | Best fused |
|---|---:|---:|---:|
| 1 | 5,073 | 0.179 ms | 0.336 ms |
| 2 | 10,343 | 0.360 ms | 0.703 ms |
| 3 | 15,510 | 0.647 ms | 1.064 ms |
| 5 | 25,989 | 0.916 ms | 1.807 ms |

The prototype is not dispatched during serving.
