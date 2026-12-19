# Faster multi-item scoring on Hopper

On Hopper, `--enable-mis` selects indexed FlashInfer Gated Delta Network
(GDN) prefill for the dense FP16 Qwen3.5-0.8B geometry with FP32 recurrent
state. The measured text-only configuration uses the fused kernels and
score-row optimization below without additional flags. It still scores every
candidate with the same model weights and attention mask. The API returns
scores in the original input order; small numerical shifts can change the
ranking of near ties.

Automatic FlashInfer selection does not override an explicit backend or
deterministic inference. `--linear-attn-prefill-backend triton` retains the
previous ranking-preserving MIS path, including the Triton GEMM fusion.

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
- **Write recurrence inputs directly.** On the eligible FlashInfer path,
  the branch convolution also normalizes Q/K, lays out Q/K/V, and computes
  the GDN gates. It preserves the FP16 convolution boundary and skips the
  24 KiB intermediate write/read per candidate token. cuBLAS still performs
  the input projection, and the query and explicit Triton paths still use
  separate preparation.
- **Batch the indexed recurrence.** FlashInfer loads the query's recurrent
  state by slot index and suppresses writes from sibling candidates, so
  candidates can share the same starting state without cloning it. One
  Triton kernel applies gated RMSNorm using each destination row's strided
  gate and scatters directly into token order.
- **Fuse the gate/up projection and SwiGLU.** The Hopper CuTe GEMM applies
  SwiGLU in the epilogue for large unquantized FP16 prefills (at least 1,024
  rows, with TP=1). This avoids materializing the intermediate gate/up
  activations. Unlike the Triton version, the CuTe epilogue does not round
  the two projections to FP16 before gating.
- **Compute the final MLP only for score rows.** The attention stack still
  processes every token. After the last attention layer, a token's MLP
  result affects only that token; delimiter scoring reads just the preceding
  rows. Only the logits-only text path gathers those rows. Embedding and
  hidden-state consumers, quantized models, LoRA, and distributed layouts
  keep the full final MLP.

## Measured impact

Synthetic Qwen3.5-0.8B scoring replay: FP16, 50 candidates and about 5,100 tokens
per request, three CUDA MPS replicas on one H200, and 180 offered req/s.
Throughput counts completed requests. Each run offered the same seeded traffic
for 60 seconds with a 30,000-token prefill budget and a 60,000-token pool per
replica. The client dropped arrivals when its 100 total in-flight slots filled.

| Variant | MPS active thread cap | Completed req/s | p99 |
|---|---:|---:|---:|
| Original Triton MIS baseline | 50% | 61.14 | 1.74 s |
| Automatic Hopper MIS before branch-prep fusion (earlier run) | 50% | 79.85 (+30.6%) | 1.38 s |
| Original Triton MIS baseline (earlier run) | None | 60.33 | 1.77 s |
| Previous ranking-preserving default (earlier run) | None | 64.48 | 1.68 s |
| Automatic Hopper MIS before branch-prep fusion (earlier run) | None | 80.18 (+32.9%) | 1.36 s |
| Automatic Hopper MIS with split branch prep (matched baseline) | None | 79.91 | 1.38 s |
| Automatic Hopper MIS with fused branch prep | None | 81.88 (+2.46%) | 1.37 s |

The automatic path exceeds the 78.74 req/s prototype with or without the
50% cap. SGLang does not set `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`; it is a
deployment setting, not a feature flag or a change to replica count. The
latest uncapped run was about 1.36x the original baseline, not 2x.

A serving trace for one 5,032-token, 50-candidate request confirmed 18 fused
branch preparation launches, replacing 18 standalone branch convolutions
and 18 candidate Q/K/V preparation launches. The query path still uses
separate preparation. The trace also shows 36 indexed FlashInfer recurrence
launches, 36 mapped gated RMSNorm launches and 23 CuTe fused SwiGLU GEMMs.
The remaining MLP processed 51 delimiter rows rather than all 5,032 token rows.

On the same H200, a cold-L2 microbenchmark of the convolution-to-recurrence
boundary measured 0.081 to 0.060 ms for one request, 0.221 to 0.164 ms for
three, and 0.360 to 0.269 ms for five. V and both gates were bit-identical;
Q/K differed by at most one FP16 ULP in the kernel test.

### Score similarity

We compared the actual default to the original Triton baseline on 128 seeded
requests in waves of 1, 3 and 5. Each request ranked all 50 candidates by
descending positive-label score, with ties broken by input order. Score
errors count both labels on the [0, 1] scale.

| Metric | Replay acceptance gate | Actual default |
|---|---:|---:|
| Top result unchanged | All requests | 128 / 128 |
| Pairwise ranking agreement (mean / worst request) | At least 95% per request | 99.87% / 99.43% |
| Mean top-10 overlap | At least 95% | 99.69% |
| Label scores within 0.002 absolute | At least 95% | 99.69% |
| Maximum absolute score difference | At most 0.005 | 0.00376 |

Of 128 lists, 103 had at least one rank change, but no candidate moved more
than two places. The largest baseline score gap between two candidates
that swapped was 0.00245. The p95 and p99 absolute score differences were
0.000913 and 0.001681. Relative to the automatic MIS path before branch-prep
fusion, 99.87% of pairs and all top results agreed, with a maximum score
difference of 0.00291. This measures numerical agreement on a fixed synthetic
replay, not ranking quality on real traffic.

The explicit Triton path reproduced all baseline scores bit-for-bit on the
same replay. The 41 targeted backend policy, GDN output and branch
convolution tests passed.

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
