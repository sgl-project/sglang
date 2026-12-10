# Sequence-parallel prefill collectives: TLX vs RCCL / aiter (2026-12-09)

## What runs where

**Kernels:** new `tlx.ops` ops `all_gather`, `all_to_all` and `reduce_scatter`.
- Upstream: facebookexperimental/triton#5744, vendored from branch commit f1fbbeaaff.
- Location: `kernels/ops/communication/tlx_collectives_*.py`.
- They are pull-based: every rank reads the peers' symmetric input over xGMI, with `all_reduce`'s per-program
  barriers.

**Under uTLX** they need the uTLX volatile-load fix (triton-lang/triton-ext#201, installed in the venv as
`3.9.0.post7+attnparity.volatile`). Without it, stock `ConvertToBufferOps` erases the barrier spin loops, and every
fbtriton collective, `all_reduce` included, races and returns wrong results.

**Flag:** `SGLANG_USE_TLX_SP_COLLECTIVES` (default off), wired in `rocm_muse_spark/sequence_parallel.py`:
- **Ulysses all-to-alls:** zero-copy.
  - QKV send buffers are written straight into the workspace, each pipelined chunk in its own region.
  - On the output side, the existing padding copy writes into the workspace.
- **Expert-output reduce-scatter:** one staging copy into the workspace.
- **Token-shard all-gathers:** up to `SGLANG_TLX_SP_ALL_GATHER_MAX_BYTES` (4 MB) per rank.
- **Workspace:** `SGLANG_TLX_SP_WORKSPACE_MB` (160 MB of input, 320 MB allocated per rank), created at load in
  `prepare_ulysses`.

## Kernel speed (TP8, graph replay, slowest rank, TLX / RCCL)

| op | sizes | TLX / RCCL |
|---|---|---|
| all_to_all | 1-40 MB (Ulysses QKV / O) | 0.48-0.74 |
| all_gather | 32 KB-0.5 MB per rank | 0.52-0.58 |
| all_gather | 8 / 16 MB per rank | 1.01 / **1.46** (pulled reads cap near 230 GB/s into a rank; RCCL reaches about 340) |
| reduce_scatter | 8-256 MB in | 0.67-0.88 |

## In the server: no end-to-end change

TP8, with the TLX attention / all-reduce / boundary-norm / router flags on in both runs:

| prompt | TLX collectives | RCCL / aiter |
|---|---|---|
| 62K tokens | 1.45 s | 1.46 s |
| 166K tokens | 4.40 s | 4.39 s |

- **Correctness:** the needle answer is correct in both.
- **Where the collectives ran:** the profile confirms the TLX kernels ran: 992 pulled all-to-alls and small gathers,
  plus 248 reduce-scatters per 62K prefill.

**Why there is no change: rank skew.** Collectives are 31% of prefill time and none of it overlaps compute. But
most of that time is waiting for the slowest rank (MoE load imbalance across the expert-parallel ranks), not moving
data.
- **TLX reduce-scatter:** p10 300 us on every rank (the transfer itself) against p50 770-1210 us (the wait).
- **Pulled all-to-all:** p10 6 us; the last rank finds the data waiting.

RCCL absorbs the same wait, so a faster transfer only takes the transfer delta off the critical path: about 50 us
per reduce-scatter and 25 us per all-to-all, about 40 ms per 62K prefill. That is within run-to-run noise.

## What would move it

- **Less skew:** MoE expert load balance across the expert-parallel ranks.
- **Overlap the reduce-scatter with compute instead of waiting:**
  - fbtriton's `collectives/fused/moe_finalize_sharded` fuses MoE finalize with the reduce;
  - or pipeline it with the next layer's work.
- **Push-based all-gather** for the large (8 MB+) gathers, which still go to aiter.
