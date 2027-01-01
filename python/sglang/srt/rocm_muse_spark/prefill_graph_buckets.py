"""Breakable prefill CUDA graph buckets for Muse Spark on MI355X (gfx950, 256 CUs), TP4 and TP8.

A captured bucket B replays for every real extend of M tokens in (previous bucket, B], with the token rows padded
to B, so the kernels inside run the choices made for B. Replay equals eager prefill only where no op's choice for
M differs from its choice for B in a way that changes the first M rows. The Muse Spark prefill below the
sequence-parallel threshold has these M-dependent choices:

* the dense GEMM dispatch: aiter tuned rows (exact M, then the 16 / 32 / 64-row and power-of-two padded M), the
  hipBLASLt heuristic of untuned shapes (the per-rank QKV projection) and the small-M Triton tiles;
* the MoE routing front: the shared / joint router-pooler at up to 128 rows (joint rows 8 / 16 / 24 and the
  row-major widths), above it the exact-M FP32 router table (80..256 step 16, 320, 352, 384) and the FP32 / bf16x3
  router GEMMs, and the routing;
* the aiter all-reduce kernel class by message size (LL / LL128, 1-stage, 2-stage) and the fused MoE finalize
  all-reduce (bitwise the aiter 1- / 2-stage order).

Each list started as the default prefill buckets below 2048 plus the buckets calibrate_prefill_graph_buckets.py
adds for these ops on one GPU, then took the buckets an end-to-end check asked for: one prefill per token count
1..2047 on a breakable-graph server and on an eager one (prefill graphs disabled), compared bitwise on the first
output token's logprob and the last 16 input-token logprobs. A server can pick other GEMM solutions than the
one-GPU calibration (hipBLASLt falls back to rocBLAS at some widths), so the end-to-end check is what holds the
lists; with them replay equals eager prefill at every M. The lists hold for the aiter / hipBLASLt / GEMM tables they
were checked with; recheck after changing any of them. All buckets stay below SP_MIN_TOKENS (2048):
sequence-parallel prefills are GPU bound, and a capture would decide the SP path from the bucket instead of the
real token count.

This module is imported while server arguments resolve, so it must not import torch.
"""

from __future__ import annotations

# Calibrated with the rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261205 image (aiter, hipBLASLt, aiter GEMM tables).
_BUCKETS = {
    8: (
        3,
        4,
        7,
        8,
        12,
        15,
        16,
        20,
        23,
        24,
        28,
        32,
        48,
        64,
        71,
        80,
        96,
        112,
        119,
        127,
        128,
        143,
        144,
        159,
        160,
        175,
        176,
        191,
        192,
        207,
        208,
        223,
        224,
        239,
        240,
        255,
        256,
        288,
        319,
        320,
        328,
        336,
        337,
        351,
        352,
        370,
        383,
        384,
        385,
        400,
        416,
        435,
        448,
        464,
        480,
        481,
        482,
        495,
        496,
        512,
        518,
        520,
        532,
        576,
        624,
        640,
        672,
        704,
        708,
        719,
        720,
        736,
        768,
        832,
        896,
        946,
        960,
        1024,
        1056,
        1152,
        1232,
        1248,
        1279,
        1280,
        1344,
        1408,
        1440,
        1536,
        1568,
        1664,
        1720,
        1727,
        1728,
        1792,
        1830,
        1920,
        2047,
    ),
    # TP4 stops at 320 tokens: above it the prefill is mostly GPU time on 4 ranks, and the graphs' memory
    # (about 0.125 GB per bucket) comes out of the HiCache recipe's activation headroom.
    4: (
        3,
        4,
        7,
        8,
        12,
        15,
        16,
        20,
        21,
        23,
        24,
        28,
        32,
        40,
        48,
        64,
        80,
        96,
        112,
        128,
        143,
        144,
        159,
        160,
        175,
        176,
        191,
        192,
        207,
        208,
        223,
        224,
        239,
        240,
        255,
        256,
        272,
        275,
        288,
        319,
        320,
    ),
}

ARCHITECTURES = ("MuseSparkForConditionalGeneration", "MuseSparkTextForCausalLM")


def prefill_graph_buckets(tp_size: int) -> list[int] | None:
    """The calibrated buckets for this attention-TP width, None where none were calibrated."""
    buckets = _BUCKETS.get(tp_size)
    return None if buckets is None else list(buckets)
