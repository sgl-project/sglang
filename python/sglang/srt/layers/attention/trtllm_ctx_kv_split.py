# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Few-Q-tile test for running a warm extend of the global layers on trtllm-gen's
generation kernels (BF16-Q prefill over FP8 K/V).

FlashInfer 0.7.4 launches the trtllm-gen context kernel with ``mMultiCtasKvMode = false``
(csrc/trtllm_fmha_kernel_launcher.cu) and ships no multi-CTA-KV sm_107a context cubins
(FP8 Q/KV, BF16 O, head dim 128, page 64), so ``multi_ctas_kv_counter_buffer`` on
``trtllm_batch_context_with_kv_cache`` changes nothing. A warm extend (a few hundred to
~3K new tokens on a 100-230K cached prefix) runs sum ceil(q / 256) x q_heads CTAs
(16-104 on Ergo TP8, 212 SMs on VR) and is latency-bound: about 4.9 us per 1K cached
tokens per global layer, whatever q is.

When ``few_q_tiles`` holds (BF16 Q over FP8 K/V; no knob: the measured builds'
SGLANG_OPT_PF_ATTN_KV_SPLIT only added an FP8-Q route, which the BF16-Q policy
forbids), trtllm_mha runs such a batch on the stock
trtllm-gen GENERATION kernels instead (``trtllm_batch_decode_with_kv_cache`` with
``max_q_len`` / ``cum_seq_lens_q``: ragged causal Q, tokens x heads grouped, multi-CTA
KV), the call its ragged-verify path already makes. VR L0:
11.7x at 1 x 360 on 227K, 1.68x at 1 x 2600 on 155K, 1.69x / 3.2x on ragged 2-3 seq
batches. The generation grid is batch x ceil(max_q x q_heads / 128) tiles; once that
passes one wave it stops splitting KV and loses (0.86x at 3 x 1750 and 8 x 1530, 0.95x
at q = 50/300/700/1200), hence both conditions below.
"""

from __future__ import annotations

import math
from typing import Sequence

# Sm107a FP8 context cubins are Q256Kv128: one CTA per 256 query rows per head.
CONTEXT_TILE_Q = 256
# Sm107a FP8 generation cubins used here are Q128 GroupedKeepsAb: 128 (token x head) rows.
GEN_TILE_ROWS = 128


def few_q_tiles(
    q_lens: Sequence[int],
    prefix_lens: Sequence[int],
    *,
    num_q_heads: int,
    sm_count: int,
    max_waves: float = 0.5,
    min_prefix: int = 16384,
    tile_q: int = CONTEXT_TILE_Q,
    gen_tile_rows: int = GEN_TILE_ROWS,
) -> bool:
    """True when the stock context launch is latency-bound and the generation kernels
    would split KV:
      * the context launch has fewer than ``max_waves`` waves of CTAs
        (sum ceil(q / tile_q) x q heads),
      * the generation grid, batch x ceil(max_q x q heads / gen_tile_rows), fits in one
        wave (beyond that it runs without a KV split and is slower than the context kernel),
      * some sequence has at least ``min_prefix`` cached tokens."""
    if not q_lens or len(q_lens) != len(prefix_lens):
        return False
    q_lens = [int(q) for q in q_lens]
    ctas = sum(math.ceil(q / tile_q) * num_q_heads for q in q_lens)
    gen_tiles = len(q_lens) * math.ceil(max(q_lens) * num_q_heads / gen_tile_rows)
    return (
        ctas < max_waves * sm_count
        and gen_tiles <= sm_count
        and max(int(p) for p in prefix_lens) >= min_prefix
    )
