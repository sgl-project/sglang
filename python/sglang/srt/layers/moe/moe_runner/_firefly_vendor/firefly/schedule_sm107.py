"""The schedule rules of sm_107a (Rubin: 212 SMs on two dies, each with its own memory; the same shared memory per SM
as SM100), measured there on the test set's shapes. ``CuteMoE`` applies them on top of ``schedule``'s (the SM100
rules) where the GPU is sm_107a; the kernels and their output bits are those of the other rules (only the fused
finalize's order of adds varies):

- short batches: the gate/up and down as weight pairs except by die (two 128-row weight blocks per tile sharing each
  activation load: ``weight_pair_gate_up``, ``weight_pair_down``; the unfused down's K tiles ``weight_pair_down_k``;
  at block_m <= 32 the gate/up's K tiles of 256, ``weight_pair_gate_up_k``), the down's stages at sm_107a's whole
  shared memory at block_m <= 32 and before its weight pairs from M = 2 (``short_down_smem``), the gate/up
  at block_m 16 without weight pairs 8 stages of K 256 (``gate_up_k256``; gated shapes by die keep K 512), and with
  split copies of the weights on the
  dies' memory the weight-major GEMMs by die (``die_schedule``, ``locality``), at large H with the stages of sm_107a's
  whole shared memory (``die_cta_smem``);
- long batches: MMAs of K 128 (``k128_mmas``), their own CTA-pair limits (``two_cta_gate_up``, ``down_pairs``), the
  token-major down pairs over two N tiles (``wide_down_pairs``), the 1-CTA gate/up's weights without the 256 B L2
  promotion (``gate_up_weight_l2_256``), the non-gated gate/up's worker-warp registers (``gate_up_worker_regs``),
  and
  with split copies the token-major and CTA-pair GEMMs by die (``die_schedule``), the down 1-CTA after a 1-CTA
  gate/up at large H (``die_long_down``) and its 1-CTA stages at sm_107a's whole shared memory (``die_long_down_smem``);
- the unit direct GEMMs keep only the batches whose CTAs fit them well (``direct_unit``).
"""

from . import schedule
from .schedule import cdiv, direct_down_stages, padded_rows

# the short batches' weight pairs (weight_pair_gate_up: N1 at least WPAIR_GU_N and M at least WPAIR_GU_M, or below
# WPAIR_GU_M at least WPAIR_GU_SM_TILES pair tiles per SM; weight_pair_down: I and M at least WPAIR_DN_I / WPAIR_DN_M)
WPAIR_GU_N = 2048
WPAIR_GU_M = 32
WPAIR_GU_SM_TILES = 8
WPAIR_DN_I = 1024
WPAIR_DN_M = 8
# from this H the weight pairs' gate/up takes K tiles of 256 at block_m <= 32 (weight_pair_gate_up_k) and the
# weight-pair down at block_m <= 32 the stages of sm_107a's 327 KB (short_down_smem)
WPAIR_K256_H = 2048
# with split copies of the weights: the short batches' expected weight bytes per call from which their weight-major
# GEMMs run by die (die_schedule): DIE_MIN_BYTES; DIE_MIN_BYTES_LARGE for experts of at least DIE_LARGE_EXPERT bytes
# (both GEMMs); smaller experts at block_m 64: DIE_MIN_BYTES_BM64
DIE_MIN_BYTES = 250 << 20
DIE_MIN_BYTES_LARGE = 200 << 20
DIE_LARGE_EXPERT = 4 << 20
DIE_MIN_BYTES_BM64 = 300 << 20
# the long batches by die (die_schedule): H of at least DIE_LONG_H, else up to DIE_LONG_RPE routes per expert; above
# that only with the fused finalize and experts of at least DIE_LARGE_EXPERT
DIE_LONG_H = 4096
DIE_LONG_RPE = 256
# the shared memory a CTA can use on sm_107a (327 KB; the device attributes report the 227 KB of SM100), and the H from
# which the short batches' weight-major GEMMs by die size their stages for it (die_cta_smem): DIE_SMEM_H with the
# unfused finalize, DIE_SMEM_H_FUSED (the gate/up only) with the fused one
SM107_CTA_SMEM = 334848
DIE_SMEM_H = 4096
DIE_SMEM_H_FUSED = 5120
# the short batches' gate/up by die without weight pairs (die_gate_up_stages): from DIE_GU_STAGES_M tokens, or at H of
# at least DIE_GU_STAGES_H at any M
DIE_GU_STAGES_M = 8
DIE_GU_STAGES_H = 6144
# with the split layout as the only copy (weights.localize_weights(localize="split")): the direct GEMMs' limit
# (split_direct): gate/up CTAs per SM
SPLIT_DIRECT_CTAS = 1.25
# the unit direct GEMMs' limit (direct_unit): gate/up CTAs per SM
DIRECT_GU_CTAS = 2.25
# from this H the long batches' 1-CTA gate/up loads its weights with the 128 B L2 promotion (gate_up_weight_l2_256)
GU_L2_128_H = 2048
# the short batches' gate/up at M <= GU_CLAIM_M claims its tiles at H >= GU_CLAIM_H (gate_up_claim)
GU_CLAIM_M = 4
GU_CLAIM_H = 4096
# the long batches' gate/up CTA pairs (two_cta_gate_up: an expert's gate/up weights of at least 8 MB to an expected
# padding ratio of GU_PAIR_PAD, at least 4 MB to GU_PAIR_PAD_SMALL) and down CTA pairs (down_pairs)
GU_PAIR_PAD = 1.35
GU_PAIR_PAD_SMALL = 1.05
# by die (die_schedule): the gate/up pairs only from GU_PAIR_DIE_RPE routes per expert
GU_PAIR_DIE_RPE = 144
DOWN_PAIR_PAD = 1.36
DOWN_PAIR_PAD_HIGH_RPE = 1.25


def two_cta_gate_up(m, topk, h, n1, experts, die=False):
    """Long batches on sm_107a (with the K-128 MMAs, ``k128_mmas``): whether the token-major gate/up runs as CTA pairs
    (``schedule.two_cta_gate_up`` elsewhere): where an expert's gate/up weights (h x n1 / 2 bytes) are at least 8 MB and the
    expected rows padded to 256 at most GU_PAIR_PAD times those padded to 128, or at least 4 MB and at most
    GU_PAIR_PAD_SMALL. The pairs load each weight row once per 256 tokens: with the K-128 MMAs they are faster
    the larger the weights and the less the padding (up to 16% at M = 4096-16384), and below these limits the padded
    rows cost more energy than the pairs save at the GPU's power limit (up to 5% slower). Measured on the test set's
    gated and ReLU2 shapes at M = 4096-16384 (19 cells).

    ``die`` (the gate/up by die over the split copy, ``die_schedule``): also at least GU_PAIR_DIE_RPE routes per
    expert. At about 128 (one 128-row block per expert, a pair tile half padding) the 1-CTA gate/up by die was 2-5%
    faster (DeepSeek-V3 and Muse-Spark at M = 4096, DeepSeek-V4.1-Flash at M = 8192; per-token and per-tensor, both
    finalize settings), the pairs 4-18% faster from 160 routes per expert on."""
    if die and m * topk < GU_PAIR_DIE_RPE * experts:
        return False
    wmb = h * n1 / 2 / 1e6
    ratio = padded_rows(m, topk, experts, 256) / padded_rows(m, topk, experts, 128)
    return (wmb >= 8 and ratio <= GU_PAIR_PAD) or (
        wmb >= 4 and ratio <= GU_PAIR_PAD_SMALL
    )


def down_pairs(m, topk, h, i, experts, fused):
    """Long batches on sm_107a: whether the down GEMM runs as token-major CTA pairs also where ``schedule.down_pairs`` does not:
    at I > 1024 where the expected rows paired are at most DOWN_PAIR_PAD times those padded to 128, fused, or
    unfused at H >= 4096, from 288 routes per expert (2.25 row blocks of 128) only to DOWN_PAIR_PAD_HIGH_RPE.
    The pairs load each weight row once per 256 tokens; with the K-128 MMAs the padded rows cost less than on SM100.
    Fused (against the 1-CTA token-major GEMM): 4-21% faster at ratios 1.20-1.35. Unfused (against the weight-major
    GEMM): 1.2-16% faster at H >= 4096 below 288 routes per expert; from about 300 routes at ratios 1.32-1.33 2-3.6%
    slower in short bursts (level to 2% faster at the power limit); at H <= 2048 (Nemotron 3 Ultra / Super) 4-6%
    slower. Measured to a ratio of 1.349 on the test set's shapes with I > 1024."""
    if i <= 1024 or not (fused or h >= 4096):
        return False
    limit = (
        DOWN_PAIR_PAD if fused or m * topk < 288 * experts else DOWN_PAIR_PAD_HIGH_RPE
    )
    return padded_rows(m, topk, experts, 256) <= limit * padded_rows(
        m, topk, experts, 128
    )


def die_schedule(
    m, topk, experts, total_experts, n1, h, i, long, bm, fused=False, split=False
):
    """sm_107a, split copies of the weights on their dies' memory (``weights.localize_weights``) and an SM table
    (``locality.sm_table``): whether a batch's grouped GEMMs run each N half's tiles on the SMs of the die whose memory
    holds it (``GroupedGemm(die)``). ``split``: the weights in the split layout as their only copy (``split_layout``):
    their short batches always by die (below).

    Short batches (the weight-major GEMMs, with per-die tile claiming): where the batch's expected weight bytes (both
    GEMMs, over the expected number of distinct local experts of m * topk uniform routes) reach DIE_MIN_BYTES;
    DIE_MIN_BYTES_LARGE where an expert's weights take at least DIE_LARGE_EXPERT; for smaller experts at block_m 64,
    DIE_MIN_BYTES_BM64.

    Long batches (the token-major and CTA-pair GEMMs, in static per-die lists; ``CuteMoE`` leaves out the 1-CTA down
    after a CTA-pair gate/up, which skips the padding's empty row blocks): where H is at least DIE_LONG_H, or the routes
    per expert m * topk / total_experts are at most DIE_LONG_RPE, or with the fused finalize where an expert's weights
    take at least DIE_LARGE_EXPERT. Measured on the test set (B and at the power limit P, per-token and per-tensor,
    both finalize settings): the shapes of H >= 4096 0.82-0.94x the time of ordinary weights at M = 2048-4096,
    0.93-0.98x at M = 8192 and 0.95-0.98x (P) at M = 16384; at H <= 2048 0.86-0.94x up to 176-256 routes per expert,
    while Cohere North-Mini-Code 1.0 at 512 and more (M >= 8192) was 1.3-4.8% slower, Qwen3.6-35B-A3B at 512 (M = 16384)
    fused 1.3%, Nemotron 3 Ultra unfused at 352-704 (M = 8192-16384) 1.6-3.9% in B (P level to 1.7% faster), its fused
    finalize 0.94-0.98x there. Balancing the static lists by the dies' CTA counts (unequal on some GPUs: 104 / 108 SMs)
    made those cells slower still: the tiles moved to the other die read its memory.

    Measured on the test set (unfused per-token, B; the same in fused and per-tensor): 0.76-0.90x the time of ordinary
    weights from M = 4-16 on, on the shapes above 2 GB of weights (most at 0.77-0.80x), 0.87-0.96x on Nemotron 3 Super
    and Qwen3.6-35B-A3B from M = 8 / 64, 0.95-0.96x on Cohere North-Mini-Code 1.0 at M = 256. Below the thresholds the
    latency-bound batches were up to 24% slower (Cohere North-Mini-Code 1.0 and Qwen3.6-35B-A3B at M = 8-16, Nemotron 3
    Super at M = 1-4 (217 MiB at M = 4: 1.3-1.7% slower)), while M = 1 of Nemotron 3 Ultra (215 MiB, 10 MiB per expert)
    and Qwen3.8-2.4T (238 MiB) were 5% and 2% faster: hence the lower threshold for large experts. Cohere North-Mini-Code
    1.0 at block_m 64 (M = 384-768, all its 288 MiB): 1.6-2.1% slower (fused, per-tensor; level unfused), hence
    DIE_MIN_BYTES_BM64 (Qwen3.6-35B-A3B at block_m 64, 384 MiB: 0.94x). The thresholds are tuned on these shapes; the
    gain depends on the memory system (on a GPU whose dies read their own memory at 7.2 rather than 8.1 TB/s: 0.84x
    instead of 0.77x)."""
    per_expert = n1 * h // 2 + h * i // 2
    if split and not long and per_expert >= DIE_LARGE_EXPERT:
        # the split layout's short batches outside the thresholds below would read it off-die (each tile from one
        # die's memory): by die they were 0.98-1.03x the time of ordinary weights against 1.02-1.04x off-die
        # (GLM-5.3-Flash M=2, Muse-Spark M=1); at or above the thresholds the same as the copy's
        return True
    if long:
        return (
            h >= DIE_LONG_H
            or m * topk <= DIE_LONG_RPE * total_experts
            or (fused and per_expert >= DIE_LARGE_EXPERT)
        )
    expected = experts * (1.0 - (1.0 - 1.0 / total_experts) ** (m * topk)) * per_expert
    if per_expert >= DIE_LARGE_EXPERT:
        return expected >= DIE_MIN_BYTES_LARGE
    return expected >= DIE_MIN_BYTES and (bm <= 32 or expected >= DIE_MIN_BYTES_BM64)


def split_layout(w1_expert_bytes, w2_expert_bytes):
    """Whether ``weights.localize_weights(localize="split")`` puts a layer's weights in the split layout as their only
    copy (each expert's FP4 gate/up and down bytes): experts of at least DIE_LARGE_EXPERT. Smaller experts keep the
    ordinary layout (no copy, no die schedule): theirs reach the die schedule's thresholds only from M = 64 (Cohere
    North-Mini-Code 1.0, Qwen3.6-35B-A3B: 2.2 / 1.5 MiB) and the short batches below read the split layout off-die,
    1.02-1.06x the time of ordinary weights at M = 8-32 and 1.03-1.19x on the direct path at M = 4 (each tile from one
    die's memory, so half the CTAs read theirs from the other die), while the die schedule there was slower still.
    Nemotron 3 Super (2.6 MiB; only its down splits) was within 1.3% at M = 1-4 and runs by die from M = 8."""
    return w1_expert_bytes + w2_expert_bytes >= DIE_LARGE_EXPERT


def split_direct(m, n, topk, k, sms, sm_smem):
    """With the split layout as the only copy (``split_layout``): whether the unit direct path keeps a batch (on top of
    ``direct_unit``): at most SPLIT_DIRECT_CTAS gate/up CTAs per SM (m x topk x n / 128), else the grouped path, whose
    short batches run by die (``die_schedule(split)``). Not a limit of the per-token direct path (512 <= I <= 768,
    ``select_schedule`` takes it at M <= 4 before ``direct_ok``): with split weights (experts of at least
    DIE_LARGE_EXPERT: H >= 3840 at I = 768, H >= 5632 at I = 512) it stays direct through M = 4 whatever its CTA count;
    not measured, as no test shape splits there, and its grouped replacement would change the intermediate's
    quantization (block scales only instead of per token). The direct GEMMs read each 128-row tile from one die's memory:
    in about one wave (216-256 CTAs: DeepSeek-V3 / V4.1-Flash / GLM-5.3-Flash at M = 1) 0.98-1.00x the time of ordinary
    weights, in two (432: DeepSeek-V4.1-Flash at M = 2) 1.08-1.11x, where the grouped path by die was 0.95-1.00x (and
    1.02-1.14x at M = 1)."""
    return m * topk * (n // 128) <= SPLIT_DIRECT_CTAS * sms


def die_cta_smem(h, cta_smem, down, fused):
    """The shared memory the short batches' weight-major GEMMs by die (``die_schedule``; ``down``: the down, else the
    gate/up) fit their stages to: sm_107a's 327 KB (the device attributes report 227 KB; past 256 KB the MMA
    descriptors need address bits 14-15) for more weight stages in flight from the die's own memory (the gate/up as
    weight pairs 5 -> 8 stages of K 256, the down's 11 -> 16 of K 128):
    - unfused finalize, H of at least DIE_SMEM_H: both GEMMs, up to 5.7% faster (at H 1024-2048 level to 2% slower);
    - fused finalize: the gate/up from DIE_SMEM_H_FUSED, up to 3.6% faster; at H 4096 it was up to 1.4% slower, and the
      fused down 0.2-0.7% slower at every H;
    else ``cta_smem``."""
    if fused:
        return SM107_CTA_SMEM if not down and h >= DIE_SMEM_H_FUSED else cta_smem
    return SM107_CTA_SMEM if h >= DIE_SMEM_H else cta_smem


def die_long_down(h, two):
    """Long batches by die (``die_schedule``): whether the down GEMM keeps the token-major CTA pairs that ``down_pairs``
    / ``schedule.down_pairs`` give it. At H of at least DIE_LONG_H after a 1-CTA gate/up (``two`` False: fewer than
    GU_PAIR_DIE_RPE routes per expert) it gives them up: with the fused finalize for the 1-CTA token-major down
    (``die_long_down_smem``), 1.6-4.4% faster; unfused for the weight-major down, as CTA pairs where ``two_cta_down``
    holds (DSV3 and Muse-Spark at M=4096, DSV4.1 Flash at M=8192: 3.6-5% faster), else 1-CTA (``die_long_down_smem``).
    At H = 1024 (Nemotron 3 Super) giving them up was 2.5% (fused) and 11% (unfused) slower."""
    return two or h < DIE_LONG_H


def die_long_down_smem():
    """Long batches by die: the shared memory the 1-CTA down GEMM (token-major with the fused finalize, at bn 256;
    weight-major unfused) fits its stages to: sm_107a's 327 KB (``die_cta_smem``). Fused: 4 stages of K 256 at bn 256
    (instead of 5 of K 256 at bn 128), 1.5-4.4% faster at M = 2048-4096 on the shapes of I >= 2048 (bn 128 with 4 stages
    of K 512 was up to 1.8% slower); at I <= 1024 (bn 256) 1.7-4.2% faster. Unfused: 1.5-3.9% faster at M = 1024-4096.
    The CTA pairs keep the device's 227 KB (their stages at 327 KB were 2-5% slower)."""
    return SM107_CTA_SMEM


def gate_up_weight_l2_256(h, two):
    """Whether the long batches' token-major gate/up loads its weights with the TMA's 256 B L2 promotion
    (``GroupedGemm(w_l2_256)``; SM100 / SM103 and by die: always): as CTA pairs, and at H < GU_L2_128_H. On the
    ordinary weights half of each tile's weights come through the other die, whose L2 also serves the promoted second
    halves. The 1-CTA gate/up with the 128 B promotion instead: 0.974-1.000x the time on the test set's shapes with
    H >= 2048 (M = 1024-16384, 17 cells per mode; per-token and per-tensor, both finalize settings; geometric mean
    0.984-0.988), 0.974-0.989x at H >= 4096 (DeepSeek-V3 / Muse-Spark / GLM-5.3-Flash at M = 2048, DeepSeek-V4.1-Flash /
    GLM-5.3-Flash / Qwen3.8 at M = 4096), and at the power limit 0.975-1.002x. At H = 1024 (Nemotron 3 Super) 0.988-1.000x
    except at M = 1024 with per-tensor input, 1.017-1.024x on two GPUs. As CTA pairs without it (with the down's
    token-major weights too) 1.3-1.8% slower in short bursts at M = 16384 and 1-1.4% at Nemotron 3 Ultra's M = 4096."""
    return two or h < GU_L2_128_H


def k128_mmas(long):
    """Whether a grouped GEMM takes MMAs of K 128 (``GroupedGemm(k128)``): the long batches' GEMMs on sm_107a (the
    token-major gate/up and down, their CTA pairs, the weight-major down). There the K-64 MMAs keep the tensor cores
    about twice as busy as K-128 MMAs for the same work; K 128 makes the long batches up to 7% faster at the GPU's
    power limit (with ``two_cta_gate_up_sm107``; without it two shapes were 1.5-2.4% slower at M = 16384). Same
    output bits as K 64. The short batches, bound by the weights' DRAM traffic, gain at most 0.5%."""
    return long


def weight_pair_gate_up(m, n1, sf_gather, experts, total_experts, topk, sms, die=False):
    """Short batches on sm_107a: whether the weight-major gate/up runs as weight pairs (``GroupedGemm(wpair)``: two
    128-row weight blocks per tile and stage, one activation box for both MMAs; the most stages that fit): at
    N1 >= WPAIR_GU_N (16 or more N tiles per expert) and M >= WPAIR_GU_M, except with the activation scales of
    ``sf_gather_mode`` 1. On sm_107a the short batches' GEMMs with one 128-row block per tile reach 67-71% of the DRAM
    bandwidth (FlashInfer's TRT-LLM and CuTe-DSL swap-AB kernels up to 73%): the pairs halve the activation loads and the
    per-tile costs, 3.2-6.3% faster end to end at M = 32-512 on the test set's seven larger shapes (with
    ``weight_pair_down``), 1-1.5% at block_m 64. At N1 < 2048 they are up to 12% slower, with mode 1 (Nemotron 3 Ultra at
    M = 1024) slower. Below M = 32 the pairs halve the tile count, which then decides: weight pairs where the expected
    pair tiles (``experts`` local experts of ``total_experts`` with at least one of the m x topk routes, uniform
    routing, times the N tile pairs) are at least WPAIR_GU_SM_TILES per SM: 1.3-2.6% faster at 8.6-24 per SM (Nemotron
    3 Ultra at M = 8, 16, Qwen3.8 and Nemotron 3 Super at M = 16, Muse-Spark at M = 8, 16); fewer tiles leave the last
    wave short (4.3 per SM: 3.9% slower). Not by die (``die``, ``die_schedule``), with ``weight_pair_down``: there
    the GEMMs read their own die's memory, and one 128-row block per tile is 0.976-1.007x the time of the pairs at
    M = 1-2048 on the test set's six shapes with experts of at least 4 MiB (the gate/up's part alone up to 1.8% slower
    on DeepSeek V3 at M = 32-512, 0.94-1.00x elsewhere), with both 0.92-1.01x (geometric mean 0.978-0.981 per mode;
    per-token and per-tensor, both finalize settings)."""
    if die or not (n1 >= WPAIR_GU_N and sf_gather != 1):
        return False
    if m >= WPAIR_GU_M:
        return True
    live = experts * (1 - (1 - 1 / total_experts) ** (m * topk))
    return live * cdiv(n1 // 128, 2) >= WPAIR_GU_SM_TILES * sms


def gate_up_k256(bm, die=False, gated=True):
    """Short batches on sm_107a: whether the weight-major gate/up at block_m 16 (without weight pairs,
    ``weight_pair_gate_up``, which take precedence) takes 8 stages of
    K 256 instead of 4 of K 512 (the same shared memory; the same output bits): the MMAs start on smaller stages
    while the weights stream. 1-3.8% faster on the test set's gated shapes at M = 2-128 (Qwen3.8-2.4T at M = 2
    0.6-1.8%), level on Nemotron 3 Super and Ultra. Not by die (``die``, ``die_schedule``) for gated shapes: there the
    gate/up keeps K 512 (7 stages of ``die_cta_smem``, ``die_gate_up_stages``, instead of 14 of K 256), as FlashInfer's
    TRT-LLM localized MoE picks at M = 8 (``128x8x512u2_s5``): 0.988-0.999x the time on the test set's five gated
    shapes above 4 MiB per expert at M = 2-512 (split and copy layouts; per-token and per-tensor input, both finalize
    settings; the same output bits), level at M = 2-4 on DeepSeek-V4.1-Flash and Muse-Spark; Nemotron 3 Ultra (ReLU2)
    1.002-1.004x at M = 8-128, hence gated only."""
    return bm == 16 and not (die and gated)


def gate_up_worker_regs(long, gated):
    """The registers of the gate/up's worker warps (load, MMA, scale and gather warps; the epilogue warps get the rest
    of the register file, ``GroupedGemm(worker_regs)``): 48 for the long batches' token-major gate/up of non-gated
    shapes (ReLU2), else 32. At 32 the gather warps' tokens of a tile spill; at 48 they do not and the gate/up runs
    faster, but its CTAs drift further apart over the static tile order, so the experts' weights are shared less in
    L2 (2-12% more L2 misses: Muse-Spark, Qwen3.8-2.4T, Nemotron 3 Super at M = 16384). Non-gated: Nemotron 3 Super
    0.970-0.991x the time (at the power limit 0.976-0.981x) at M = 1024-16384, Nemotron 3 Ultra 0.976-0.995x (0.986-0.994x)
    at M = 2048-16384, their gate/up bound by its row gathers (Super: tensor pipes 23% busy). Gated shapes: mostly
    within 1% but slower where the DRAM bound (Muse-Spark at M = 16384 4.2%) or at the power limit (Qwen3.8-2.4T at
    M = 16384, GLM-5.3-Flash at M = 8192: 1.3-1.4%)."""
    return 48 if long and not gated else 32


def gate_up_claim(m, h):
    """Short batches on sm_107a over the ordinary weights: whether the weight-major gate/up claims its tiles
    (``GroupedGemm(claim_tiles=1)``: each CTA's tiles after its first two from a counter) also where
    ``schedule.claim_tiles`` leaves it round-robin: at M <= GU_CLAIM_M and H >= GU_CLAIM_H, i.e. tiles of at least
    256 KB of weights. Round-robin leaves the CTAs with one more tile than the others a full tile's time behind when
    the last wave is short (Qwen3.8-2.4T at M = 2: 640 tiles on 212 SMs, 0.965-0.968x the time with the claims); level
    (0.990-1.007x) on the test set's other gated shapes with H >= 4096 at M = 1-4. At H <= 2048 the claims' atomics
    cost more than the short tiles' tail (Nemotron 3 Super at M = 1 and 4 1.015-1.019x)."""
    return m <= GU_CLAIM_M and h >= GU_CLAIM_H


def die_gate_up_stages(m, h):
    """Short batches by die (``die_schedule``): whether the weight-major gate/up without weight pairs fits its stages to
    ``die_cta_smem`` (K 256 at block_m 16: 8 -> 14 stages at 327 KB; K 512 for gated shapes, ``gate_up_k256``: 4 -> 7)
    rather than keeping the stage count of
    ``gate_up_k256`` / ``pick_tiles``. From DIE_GU_STAGES_M tokens 1-5.8% faster on the gated shapes with H of 4096 and
    more (level at H 2048); at M = 2-4 2-5% faster at H 7168 / 8192 (DeepSeek V3, Qwen3.8-2.4T) but up to 2% slower at
    H 4096 / 5120 (GLM-5.3-Flash, Muse-Spark, DeepSeek V4.1 Flash), hence DIE_GU_STAGES_H."""
    return m >= DIE_GU_STAGES_M or h >= DIE_GU_STAGES_H


def weight_pair_down(m, i, die=False):
    """Short batches on sm_107a: whether the weight-major down GEMM runs as weight pairs (``GroupedGemm(wpair)``, K
    tiles of 128, the most stages that fit, two accumulators): at I >= WPAIR_DN_I and M >= WPAIR_DN_M, fused or not.
    Below (M <= 4 on the grouped path, I < 1024) up to 5% slower unfused and 2-14% slower fused. Not by die (``die``):
    one 128-row block per tile is 0.95-1.01x the time there (``weight_pair_gate_up``)."""
    return not die and i >= WPAIR_DN_I and m >= WPAIR_DN_M


def weight_pair_down_k(bm, i, fused):
    """K tile of the weight-pair down GEMM (``weight_pair_down``): 512 for the unfused down GEMM at block_m 64 where 512
    divides I, else 128 (the most stages). At block_m 64 the K-512 tiles are 1.5-2% faster where they apply in the test
    set (Qwen3.8 at M = 2048, DeepSeek V3 at M = 1536) and level elsewhere; K 128 is up to 1% faster below block_m 64
    and with the fused finalize."""
    return 512 if bm == 64 and i % 512 == 0 and not fused else 128


def weight_pair_gate_up_k(h, bm, bk):
    """K tile of the weight-pair gate/up (``weight_pair_gate_up``; ``bk``: the schedule's): 256 from H = WPAIR_K256_H at
    block_m <= 32 (5 stages instead of 2: with ``short_down_smem`` up to 2.3% faster at M = 8-1024, see there); at
    block_m 64 0.994-1.013x the time, at H = 1024 1.02-1.04x."""
    return 256 if h >= WPAIR_K256_H and bm <= 32 else bk


def short_down_smem(m, h, i, bm, wpair, cta_smem):
    """The shared memory the short batches' down GEMM on the ordinary weights fits its stages to (by die:
    ``die_cta_smem``; ``wpair``: ``weight_pair_down``), sm_107a's 327 KB for:

    - the weight pairs at block_m <= 32 (K 128) from H = WPAIR_K256_H: 16 stages instead of 10. With
      ``weight_pair_gate_up_k``'s K tiles 0.977-1.007x the time at block_m <= 32 on the test set's six shapes with
      H >= 2048 (M = 8-1024; per-token and per-tensor, both finalize settings: 44 cells each, geometric mean
      0.991-0.994), the down's part 0.3-1.3% at M = 8-32; at block_m 64 (K 512, 3 stages instead of 2) up to 1.1%
      slower;
    - the grouped down before its weight pairs (M < WPAIR_DN_M at I >= WPAIR_DN_I; block_m 16, K 512) from M = 2:
      7 stages instead of 5, 0.970-1.005x the time at M = 2 and 4 on the seven shapes with I >= 1024 (H = 1024-8192),
      at M = 1 0.970-1.013x.

    Else ``cta_smem``."""
    if wpair:
        return SM107_CTA_SMEM if h >= WPAIR_K256_H and bm <= 32 else cta_smem
    return SM107_CTA_SMEM if i >= WPAIR_DN_I and 2 <= m < WPAIR_DN_M else cta_smem


def wide_down_pairs(h, i, bn, k_tail, split=False, fused=False):
    """Long batches on sm_107a: whether the token-major down pairs (``down_pairs``) cover two N tiles of bn = 256
    weight rows per pair tile (``GroupedGemm(wide)``: the activation box read once for 512 weight rows through the
    MMA's A collector, two accumulators in sm_107a's 576 TMEM columns, K 256 and the stages of the 327 KB a CTA can
    use): at I a multiple of 256, without a K tail, and H a multiple of 1024, i.e. an even count of 512-row pair
    tiles per row block. With an odd count (H = 2560, 3584, 4608 at I = 2048, E = 256, topk 8) they were up to 6.4%
    slower in short bursts and 5.1% at the power limit at M = 4096-16384, both finalize settings, where H = 3072
    (six) was 1.6-2.2% faster at M = 16384. By die or over the split layout (``split``): the same multiple of 1024
    (both N tiles in one die's half), with the fused finalize of 2048 (an even count of pair tiles per die and row
    block: DeepSeek V3 and V4.1 Flash, with 7 and 5, were 1.0-1.3% slower fused at M = 16384, per-tensor, two GPUs;
    unfused up to 3.7% faster in short bursts). Fewer bytes from L2 and through the shared-memory operand path per
    FLOP, i.e. less energy, against an epilogue that overlaps the next tile's MMAs only for its second half. On the
    test set's cells with down pairs (M = 4096-16384; per-token and per-tensor, both finalize settings): 0.92-1.02x
    the time in short bursts, 0.96-1.01x at the power limit (geometric mean 0.990-0.996 per mode), most where the
    routes per expert are many (Nemotron 3 Ultra at M = 16384: 0.92-0.93x / 0.96-0.98x). By die over the split
    layout (M = 2048-16384, the same four settings, under those conditions): 0.91-1.003x in short bursts,
    0.95-1.001x at the power limit."""
    mult = 2048 if split and fused else 1024
    return bn == 256 and h % mult == 0 and i % 256 == 0 and not k_tail


def direct_unit(m, n, topk, k, sms, sm_smem):
    """sm_107a: whether the unit direct GEMMs (``schedule.direct_unit_stages`` found room) keep the batch, else the grouped
    path: at most DIRECT_GU_CTAS gate/up CTAs per SM (m x topk x n / 128) and the down GEMM at 3 or more stages
    (``schedule.direct_down_stages``). On Rubin's 212 SMs the direct GEMMs lose to the grouped path where the gate/up's 512 CTAs
    run 3 per SM at 3 stages (5-10% slower unfused, 3-7% fused) or the down GEMM's 640 CTAs fit one wave only at 2
    stages (Qwen3.8 at M = 1: 7-9% slower unfused); they stay faster with 216-256 gate/up CTAs (3-8%) and level at 432
    (fused 2.6% faster). Thresholds from the test set's shapes."""
    return m * topk * (n // 128) <= DIRECT_GU_CTAS * sms and (
        direct_down_stages(m, n, topk, k, sms, sm_smem) >= 3
    )


def pair_claim_words(sms):
    """The claims of a CTA-pair GEMM by die (``GroupedGemm(die)`` with ``two_cta``): 8 words (its rank counters; claims[7]
    takes the peers' unused writes), then one rank slot per pair (claims[8 + pair]). ``CuteMoE`` launches at most two
    CTAs per SM, so at most ``sms`` pairs."""
    return 8 + sms


def _late(name):
    """A ``Rules`` method calling this module's function ``name`` as it is at the call (also a patched one)."""
    return staticmethod(lambda *a, **kw: globals()[name](*a, **kw))


class Rules(schedule.Rules):
    """sm_107a's rules by decision (``schedule.Rules``): the functions above on top of SM100's."""

    @staticmethod
    def claim_words(sms):
        """The tile counters, also by die (GroupedGemm(die)): the 1-CTA GEMMs' blocks of 6 at 8 (gate/up) and 16
        (down), the CTA pairs' blocks of ``pair_claim_words`` from 32 (gate/up, then down)."""
        return 32 + 2 * pair_claim_words(sms)

    # the shared memory a CTA can use (the wide down pairs fill it)
    max_cta_smem = SM107_CTA_SMEM

    def direct_ok(self, split):
        """The unit direct path's limits (``direct_unit``; with the split layout as the only copy also ``split_direct``)."""
        if not split:
            return direct_unit
        return lambda m, n, topk, k, sms, sm_smem: (
            direct_unit(m, n, topk, k, sms, sm_smem)
            and split_direct(m, n, topk, k, sms, sm_smem)
        )

    def down_pairs(self, m, topk, h, i, total_experts, fused):
        """``schedule.down_pairs``, and also where this module's ``down_pairs`` holds."""
        return super().down_pairs(m, topk, h, i, total_experts, fused) or down_pairs(
            m, topk, h, i, total_experts, fused
        )

    def gate_up_w_l2_256(self, h, long, two):
        return not (long and not gate_up_weight_l2_256(h, two))

    two_cta_gate_up = _late("two_cta_gate_up")
    by_die = _late("die_schedule")
    k128 = _late("k128_mmas")
    gate_up_claim = _late("gate_up_claim")
    weight_pair_gate_up = _late("weight_pair_gate_up")
    gate_up_k256 = _late("gate_up_k256")
    gate_up_worker_regs = _late("gate_up_worker_regs")
    weight_pair_down = _late("weight_pair_down")
    short_down_smem = _late("short_down_smem")
    wide_down_pairs = _late("wide_down_pairs")
    # sm_107a alone (reached only through the decisions above)
    weight_pair_gate_up_k = _late("weight_pair_gate_up_k")
    weight_pair_down_k = _late("weight_pair_down_k")
    die_gate_up_stages = _late("die_gate_up_stages")
    die_cta_smem = _late("die_cta_smem")
    die_long_down = _late("die_long_down")
    die_long_down_smem = _late("die_long_down_smem")
