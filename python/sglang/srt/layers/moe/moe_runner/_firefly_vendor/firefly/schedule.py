"""The schedule rules of the tcgen05 GPUs (tuned on SM100, B200: 148 SMs, 228 KB of shared memory per SM; the SM count
and shared memory come from the device): the path and tiles of a batch (``select_schedule``) and the grouped paths'
launch choices that ``CuteMoE`` takes from them. sm_107a's own rules are in ``schedule_sm107``.
"""

import math
from typing import NamedTuple

# routing and path-selection constants
SORT_CHUNK = 8192  # routes from which routing counts and places chunks (no PDL)
ROUTE_TOKENS = 16  # tokens per routing CTA / counting chunk on long batches
# long batches up to this M: the chunks' offsets from atomics in SelectExperts, no ScanCounts (atomic_offsets)
ATOMIC_OFFSETS_M = 4096
# routes per expert from which a long batch's unfused down GEMM is bound by its MMAs rather than by the weights' DRAM
# traffic: from here it takes K 256 tiles with a K tail or as CTA pairs with a K loop of at least 8 stages of K 512
# (I >= 4096), and runs as CTA pairs at H < 4096 or I < 2048 (two_cta_down; at H < 2048 from twice as many)
DOWN_MMA_RPE = 128
# routes per expert from which the unfused down GEMM runs as CTA pairs at H >= 4096 and I >= 2048 (two_cta_down):
# below DOWN_MMA_RPE they are faster only at the GPU's power limit
DOWN_PAIR_RPE = 80
# the gate/up CTA pairs' padding limits (two_cta_gate_up): expected rows padded to 256 over those padded to 128, from
# GU_PAIR_EXP_RPE routes per expert and below
GU_PAIR_PAD = 1.12
GU_PAIR_EXP_RPE = 192
GU_PAIR_PAD_LOW = 1.28
# the long down GEMM's token-major CTA pairs' padding limits (down_pairs): expected rows paired (each expert's 128-row
# blocks two by two) over those padded to 128; fused at I > 1024 and at 768 <= I <= 1024, unfused at 1024 < I <= 4096
# and at I > 4096
FUSED_DOWN_PAIR_PAD = 1.25
FUSED_DOWN_PAIR_PAD_SHORT = 1.10
DOWN_PAIR_PAD = 1.12
DOWN_PAIR_PAD_LONG_K = 1.05


def long_rpe(gated, k):
    """Routes per expert from which M * topk >= SORT_CHUNK takes the long-batch path (select_schedule): 56 for a gated
    activation; non-gated (ReLU2) 40 at H <= 1024 (its short-batch gate/up, two K stages of 512, is slower there), else
    48. Measured in short bursts (high clocks) and in the steady state of continuous load at the GPU's power limit:
    non-gated at H = 2048 the short path is faster in both below 48; from 48 the unfused long path is faster in the
    steady state (from 52 by 3%) and slower in bursts, and the steady state decides."""
    return 56 if gated else 40 if k <= 1024 else 48


def down_l2_tiles(m, h, i):
    """Short batches (PDL): tiles past the first whose weights each down GEMM CTA L2-prefetches before its
    griddepcontrol.wait (``GroupedGemm(l2_tiles=)``; ``h``, ``i``: the MoE's H and I): 0 tiles at M <= 2, 1 at
    M <= 8, 2 at M <= 512 with H < 4096, else 0; none where a tile's weights (128 rows x I / 2 bytes) exceed 128 KB
    (I > 2048: Nemotron 3 Super and Ultra were 0.5-1.5% faster without). The gate/up GEMM prefetches none."""
    if i > 2048:
        return 0
    if m <= 8:
        return 0 if m <= 2 else 1
    return 2 if m <= 512 and h < 4096 else 0


def weight_evict(which, m, k512=0, long=False, bm=128):
    """Whether the GEMM ``which`` ("GU" gate/up, "DN" down) loads its weights with L2 EVICT_FIRST on their
    last use (``GroupedGemm(evict_weights=)``; not the direct path): gate/up at M <= 1024 and, on the short-batch path
    (``long`` False) with a K loop of at most 8 stages of K 512, at any M; down at M <= 2048. Not a grouped gate/up at
    M >= 8 with a token tile ``bm`` > 32 whose K loop has ``k512`` >= 12 stages of K 512 (0: another K tile): there it
    is 0.5-1.6% slower, with ``bm`` <= 32 0.6-2.8% faster. The direct path does not use it (``CuteMoE``)."""
    if which == "GU" and m >= 8 and k512 >= 12 and bm > 32:
        return False
    if which == "GU" and not long and 1 <= k512 <= 8:
        return True
    return m <= (1024 if which == "GU" else 2048)


def sf_gather_mode(m, bm, k):
    """Short batches: how the gate/up GEMM (K = k, token tile bm) gets the activation block scales
    (``GroupedGemm(x_sf_gather=)``; ``Scatter(rowtok=, sf_linear=)``):

    - 0 (M <= 4): the TMA loads the scatter's tile-packed copy (one 4-byte store per 512-byte block in the scatter);
    - 3 (bm 64 and K >= 4096, i.e. at least 8 K stages of 512): the scatter writes row-major scale rows, the TMA loads
      a bm x 512 / 16 box per stage and two scale warps rearrange it in shared memory;
    - 1 (else): the scatter writes each row's token, two scale warps load the scales of each stage straight from the
      MoE input (no copy).

    Modes 1 and 3 are bit-identical with mode 0."""
    if m <= 4:
        return 0
    return 3 if bm == 64 and k >= 4096 else 1


# FP4 weight bytes per SM from which a grouped GEMM launch claims its tiles (claim_tiles), about 1.8 MB
CLAIM_BYTES = 56 * 32768


def gate_up_4th_stage(gu_claim, bm, bk, k):
    """Whether the grouped gate/up takes a 4th K stage: block_m 64, K 512, a launch that claims its tiles and a K loop
    of at least 8 stages (CuteMoE._build)."""
    return bool(gu_claim) and bm == 64 and bk == 512 and k // 512 >= 8


def claim_tiles(bn, k, sms, max_tiles):
    """Short batches (PDL): the tile count (tiles of bn weight rows, K = k) from which a weight-major grouped GEMM
    launch takes each CTA's tiles after its first two from a global counter instead of round-robin
    (``GroupedGemm(claim_tiles=)``), i.e. CLAIM_BYTES of weights per SM; 0 (round-robin only) when no launch reaches
    it (``max_tiles``)."""
    t = cdiv(CLAIM_BYTES * sms, bn * k // 2)
    return t if max_tiles >= t else 0


def cdiv(a, b):
    return (a + b - 1) // b


def two_cta_down(m, topk, h, i, experts):
    """Long batches, unfused: whether the down GEMM (N = h = H, K = i = I) runs as weight-major CTA pairs
    (``GroupedGemm(two_cta=True)``, wm2: MMAs of 256 weight rows x 128 tokens, each CTA loading half of the tokens and
    storing its 128 weight rows' outputs), with a K loop longer than one stage of K 512 (I = 512, Qwen3.6-35B: no
    gain), from these routes per expert on average: DOWN_PAIR_RPE at H >= 4096 and I >= 2048, else DOWN_MMA_RPE at
    H >= 2048 and twice DOWN_MMA_RPE at H < 2048 (Nemotron 3 Super's H = 1024: the pairs are slower below that). From
    DOWN_MMA_RPE the MMAs rather than the weights' DRAM traffic bound the down GEMM and the pairs are faster at any
    clock. From DOWN_PAIR_RPE to DOWN_MMA_RPE, at H >= 4096 and I >= 2048, they are 1.3-3% faster in the steady state
    of continuous load at the GPU's power limit (they move fewer bytes) and 1-3.5% slower in short bursts at higher
    clocks; the steady state decides. At H = 2048 (I = 5120) they gain at most 1.3% there in the steady state and are
    3-4% slower in bursts; at I < 2048 the GPU stays below its power limit and they are slower. The thresholds are
    measured on the test set's nine shapes (H = 1024 only on one)."""
    rpe = m * topk / experts
    need = (
        2 * DOWN_MMA_RPE
        if h < 2048
        else DOWN_PAIR_RPE
        if h >= 4096 and i >= 2048
        else DOWN_MMA_RPE
    )
    return h % 256 == 0 and i > 512 and rpe >= need


def padded_rows(m, topk, experts, tile):
    """Expected rows of one expert's routes padded to a multiple of ``tile``: its route count binomial (M tokens, each
    routed to it with probability topk / experts, as evenly spread routes), in the normal approximation,
    tile * sum over j >= 0 of P(routes > j * tile)."""
    p = topk / experts
    mu = m * p
    sd = math.sqrt(max(mu * (1 - p), 1e-9))
    return tile * sum(
        0.5 * math.erfc((j * tile + 0.5 - mu) / (sd * math.sqrt(2)))
        for j in range(int((mu + 8 * sd) // tile) + 1)
    )


def two_cta_gate_up(m, topk, k, experts):
    """Long batches: whether the token-major gate/up runs as CTA pairs (``GroupedGemm(two_cta=)``, 5 stages; experts
    padded to 256 rows, the down GEMM skipping the empty 128-row halves): K = H >= 4096 and padding to 256 rows adds
    at most 15% to padding to 128 for the average routes per expert rpe = M * topk / E (ceil(rpe / 256) * 256 <=
    1.15 * ceil(rpe / 128) * 128), and the expected rows padded to 256 at most GU_PAIR_PAD (from GU_PAIR_EXP_RPE routes
    per expert) or GU_PAIR_PAD_LOW (below) times those padded to 128 (``padded_rows``, evenly spread routes). The
    average misjudges an average just above or below a multiple of 256 or 128, where about half of the experts pad to
    the next 256: at 256 routes per expert 20% more rows (the pairs 2-9% slower), at 384-390 11-13% (as fast or
    slower), at 128-130 28-35% (1-7% slower). Below GU_PAIR_EXP_RPE the pairs gain more and stay faster to an expected
    ratio of about 1.15-1.27 (130-138 routes per expert, the larger H the higher); at 512 (1.11) they are faster in
    some modes and shapes, slower in others. Measured at 100-512 routes per expert on five shapes; skewed routing pads
    more."""
    rpe = m * topk / experts
    return (
        k >= 4096
        and -(-rpe // 256) * 256 <= 1.15 * (-(-rpe // 128) * 128)
        and padded_rows(m, topk, experts, 256)
        <= (GU_PAIR_PAD if rpe >= GU_PAIR_EXP_RPE else GU_PAIR_PAD_LOW)
        * padded_rows(m, topk, experts, 128)
    )


def down_pairs(m, topk, i, experts, fused):
    """Long batches: whether the down GEMM (K = i = I) runs token-major as CTA pairs (``GroupedGemm(two_cta,
    pair_table)``: MMAs of 256 tokens x 256 weight rows over each expert's 128-row blocks two by two,
    ``ScatterChunks(pairs=True)``; ``fused``: each row added into its token's output, else stored into its routed
    row): where the expected rows paired (``padded_rows`` at 256) are at most FUSED_DOWN_PAIR_PAD (fused, I > 1024),
    FUSED_DOWN_PAIR_PAD_SHORT (fused, 768 <= I <= 1024), DOWN_PAIR_PAD (unfused, 1024 < I <= 4096) or
    DOWN_PAIR_PAD_LONG_K (unfused, I > 4096) times those padded to 128.
    The pairs load each weight row once per 256 tokens (and, against the tiles of 128 weight rows, each token row once
    per 256 weight rows): about half the bytes into the SMs of the fused 1-CTA token-major GEMM. They compute the
    second block of an expert's odd last pair (no output): one block per expert (ratio 2, below 128 routes per expert)
    is 4-20% slower.
    Fused (against the 1-CTA token-major GEMM): 4-12% faster end to end at I >= 2048 and ratios up to 1.25; at
    1.29-1.35 even to 4% faster on the gated shapes with I >= 2048 and up to 2% slower on Nemotron 3 Super. At
    I <= 1024 (a short K loop, the 1-CTA GEMM already at 256 weight rows) they gain less: at I = 768 2-4% to a ratio of
    1.10 and up to 3% slower at 1.15; at I = 512 1-8% slower at most ratios (I = 768 and 512 each measured on one
    shape).
    Unfused (against the weight-major GEMM, CTA pairs from two_cta_down): 1-9% faster at ratios up to 1.12, even at
    1.15-1.20, 1-5% slower from 1.22; at I <= 1024 3-13% slower. At I = 5120 (Nemotron 3 Ultra, its weight-major CTA
    pairs with K 256; measured on that shape only) 2-4% faster to a ratio of 1.02, even to 3% faster at 1.05, up to 1%
    slower in short bursts at 1.08 and 0.6-2% at 1.12."""
    if fused:
        limit = (
            FUSED_DOWN_PAIR_PAD
            if i > 1024
            else FUSED_DOWN_PAIR_PAD_SHORT
            if i >= 768
            else 0
        )
    else:
        limit = (
            DOWN_PAIR_PAD
            if 1024 < i <= 4096
            else DOWN_PAIR_PAD_LONG_K
            if i > 4096
            else 0
        )
    return limit > 0 and padded_rows(m, topk, experts, 256) <= limit * padded_rows(
        m, topk, experts, 128
    )


def atomic_offsets(m, long):
    """Long batches: whether SelectExperts places the chunks itself (``SelectExperts(atomic_offsets)``: one gpu atomic
    per chunk and expert with routes on the expert's total) instead of ``ScanCounts`` scanning the per-chunk counts:
    up to M = ATOMIC_OFFSETS_M (256 chunks). One kernel fewer: 1.4-3.3% faster on Cohere North-Mini-Code 1.0 at
    M = 1024-4096, 0.6-1.4% on Qwen3.6-35B-A3B, 0.3-0.7% on Nemotron 3 Super, level on the larger shapes. At
    M = 16384 the atomics on each expert's total are slower than the scan (Qwen3.6-35B-A3B 1.3%); up to M = 6144
    within 0.4%. Measured on sm_107a; the same output bits unfused."""
    return long and m <= ATOMIC_OFFSETS_M


class Tiles(NamedTuple):
    block_n: int
    block_k: int
    stages: int


class Schedule(NamedTuple):
    direct: bool
    block_m: int
    gate_up: Tiles
    down: Tiles
    fuse_quantization: bool  # direct: the down GEMM quantizes the intermediate per token (else the gate/up, unit)
    launch_pdl: bool


def direct_unit_stages(m, n, topk, k, sms, sm_smem):
    """Gate/up stages of the unit direct GEMMs at M <= 4 (shapes outside 512 <= I <= 768; n = 2 I, k = H), else 0
    (the grouped path).

    The most stages (5, 4, 3; 22.5 KB each at BK 256, about 2 KB per CTA beyond them) at which the gate/up's
    m x topk x n / 128 CTAs (one per (route, 128 rows), not persistent) are all resident at once: every CTA then issues
    its weight loads before its PDL wait. The exception, M = 1 beyond one wave: 5 stages where the gate/up's CTAs fit
    two waves and the down GEMM's (topk x H / 128 at 4 stages) one."""
    slots = lambda st: sms * (sm_smem // (st * 22528 + 2048))  # noqa: E731
    gu, dn = m * topk * (n // 128), m * topk * (k // 128)
    for st in (5, 4, 3):
        if gu <= slots(st):
            return st
    return 5 if m == 1 and gu <= 2 * slots(5) and dn <= slots(4) else 0


def direct_down_stages(m, n, topk, k, sms, sm_smem):
    """Stages of the unit direct down GEMM (n = 2 I, k = H): of 4, 3, 2 (at most I / 256), the fewest waves of its
    m x topk x k / 128 CTAs (not persistent; at most one per (route, 128 rows)), then the most stages. CTAs past the
    first wave issue their weight loads only when an earlier CTA ends; one wave of 2-stage CTAs streams the weights
    better than more waves of 4-stage ones (448-480 CTAs at 2 stages: 1.3-1.8% faster), as do two waves of 3 stages
    against three of 4 (640 CTAs: 3.7% faster). One wave at 4 stages stays (fewer stages there are 2.5-17% slower)."""
    slots = lambda st: sms * (sm_smem // (st * 22528 + 2048))  # noqa: E731
    dn = m * topk * (k // 128)
    _waves, neg_st = min(
        (-(-dn // slots(st)), -st) for st in (4, 3, 2) if st <= n // 2 // 256
    )
    return -neg_st


def select_schedule(
    m,
    n,
    topk,
    k=2048,
    experts=None,
    direct=True,
    gated=True,
    *,
    sms,
    sm_smem,
    direct_ok=None,
):
    """The schedule of a batch of ``m`` tokens (n = 2 I, k = H): the direct or grouped path, block_m and the gate/up's
    tiles. The grouped gate/up takes 4 stages at block_m <= 32 (M <= 256 at E <= 16 topk; one CTA per SM, 189-206 KB
    of shared memory), 3 at block_m 64; ``CuteMoE`` gives it 4 stages at block_m 64 too where its launch claims its
    tiles and its K loop has at least 8 stages of K 512. The down GEMM's K tile and stages are chosen in ``CuteMoE``
    (``GroupedGemm.pick_tiles``).

    M <= 4 takes the per-token direct GEMMs if 512 <= I <= 768 (the direct down GEMM needs >= 2 K stages and stages
    the quantized row in 512 bytes; their stage counts capped at K / 256), else the unit direct GEMMs where
    ``direct_unit_stages`` finds room (the gate/up in one wave, or M = 1 with the gate/up in two and the down in one;
    the down GEMM's stages from ``direct_down_stages``);
    the gate/up K tile is 256 when 512 does not divide H.

    block_m is the smaller of M's step and, given ``experts``, the same step for the routes per expert
    (M * topk / experts).

    Long batches (M * topk >= SORT_CHUNK, no PDL) take block_m 128 and the token-major gate/up (bn 256) unless the
    experts average fewer than ``long_rpe`` routes: then the short-batch path (PDL, weight-major, block_m <= 64; a
    128-token tile would be mostly padding).

    ``direct=False``: never the direct GEMMs.

    ``gated=False`` (a non-gated activation, ReLU2): n = I weight rows (no gate rows); never the direct GEMMs; the
    long batches' token-major gate/up takes bn 256 (256 outputs per tile; where 256 does not divide I, the last N
    tile's rows past I are the TMA's zeros: ``GroupedGemm`` n_tail); token tile 32 up to 24 routes per expert.

    ``sms``, ``sm_smem``: the GPU's SM count and shared memory per SM (the direct path's one-wave rule,
    ``direct_unit_stages``; B200: 148 SMs, 228 KB). ``direct_ok``: the architecture's own limit on the unit
    direct GEMMs, a function of (m, n, topk, k, sms, sm_smem) (sm_107a: ``schedule_sm107.direct_unit``)."""
    if direct and m <= 4 and 512 <= n // 2 <= 768 and (n // 2) % 256 == 0 and k >= 512:
        stages = 4 if m <= 2 else 3
        # gate/up: the most stages (5 / 4 / 3) at which its CTAs are resident in one wave (direct_unit_stages, as the
        # unit direct path), else 5 at M=1 and the down GEMM's count
        gst = direct_unit_stages(m, n, topk, k, sms, sm_smem) or (
            5 if m == 1 else stages
        )
        return Schedule(
            True,
            1,
            Tiles(128, 256, min(gst, k // 256)),
            Tiles(128, 256, stages),
            m <= 8 and n // 2 <= 1024,
            True,
        )
    # M <= 4, other shapes: the direct GEMMs with the intermediate quantized by the gate/up (block scales only, as the
    # grouped paths: fuse_quantization False; bit-identical to them) where direct_unit_stages finds room (the gate/up's
    # CTAs resident in one wave, or M = 1 with the gate/up in two waves and the down GEMM in one); else the grouped path
    if (
        direct
        and m <= 4
        and k >= 512
        and k % 256 == 0
        and (n // 2) % 256 == 0
        and n // 2 >= 512
    ):  # down: >= 2 K stages
        gst = direct_unit_stages(m, n, topk, k, sms, sm_smem)
        if gst and (direct_ok is None or direct_ok(m, n, topk, k, sms, sm_smem)):
            return Schedule(
                True,
                1,
                Tiles(128, 256, min(gst, k // 256)),
                Tiles(128, 256, direct_down_stages(m, n, topk, k, sms, sm_smem)),
                False,
                True,
            )
    long = m * topk >= SORT_CHUNK and not (
        experts and m * topk < long_rpe(gated, k) * experts
    )
    bm = 16 if m <= 128 else 32 if m <= 256 else 64 if m <= 1024 else 128
    if long:
        bm = 128  # the token-major gate/up
    else:
        if experts:
            rpe = m * topk / experts  # routes per expert
            # token tile 16 up to 10 routes per expert, 32 up to 22 at M <= 1024 and 16 beyond (non-gated, ReLU2: 24):
            # at 16-22 routes per expert block_m 32 is 2-6% faster than 64 where M <= 1024 (at 22 1-5%); at 24 still on
            # four of the five gated shapes with M <= 1024 there but up to 2% slower on one (I = 4096), and from 26 64
            # is faster at the power limit; beyond M = 1024 (topk 6, E = 384) the gate/up has no evict_first there and
            # 32 is 1% slower
            r32 = (22 if m <= 1024 else 16) if gated else 24
            bm = min(
                bm, 16 if rpe <= 10 else 32 if rpe <= r32 else 64 if rpe <= 64 else 128
            )
        # the weight-major (short-batch) GEMMs take block_m <= 64 (128 is the token-major gate/up's): short batches
        # with more than 64 routes per expert (few experts, M * topk < SORT_CHUNK, e.g. Mixtral's E = 8 at M=1024)
        bm = min(bm, 64)
    gk = 512 if k % 512 == 0 else 256  # gate/up K tile
    if bm <= 32:
        gate_up = Tiles(128, gk, 4)
    elif bm <= 64:
        gate_up = Tiles(128, gk, 3)
    else:
        # the long batches' token-major gate/up: bn 256, 4 stages of K 256 (the epilogue's scratch at 9 KB makes room
        # for the 4th; CTA pairs take 5 in CuteMoE). Non-gated: 256 outputs per tile, the epilogue in two passes of 128
        # through the gated path's 9 KB scratch (the same shared memory); where 256 does not divide I the weights are
        # addressed per expert and the last N tile's rows past I are zeros (GroupedGemm n_tail)
        gate_up = Tiles(256, 256, 4)
    # the down GEMM's K tile and stages follow from its shared memory (GroupedGemm.pick_tiles, in CuteMoE, which knows
    # the exact configuration): here 128 weight rows only
    down = Tiles(128, 0, 0)
    assert not long or gate_up.block_n == 256 or not gated, (
        "long batches: the token-major gate/up needs 2 I % 256 == 0"
    )
    return Schedule(False, bm, gate_up, down, False, not long)


class Rules:
    """The schedule rules by decision, as ``CuteMoE`` takes them (``CuteMoE.rules``): those of SM100 / SM103 here, and
    ``schedule_sm107.Rules`` overrides them on sm_107a. The decisions sm_107a alone makes (weight pairs, K-128 MMAs,
    by die, ...) are off here; their parameters only exist on sm_107a's side."""

    @staticmethod
    def claim_words(sms):
        """The grouped GEMMs' tile counters (Int32): the gate/up's and the down's."""
        return 2

    def direct_ok(self, split):
        """``select_schedule(direct_ok=)``: no limit beyond ``direct_unit_stages``."""
        return None

    def two_cta_gate_up(self, m, topk, h, n1, total_experts, die):
        """Long batches: the token-major gate/up as CTA pairs (``two_cta_gate_up``)."""
        return two_cta_gate_up(m, topk, h, total_experts)

    def down_pairs(self, m, topk, h, i, total_experts, fused):
        """Long batches: the down GEMM as token-major CTA pairs (``down_pairs``)."""
        return down_pairs(m, topk, i, total_experts, fused)

    def by_die(self, m, topk, experts, total_experts, n1, h, i, long, bm, fused, split):
        """Whether a GEMM over weights split on their dies' memory runs by die: no locality domains here."""
        return False

    def k128(self, long):
        """MMAs of K 128 (``GroupedGemm(k128)``): none."""
        return False

    def gate_up_w_l2_256(self, h, long, two):
        """The gate/up's weights with the 256 B L2 promotion (``GroupedGemm(w_l2_256)``): always."""
        return True

    def gate_up_claim(self, m, h):
        """Short batches: the gate/up claims its tiles where ``claim_tiles`` does not: never."""
        return False

    def weight_pair_gate_up(
        self, m, n1, sf_gather, experts, total_experts, topk, sms, die
    ):
        """Short batches: the gate/up as weight pairs (``GroupedGemm(wpair)``): never."""
        return False

    def gate_up_k256(self, bm, die=False, gated=True):
        """Short batches: the gate/up without weight pairs at K 256 x 8 stages: never."""
        return False

    def gate_up_worker_regs(self, long, gated):
        """The gate/up's worker-warp registers (``GroupedGemm(worker_regs)``): 32."""
        return 32

    def weight_pair_down(self, m, i, die):
        """Short batches: the down GEMM as weight pairs: never."""
        return False

    def short_down_smem(self, m, h, i, bm, wpair, cta_smem):
        """Short batches over the ordinary weights: the shared memory the down GEMM's stages fill: the device's."""
        return cta_smem

    def wide_down_pairs(self, h, i, bn, k_tail, split, fused):
        """Long batches: the token-major down pairs over two N tiles (``GroupedGemm(wide)``): never."""
        return False
