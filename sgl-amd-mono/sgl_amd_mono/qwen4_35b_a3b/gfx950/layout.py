# SPDX-License-Identifier: Apache-2.0
"""Compile-time geometry and scratch (mailbox) layout of the Qwen4-35B-A3B launch,
kept free of FlyDSL so it is testable without a GPU. Forked from Qwen3.8-Flash-Next's
(``qwen38_flash_next/gfx950/layout.py``): every split below is re-derived for this
model's shapes on the same 256-CTA grid.

A launch serves R requests x L verify tokens = S rows (S <= 32). Every activation
mailbox is row-major [S][n], row t = request t // L, draft step t % L."""

from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, padded

from .config import (
    GDN_CONV_DIM,
    GDN_DK,
    GDN_DV,
    GDN_HV,
    GDN_QKVZ,
    GDN_VAL_DIM,
    HC_DIM,
    HC_LOWRANK,
    HEAD_DIM,
    HIDDEN,
    KV_HEADS,
    MOE_INTER,
    N_EXPERTS,
    N_HEADS,
    TOPK,
)

assert (BLOCKS, THREADS, WAVES) == (256, 512, 8)  # one CTA per MI355X CU, co-resident
# out_proj (GDN) and o_proj (QSA) share one K and the og mailbox [S][4096]
assert N_HEADS * HEAD_DIM == GDN_VAL_DIM
# routing: one thread per expert flag of the top-k union, and a row's top-k ids /
# weights in a [S][16] route table
assert N_EXPERTS <= THREADS and TOPK <= 16
MOE_PAIR = TOPK + 1  # (row, expert) pairs per row: top-8 routed + the shared expert

# hyper-connection mix
MIX_KSPLIT = HC_DIM // 1024  # 8: down GEMV split-K across CTAs (1024-wide K slices)
MIX_DOWN_RG = HC_LOWRANK // 16 + 1  # 16 row tiles + the combine-gate tile
MIX_DOWN_TASKS = MIX_DOWN_RG * MIX_KSPLIT  # 136
MIX_UP_TASKS = HIDDEN // 16  # 128 (each covers 16 outputs x 4 branches)
# sum-of-squares partials per (token, branch) published with a residual stream (one
# per 16-row group)
NPART = HIDDEN // 16

# GDN
IP_ROWS = GDN_QKVZ + 2 * GDN_HV  # 12352: [q k v | z | b | a]
IP_RG_MAIN = GDN_QKVZ // 16  # 768 = 3 per CTA; the core tasks compute the b/a rows
MAX_CORE_SPLIT = 8  # the scratch's bound on core_split


def core_split(T):
    """V-row splits per value head of the GDN core: 4 for every T (128 tasks; 8 would
    fill the 256 CTAs and is the first thing to try once the port runs)."""
    return 4


def core_geom(split):
    """(V rows per task, tasks, threads per V row, K elements per thread, xor offsets
    of a row reduce) of the GDN core at ``split``."""
    rows = GDN_DV // split
    rpt = THREADS // rows
    kpt = GDN_DK // rpt  # state words per thread
    red_offs = tuple(rpt >> k for k in range(1, rpt.bit_length()))
    return rows, GDN_HV * split, rpt, kpt, red_offs


OUT_RG = HIDDEN // 16  # 128

# MoE
SHARED_EXPERT = N_EXPERTS  # index of the shared expert in the stacked arrays
ROUTER_ROWS = N_EXPERTS + 16  # 256 routed logits + shared gate + 15 zero rows
ROUTER_RG = ROUTER_ROWS // 16  # 17
# BF16 experts in SGLang's AITER layout: FusedMoE w13 [257, 2 * 512, 2048] (gate rows
# 0..511, up rows 512..1023), w2 [257, 2048, 512], each shuffle_weight(w, (16, 16))'d
# by UnquantizedFusedMoEMethod.process_weights_after_loading; no scales, no padding.
# gate/up tasks per expert (32): gate tile n + up tile n + UP_TILE0
GU_PAIRS = MOE_INTER // 16
UP_TILE0 = MOE_INTER // 16  # 32: first up row tile of w13
DN_RG = HIDDEN // 16  # 128
GU_BYTES = 2 * MOE_INTER * HIDDEN * 2  # bf16 bytes per expert (w13)
DN_BYTES = HIDDEN * MOE_INTER * 2  # w2: bf16 [2048, 512]


def max_slots(T):
    """Union of routed experts of T tokens + the shared expert."""
    return min(TOPK * T, N_EXPERTS) + 1


def max_groups(T, sg):
    """MoE down K-groups of ``sg`` expert slots (partials summed by the combine)."""
    return (max_slots(T) + sg - 1) // sg


def kphases(T):
    """K phases of the K=2048 activation GEMMs: the [T][2048] bf16 rows (32,896 LDS
    words at T = 32) fit next to the accumulator slots for every T <= 32, so the
    CTA stages the whole activation once (2: two K halves, accumulators of all its
    row tiles kept across them)."""
    return 1


def gu_kphases(T):
    """K halves of the MoE gate/up: the staged [T][2048] bf16 rows + the route tables
    fit the LDS for every T <= 32 (2: a CTA stages one K half and publishes f32
    gate/up partials, summed by the down staging)."""
    return 1


def dn_sg(T):
    """Expert slots per MoE down K-group: the staged [T][SG * 512] bf16 mid of a
    group must fit the LDS next to the route tables ([32][2048] at SG = 4)."""
    return 4


# QSA (full attention) layer
# [q | gate per head | k | v | index q (4 x 128) + index k (128)]
QH_ROWS = 2 * HEAD_DIM  # per query head: q (256) + its output gate (256)
KV_ROWS = KV_HEADS * HEAD_DIM  # 512
IDX_ROWS = 4 * 128 + 128  # index q (4 heads x 128) + index k (128)
QP_ROWS = N_HEADS * QH_ROWS + 2 * KV_ROWS + IDX_ROWS  # 9856
QP_RG = QP_ROWS // 16  # 616
QP_K_OFF = N_HEADS * QH_ROWS  # 8192
QP_V_OFF = QP_K_OFF + KV_ROWS
QP_IDX_OFF = QP_V_OFF + KV_ROWS
# top-512 selection: an exact top-512 per segment (16 blocks a thread), then a merge
SEG_BLOCKS = 8192
NSEG_MAX = 9
MAX_BLOCKS = SEG_BLOCKS * NSEG_MAX  # 73728 compressed blocks
MAX_CTX = MAX_BLOCKS * 4  # 294912 contexts (verify tokens included)
ATT_CHUNK = 64  # tokens per attention split
ATT_CHUNKS = 2048 // ATT_CHUNK + 1  # 32 block chunks + 1 tail chunk
ATT_TASKS = ATT_CHUNKS  # per token; one task covers both kv heads
PART_STRIDE = N_HEADS * HEAD_DIM + 2 * N_HEADS  # per task: o[16][256], m[16], l[16]
MERGE_TASKS = N_HEADS  # one per (token, head)
PREP_Q_TASKS = N_HEADS  # CTAs [0, 16): one attention q head each (all tokens)
PREP_K_CTA = N_HEADS  # CTAs 16, 17: k head (norm+rope) + v -> KV cache
# CTAs [18, 18 + R): index q + index k ring / compress of request r (its tokens, in
# order)
PREP_IDX_CTA0 = N_HEADS + KV_HEADS


def sel2_cta0(T):
    """CTAs [256 - T, 256): merge of the segment top-512s of row t (long contexts)."""
    return 256 - T


SEL_STRIDE = 1026  # pairs per token: (block, loc) as 2 pairs each, count at pair 1024


def cnew_slots(L):
    """Compressed blocks completed inside one request's L verify tokens."""
    return L // 4 + 2


# per-layer pointer table slots
P_HCA_NORM, P_HCA_DOWN, P_HCA_UP, P_HCA_INJ = 0, 1, 2, 3
P_IP, P_CONV_W, P_NEG_A, P_DT_BIAS, P_NORM_W, P_OUT = 4, 5, 6, 7, 8, 9
P_CONV_STATE, P_SSM_STATE = 10, 11
P_HCM_NORM, P_HCM_DOWN, P_HCM_UP, P_HCM_INJ = 12, 13, 14, 15
P_ROUTER, P_GU, P_DN = 16, 17, 19
# QSA reuses P_IP (packed [qkv_proj; indexer.index_qk_proj]) and P_OUT (o_proj)
P_QNORM, P_KNORM, P_IQNORM, P_IKNORM = 5, 6, 7, 8
P_KBUF, P_VBUF, P_RING, P_COMP = 10, 11, 21, 22
P_BA = 23  # GDN: SGLang's row-major in_proj_ba [b (32) ; a (32)] x HIDDEN bf16
# PLE (layer 1 only): fused into the start of the launch whose first layer carries it
P_PLE_W, P_PLE_NK, P_PLE_NQ, P_PLE_NC, P_PLE_CW, P_PLE_STATE = 24, 25, 26, 27, 28, 29
# GDN verify scratch: per-draft-step SSM states / conv windows (batch row 0)
P_ISSM, P_ICONV = 30, 31
# PLE verify scratch: per-draft-step short-conv windows (GDN rows leave P_RING free)
P_PLE_ISTATE = 21
PLE_ROWS = HC_DIM + HIDDEN  # [key_proj (8192) ; value_proj (2048)]
PLE_RG = PLE_ROWS // 16  # 640
PLE_STATE_LEN = 9
PLE_STATE_SLOT_BYTES = HC_DIM * PLE_STATE_LEN * 2
PLE_CH_PER_CTA = HC_DIM // 256  # 32
PLE_PARTS = HIDDEN // PLE_CH_PER_CTA  # 64 ple_h producers per branch
N_PTR = 40
# QSA: rows [0, 576 * 16) of the packed projection are SGLang's qkv_proj, the rest
# its indexer.index_qk_proj
QP_RG_QKV = (N_HEADS * QH_ROWS + 2 * KV_ROWS) // 16  # 576
BA_ROWS = 2 * GDN_HV  # in_proj_ba: [b (32) ; a (32)], bf16 row-major, unpadded
# global row (index n_layers of the table)
G_POS, G_LOC, G_REQ, G_SEQ = 0, 1, 2, 3
G_RTT, G_COS, G_ROPEPOS, G_MAMBA_MAP = 4, 5, 6, 7
G_PLE_EMB = 9  # (slot 8 is unused)
G_FIN_OUT = 10  # final mixer output x [T, HIDDEN] bf16 (final_mix launches)
G_HIN_SSQ, G_HOUT_SSQ = 11, 12  # f32 [T, 4, NPART] sum-of-squares of h_in / h_out
G_INPUT_IDS, G_EMBED_W = 13, 14
# the BF16 PLE n-gram table [rows, NGRAM_DIM] (SGLang's, in place), the context pool,
# the n-gram metadata (slot 16 is unused)
G_NGRAM_W, G_NGRAM_CTX, G_NGRAM_META = 15, 17, 18
# int64 [T, 2] per-draft-step n-gram history (batch row 0 of intermediate_context)
G_NGRAM_ICTX = 19
# MTP draft launches (first_src "mtp"): input fusion of the draft model
# bf16 [T, HC_DIM] target (or previous draft step) hyper-connection hidden states
G_MTP_HIN = 20
# pre_fc_norm_embedding [HIDDEN], pre_fc_norm_hidden [HC_DIM] (bf16)
G_MTP_PE, G_MTP_PH = 21, 22
G_MTP_FCE, G_MTP_FCH = 23, 24  # packed bf16 fc_embedding / fc_hidden [HIDDEN, HIDDEN]
# the PLE n-gram embedding: heads_per_ngram x (ngram_size - 1) heads of
# ple_embed_dim / 16 each (ple_embed_dim = HIDDEN: the PLE projections' K)
NGRAM_HEADS, NGRAM_DIM, HEADS_PER_NGRAM = 16, HIDDEN // 16, 8
PRELUDE_CTA0 = 224  # CTAs [224, 224 + T): PLE n-gram rows of verify row t
CONV_SLOT_BYTES = GDN_CONV_DIM * 3 * 2  # bf16 [8192, 3] per mamba slot
SSM_SLOT_BYTES = GDN_HV * GDN_DK * GDN_DV * 4  # f32 [32, 128, 128] per mamba slot
SSM_STEP_WORDS = GDN_HV * GDN_DK * GDN_DV
LAUNCH_SLOTS = 64  # tag = step * LAUNCH_SLOTS + launch_id + 1


def scratch_layout(n_layers: int, T: int, R: int = 1):
    """Byte offsets of every tagged-pair mailbox, one region per (layer, stage), and
    the total size. T = rows, R = requests."""
    regions = {}
    off = 0

    def add(name, pairs):
        nonlocal off
        regions[name] = off
        off += padded(pairs * 8, 256)

    for layer in range(n_layers):
        p = f"L{layer}."
        add(p + "qp", T * QP_ROWS // 2)
        add(p + "q", T * N_HEADS * HEAD_DIM // 2)
        add(p + "kvnew", T * 2 * KV_ROWS // 2)
        add(p + "qi", T * 512 // 2)
        add(p + "cnew", R * cnew_slots(T // R) * 64)  # [R][CN][64]
        add(p + "ilog", T * MAX_BLOCKS)
        add(p + "sel", T * SEL_STRIDE)
        # per (token, segment): key bits of the segment's top-512
        add(p + "cand_k", T * NSEG_MAX * 512)
        add(p + "cand_bl", T * NSEG_MAX * 512 * 2)  # (block, KV loc)
        add(p + "part", T * ATT_TASKS * PART_STRIDE)
        add(p + "og", T * N_HEADS * HEAD_DIM // 2)
        add(p + "ple_kv", T * PLE_ROWS // 2)
        add(p + "ple_h", T * HC_DIM // 2)
        add(p + "ple_ssq", T * 4 * PLE_PARTS)
        for hc in ("a", "m"):
            add(p + hc + ".mixd", MIX_KSPLIT * T * HC_LOWRANK)
            add(p + hc + ".mixx", T * HIDDEN // 2)  # bf16 pairs
            add(p + hc + ".injp", MIX_KSPLIT * T * 4)
        add(p + "ip", T * IP_ROWS // 2)  # bf16 pairs
        # per (token, head, split) sum of squares of the GDN output
        add(p + "ssq", T * GDN_HV * MAX_CORE_SPLIT)
        add(p + "h1", T * HC_DIM // 2)  # bf16 pairs
        add(p + "h1ssq", T * 4 * NPART)
        add(p + "logit", T * ROUTER_ROWS)  # f32
        # (row, expert) pairs p = t * 9 + rank: bf16 h = silu(g) * u [p][512], and
        # under gu_kphases 2 the f32 K-half-0 gate/up partials [p][1024]
        add(p + "mid", MOE_PAIR * T * MOE_INTER // 2)
        if gu_kphases(T) == 2:
            add(p + "gupart", MOE_PAIR * T * 2 * MOE_INTER)
        add(p + "dpart", max_groups(T, dn_sg(T)) * T * HIDDEN)  # f32 [group][T][2048]
        add(p + "h2", T * HC_DIM // 2)  # bf16 pairs
        add(p + "h2ssq", T * 4 * NPART)
        # MTP input fusion output (layer-0 input of a draft launch)
        add(p + "mtp_h", T * HC_DIM // 2)
        add(p + "mtp_ssq", T * 4 * NPART)
    return regions, off
