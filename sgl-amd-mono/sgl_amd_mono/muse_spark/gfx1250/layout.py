# SPDX-License-Identifier: Apache-2.0
"""Where the Muse Spark launches put their tasks and data, per step width.

Plain Python, evaluated at build time: which CTA runs each stage's tasks, the
scratch regions and the LDS sizes. Kept free of FlyDSL.
"""

from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, pair_layout

TRACE_SLOTS = 96  # stage stamps a CTA (``device.stamp``, 32) and its waves' (``device.wstamp``), an int64 pair each
TRACE_LAYERS = 64  # stamp slots a layer: a trace region holds every layer's last launch
from sgl_amd_mono.muse_spark.gfx1250.config import (
    HEAD_DIM,
    HIDDEN,
    LOCAL_KV_HEADS,
    LOCAL_Q_HEADS,
    MAX_TOKENS,
    Q_K,
    QKVG_ROWS,
)

# ---------------------------------------------------------------- K1 (pre_attn)
ROWS = 16  # projection rows a WMMA tile: the WMMA's M
TILE = 16  # tokens a WMMA B operand holds: a token tile
K_STEP = 32  # the bf16 WMMA's K
ROW_TILES = QKVG_ROWS // ROWS  # 144


def _k1_split():
    """(K parts, row tiles a task): the fewest K parts whose (part, row tile) units
    split evenly over the resident CTAs, a task's tiles within one row group, and each
    wave's K range a whole number of WMMA steps."""
    for kp in (1, 2, 4, 8, 16):
        units = ROW_TILES * kp
        if units % BLOCKS or ROW_TILES % (units // BLOCKS):
            continue
        if (HIDDEN // kp) % (WAVES * K_STEP):
            continue
        return kp, units // BLOCKS
    raise ValueError(f"no K1 split of {ROW_TILES} row tiles over {BLOCKS} CTAs")


K_PARTS, G_TILES = _k1_split()  # a task: G_TILES row tiles x one K part, one a CTA
G_ROWS = G_TILES * ROWS
PARTS = K_PARTS  # partial slots a (token, row)
K_PART = HIDDEN // K_PARTS
K_PER_WAVE = K_PART // WAVES  # each wave's contiguous K range of a part
K_STEPS = K_PER_WAVE // K_STEP  # WMMAs a wave a (row tile, token tile)
STEP_BATCH = K_STEPS  # one batch: a task's weights all in flight
GEMV_GROUPS = ROW_TILES // G_TILES
GEMV_TASKS = GEMV_GROUPS * K_PARTS  # exactly one a CTA
SECOND_TASKS = GEMV_TASKS - BLOCKS  # 0
HEAD_TASKS = LOCAL_Q_HEADS + 2 * LOCAL_KV_HEADS  # 20: a CTA a q, k or v head
GATE_TASKS = Q_K // HEAD_DIM  # 16: the gate rows' part sums, 64 rows a task
HT0 = 0  # the first head task's CTA (0..S-1 have 0 GEMV tiles, S..35 have 3 GEMV tiles)
GT0 = HT0 + HEAD_TASKS  # the first gate task's CTA
QT0 = GT0 + GATE_TASKS  # the first CTA with a second GEMV task (none: SECOND_TASKS 0)
ELEMS = 4  # a head task lane's dims: 16 lanes x 4 = HEAD_DIM, two RoPE pairs
TOKEN_LANES = 16
TOKENS_PER_PASS = THREADS // TOKEN_LANES  # 32 tokens a head / gate pass
ACC = 8  # fp32 accumulator elements a lane of a WMMA tile
RED_FLOATS = WAVES * WAVE * ACC  # one (row tile, token tile)'s accumulators in LDS
assert GEMV_GROUPS * G_ROWS == QKVG_ROWS and GEMV_TASKS == BLOCKS
assert HT0 >= 0 and QT0 <= BLOCKS
assert MAX_TOKENS % TILE == 0


def token_tiles(s: int) -> int:
    """The token tiles of a step of ``s`` rows (a GEMV accumulator each)."""
    return -(-s // TILE)


def token_passes(s: int) -> int:
    """The head / gate task passes of a step: TOKENS_PER_PASS tokens a pass."""
    return -(-s // TOKENS_PER_PASS)


def k1_scratch_layout() -> dict:
    """K1's scratch regions, name -> (byte offset, bytes), sized for MAX_TOKENS:
    the K parts' fp32 partials (a pair a (part, token, row)), in a merged
    launch a flag a token for its x, and in a persistent multi-layer loop a flag
    per head / gate CTA for K1 -> Attention hand-off."""
    return pair_layout(
        [
            ("k1_part", PARTS * MAX_TOKENS * QKVG_ROWS),
            ("k1_xflag", MAX_TOKENS * 8),
            ("k1_trace", TRACE_LAYERS * BLOCKS * TRACE_SLOTS),
            ("k1_done", (HEAD_TASKS + GATE_TASKS) * 8),
        ],
        align=256,
    )


def scratch_bytes(layout: dict) -> int:
    return max(off + nbytes for off, nbytes in layout.values())


def k1_lds_floats(s: int) -> int:
    """K1's LDS floats at width ``s``: a reduction set a (row tile, token tile)."""
    return G_TILES * token_tiles(s) * RED_FLOATS


def k1_lds_bytes(s: int) -> int:
    return 4 * k1_lds_floats(s)


# ---------------------------------------------------------------- K-attn (attention)
GQA = 8  # query heads a KV head on a rank
ATTN_KEYS_PER_WAVE = (
    32  # keys a wave a chunk: two 16-key tiles, one 32-key PV WMMA step
)
ATTN_KEY_SPLITS = WAVES  # the waves share a task's keys
ATTN_CHUNK = ATTN_KEY_SPLITS * ATTN_KEYS_PER_WAVE  # keys a chunk of the task loop
ATTN_CHUNK_PAGES = ATTN_CHUNK // 16  # page ids a chunk
ATTN_KEY_TILES = ATTN_KEYS_PER_WAVE // 16  # 2
ATTN_V_STEPS = ATTN_KEYS_PER_WAVE // 32  # 32-key PV steps a wave: 1
ATTN_MAX_PARTS = 128  # partitions a request at most (the kernel sizes ``part`` to fit)
ATTN_RING_DEPTH = (
    2  # chunks of K / V a wave keeps in flight (async LDS copies, 4 KB a chunk)
)
ATTN_IDS = 2048  # page ids a task stages in LDS at once
ATTN_IDS_CHUNKS = (
    ATTN_IDS // ATTN_CHUNK_PAGES
)  # chunks whose page ids a task stages at once
ATTN_MERGE_GROUPS = (
    8  # level-1 merge jobs a (request, KV head, row tile) when it has more partitions
)
ATTN_Q_PITCH = HEAD_DIM + 8  # LDS pitch (bf16 elements): 16 B aligned rows
ATTN_V_PITCH = 40  # keys: a 32-key V^T sub-block's row
ATTN_PART_ROW = (
    4 + HEAD_DIM
)  # fp32 words a partial row: (m, l, pad, pad, O[64]), O 16 B aligned
ATTN_P_PITCH = ATTN_KEYS_PER_WAVE + 8  # bf16 elements, 16 B aligned
assert GQA * LOCAL_KV_HEADS == LOCAL_Q_HEADS


def attn_rows(q_len: int) -> int:
    """Rows a (request, KV head): the request's q_len rows x GQA heads."""
    return q_len * GQA


ATTN_PLAN_WORDS = 2 * (
    1 + MAX_TOKENS
)  # both layer kinds' plans (attention.PLAN_WORDS each)


def kattn_scratch_layout(tokens: int, q_len: int) -> dict:
    """K-attn's scratch (a "pair" is 8 bytes): the tasks' partial rows ((request, head,
    partition, row) x ATTN_PART_ROW fp32 words) and a flag a task, (request, head,
    first row tile, partition): the tasks of one partition's row tiles finish apart,
    so each has its own flag; the level-2 records
    ((request, head, row tile, group, row16) x ATTN_PART_ROW words) and a flag each."""
    R = tokens // q_len
    rows = attn_rows(q_len)
    tiles = (rows + 15) // 16
    part_words = R * LOCAL_KV_HEADS * ATTN_MAX_PARTS * rows * ATTN_PART_ROW
    l2_words = R * LOCAL_KV_HEADS * tiles * ATTN_MERGE_GROUPS * 16 * ATTN_PART_ROW
    return pair_layout(
        [
            ("attn_part", part_words // 2),
            ("attn_pflag", R * LOCAL_KV_HEADS * tiles * ATTN_MAX_PARTS),
            ("attn_l2", l2_words // 2),
            ("attn_l2flag", R * LOCAL_KV_HEADS * tiles * ATTN_MERGE_GROUPS),
            ("attn_trace", TRACE_LAYERS * BLOCKS * TRACE_SLOTS),
            # the step's attention plan (``attention.PLAN_WORDS`` int32 words a layer kind; last: the regions
            # before it keep their offsets)
            ("attn_plan", ATTN_PLAN_WORDS // 2),
        ],
        align=256,
    )


def kattn_lds_bytes(nt: int) -> int:
    """The LDS of a task of ``nt`` row tiles: Q, then the larger of the chunk loop's
    K / V ring and page ids, and the key-split tree (they alias)."""
    qs = nt * 16 * ATTN_Q_PITCH * 2
    ring = (
        WAVES * ATTN_RING_DEPTH * (2 * ATTN_KEY_TILES * 16 * HEAD_DIM + 64)
    )  # (K, V) x 2 pages x 16 keys x 64 fp8 a chunk, the V skew
    ids = ATTN_IDS * 4
    comb = WAVES * nt * 16 * ATTN_PART_ROW * 4
    return qs + max(ring + ids, comb)
