# SPDX-License-Identifier: Apache-2.0
"""Shapes and buffer layouts the low-batch sparse attention kernels share.

Plain integers only: the host code reads them without importing ``cutlass``.
"""

MAX_ROWS = 32  # query rows a step (requests x queries)
MAX_REQS = 32
MAX_QUERY_LEN = 8
HEADS = 16  # query heads of the kernels' MMA tile, on one KV head
QUERY_HEADS = (HEADS, 8)  # a rank's: TP4, or TP8 in the tile's first half
HEAD_DIM = 128
Q_SIZE = HEADS * HEAD_DIM
PAGE = 128  # tokens a page
MAX_PAGES = 8192  # pages a request (1M tokens)
TOPK = 16  # 15 ranked history pages and the local page
HISTORY = TOPK - 1

# An NVFP4 page slot: E2M1 codes [token, 64], then E4M3 scales [token, 8]
# (one per 16 dims), both linear. An index page is one slot; a main page is
# the K slot followed by the V slot.
CODE_BYTES = PAGE * HEAD_DIM // 2
SCALE_BYTES = PAGE * HEAD_DIM // 16
SLOT_BYTES = CODE_BYTES + SCALE_BYTES

# Index scores: (FP32 score, int32 physical page) [row, page].
SCORE_STRIDE = MAX_PAGES
# A query row's record (``index_cute.PageList``).
RECORD_BYTES = 128

INDEX_CTAS_PER_SM = 4
ATTENTION_CTAS = 8  # CTAs a row, two page slots each

# The attention CTAs' partials of a row: per head the maximum and the sum,
# then the unnormalized outputs.
STAT_BYTES = MAX_ROWS * ATTENTION_CTAS * 2 * HEADS * 4
PARTIAL_BYTES = STAT_BYTES + MAX_ROWS * ATTENTION_CTAS * Q_SIZE * 4


def work_entries(index_ctas: int) -> int:
    """Entries of the step's page list: its count, every page of
    ``MAX_REQS`` requests, and the reads past the end of an index CTA's last
    batch of 32."""
    return 1 + MAX_REQS * SCORE_STRIDE + 32 * index_ctas


# Where a lane of the attention reads a page slot. A lane is ``g = lane // 4``,
# ``t = lane % 4``. The functions take plain or DSL integers, so the kernels
# and the layout test share them.


def k_token(first, n, g):
    """The token whose key lane group ``g`` loads for 8-token MMA tile ``n``
    (0-3) of the 32 tokens from ``first``: the tile's B column ``g``."""
    return first + 16 * (n // 2) + 4 * (g // 2) + 2 * (n % 2) + g % 2


def k_code_at(token, t):
    """Slot byte of the 16 code bytes (dims 32t .. 32t + 31) of ``token``."""
    return token * (HEAD_DIM // 2) + 16 * t


def k_scale_at(token, t):
    """Slot byte of the two scales (dims 32t .. and 32t + 16 ..) of ``token``."""
    return CODE_BYTES + token * (HEAD_DIM // 16) + 2 * t


def v_token(first, step, t):
    """The first of the four tokens whose values lane ``t`` loads for 16-token
    MMA step ``step`` (0-1) of the 32 tokens from ``first``."""
    return first + 16 * step + 4 * t


def v_code_at(token, g):
    """Slot byte of the 8 code bytes (dims 16g .. 16g + 15) of ``token``."""
    return token * (HEAD_DIM // 2) + 8 * g


def v_scale_at(token, g):
    """Slot byte of the scale of dims 16g .. 16g + 15 of ``token``. The next
    three tokens' are ``V_SCALE_STEP`` bytes apart each (linear layout)."""
    return CODE_BYTES + token * (HEAD_DIM // 16) + g


V_SCALE_STEP = HEAD_DIM // 16
