# SPDX-License-Identifier: Apache-2.0
"""MK_GDN at 20/24/28/32 target-verify rows (5..8 requests x 4 draft tokens), Rubin TEP4 only.

The fused in-proj + conv front (one 32-token tile, q38_mkgdn_front.py) and the ReplaySSM core with the fused gated
norm (q38_mkgdn.py) take these rows, as SGLANG_Q38C_MK_GDN_WIDE does for 16.
"""
from __future__ import annotations

from sglang.srt.layers.dp_attention import is_sm107_tep

ROWS = (20, 24, 28, 32)


def enabled() -> bool:
    return is_sm107_tep()


def admits(rows: int) -> bool:
    return rows in ROWS and enabled()
