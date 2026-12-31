# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hold slot values and page tokens, the one packing owner, reader and service use (protocol.py names them too)."""

# ------------------------------------------------------------------------------------------ hold slots
#: A hold generation slot (the owner's table beside its word, adapters/sglang/exportepoch.HoldGens): why its value last
#: changed, its low 3 bits; owner, reader and service pack and read a value only through hold_value / hold_fields
HOLD_CAUSES = ("claim", "make_room", "retract", "partial_end", "degrade", "reset", "drop", "replaced")
#: a slot value: cause (bits 0..2), counter (bits 3..39), a cut's kept leading pages (bits 40..63; 0: none kept). The
#: counter wraps after 2**37 moves of one slot: at 200 moves/s on a single slot (a hot LIFO slot, 100 holds/s) that is
#: about 22 years, far past any grant's life
_KEPT_SHIFT = 40
_COUNTER_MASK = (1 << (_KEPT_SHIFT - 3)) - 1


def hold_value(counter: int, cause: str, kept: int = 0) -> int:
    """A hold slot's value (the one packing, owner side)."""
    return (int(counter) & _COUNTER_MASK) << 3 | HOLD_CAUSES.index(cause) | int(kept) << _KEPT_SHIFT


def hold_fields(v: int) -> tuple:
    """(counter, cause, kept) of a hold slot's value (the one unpacking, owner and reader)."""
    v = int(v)
    return (v >> 3) & _COUNTER_MASK, HOLD_CAUSES[v & 7], v >> _KEPT_SHIFT


def page_token(slot, gen):
    """A claimed page's word (exportepoch.PageWords): its claim's slot (bits 0..23) and generation (24..63); never 0."""
    return (gen & ((1 << _KEPT_SHIFT) - 1)) << 24 | slot


def page_token_hold(token):
    """(slot, generation) of the claim's hold a page token names (``page_token``'s inverse: a claim keeps no bits)."""
    return int(token) & ((1 << 24) - 1), int(token) >> 24
