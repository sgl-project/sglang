# SPDX-License-Identifier: Apache-2.0
"""Fixed request/query axes for the K31 tensor-only verify binding."""


# The DFlash blocks (draft tokens per request, the verify's query width) served at every Breq up to
# the 64-row envelope: Q5 (K4), Q6 (K5) and Q8 (K7).
SERVED_BLOCKS = (5, 6, 8)


def supported_query_width(query_width):
    """The served draft token counts: Q5, Q6 and Q8 (one DFlash block of 5, 6 or 8), legacy Q16."""
    return int(query_width) in SERVED_BLOCKS + (16,)


# Requests per TARGET_VERIFY step the K31 verify serves at Q8 (Q16 is legacy Breq1 only). The
# sparse validate, the host weights view and the graph policy all read served_request_batches.
Q8_REQUEST_BATCHES = (1, 2, 3, 4, 5, 6, 7, 8)

# Verify rows (Breq x Q) every row-sized buffer and tactic table is built for: the DCP q
# mailbox CAP, the sparse-attention workspace (_CP_MAX_ROWS), the o_proj / MoE front / tail
# mailboxes, the claimed experts and the projection tactics all stop at 64 rows.
MAX_VERIFY_ROWS = 8 * max(Q8_REQUEST_BATCHES)


def served_request_batches(query_width):
    """Breq 1..floor(64 / Q): Q8 serves 1-8 requests, Q6 1-10 (60 rows), Q5 1-12 (60 rows)."""
    q = int(query_width)
    if q not in SERVED_BLOCKS:
        return (1,)
    return tuple(range(1, MAX_VERIFY_ROWS // q + 1))


def verify_keys(query_width, request_batches):
    q = int(query_width)
    batches = tuple(int(b) for b in request_batches)
    if not supported_query_width(q):
        raise ValueError("K31 verify requires Q5, Q6, Q8 or legacy Q16")
    if not batches or batches != tuple(sorted(set(batches))) or batches[0] != 1:
        raise ValueError(
            "verify request capacities must be sorted, unique and include 1"
        )
    allowed = served_request_batches(q)
    if any(b not in allowed for b in batches):
        raise ValueError(f"K31 verify covers Breq {allowed} at Q{q}")
    return tuple((b, q, b * q) for b in batches)


def request_capacity(requests, request_batches):
    """Graph planning only; padding remains owned by SGLang's graph runner."""
    return next((b for b in request_batches if 0 < requests <= b), None)
