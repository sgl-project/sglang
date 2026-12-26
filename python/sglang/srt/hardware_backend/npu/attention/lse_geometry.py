"""KV window geometry for the eager Ascend MHA return_lse path.

Kept free of torch/torch_npu imports so the alignment convention can be
tested on the CPU gate.
"""

from __future__ import annotations

from typing import Optional, Tuple


def lse_attention_geometry(
    *,
    seq_len: int,
    query_len: int,
    window: Optional[int],
):
    prefix = seq_len - query_len

    if prefix < 0:
        raise ValueError(
            "Query length exceeds KV sequence length."
        )

    if window is not None and window >= 0:
        kv_start = max(0, prefix - window)
    else:
        kv_start = 0

    # FIA V3: Q_S=1 does not support sparse-mode
    # compressed mask semantics in this MHA path.
    if query_len == 1:
        return prefix, kv_start, 0, None

    if window is not None and window >= 0:
        return prefix, kv_start, 4, window

    return prefix, 0, 3, None
