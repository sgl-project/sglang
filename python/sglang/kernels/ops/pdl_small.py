"""Opt-in Rubin PDL launch coverage; arithmetic and stream ownership are unchanged."""
import os

ENABLED = os.environ.get("SGLANG_Q38C_PDL_SMALL", "0") == "1"


def early() -> bool:
    """Rubin TEP: trigger dependents right after the entry wait (consumers still wait for full completion)."""
    from sglang.srt.layers.dp_attention import is_sm107_tep

    return ENABLED and is_sm107_tep()
