"""Opt-in Rubin PDL launch coverage; arithmetic and stream ownership are unchanged."""
import os

ENABLED = os.environ.get("SGLANG_Q38C_PDL_SMALL", "0") == "1"
# trigger dependents right after the entry wait (consumers still wait for full completion)
EARLY = os.environ.get("SGLANG_LLK3_PDL_EARLY", "0") == "1"
