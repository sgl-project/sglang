"""msfp `lengthblind` overlay (PLATFORM-1, lead rule 12-02): scheduling and KV reservation never read a request's
max_new_tokens (under AgentX it is the recorded output length, i.e. output-length knowledge).

Every scheduling/reservation read of ``req.sampling_params.max_new_tokens`` (PrefillAdder budgets, running-request
offsets, longest-output sort, retract ratio estimate, PD-decode prealloc admission) goes through
``sched_max_new(req)``, a length-blind stand-in:

    generated + max(SGLANG_MSFP_RESERVE_TOKENS - generated, SGLANG_MSFP_RESERVE_FLOOR)

i.e. a constant reservation (default 4096 = the stock SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION clip) decremented by the
tokens already generated and floored at a constant (default 256), never at max_new_tokens. The stock code then applies
its usual ``min(..., CLIP)`` and ``- len(output_ids)`` arithmetic to it. Stopping at max_new_tokens (finish checks,
spec-decode budgets, memory clamps of the request itself) is untouched, so outputs do not change; only which requests
are admitted when, and how much KV is held back for them, can differ.

Env: SGLANG_MSFP_LENGTHBLIND (default 1; 0 = stock behaviour, for A/Bs: max_new_tokens, ignore_eos and the
new-token ratio are read as before), SGLANG_MSFP_RESERVE_TOKENS (4096),
SGLANG_MSFP_RESERVE_FLOOR (256). Read once at import.
"""
import os
import sys

ENABLED = os.environ.get("SGLANG_MSFP_LENGTHBLIND", "1") not in ("0", "false", "False", "")
RESERVE = int(os.environ.get("SGLANG_MSFP_RESERVE_TOKENS", "4096"))
FLOOR = int(os.environ.get("SGLANG_MSFP_RESERVE_FLOOR", "256"))

# Startup line naming the admission policy and the overlay build (lead 12-02 19:45): one per process that imports the
# scheduler policy (each scheduler rank). MSFP_OVERLAY_BUILD is set by msfp_launch from the composed overlay hash.
print(f"[msfp] msfp_lengthblind {'active' if ENABLED else 'DISABLED (stock max_new_tokens scheduling)'} "
      f"reserve={RESERVE} floor={FLOOR} build={os.environ.get('MSFP_OVERLAY_BUILD', 'unknown')} pid={os.getpid()}",
      file=sys.stderr, flush=True)


def sched_max_new(req) -> int:
    """Length-blind stand-in for req.sampling_params.max_new_tokens in scheduling and reservation arithmetic."""
    mnt = req.sampling_params.max_new_tokens
    if not ENABLED or mnt is None:
        return mnt
    n = len(req.output_ids)
    return n + max(RESERVE - n, FLOOR)
