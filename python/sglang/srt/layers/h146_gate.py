# SPDX-License-Identifier: Apache-2.0
"""H146 ABS6 gate (SGLANG_OPT_DSA_VERIFY_ABSORB_ONE_LAUNCH=2): the target-verify absorb launch waits for the indexer logits to complete,
on its own stream forked from alt_stream, so it cannot take the SMs the logits needs; it then runs beside the top-k
(PDL-pending on the logits, so placed first) and must end before the sparse attention. Scheduling dependency only.
"""
import os

import torch

MODE = int(os.environ.get("SGLANG_OPT_DSA_VERIFY_ABSORB_ONE_LAUNCH", "0").strip() or 0)
_ev = None
_stream = None


def mark_logits() -> None:
    """Right after the indexer's logits launch: record its completion event."""
    global _ev
    if MODE == 2:
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        _ev = ev


def clear() -> None:
    global _ev
    _ev = None


def take():
    """(stream, had_event): the gate stream, already waiting on the last logits event (consumed)."""
    global _ev, _stream
    if _stream is None:
        _stream = torch.cuda.Stream()
    ev, _ev = _ev, None
    if ev is not None:
        _stream.wait_event(ev)
    return _stream, ev is not None
