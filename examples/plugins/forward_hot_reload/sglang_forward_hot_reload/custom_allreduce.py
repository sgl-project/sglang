"""How a hot recapture captures custom all-reduce.

A capture that binds the graph's own buffers (the registered capture, SGLang's
default) takes a row of custom all-reduce's fixed-size rank-data table for every
captured collective that reads its peers through it, and nothing frees a row:
an engine that recaptures often overflows the table ("Rank data buffer is
overflowed"), and the failed swap's rollback fails the same way. A recapture
therefore sets ``enable_register_for_capturing = False`` on every custom
all-reduce communicator while it runs, so captured collectives copy their input
into the buffer exchanged at init, which takes no row and registers no IPC
handle. SGLANG_FORWARD_HOT_RELOAD_REGISTERED_CUSTOM_AR=1 keeps the registered
capture.
"""

import contextlib
import os
import sys
from typing import Protocol, runtime_checkable

REGISTERED_OPT_IN = "SGLANG_FORWARD_HOT_RELOAD_REGISTERED_CUSTOM_AR"


@runtime_checkable
class _SwitchableCapture(Protocol):
    enable_register_for_capturing: bool


def _comms() -> list:
    """Every process group's enabled custom all-reduce communicator, once each."""
    # An engine has imported it to create its groups; without it there are none.
    parallel_state = sys.modules.get("sglang.srt.distributed.parallel_state")
    if parallel_state is None:
        return []
    comms = []
    for ref in tuple(parallel_state._groups.values()):
        group = ref()
        if group is None:
            continue
        comm = group.ca_comm
        if comm is None or comm.disabled:
            continue
        if not any(comm is seen for seen in comms):
            comms.append(comm)
    return comms


def capture_mode() -> str | None:
    """How a recapture captures custom all-reduce: "copy_in", "registered", or
    None without custom all-reduce."""
    comms = _comms()
    if not comms:
        return None
    if os.environ.get(REGISTERED_OPT_IN) == "1":
        return "registered"
    if all(isinstance(comm, _SwitchableCapture) for comm in comms):
        return "copy_in"
    return "registered"


@contextlib.contextmanager
def copy_in():
    """Capture custom all-reduce through its init-time input buffer while open."""
    comms = []
    if os.environ.get(REGISTERED_OPT_IN) != "1":
        comms = [c for c in _comms() if isinstance(c, _SwitchableCapture)]
    previous = [comm.enable_register_for_capturing for comm in comms]
    try:
        for comm in comms:
            comm.enable_register_for_capturing = False
        yield
    finally:
        for comm, value in zip(comms, previous):
            comm.enable_register_for_capturing = value
