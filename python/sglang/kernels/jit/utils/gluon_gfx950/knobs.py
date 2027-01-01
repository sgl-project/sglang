"""Process-wide Triton compiler knobs for the gfx950 Gluon kernels."""

import contextlib
import threading

from triton import knobs

# One lock for the whole process: the knob below is global state that the
# compiler reads, so a kernel overriding it has to exclude every other kernel
# that overrides it, not just its own concurrent launches. Re-entrant so a
# nested override restores the enclosing value rather than the default.
_KERNARG_PRELOAD_LOCK = threading.RLock()


@contextlib.contextmanager
def kernarg_preload(dwords: int):
    """Set the kernarg preload budget for launches made inside the block.

    Read by the compiler only when a launch compiles the variant. The knob is
    process-global and exists only in the ROCm Triton build; upstream Triton has
    no per-kernel equivalent, so elsewhere the compiler default applies.
    """
    if not hasattr(knobs.amd, "kernarg_preload_max_dwords"):
        yield
        return
    with _KERNARG_PRELOAD_LOCK:
        saved = knobs.amd.kernarg_preload_max_dwords
        knobs.amd.kernarg_preload_max_dwords = dwords
        try:
            yield
        finally:
            knobs.amd.kernarg_preload_max_dwords = saved
