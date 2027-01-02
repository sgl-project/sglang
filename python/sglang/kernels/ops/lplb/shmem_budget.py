"""Shared-memory budget accounting for the fused IPM kernel.

Matches ``sizeof(ipm_smem<NC, NV>)`` in ``csrc/lplb/ipm.cuh``::

    b           NC       float
    a           NC * NV  float
    c           NV       float
    ax2         NC * NV  float
    ax2a        NC * NC  float
    x           NV       float
    ax2c        NC       float
    r           NV       float
    d           NV       float
    alpha       1        float
    avail_flag  1        bool (+3 bytes tail padding to 4-byte alignment)
"""

from __future__ import annotations

from sglang.kernels.arch import current_arch

# sizeof(float) == 4; alpha (4 B) + avail_flag (1 B) + 3 B tail padding == 8 B.
_BYTES_PER_FLOAT = 4
_SCALAR_TAIL_BYTES = 8


def shmem_bytes(nc: int, nv: int) -> int:
    """Exact ``sizeof(ipm_smem<NC, NV>)`` in bytes for ``csrc/lplb/ipm.cuh``."""
    num_floats = 2 * nc * nv + nc * nc + 4 * nv + 2 * nc
    return _BYTES_PER_FLOAT * num_floats + _SCALAR_TAIL_BYTES


def assert_fits(nc: int, nv: int) -> None:
    """Raise if ``ipm_smem<nc, nv>`` exceeds the current device's opt-in smem cap."""
    used = shmem_bytes(nc, nv)
    budget = current_arch().smem_per_block_optin
    if used > budget:
        raise ValueError(
            f"fused IPM kernel needs {used / 1024:.1f} KiB of shared memory for "
            f"NC={nc}, NV={nv}, but device allows "
            f"{budget / 1024:.1f} KiB/block opt-in dynamic shared memory. "
            "Either reduce problem size or switch to a tiled design."
        )
