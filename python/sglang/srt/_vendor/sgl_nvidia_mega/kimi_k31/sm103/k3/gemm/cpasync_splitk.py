# SPDX-License-Identifier: Apache-2.0
"""K3.1 verify projection for 1-8 rows as a cp.async warp split-K GEMM (cpasync_splitk.cuh), one persistent PDL kernel
(ARIA R5-C; vLLM's CpAsyncWarpSplitK tactic).

BF16 weight [N, K] (row pitch kept, 16-B aligned), BF16 x [M <= 8, K], BF16 out [M, N] (row pitch kept); FP32
accumulation and one BF16 rounding. One CTA per SM owns a contiguous run of output columns over the full K (no
cross-CTA reduction); 16 warps split K and reduce in SMEM in warp order. The weight ring (``ring`` x 32 KB per CTA)
is filled before ``griddepcontrol.wait``; ``l2_prefetch`` also prefetches the rest of the CTA's weights to L2 there.
"""

from functools import cache
from pathlib import Path

import torch

SGLANG_READS = {
    "kernels/jit/utils/__init__.py": ("load_jit",),
}

MAX_ROWS = 8


@cache
def _load():
    import sglang
    from sglang.kernels.jit.utils import load_jit

    return load_jit(
        "k31_cpasync_splitk",
        cuda_files=[_cuh_file()],
        cuda_wrappers=[
            ("run", "r5c_cpasync_splitk::Binding::run"),
            ("resources", "r5c_cpasync_splitk::Binding::resources"),
        ],
        extra_include_paths=[str(Path(sglang.__file__).parent / "kernels/jit/csrc")],
    )


@cache
def _sm_count(index):
    return torch.cuda.get_device_properties(index).multi_processor_count


class CpAsyncSplitK:
    """``run(x, out)``: out[M, N] = bf16(x[M, K] @ weight[N, K]^T) for M <= 8, launched with PDL on the current
    stream (weights streamed before the PDL wait, x read after it)."""

    def __init__(self, weight, *, ring=6, l2_prefetch=True, ctas=0, reserve=0, late_weight=8):
        if weight.dim() != 2 or weight.dtype != torch.bfloat16 or weight.stride(1) != 1:
            raise ValueError("cp.async split-K: BF16 [N, K] weight with unit inner stride")
        if weight.stride(0) % 8 or weight.data_ptr() % 16 or weight.shape[1] % 1024:
            raise ValueError("cp.async split-K: 16-B row pitch/alignment and K % 1024 == 0")
        self.weight, self.ring, self.l2_prefetch, self.ctas = weight, int(ring), int(bool(l2_prefetch)), int(ctas)
        # reserve: CTAs expected to start late (a PDL producer's SMs, e.g. AttnRes's 7 x rows CTAs) get late_weight/8 rows
        self.reserve, self.late_weight = int(reserve), int(late_weight)
        self._no_dbg = torch.empty(0, dtype=torch.int64, device=weight.device)
        self.module = _load()

    def run(self, x, out, dbg=None, reserve=None):
        if not 1 <= x.shape[0] <= MAX_ROWS or x.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
            raise ValueError(f"cp.async split-K: BF16 x with 1-{MAX_ROWS} rows, got {tuple(x.shape)} {x.dtype}")
        self.module.run(
            self.weight, x, out, self.ring, self.l2_prefetch, self.ctas,
            self.reserve if reserve is None else int(reserve), self.late_weight,
            self._no_dbg if dbg is None else dbg,
        )
        return out


def _cuh_file() -> str:
    """cpasync_splitk.cuh, written from its vendored string constant (``cpasync_splitk_cuh``) for load_jit."""
    from . import cpasync_splitk_cuh
    from ...dsa._cuh import materialize

    return materialize(cpasync_splitk_cuh)
