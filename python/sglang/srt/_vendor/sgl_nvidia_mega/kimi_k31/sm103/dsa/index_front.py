# SPDX-License-Identifier: Apache-2.0
"""K3.1 sparse verify index front over the folded MLA projection, as one PDL kernel (index_front.cuh), for 1-64 rows.

The verify's packed projection carries the indexer's wk and weights_proj rows (verify_spec / SGLang's sparse verify
binding fold them), so the index key and the head gate arrive in the projection's output row. This kernel then does
the index key's LayerNorm + FP8 store into the index-K cache and the index query (rmsnorm, wq_b, act_quant, head gate)
with stock's rounding points. It replaces the index-K writer (mm + LayerNorm + fused_store_index_k_cache), the gate mm,
and the index query chain (FusedIndexQuery up to 8 rows; rmsnorm + wq_b mm + indexer_q_quant_head_gate above).
"""

import os
from functools import cache
from pathlib import Path

import torch

from ...dsa.scratch import row_buffer

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": ("load_jit",),
}

MAX_ROWS = 64


@cache
def _load():
    import sglang
    from sglang.kernels.jit.utils import load_jit

    return load_jit(
        "k31_index_front",
        cuda_files=[_cuh_file()],
        cuda_wrappers=[("run", "k31_index_front::Binding::run")],
        extra_include_paths=[str(Path(sglang.__file__).parent / "kernels/jit/csrc")],
    )


class FusedIndexFront:
    """(q8 [rows,32,128] FP8, weights [rows,32,1] FP32) from the folded projection row, and the rows' index keys
    stored into the index-K cache at their (rank-local) slots. ``poll``: the row's q_a columns are the TP-sharded
    latent box's (sm103/k3/gemm/latent_push.py): the kernel re-polls a chunk until no word is the box's sentinel and
    faults after ``deadline_ns`` (> 0)."""

    def __init__(self, weights, key, rows, *, key_col, gate_col, scratch=None, poll=False, deadline_ns=0):
        if weights.query.shape != (4096, 1536) or not 1 <= rows <= MAX_ROWS:
            raise ValueError("index front: replicated 32x128 heads, 1-64 rows")
        if key.norm.shape != (128,) or key.norm.dtype != torch.float32:
            raise ValueError("index front: FP32 affine LayerNorm128 for the index key")
        self.weights, self.key, self.rows = weights, key, rows
        self.key_col, self.gate_col = int(key_col), int(gate_col)
        self.poll, self.deadline_ns = int(bool(poll)), int(deadline_ns)
        device = weights.query.device
        self.query = row_buffer(
            scratch, "index_front.query", rows, (32, 128), torch.uint8, device
        )
        self.gates = row_buffer(
            scratch, "index_front.gates", rows, (32, 1), torch.float32, device
        )
        self.module = _load()

    def run(self, projected, cache, slots):
        """``cache``: uint8 index-K pages [pages, 64*132]; ``slots``: int64 [rows] (DCP: the rank-local slot, -1 where
        another rank owns the token)."""
        w, k = self.weights, self.key
        self.module.run(
            projected,
            w.query_norm,
            w.query,
            self.query,
            self.gates.view(-1, 32),
            float(w.epsilon),
            self.key_col,
            self.gate_col,
            k.norm,
            k.bias,
            float(k.eps),
            cache,
            slots,
            self.poll,
            self.deadline_ns,
        )
        return self.query.view(torch.float8_e4m3fn), self.gates



SMALL_MAX_ROWS = 32
# SmallIndexFront's weight feed (index_front_s.cuh). "1" (default): each 64 x 128 wq_b chunk lands as two TMA tiles
# (128-B swizzle, one thread, a per-stage mbarrier). "0": 1024 16-B cp.async per chunk, whose issue bounds the fill to
# ~50 GB/s per SM (A/B switch). Same CTAs, MMA sequence and rounding points: bit-identical outputs at 1-32 rows. GB300,
# one GPU, 64 CTAs, wq_b from HBM: 18 / 24 / 30 rows 13.1 / 13.5 / 14.5 -> 11.9 / 12.2 / 13.6 us alone, and beside a
# 96-CTA SM occupier (the MLA query's SMs) 15.2 / 17.2 / 19.2 -> 13.3 / 13.9 / 15.4 us (ARIA 60858cdd).
SMALL_LAYOUT = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL_TMA", "1"))


class SmallIndexFront(FusedIndexFront):
    """FusedIndexFront's outputs from 64 CTAs (index_front_s.cuh: 2 per index head, wq_b streamed through a 6-stage
    ring, the first half before the PDL wait), for 1-32 rows; leaves the other SMs to the MLA query and the score."""

    def __init__(self, weights, key, rows, *, key_col, gate_col, scratch=None, poll=False, deadline_ns=0, layout=None):
        if not 1 <= rows <= SMALL_MAX_ROWS:
            raise ValueError("small index front: 1-32 rows")
        super().__init__(
            weights, key, rows, key_col=key_col, gate_col=gate_col, scratch=scratch, poll=poll, deadline_ns=deadline_ns
        )
        from .index_front_s import load

        self.module = load()
        self.layout = SMALL_LAYOUT if layout is None else int(layout)

    def run(self, projected, cache, slots):
        w, k = self.weights, self.key
        self.module.run(
            projected,
            w.query_norm,
            w.query,
            self.query,
            self.gates.view(-1, 32),
            float(w.epsilon),
            self.key_col,
            self.gate_col,
            k.norm,
            k.bias,
            float(k.eps),
            cache,
            slots,
            self.poll,
            self.deadline_ns,
            self.layout,
        )
        return self.query.view(torch.float8_e4m3fn), self.gates


def _cuh_file() -> str:
    """index_front.cuh, written from its vendored string constant (``index_front_cuh``) for load_jit."""
    from . import index_front_cuh
    from ._cuh import materialize

    return materialize(index_front_cuh)
