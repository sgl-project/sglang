# SPDX-License-Identifier: Apache-2.0
"""Snapshot-free GDP (Gated DeltaProduct, Cake) MTP verify and one-launch replay commit
for SM90, at Mistral 5 Flash's per-rank shape (10 heads, K 128, V 64, 3 Householder
sub-steps, 4 draft tokens).

The verify (one launch per layer) reads the live FP32 state slot directly and never
writes the pool: no seed copy and no per-token snapshots. Per (row, head) the 4 draft
tokens x 3 sub-steps are evaluated in the projected form of the sequential recurrence:
the only state-dependent quantities are the dots of the initial state S0 with the 12
raw k and the 4 raw q vectors (P = S0 [k; q]^T on tf32 tensor cores, S0 split hi + lo);
with the Gram matrix of those 16 vectors the update S <- alpha S; u = S kn;
d = beta (v - u); S <- S + d kn^T; o = S qn / sqrt(K) is replayed on the 16
projections in FP32. The gated RMSNorm (gate first, one head per group) is fused as
the epilogue, so the verify returns the out_proj input. Per (layer, row, head) it
records what the commit needs: d' = d * inv_norm per V row (fp64), the raw k (bf16)
and the 4 decays (fp64).

The commit (one launch for all layers) forms the state after token n as
S_n = G_n S0 + D_n K on fp64 tensor cores (m8n8k4), accumulated in fp64 and rounded
once to FP32 (d' comes from the FP32 projection chain, so the result is FP32-level
accurate), and writes
the accepted state to the live slot and, for rows with a track step, the tracked
state to the track slot, from one read of S0. Padding rows (slot < 0) are skipped,
and rows with accept < 0 keep their live slot. No atomics; reductions have a fixed
order (bitwise deterministic, independent of the batch position).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

NUM_HEADS = 10
HEAD_K_DIM = 128
HEAD_V_DIM = 64
NUM_HOUSEHOLDER = 3
NUM_DRAFT_TOKENS = 4
_NUM_SUBSTEPS = NUM_HOUSEHOLDER * NUM_DRAFT_TOKENS
_ALIGN = 256


@cache_once
def _jit_gdp_verify_replay_module() -> Module:
    if not current_arch().is_sm(9, 0):
        raise RuntimeError("the GDP verify replay kernels are built for SM90 only")
    return load_jit(
        "gdp_verify_replay_sm90",
        cuda_files=["attention/gdp_verify_replay_sm90.cuh"],
        cuda_wrappers=[
            ("verify", "GdpVerifyReplay::verify"),
            ("commit", "GdpVerifyReplay::commit"),
        ],
    )


def prewarm_gdp_verify_replay() -> None:
    _jit_gdp_verify_replay_module()


def _round_up(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


def _workspace_parts(num_layers: int, max_batch: int):
    L, B, H = num_layers, max_batch, NUM_HEADS
    parts = (
        ("d", (L, B, H, HEAD_V_DIM, _NUM_SUBSTEPS), torch.float64),
        ("alpha", (L, B, H, NUM_DRAFT_TOKENS), torch.float64),
        ("k", (L, B, H, _NUM_SUBSTEPS, HEAD_K_DIM), torch.bfloat16),
    )
    for name, shape, dtype in parts:
        numel = 1
        for s in shape:
            numel *= s
        yield name, numel * dtype.itemsize, shape, dtype


def gdp_verify_replay_workspace_bytes(num_layers: int, max_batch: int) -> int:
    return sum(_round_up(n) for _, n, _, _ in _workspace_parts(num_layers, max_batch))


def gdp_verify_replay_workspace(
    storage: torch.Tensor, num_layers: int, max_batch: int
) -> dict[str, torch.Tensor]:
    """The verify -> commit records of ``num_layers`` layers and up to ``max_batch``
    rows, as views of ``storage`` (any contiguous CUDA tensor of at least
    ``gdp_verify_replay_workspace_bytes`` bytes). Nothing is carried from one verify
    step to the next: each verify rewrites its layer's records of every real row."""
    raw = storage.view(-1).view(torch.uint8)
    need = gdp_verify_replay_workspace_bytes(num_layers, max_batch)
    if raw.numel() < need:
        raise ValueError(f"workspace needs {need} bytes, storage has {raw.numel()}")
    ws, off = {}, 0
    for name, nbytes, shape, dtype in _workspace_parts(num_layers, max_batch):
        ws[name] = raw[off : off + nbytes].view(dtype).view(shape)
        off += _round_up(nbytes)
    return ws


def gdp_verify_replay(
    ws: dict[str, torch.Tensor],
    layer_idx: int,
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    z: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    live_pool: torch.Tensor,
    slots: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Verify of 4 chained draft tokens per row for one layer.

    q [B*4, 10, 128], k [B*4, 3, 10, 128], v [B*4, 3, 10, 64], a [B*4, 10],
    b [B*4, 30] bf16 contiguous (fused_gdp_decode_prep's outputs), z [B*4, 640] bf16
    (unit last stride), A_log / dt_bias [10] fp32, norm_weight [640] bf16,
    live_pool [slots, 10, 64, 128] fp32 (read only), slots [B] int32 (< 0: padding).
    Writes the gated-RMSNorm output to ``out`` [B*4, 640] bf16 (padding rows are not
    written) and returns it."""
    _jit_gdp_verify_replay_module().verify(
        q,
        k,
        v,
        a,
        b,
        z,
        A_log,
        dt_bias,
        norm_weight,
        float(eps),
        live_pool,
        slots,
        out,
        ws["d"][layer_idx],
        ws["k"][layer_idx],
        ws["alpha"][layer_idx],
    )
    return out


def gdp_commit_replay(
    ws: dict[str, torch.Tensor],
    *,
    live_pool_all: torch.Tensor,
    slots: torch.Tensor,
    accept: torch.Tensor,
    track_slots: torch.Tensor,
    track_steps: torch.Tensor,
) -> None:
    """For every layer: live_pool_all[l, slots[i]] = state after token accept[i]
    (0-based; accept < 0 leaves the slot) and live_pool_all[l, track_slots[i]] = state
    after token track_steps[i] where both are >= 0. All index tensors [B] int32, rows in
    the verify's batch order; live_pool_all [L, slots, 10, 64, 128] fp32, updated in
    place. Reads each live slot's pre-verify state: one commit per verify."""
    _jit_gdp_verify_replay_module().commit(
        live_pool_all,
        slots,
        accept,
        track_slots,
        track_steps,
        ws["d"],
        ws["k"],
        ws["alpha"],
    )
