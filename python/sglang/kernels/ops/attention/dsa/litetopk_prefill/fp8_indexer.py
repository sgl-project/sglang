"""FP8 DSA prefill candidate indexer (SM100)."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

from .workspace import get_workspace

if TYPE_CHECKING:
    from tvm_ffi.module import Module

FP8_INDEXER_NUM_HEADS = (32, 64)
FP8_INDEXER_HEAD_DIM = 128
FP8_INDEXER_CAP = 12288
DEFAULT_KV_STAGES = 3
DEFAULT_Q_STAGES = 2
# Without linear-term rows, 1 Q stage suffices and frees SMEM for a 4-stage KV ring.
EXACT_RELU_KV_STAGES = 4
EXACT_RELU_Q_STAGES = 1
# Matches kBlockQ = 256 / heads in fp8_indexer.cuh.
FP8_INDEXER_BLOCK_ROWS = {32: 8, 64: 4}


class Fp8IndexerCandidates(NamedTuple):
    scores: torch.Tensor  # [rows, cap] fp32, unordered
    indices: torch.Tensor  # [rows, cap] int32, key - ks[row]
    counts: torch.Tensor  # [rows] int32, scores >= T (may exceed cap)
    thresholds: torch.Tensor  # [rows] fp32
    overflow: torch.Tensor  # [rows] int32, 1 when count > cap


# Per-unit sync overhead in 256-key tiles (fitted on B200).
UNIT_OVERHEAD_TILES = 10


def pick_tail_chunks(num_blocks: int, num_ctas: int, block_tiles: int) -> int:
    unit_cost = UNIT_OVERHEAD_TILES / max(block_tiles, 1)

    def launch_time(c: int) -> float:
        grid = min(num_ctas, num_blocks * c)
        tail = num_blocks % grid
        units = -(-tail * c // grid)
        return num_blocks // grid * (1 + unit_cost) + (
            units / c + units * unit_cost if tail else 0.0
        )

    return min((1, 2, 4, 8, 16, 32), key=launch_time)


def _alloc_sample_codes(device: torch.device) -> torch.Tensor:
    return torch.empty(
        current_arch().num_sms * 32 * 2 * 256 * 2, dtype=torch.int32, device=device
    )


@cache_once
def is_fp8_indexer_supported() -> bool:
    return current_arch().is_sm(10)


@cache_once
def _jit_fp8_indexer_module(
    num_heads: int, kv_stages: int, q_stages: int, exact_relu: bool
) -> Module:
    if not is_fp8_indexer_supported():
        raise RuntimeError("fp8_indexer_candidates requires CUDA SM100")
    if num_heads not in FP8_INDEXER_NUM_HEADS:
        raise RuntimeError(
            f"num_heads must be one of {FP8_INDEXER_NUM_HEADS}, got {num_heads}"
        )
    args = make_cpp_args(num_heads, kv_stages, q_stages, exact_relu)
    return load_jit(
        "dsa_prefill_fp8_indexer",
        *args,
        cuda_files=["dsa/litetopk_prefill/fp8_indexer.cuh"],
        cuda_wrappers=[("run", f"Fp8IndexerKernel<{args}>::run")],
    )


def fp8_indexer_candidates(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    kv_fp8: torch.Tensor,
    kv_scale: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    topk: int,
    *,
    cap: int = FP8_INDEXER_CAP,
    dense_bound: Optional[int] = None,
    num_ctas: int = 0,
    kv_stages: Optional[int] = None,
    q_stages: Optional[int] = None,
    tail_chunks: Optional[int] = None,
    exact_relu: bool = False,
    out: Optional[Fp8IndexerCandidates] = None,
    fallback_rows: Optional[torch.Tensor] = None,
    fallback_state: Optional[torch.Tensor] = None,
) -> Fp8IndexerCandidates:
    """Filter visible keys ``[ks[r], ke[r])`` into a per-row fp32 candidate slab.

    ``q_fp8`` is ``[rows, heads, 128]`` e4m3, ``weights`` ``[rows, heads]`` fp32,
    ``kv_fp8`` ``[keys, 128]`` e4m3, ``kv_scale`` ``[keys]`` fp32. Calls on one device
    must not overlap (shared per-device workspace).
    """
    rows, num_heads = q_fp8.shape[:2]
    if kv_stages is None:
        kv_stages = EXACT_RELU_KV_STAGES if exact_relu else DEFAULT_KV_STAGES
    if q_stages is None:
        q_stages = EXACT_RELU_Q_STAGES if exact_relu else DEFAULT_Q_STAGES
    module = _jit_fp8_indexer_module(num_heads, kv_stages, q_stages, exact_relu)
    if dense_bound is None:
        dense_bound = topk
    num_blocks = -(-rows // FP8_INDEXER_BLOCK_ROWS[num_heads])
    if tail_chunks is None:
        num_sms = current_arch().num_sms
        grid = min(num_ctas if num_ctas > 0 else num_sms, num_sms)
        tail_chunks = pick_tail_chunks(num_blocks, grid, kv_fp8.shape[0] // 256)
    if out is None:
        device = q_fp8.device
        out = Fp8IndexerCandidates(
            scores=torch.empty((rows, cap), dtype=torch.float32, device=device),
            indices=torch.empty((rows, cap), dtype=torch.int32, device=device),
            counts=torch.empty((rows,), dtype=torch.int32, device=device),
            thresholds=torch.empty((rows,), dtype=torch.float32, device=device),
            overflow=torch.empty((rows,), dtype=torch.int32, device=device),
        )
    module.run(
        q_fp8,
        weights,
        kv_fp8,
        kv_scale,
        ks,
        ke,
        get_workspace(q_fp8.device),
        _alloc_sample_codes(q_fp8.device),
        out.scores,
        out.indices,
        out.counts,
        out.thresholds,
        out.overflow,
        fallback_rows,
        fallback_state,
        topk,
        dense_bound,
        num_ctas,
        tail_chunks,
    )
    return out
