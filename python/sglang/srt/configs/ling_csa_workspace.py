"""Shared CPU-only workspace planning for Ling CSA scoring.

The KV pool reserves the same configurable budget that bounds scorer chunks.
Inputs and returned token indices are model activations, covered by the normal
runtime slack. This budget covers temporary gathered keys, padded logits and
selection tensors. Kernel/allocator peaks still require CUDA verification.
"""

from typing import Literal

ScoringMode = Literal["prefill", "paged_decode", "gathered_decode"]
_KERNEL_ALLOWANCE_BYTES = 1 << 20


class CSAWorkspaceError(ValueError):
    """The scoring workspace cannot hold a single query row."""


def ling_csa_workspace_bytes():
    from sglang.srt.environ import envs

    mb = envs.SGLANG_LING_CSA_WORKSPACE_MB.get()
    if mb <= 0:
        raise ValueError("SGLANG_LING_CSA_WORKSPACE_MB must be positive")
    return mb << 20


def _align(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def csa_logits_bytes(rows, blocks, heads, mode: ScoringMode):
    if mode == "paged_decode":
        return 4 * rows * blocks
    # DeepGEMM pads the FP32 logits by row and reserves 256 extra columns
    # before aligning the row stride.
    row_alignment = 128 // heads if heads > 0 and 128 % heads == 0 else 128
    columns = rows * blocks if mode == "gathered_decode" else blocks
    return 4 * _align(rows, row_alignment) * _align(columns + 256, 256)


def csa_scorer_bytes(
    rows,
    blocks,
    heads,
    index_width,
    mode: ScoringMode,
    *,
    fused_select=False,
    tile_shortlist=False,
    logits_scratch_bytes=None,
):
    """Conservative live tensor estimate for the selector that will run."""
    if mode not in ("prefill", "paged_decode", "gathered_decode"):
        raise ValueError(f"Unknown Ling CSA scoring mode: {mode}")
    if rows <= 0:
        return 0
    gathered = 0
    if mode == "prefill":
        gathered = 132 * blocks
    elif mode == "gathered_decode":
        gathered = 132 * rows * blocks
    # Gathered decode scores all request pages before taking the diagonal.
    columns = rows * blocks if mode == "gathered_decode" else blocks
    scratch = logits_scratch_bytes(rows, columns, heads) if logits_scratch_bytes else 0
    # dense_mqa_logits pads small indexers to 32 heads for SM90. Count the
    # complete padded FP8 query (128 channels) and FP32 head-gate buffers;
    # the original inputs remain live outside the scoring workspace.
    head_padding = rows * 32 * (128 + 4) if mode != "paged_decode" and heads < 32 else 0
    if fused_select:
        from sglang.kernels.ops.attention.ling.csa_select import (
            fused_select_scratch_bytes,
        )

        selection = fused_select_scratch_bytes(
            rows, blocks, tile_shortlist=tile_shortlist
        )
    else:
        # Eager selector: mask/inverse mask, masked logits, top-k values/indices,
        # int64 expansion, sorting, and page/bounds temporaries.
        selection = (
            10 * rows * blocks + 96 * rows * index_width + 8 * blocks + 64 * rows
        )
    return (
        gathered
        + scratch
        + head_padding
        + csa_logits_bytes(rows, blocks, heads, mode)
        + selection
        + _KERNEL_ALLOWANCE_BYTES
    )


def csa_score_chunk_size(
    rows,
    blocks,
    heads,
    index_width,
    mode: ScoringMode,
    *,
    budget_bytes=None,
    logits_budget_bytes=None,
    fused_select=False,
    tile_shortlist=False,
    extra_bytes_per_row=0,
    reserved_bytes=0,
    logits_copies=1,
    logits_scratch_bytes=None,
):
    """Plan from static shapes; safe to use during ordinary graph capture."""
    if rows <= 0:
        return 0
    budget = ling_csa_workspace_bytes() if budget_bytes is None else budget_bytes

    def scorer_bytes(count):
        return (
            reserved_bytes
            + count * extra_bytes_per_row
            + (logits_copies - 1) * csa_logits_bytes(count, blocks, heads, mode)
            + csa_scorer_bytes(
                count,
                blocks,
                heads,
                index_width,
                mode,
                fused_select=fused_select,
                tile_shortlist=tile_shortlist,
                logits_scratch_bytes=logits_scratch_bytes,
            )
        )

    def fits(count):
        return scorer_bytes(count) <= budget and (
            logits_budget_bytes is None
            or logits_copies * csa_logits_bytes(count, blocks, heads, mode)
            <= logits_budget_bytes
        )

    if not fits(1):
        required = scorer_bytes(1)
        raise CSAWorkspaceError(
            f"Ling CSA {mode} cannot fit one query with all {blocks} blocks: "
            f"estimated workspace {required} bytes, budget {budget} bytes. "
            "Increase SGLANG_LING_CSA_WORKSPACE_MB and, for gathered decode, "
            "SGLANG_LING_CSA_DECODE_LOGITS_BUDGET_MB; or reduce the context limit."
        )
    lo, hi = 1, rows
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    # Balance the last chunk without exceeding the proven maximum.
    chunks = (rows + lo - 1) // lo
    return (rows + chunks - 1) // chunks
