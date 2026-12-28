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
    all_visible=False,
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
    # dense_mqa_logits pads small indexers to 32 heads for SM90. Count the
    # complete padded FP8 query (128 channels) and FP32 head-gate buffers;
    # the original inputs remain live outside the scoring workspace.
    head_padding = rows * 32 * (128 + 4) if mode != "paged_decode" and heads < 32 else 0
    # Preserve the wide-row workspace margin and the resulting decode
    # chunk boundaries, which determine the SM103 paged MQA schedule.
    selection = 66_052 * rows if blocks > 16_384 else 0
    if all_visible:
        selection = 96 * rows * index_width + 64 * rows
    return (
        gathered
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
    all_visible=False,
):
    """Plan from static shapes; safe to use during ordinary graph capture."""
    if rows <= 0:
        return 0
    budget = ling_csa_workspace_bytes()

    def scorer_bytes(count):
        return csa_scorer_bytes(
            count,
            blocks,
            heads,
            index_width,
            mode,
            all_visible=all_visible,
        )

    required = scorer_bytes(1)
    if required > budget:
        raise CSAWorkspaceError(
            f"Ling CSA {mode} cannot fit one query with all {blocks} blocks: "
            f"estimated workspace {required} bytes, budget {budget} bytes. "
            "Increase SGLANG_LING_CSA_WORKSPACE_MB or reduce the context limit."
        )
    lo, hi = 1, rows
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if scorer_bytes(mid) <= budget:
            lo = mid
        else:
            hi = mid - 1
    # Balance the last chunk without exceeding the proven maximum.
    chunks = (rows + lo - 1) // lo
    return (rows + chunks - 1) // chunks
