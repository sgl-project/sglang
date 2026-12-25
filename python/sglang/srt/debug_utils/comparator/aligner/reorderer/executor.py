from typing import Optional

import torch

from sglang.srt.debug_utils.comparator.aligner.reorderer.types import (
    InterleaveToNaturalParams,
    ReordererPlan,
    ZigzagToNaturalParams,
    ZigzagToNaturalThdParams,
)
from sglang.srt.debug_utils.comparator.dims_spec import (
    apply_dim_names,
    get_dim_names,
    resolve_dim_by_name,
    without_dim_names,
)


def execute_reorderer_plan(
    plan: ReordererPlan,
    tensors: list[torch.Tensor],
) -> list[torch.Tensor]:
    if isinstance(plan.params, ZigzagToNaturalThdParams):
        thd_dim: int = resolve_dim_by_name(tensors[0], plan.params.dim_name)
        return [
            _reorder_zigzag_to_natural_thd(
                tensor,
                dim=thd_dim,
                cp_size=plan.params.cp_size,
                seq_lens=plan.params.seq_lens,
            )
            for tensor in tensors
        ]

    if isinstance(plan.params, ZigzagToNaturalParams):
        dim: int = resolve_dim_by_name(tensors[0], plan.params.dim_name)
        return [
            _reorder_zigzag_to_natural(tensor, dim=dim, cp_size=plan.params.cp_size)
            for tensor in tensors
        ]

    if isinstance(plan.params, InterleaveToNaturalParams):
        dim: int = resolve_dim_by_name(tensors[0], plan.params.dim_name)
        return [
            _reorder_interleave_to_natural(tensor, dim=dim, cp_size=plan.params.cp_size)
            for tensor in tensors
        ]

    raise ValueError(f"Unsupported reorderer params type: {type(plan.params).__name__}")


def _reorder_zigzag_to_natural_thd(
    tensor: torch.Tensor, *, dim: int, cp_size: int, seq_lens: list[int]
) -> torch.Tensor:
    """Undo CP zigzag interleaving for THD (packed-seq) format.

    Each seq in seq_lens is independently reordered from zigzag to natural order
    along the given dim.
    """
    names: tuple[Optional[str], ...] = get_dim_names(tensor)
    stripped: torch.Tensor = without_dim_names(tensor)

    split_sizes: list[int] = list(seq_lens)
    remainder: int = stripped.shape[dim] - sum(split_sizes)
    if remainder < 0:
        raise ValueError(
            f"sum(seq_lens)={sum(split_sizes)} exceeds tensor dim size "
            f"{stripped.shape[dim]} along dim={dim}"
        )
    if remainder > 0:
        split_sizes.append(remainder)

    segments: list[torch.Tensor] = list(stripped.split(split_sizes, dim=dim))

    reordered_segments: list[torch.Tensor] = [
        _reorder_zigzag_to_natural(seg, dim=dim, cp_size=cp_size)
        for seg in segments[: len(seq_lens)]
    ]

    # Tail padding — pass through unchanged
    if remainder > 0:
        reordered_segments.append(segments[-1])

    result: torch.Tensor = torch.cat(reordered_segments, dim=dim)

    if names[0] is not None:
        result = apply_dim_names(result, list(names))
    return result


def _reorder_zigzag_to_natural(
    tensor: torch.Tensor, *, dim: int, cp_size: int
) -> torch.Tensor:
    """Undo CP zigzag interleaving, restoring natural chunk order.

    Generalized from Megatron-LM _undo_attention_load_balancing
    (megatron/core/ssm/mamba_context_parallel.py:360-373).
    """
    names: tuple[Optional[str], ...] = get_dim_names(tensor)
    stripped: torch.Tensor = without_dim_names(tensor)

    num_chunks: int = cp_size * 2
    chunks: tuple[torch.Tensor, ...] = stripped.chunk(num_chunks, dim=dim)
    order: list[int] = [2 * i for i in range(cp_size)] + [
        num_chunks - 2 * i - 1 for i in range(cp_size)
    ]
    result: torch.Tensor = torch.cat([chunks[i] for i in order], dim=dim)

    if names[0] is not None:
        result = apply_dim_names(result, list(names))
    return result


def _reorder_interleave_to_natural(
    tensor: torch.Tensor, *, dim: int, cp_size: int
) -> torch.Tensor:
    """Undo CP interleave sharding, restoring natural token order.

    In interleave CP (see ``sglang.srt.layers.cp.interleave``), global token
    ``g`` is assigned to rank ``g % cp_size`` at local index ``g // cp_size``.
    After rank-order concatenation along ``dim`` (length ``N``), rank ``i``
    holds global positions ``i, i + cp_size, ... < N``. This handles divisible
    shards, evenly-padded physical shards (valid tokens pack at ``[:L]`` with
    padding trailing at ``[L:]``), and non-divisible tight shards (first
    ``N % cp_size`` ranks hold one extra token each).
    """
    if cp_size <= 0:
        raise ValueError(f"cp_size must be > 0, got {cp_size}")

    names: tuple[Optional[str], ...] = get_dim_names(tensor)
    stripped: torch.Tensor = without_dim_names(tensor)

    total: int = stripped.shape[dim]
    if total == 0 or cp_size == 1:
        result: torch.Tensor = stripped.clone()
    else:
        positions: torch.Tensor = torch.cat(
            [
                torch.arange(
                    i,
                    max(i, total),
                    cp_size,
                    dtype=torch.long,
                    device=stripped.device,
                )
                for i in range(cp_size)
            ]
        )
        order: torch.Tensor = torch.argsort(positions)
        result = stripped.index_select(dim, order)

    if names[0] is not None:
        result = apply_dim_names(result, list(names))
    return result
