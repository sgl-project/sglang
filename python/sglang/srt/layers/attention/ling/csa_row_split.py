"""Split prefill query rows across attention TP ranks.

Rank r scores rows r, r + tp, ... against its full compressed key cache.
Ranks gather token IDs or exchange complete block IDs and expand them
locally. Smaller projection GEMMs may change floating-point rounding.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence, Tuple

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.device import is_cuda

if TYPE_CHECKING:
    from sglang.srt.layers.attention.ling.csa_metadata import LingCSAIndexerMetadata


class LingCSARowSplit(msgspec.Struct, frozen=True):
    """This rank's share of one extend forward, reused by every CSA layer."""

    size: int
    # [ceil((num_real_rows - rank) / size)] int64 global query rows rank,
    # rank + size, ... below the real (unpadded) extend row count.
    row_indices: torch.Tensor
    # visible_lengths / logical_offsets of the metadata at row_indices.
    visible_lengths: torch.Tensor
    logical_offsets: torch.Tensor
    # Per request, the [lo, hi) range of local rows it owns.
    request_bounds: Tuple[Tuple[int, int], ...]
    # Query rows of the forward, including TP/DP padding rows after the requests.
    num_out_rows: int

    @property
    def num_local_rows(self) -> int:
        """Per-rank row count of the all-gather; covers padded output rows."""
        return -(-self.num_out_rows // self.size)


def plan_ling_csa_row_split(
    metadata: LingCSAIndexerMetadata,
) -> Optional[LingCSARowSplit]:
    """Row split for this forward, or None to keep the full indexer.

    The decision reads only host-side batch shape, identical on every
    attention-TP rank, so all ranks agree on whether the all-gather runs.
    """
    if (
        metadata.is_decode
        or getattr(metadata, "is_target_verify", False)
        or not is_cuda()
        or not envs.SGLANG_ENABLE_LING_CSA_INDEXER_ROW_SPLIT.get()
        or torch.cuda.is_current_stream_capturing()
    ):
        # Target-verify rows are device-only (no extend CPU mirrors) and run
        # inside the decode CUDA graph; the prefill all-gather never applies.
        return None
    group = get_parallel().attn_tp_group
    size = group.world_size
    # Every rank must have at least one real query for the projection kernels.
    if size == 1 or sum(metadata.extend_lens_cpu) < size:
        return None
    config = metadata.config
    # The all-visible prefill selects without scoring; there is nothing to split.
    if metadata.max_seq_len <= config.token_budget:
        return None
    work = indexer_block_work(
        metadata.prefix_lens_cpu,
        metadata.extend_lens_cpu,
        metadata.active_request_mask_cpu,
        compress_ratio=config.compress_ratio,
    )
    if work < envs.SGLANG_LING_CSA_INDEXER_ROW_SPLIT_MIN_BLOCKS.get():
        return None
    return build_ling_csa_row_split(metadata, rank=group.rank_in_group, size=size)


def build_ling_csa_row_split(
    metadata: LingCSAIndexerMetadata, *, rank: int, size: int
) -> LingCSARowSplit:
    """Rank's share of an extend forward, with no eligibility checks."""
    row_indices = torch.arange(
        rank,
        sum(metadata.extend_lens_cpu),
        size,
        dtype=torch.int64,
        device=metadata.visible_lengths.device,
    )
    return LingCSARowSplit(
        size=size,
        row_indices=row_indices,
        visible_lengths=metadata.visible_lengths[row_indices],
        logical_offsets=metadata.logical_offsets[row_indices],
        request_bounds=local_request_bounds(
            metadata.extend_lens_cpu, rank=rank, size=size
        ),
        num_out_rows=metadata.visible_lengths.numel(),
    )


def indexer_block_work(
    prefix_lens: Sequence[int],
    extend_lens: Sequence[int],
    active: Sequence[bool],
    *,
    compress_ratio: int,
) -> int:
    """Upper bound of the block logits work: rows times the request's blocks."""
    return sum(
        length * ((prefix + length) // compress_ratio)
        for prefix, length, enabled in zip(prefix_lens, extend_lens, active)
        if enabled
    )


def gather_row_split_blocks(local, visible, size, ratio, index_width):
    """Communicate complete logical block IDs; physical addresses never leave a rank."""
    from sglang.kernels.ops.attention.ling.csa_block_gather import (
        expand_rank_major_blocks,
    )

    gathered = local.new_empty((size * local.shape[0], local.shape[1]))
    get_parallel().attn_tp_group.all_gather_into_tensor(gathered, local)
    return expand_rank_major_blocks(gathered, visible, size, ratio, index_width)


def local_request_bounds(
    extend_lens: Sequence[int], *, rank: int, size: int
) -> Tuple[Tuple[int, int], ...]:
    """[lo, hi) of this rank's local rows inside each request's global rows.

    Local row j is global row rank + j * size, so the local rows below a global
    boundary c number ceil((c - rank) / size); requests with no local row get an
    empty range.
    """
    bounds, boundary, lo = [], 0, 0
    for length in extend_lens:
        boundary += length
        hi = max((boundary - rank + size - 1) // size, 0)
        bounds.append((lo, hi))
        lo = hi
    return tuple(bounds)


def gather_row_split_topk(
    local_topk: torch.Tensor, *, size: int, num_out_rows: int
) -> torch.Tensor:
    """Reassemble [num_out_rows, topk] from every rank's interleaved rows.

    local_topk is [ceil(num_out_rows / size), topk]; its row j is global row
    rank + j * size, and rows at or past the real extend count hold -1.
    """
    num_local_rows, topk = local_topk.shape
    gathered = local_topk.new_empty((size * num_local_rows, topk))
    get_parallel().attn_tp_group.all_gather_into_tensor(gathered, local_topk)
    out = torch.empty_like(gathered)
    # gathered is rank-major; out puts rank r's row j at global row j * size + r.
    out.view(num_local_rows, size, topk).copy_(
        gathered.view(size, num_local_rows, topk).transpose(0, 1)
    )
    return out[:num_out_rows]
