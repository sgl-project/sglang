"""The top-k selections of the V4.1 index layers under ``--dsa-topk-backend``.

flashinfer runs every selection through FlashInfer's fused page-table transform (``top_k``
for torch-scored rows) under SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC and
SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK. FlashInfer breaks ties by score column, so every
caller lays its columns out in logical order: positions, block ids, or ascending
candidate blocks. sgl-kernel keeps DeepSelect, top-k v2 and the bf16 sparse kernel.
torch shares the V4.1 sgl-kernel selections and their CUDA routing plans."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    amax_block_keys,
    amax_topk_blocks,
)
from sglang.kernels.ops.attention.dsv4.candidate_table import CANDIDATE_BLOCK_SIZE
from sglang.kernels.ops.attention.dsv4.topk import (
    topk_transform_paged_aot,
    topk_transform_paged_v2,
    topk_transform_ragged_v2,
    topk_transform_sparse,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    _flashinfer_tie_break_value,
)
from sglang.srt.layers.attention.dsv4.indexer import (
    topk_transform_flashinfer_fused,
    topk_transform_paged_bf16,
)


class TopKSelector:
    """Selections are int32, ``-1`` padded and unordered, written into contiguous
    outputs with one row per score row."""

    def __init__(
        self,
        backend: DSATopKBackend,
        device: Optional[Union[torch.device, str]] = None,
    ) -> None:
        if backend.is_sgl_kernel() or backend.is_torch():
            self.backend = DSATopKBackend.SGL_KERNEL
        elif backend.is_flashinfer():
            self.backend = DSATopKBackend.FLASHINFER
        else:
            raise ValueError(f"Unsupported {backend = } for the V4.1 index-layer top-k")
        # FlashInfer's CUB top-k scratch is one buffer per device, so two of its
        # selections must not run on different streams at once.
        self.can_overlap_streams = self.backend.is_sgl_kernel()
        # Only sgl-kernel's paged top-k v2 consumes a precomputed routing plan.
        self.needs_topk_plan = self.backend.is_sgl_kernel()
        # Persistent 1x1 zero page table for FlashInfer position-only selections,
        # expanded to [rows, 1] with stride (0, 1) so no copy is allocated per call.
        self._zero_page: Optional[torch.Tensor] = (
            torch.zeros((1, 1), dtype=torch.int32, device=device or "cuda")
            if self.backend.is_flashinfer()
            else None
        )

    def dense(
        self, scores: torch.Tensor, k: int, *, sorted: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(values, int64 indices)`` over the last dim of torch-scored rows."""
        if self.backend.is_sgl_kernel():
            return scores.topk(k, dim=-1, sorted=sorted)
        if scores.shape[0] == 0 or k == 0:
            return (
                scores.new_empty(scores.shape[0], k),
                scores.new_empty((scores.shape[0], k), dtype=torch.int64),
            )
        import flashinfer

        # FlashInfer's graph-safe CUB path cannot sort, and it is the only graph-safe
        # path on GPUs without FilteredTopK's 128 KiB of shared memory (SM120).
        values, indices = flashinfer.top_k(
            scores.contiguous(),
            k,
            sorted=False,
            deterministic=envs.SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC.get(),
            tie_break=_flashinfer_tie_break_value(),
            dsa_graph_safe=True,
        )
        if sorted:
            values, order = values.sort(dim=-1, descending=True)
            indices = indices.gather(-1, order)
        return values, indices

    def ragged(
        self,
        scores: torch.Tensor,
        lens: torch.Tensor,
        *,
        out: torch.Tensor,
        offsets: Optional[torch.Tensor] = None,
    ) -> None:
        """Each row's top-k among its first ``lens`` columns, plus ``offsets``."""
        if self.backend.is_sgl_kernel():
            _sgl_kernel_ragged(scores, lens, out=out, offsets=offsets)
            return
        self._positions(scores, lens, out)
        if offsets is not None:
            invalid = out < 0
            out.add_(offsets.to(torch.int32)[:, None]).masked_fill_(invalid, -1)

    def raw(
        self,
        scores: torch.Tensor,
        lens: torch.Tensor,
        *,
        out: torch.Tensor,
        plan: Optional[torch.Tensor],
        deterministic: bool = False,
    ) -> None:
        """Each row's top-k positions among its first ``lens`` columns; ``plan``, the
        top-k v2 plan of ``lens``, is read by sgl-kernel only."""
        if self.backend.is_sgl_kernel():
            assert plan is not None, "sgl-kernel raw top-k needs the top-k v2 plan"
            topk_transform_paged_v2(
                scores, lens, None, out, 1, plan, deterministic=deterministic
            )
            return
        self._positions(scores, lens, out)

    def zero_offsets(self, lens: torch.Tensor) -> Optional[torch.Tensor]:
        """Batch-level zero offsets reused across prefill tiles for sgl-kernel's
        fp32 ragged top-k; None under FlashInfer, which skips offset addition."""
        return torch.zeros_like(lens) if self.backend.is_sgl_kernel() else None

    def amax_blocks(
        self,
        logits: torch.Tensor,
        seq_lens: torch.Tensor,
        nblocks: torch.Tensor,
        topk_blocks: int,
        *,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """``[rows, topk_blocks]`` ids of the blocks of 8 with the largest maxima among
        each row's first ``seq_lens`` positions, the newest block always kept."""
        if self.backend.is_sgl_kernel():
            return amax_topk_blocks(
                logits,
                seq_lens,
                nblocks,
                topk_blocks,
                deterministic=deterministic,
            )
        blocks = torch.empty(
            (logits.shape[0], topk_blocks), dtype=torch.int32, device=logits.device
        )
        self.amax_blocks_ragged(logits, seq_lens, nblocks, out=blocks)
        return blocks

    def amax_blocks_ragged(
        self,
        logits: torch.Tensor,
        seq_lens: torch.Tensor,
        nblocks: torch.Tensor,
        *,
        out: torch.Tensor,
        offsets: Optional[torch.Tensor] = None,
    ) -> None:
        """Write each row's top size-8 block ids into ``out`` without a top-k v2 plan
        (prefill tiles); ``offsets`` is an optional zero buffer for sgl-kernel."""
        if self.backend.is_sgl_kernel():
            keys = amax_block_keys(logits, seq_lens)
            self.ragged(keys, nblocks, out=out, offsets=offsets)
            return
        keys = amax_block_keys(logits, seq_lens, out_dtype=logits.dtype)
        self._positions(keys, nblocks, out)

    def paged_from_metadata(
        self,
        logits: torch.Tensor,
        metadata,
        out: torch.Tensor,
        *,
        rows: Optional[slice] = None,
        plan: Optional[torch.Tensor] = None,
    ) -> None:
        """Pool slots into ``out``; ``metadata`` is a ``PagedIndexerMetadata`` and
        ``plan`` a row chunk's top-k v2 plan."""
        seq_lens, page_table = metadata.compressed_seq_lens, metadata.page_table
        if rows is not None:
            seq_lens, page_table, out = seq_lens[rows], page_table[rows], out[rows]
        page_size = metadata.compressed_page_size
        if self.backend.is_sgl_kernel():
            if logits.dtype == torch.bfloat16:
                topk_transform_paged_bf16(logits, seq_lens, page_table, out, page_size)
            elif metadata.use_topk_v2:
                if rows is None:
                    plan = metadata.topk_metadata
                assert plan is not None, "missing top-k v2 plan for paged rows"
                topk_transform_paged_v2(
                    logits, seq_lens, page_table, out, page_size, plan
                )
            else:
                topk_transform_paged_aot(logits, seq_lens, page_table, out, page_size)
            return
        self._paged(logits, seq_lens, page_table, out, page_size)

    def sparse(
        self,
        logits: torch.Tensor,
        valid_lens: torch.Tensor,
        outputs: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """Top-k of each row of the bf16 sparse ``logits`` within its first
        ``valid_lens`` columns, into every ``(blocks, out)`` pair: column ``j`` as
        ``blocks[b, j // 8] * 8 + j % 8``. Under FlashInfer one selection feeds them all."""
        if self.backend.is_sgl_kernel():
            for blocks, out in outputs:
                topk_transform_sparse(logits, valid_lens, blocks, out)
            return
        (blocks, out), *rest = outputs
        columns = torch.empty_like(out) if rest else None
        self._paged(
            logits,
            valid_lens,
            blocks,
            out,
            CANDIDATE_BLOCK_SIZE,
            out_raw_indices=columns,
        )
        for blocks, out in rest:
            _through_table(columns, blocks, CANDIDATE_BLOCK_SIZE, out=out)

    def order_candidates(self, blocks: torch.Tensor) -> torch.Tensor:
        """Published candidate block ids in the order a consumer lays out its columns:
        ascending for FlashInfer, whose index tie-break then follows positions."""
        if self.backend.is_sgl_kernel() or blocks.shape[-1] <= 1:
            return blocks
        padding = torch.iinfo(blocks.dtype).max
        ordered = torch.where(blocks < 0, padding, blocks).sort(dim=-1).values
        return ordered.masked_fill_(ordered == padding, -1)

    def _positions(
        self, scores: torch.Tensor, lens: torch.Tensor, out: torch.Tensor
    ) -> None:
        # One zero page spanning the row makes the paged transform emit positions; unlike
        # FlashInfer's ragged transform it reads DeepGEMM's padded score rows in place.
        rows, width = scores.shape
        page_size = 1 << max(width - 1, 0).bit_length()
        assert self._zero_page is not None
        self._paged(scores, lens, self._zero_page.expand(rows, 1), out, page_size)

    def _paged(
        self,
        scores: torch.Tensor,
        lens: torch.Tensor,
        page_table: torch.Tensor,
        out: torch.Tensor,
        page_size: int,
        *,
        out_raw_indices: Optional[torch.Tensor] = None,
    ) -> None:
        if scores.shape[0] == 0 or out.shape[1] == 0:
            return
        if scores.shape[1] == 0:
            out.fill_(-1)
            if out_raw_indices is not None:
                out_raw_indices.fill_(-1)
            return
        topk_transform_flashinfer_fused(
            scores,
            lens.reshape(-1).to(torch.int32),
            page_table,
            out,
            page_size,
            out_raw_indices=out_raw_indices,
        )


def _sgl_kernel_ragged(
    scores: torch.Tensor,
    lens: torch.Tensor,
    *,
    out: torch.Tensor,
    offsets: Optional[torch.Tensor] = None,
) -> None:
    """DeepSelect for bf16 scores, top-k v2 for fp32."""
    if scores.dtype == torch.bfloat16:
        from sglang.kernels.ops.attention.deep_select import topk

        topk(
            scores,
            out.shape[1],
            end=lens,
            output_idx=out,
            output_idx_offset=offsets,
            idx_oob_fill_value=-1,
        )
        return
    if offsets is None:
        offsets = torch.zeros_like(lens)
    topk_transform_ragged_v2(scores, lens, out_offsets=offsets, out_indices=out)


def _through_table(
    columns: torch.Tensor,
    table: torch.Tensor,
    page_size: int,
    *,
    out: torch.Tensor,
) -> None:
    """Write column ``j`` as ``table[b, j // page_size] * page_size + j % page_size``
    into ``out``; ``-1`` stays ``-1``."""
    if out.numel() == 0:
        return
    if table.shape[1] == 0:
        out.fill_(-1)
        return
    torch.gather(table, 1, (columns.clamp_min(0) // page_size).long(), out=out)
    out.mul_(page_size).add_(columns % page_size).masked_fill_(columns < 0, -1)
