from __future__ import annotations

from enum import Enum, IntEnum, auto
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

import torch

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_spec
from sglang.srt.utils import is_cuda, is_gfx95_supported, is_gfx942_supported, is_hip

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

_is_hip = is_hip()

_FLASHINFER_TIE_BREAK_VALUES = {
    "small": 1,
    "large": 2,
}


def _sort_valid_indices(indices: torch.Tensor) -> torch.Tensor:
    sentinel = torch.iinfo(indices.dtype).max
    out = indices.masked_fill(indices < 0, sentinel).sort(dim=-1).values
    return out.masked_fill(out == sentinel, -1)


class TopkTransformMethod(IntEnum):
    # Transform topk indices to indices to the page table (page_size = 1)
    PAGED = auto()
    # Transform topk indices to indices to ragged kv (non-paged)
    RAGGED = auto()


class DSATopKBackend(Enum):
    SGL_KERNEL = "sgl-kernel"
    TORCH = "torch"
    FLASHINFER = "flashinfer"

    @classmethod
    def resolve(cls, model_runner: ModelRunner) -> DSATopKBackend:
        """Resolve the DSA top-k backend for one model runner.

        ``--dsa-topk-backend`` selects the target backend, while
        ``--speculative-dsa-topk-backend`` independently selects the draft.
        """
        if model_runner.is_draft_worker:
            return cls(get_spec().speculative_dsa_topk_backend)
        return cls(get_exec().kernel.dsa_topk_backend)

    def is_sgl_kernel(self) -> bool:
        return self == DSATopKBackend.SGL_KERNEL

    def is_torch(self) -> bool:
        return self == DSATopKBackend.TORCH

    def is_flashinfer(self) -> bool:
        return self == DSATopKBackend.FLASHINFER

    def should_use_topk_v2(self) -> bool:
        return self.is_sgl_kernel() and envs.SGLANG_OPT_USE_TOPK_V2.get()

    def topk_func(
        self,
        score: torch.Tensor,
        lengths: torch.Tensor,
        topk: int,
        row_starts: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.should_use_topk_v2():
            return topk_unfused_v2(score, lengths, topk, row_starts)
        if self.is_sgl_kernel():
            from sgl_kernel import fast_topk_v2

            return fast_topk_v2(score, lengths, topk, row_starts=row_starts)
        if self.is_torch():
            return _topk_unfused(
                score,
                lengths,
                topk,
                row_starts=row_starts,
                topk_op=torch.topk,
                topk_op_kwargs={"dim": -1},
            )
        if self.is_flashinfer():
            import flashinfer

            return _topk_unfused(
                score,
                lengths,
                topk,
                row_starts=row_starts,
                topk_op=flashinfer.top_k,
                topk_op_kwargs={
                    "sorted": False,
                    "deterministic": envs.SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC.get(),
                    "tie_break": _flashinfer_tie_break_value(),
                    "dsa_graph_safe": True,
                },
            )
        raise RuntimeError(f"Unsupported {self = }.")

    def topk_transform(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        topk: int,
        topk_transform_method: TopkTransformMethod,
        attn_metadata,
        cu_seqlens_q_topk: Optional[torch.Tensor] = None,
        topk_indices_offset: Optional[torch.Tensor] = None,
        row_starts: Optional[torch.Tensor] = None,
        batch_idx_list: Optional[List[int]] = None,
        force_unfused_topk: bool = False,
    ) -> torch.Tensor:
        return self.topk_transform_with_positions(
            logits=logits,
            lengths=lengths,
            topk=topk,
            topk_transform_method=topk_transform_method,
            attn_metadata=attn_metadata,
            cu_seqlens_q_topk=cu_seqlens_q_topk,
            topk_indices_offset=topk_indices_offset,
            row_starts=row_starts,
            batch_idx_list=batch_idx_list,
            force_unfused_topk=force_unfused_topk,
            want_positions=False,
        )[0]

    def topk_transform_with_positions(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        topk: int,
        topk_transform_method: TopkTransformMethod,
        attn_metadata,
        cu_seqlens_q_topk: Optional[torch.Tensor] = None,
        topk_indices_offset: Optional[torch.Tensor] = None,
        row_starts: Optional[torch.Tensor] = None,
        batch_idx_list: Optional[List[int]] = None,
        force_unfused_topk: bool = False,
        want_positions: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """topk_transform, plus the selection as positions in each row's own window.

        Both outputs come from one selection, including ties at the cutoff.
        """
        if not envs.SGLANG_DSA_FUSE_TOPK.get() or force_unfused_topk:
            positions = self.topk_func(logits, lengths, topk, row_starts=row_starts)
            return positions, positions

        # Ahead of v2 and independent of it: ROCm turns v2 off for DSA by default,
        # and real_page_table is always built on ROCm (only CUDA drops page_table_1).
        if (
            self.is_sgl_kernel()
            and topk_transform_method == TopkTransformMethod.PAGED
            and row_starts is None
            and batch_idx_list is None
            and lengths.shape[0]
            == logits.shape[0]
            == attn_metadata.real_page_table.shape[0]
            and _use_triton_topk(logits, topk)
        ):
            from sglang.kernels.ops.attention.dsa.triton_topk_transform import (
                topk_transform_paged_triton,
            )

            page_table = attn_metadata.real_page_table
            page_size = attn_metadata.page_size
            # This selector has only one output. An identity page table gives
            # the selected positions to capture and map without breaking ties twice.
            table = (
                torch.arange(
                    page_table.shape[1], dtype=torch.int32, device=logits.device
                ).expand_as(page_table)
                if want_positions
                else page_table
            )
            result = topk_transform_paged_triton(
                logits, lengths, table, page_size, topk
            )
            if want_positions:
                slots = _positions_to_page_indices(result, page_table, page_size, None)
                return slots, result
            return result, None

        # Decode-shaped PAGED top-k for the SGL backend (plain decode AND spec
        # verify / draft-extend, whose expanded rows match the same shape) routes
        # to the DeepSeek-V4 top-k v2 JIT kernel. It fuses top-k selection and the
        # page-table transform in one launch and consumes the indexer's own
        # page_size>=1 table directly, so no page_size=1 table is materialized.
        # Shared by DeepSeek-V3.2 and GLM DSA.
        # This is a deterministic dispatch on the work shape, not a best-effort
        # attempt: the fused-decode CUDA graph drops the page_size=1 table for
        # exactly this case (see dsa_drop_wide_page_table), so once the shape
        # matches we commit to v2 and never silently fall back to the legacy
        # page_size=1 path from here.
        if (
            self.should_use_topk_v2()
            and topk_transform_method == TopkTransformMethod.PAGED
            and row_starts is None
            and batch_idx_list is None
            and 0 < topk <= 2048
            and lengths.shape[0]
            == logits.shape[0]
            == attn_metadata.real_page_table.shape[0]
        ):
            return _topk_transform_v2_paged(
                logits, lengths, topk, attn_metadata, want_positions=want_positions
            )

        # Extend-shaped RAGGED top-k for the SGL backend routes to the same v2
        # kernel through its ragged entry point: no page table (the columns are
        # already flattened-KV positions), no plan (prefill has enough rows that
        # the cluster path never applies), just a per-row window and an additive
        # output transform. `batch_idx_list` is not None only on the prefill-CP
        # path, whose `topk_indices_offset` is built from cu_seqlens_q rather
        # than the KV bases -- leave that one on the legacy kernel.
        if (
            self.should_use_topk_v2()
            and topk_transform_method == TopkTransformMethod.RAGGED
            and topk_indices_offset is not None
            and batch_idx_list is None
            and 0 < topk <= 2048
            and lengths.shape[0] == logits.shape[0] == topk_indices_offset.shape[0]
        ):
            result = _topk_transform_v2_ragged(
                logits, lengths, topk, topk_indices_offset, row_starts
            )
            return _ragged_output(result, topk_indices_offset, want_positions)

        # Packed PAGED extend (DSA prefill with a paged-KV prefill backend, e.g.
        # trtllm with an fp8 KV cache): exact in the default top-k mode, where the
        # legacy fused transform truncates the threshold bin. Unsupported shapes
        # fall back off CUDA and raise on it.
        # The row -> request map is `token_to_batch_idx` for a whole-forward call
        # (a prefill-CP shard's own token rows included) and the chunk's own
        # `batch_idx_list` when the indexer split the logits.
        if batch_idx_list is None:
            row_to_batch = attn_metadata.token_to_batch_idx
        elif isinstance(batch_idx_list, torch.Tensor):
            row_to_batch = batch_idx_list
        else:
            # A Python list selects requests, not rows: leave it on legacy.
            row_to_batch = None
        if (
            self.should_use_topk_v2()
            and topk_transform_method == TopkTransformMethod.PAGED
            and 0 < topk <= 2048
            and lengths.shape[0] == logits.shape[0]
            and logits.dtype == torch.float32
            and logits.stride(1) == 1
            and logits.stride(0) % 4 == 0
            and row_starts is not None
            and row_to_batch is not None
            and row_to_batch.shape[0] == logits.shape[0]
        ):
            if want_positions:
                # The packed kernel reports no positions: run its selection
                # through the ragged entry point and map the pages here.
                row_starts = row_starts.to(torch.int32)
                positions = _topk_transform_v2_ragged(
                    logits, lengths, topk, torch.zeros_like(row_starts), row_starts
                )
                result = _positions_to_page_indices(
                    positions=positions,
                    page_table=attn_metadata.real_page_table,
                    page_size=attn_metadata.page_size,
                    row_to_batch=row_to_batch,
                )
                return result, positions
            result = _topk_transform_v2_packed(
                logits,
                lengths,
                topk,
                attn_metadata,
                row_starts=row_starts,
                row_to_batch=row_to_batch,
            )
            return result, None

        if self.is_sgl_kernel() and is_cuda():
            # CUDA has no legacy fallback: every DSA top-k shape takes a v2 entry point.
            raise RuntimeError(
                f"No top-k v2 entry point takes this {topk_transform_method.name} "
                f"call: {logits.dtype=} {tuple(logits.shape)=} {logits.stride()=} "
                f"{tuple(lengths.shape)=} {topk=} row_starts={row_starts is not None} "
                f"batch_idx_list={type(batch_idx_list).__name__} "
                f"offset={topk_indices_offset is not None}"
            )

        # The legacy transforms below read attn_metadata.page_table_1 (page_size=1),
        # which is always present here: the fold only drops it for the decode case
        # dispatched to v2 above.
        assert attn_metadata.page_table_1 is not None
        if self.is_sgl_kernel():
            from sgl_kernel import (
                fast_topk_transform_fused,
                fast_topk_transform_ragged_fused,
            )

            if topk_transform_method == TopkTransformMethod.PAGED:
                if want_positions:
                    positions = self.topk_func(
                        logits, lengths, topk, row_starts=row_starts
                    )
                    rows = row_to_batch
                    if rows is None or rows.shape[0] != logits.shape[0]:
                        rows = _paged_batch_indices(
                            row_starts,
                            cu_seqlens_q_topk,
                            batch_idx_list,
                            logits.device,
                            logits.shape[0],
                        )
                    return _positions_to_page_indices(
                        positions, attn_metadata.page_table_1, 1, rows
                    ), positions
                page_table_size_1 = (
                    attn_metadata.page_table_1[batch_idx_list]
                    if batch_idx_list is not None
                    else attn_metadata.page_table_1
                )
                result = fast_topk_transform_fused(
                    score=logits,
                    lengths=lengths,
                    page_table_size_1=page_table_size_1,
                    cu_seqlens_q=cu_seqlens_q_topk,
                    topk=topk,
                    row_starts=row_starts,
                )
                return result, None
            if topk_transform_method == TopkTransformMethod.RAGGED:
                if topk_indices_offset is None:
                    raise RuntimeError(
                        "RAGGED topk_transform requires topk_indices_offset; "
                        "expected extend-without-speculative metadata."
                    )
                result = fast_topk_transform_ragged_fused(
                    score=logits,
                    lengths=lengths,
                    topk_indices_offset=topk_indices_offset,
                    topk=topk,
                    row_starts=row_starts,
                )
                return _ragged_output(result, topk_indices_offset, want_positions)
            raise RuntimeError(f"Unsupported {topk_transform_method = }.")

        if self.is_flashinfer():
            import flashinfer

            if topk_transform_method == TopkTransformMethod.PAGED:
                row_to_batch, page_table_row_starts = _build_flashinfer_paged_args(
                    attn_metadata=attn_metadata,
                    row_starts=row_starts,
                    cu_seqlens_q_topk=cu_seqlens_q_topk,
                    batch_idx_list=batch_idx_list,
                    device=logits.device,
                    num_rows=logits.shape[0],
                )
                positions = (
                    logits.new_empty((logits.shape[0], topk), dtype=torch.int32)
                    if want_positions
                    else None
                )
                result = flashinfer.top_k_page_table_transform(
                    logits.contiguous(),
                    attn_metadata.page_table_1.contiguous(),
                    lengths.contiguous(),
                    topk,
                    row_to_batch=row_to_batch,
                    deterministic=envs.SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC.get(),
                    tie_break=_flashinfer_tie_break_value(),
                    dsa_graph_safe=True,
                    row_starts=row_starts,
                    page_table_row_starts=page_table_row_starts,
                    out_raw_indices=positions,
                )
                return result, positions
            if topk_transform_method == TopkTransformMethod.RAGGED:
                if topk_indices_offset is None:
                    raise RuntimeError(
                        "RAGGED topk_transform requires topk_indices_offset; "
                        "expected extend-without-speculative metadata."
                    )
                result = flashinfer.top_k_ragged_transform(
                    logits.contiguous(),
                    topk_indices_offset.contiguous(),
                    lengths.contiguous(),
                    topk,
                    deterministic=envs.SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC.get(),
                    tie_break=_flashinfer_tie_break_value(),
                    dsa_graph_safe=True,
                    row_starts=row_starts,
                )
                return _ragged_output(result, topk_indices_offset, want_positions)
            raise RuntimeError(f"Unsupported {topk_transform_method = }.")

        raise RuntimeError(f"Unsupported {self = } for SGLANG_DSA_FUSE_TOPK.")


def topk_unfused_v2(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Select row-local indices for DSA and QSA. The scorer supplies aligned
    rows and must not reuse logits after the ragged transform."""
    lengths = lengths.to(torch.int32)
    return _topk_transform_v2_ragged(
        logits,
        lengths,
        topk,
        torch.zeros_like(lengths),
        None if row_starts is None else row_starts.to(torch.int32),
    )


def _topk_unfused(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
    topk_op: Callable[..., Tuple[torch.Tensor, torch.Tensor]] = torch.topk,
    topk_op_kwargs: Optional[Dict[str, object]] = None,
) -> torch.Tensor:
    batch_size, max_score_len = score.shape
    topk_indices = score.new_full((batch_size, topk), -1, dtype=torch.int32)
    if batch_size == 0 or topk == 0 or max_score_len == 0:
        return topk_indices

    if row_starts is None:
        row_starts = torch.zeros_like(lengths, dtype=torch.int32, device=score.device)
    else:
        row_starts = row_starts.to(dtype=torch.int32, device=score.device)
    lengths = lengths.to(dtype=torch.int32, device=score.device)

    col_indices = torch.arange(max_score_len, dtype=torch.int32, device=score.device)
    col_indices = col_indices.unsqueeze(0)
    row_starts_unsqueezed = row_starts.unsqueeze(1)
    row_ends_unsqueezed = (row_starts + lengths).unsqueeze(1)
    valid_mask = (col_indices >= row_starts_unsqueezed) & (
        col_indices < row_ends_unsqueezed
    )

    masked_logits = score.masked_fill(~valid_mask, float("-inf"))
    valid_topk = min(topk, max_score_len)
    topk_kwargs = topk_op_kwargs or {}
    topk_scores, topk_col_indices = topk_op(masked_logits, valid_topk, **topk_kwargs)
    topk_local_indices = topk_col_indices.to(torch.int32) - row_starts_unsqueezed
    topk_local_indices = topk_local_indices.masked_fill(
        topk_scores == float("-inf"), -1
    )
    topk_indices[:, :valid_topk] = topk_local_indices

    return topk_indices


def _use_triton_topk(logits: torch.Tensor, topk: int) -> bool:
    """SGLANG_DSA_TOPK_TRITON (ROCm): the single-pass selector for decode-shaped
    PAGED rows; see kernels/ops/attention/dsa/triton_topk_transform.py."""
    if not _is_hip or not envs.SGLANG_DSA_TOPK_TRITON.get():
        return False
    # The collector hard-codes wave64 layouts and CDNA3/CDNA4 buffer ops.
    if not (is_gfx942_supported() or is_gfx95_supported()):
        return False

    from sglang.kernels.ops.attention.dsa.triton_topk_transform import MAX_ROWS

    return (
        0 < logits.shape[0] <= MAX_ROWS
        and logits.dtype == torch.float32
        and logits.stride(1) == 1
        and logits.shape[1] % 4 == 0  # collect's tail vector must stay in the row
        and logits.shape[0] * logits.stride(0) * 4 < 2**31
        and 0 < topk <= 2048
        and topk & (topk - 1) == 0  # the selector's output tile is tl.arange(0, topk)
    )


def _topk_transform_v2_paged(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    attn_metadata,
    want_positions: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Fused top-k + page-table transform via the DeepSeek-V4 v2 JIT kernel.

    Returns the transformed page indices ``(num_rows, topk)`` int32 (physical
    page_size=1 KV slots, ``-1`` padded) -- identical in meaning to
    ``fast_topk_transform_fused`` / ``flashinfer.top_k_page_table_transform`` --
    and, with ``want_positions``, the selected positions the kernel wrote
    alongside them.
    The kernel selects, per row, the top-k of ``logits[row, :lengths[row]]`` and
    maps each selected position ``p`` through the page table as
    ``real_page_table[row, p // page_size] * page_size + (p % page_size)``. Feeding
    it the indexer's compact ``real_page_table`` (page_size = pool page size,
    typically 64) yields the same physical slots as gathering the page_size=1
    table, without materializing that wide table.

    For DSA extend's packed batch-global scores see
    :func:`_topk_transform_v2_packed`.

    This is a committed contract, not a best-effort path: ``topk_transform`` routes
    here only for the decode-shaped PAGED case, and the fused-decode CUDA graph
    drops the page_size=1 table for exactly this case (see
    ``dsa_drop_wide_page_table``). The preconditions below are therefore
    invariants the caller must uphold -- they assert (raise) on violation rather
    than fall back to the slow legacy path (which may not even have a page_size=1
    table to fall back to) or silently paper over bad input (padding, recomputing
    the plan) at the cost of the performance this path exists to deliver.

    ``lengths`` entries must be NON-NEGATIVE: the kernel reads them as
    ``uint32_t``, so a negative row length (DP-padded / idle-companion rows)
    reinterprets as ~4e9 tokens and illegal-addresses. Metadata producers clamp
    padded rows to 0 (see ``fused_dsa_draft_extend_metadata`` /
    ``seqlens_expand_kernel``); 0 takes the trivial all-(-1) output path.
    """
    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_paged_v2

    num_rows = logits.shape[0]

    # The indexer (DeepGEMM) emits fp32 scores with unit row stride and a 16B-aligned
    # row stride (a multiple of 4), which is exactly the kernel's ABI (it checks
    # score_stride % 4 == 0 with strides {S, 1}). This holds even though the scores
    # may be a padded view (stride(0) > width, so not `is_contiguous()`); assert the
    # real requirement rather than force a contiguous copy of the wide score buffer.
    assert (
        logits.dtype == torch.float32
        and logits.stride(1) == 1
        and logits.stride(0) % 4 == 0
    ), (
        f"v2 top-k expects fp32 scores with unit row stride and 16B-aligned score_stride, got {logits.dtype=} {logits.stride()=}"
    )
    assert 0 < topk <= 2048, f"v2 top-k supports 0 < topk <= 2048, got {topk=}"

    page_table = attn_metadata.real_page_table

    # The plan is preprocessed once per forward (DSAMetadata.topk_v2_plan,
    # refreshed in-place under CUDA graph) and reused across layers. A missing or
    # mismatched plan means the caller skipped that preprocessing -- fail loudly
    # rather than silently recompute it per layer.
    plan = attn_metadata.topk_v2_plan
    assert plan is not None and plan.shape[0] == num_rows + 1, (
        "topk_v2_plan must be preprocessed per forward (see DSAMetadata.topk_v2_plan)"
    )

    page_size = attn_metadata.page_size
    out = logits.new_empty((num_rows, topk), dtype=torch.int32)
    deterministic = is_batch_invariant_mode_enabled()
    raw = torch.empty_like(out) if want_positions or deterministic else None
    topk_transform_paged_v2(
        logits,
        lengths,
        page_table,
        out,
        page_size,
        plan,
        out_raw_indices=raw,
        deterministic=deterministic,
    )
    if deterministic:
        order = raw.masked_fill(raw < 0, torch.iinfo(raw.dtype).max).argsort(dim=-1)
        out = out.gather(-1, order)
        if want_positions:
            raw = raw.gather(-1, order)
    return out, raw if want_positions else None


def _topk_transform_v2_packed(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    attn_metadata,
    row_starts: torch.Tensor,
    row_to_batch: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused packed-row top-k + page-table transform (DSA extend prefill).

    Same output contract as :func:`_topk_transform_v2_paged` -- ``(num_rows,
    topk)`` int32 physical KV slots, ``-1`` padded -- but the scores are packed:
    row ``i`` owns the window at ``row_starts[i]`` of one batch-global buffer and
    maps through page-table row ``row_to_batch[i]`` (prefill expands one request
    into many query-token rows). Selected indices stay row-local.

    Being a prefill-only path it dispatches per row inside the kernel, so unlike
    the paged entry point it needs no ``topk_v2_plan``.

    NOTE: ``logits`` is MODIFIED IN PLACE (the <= 3 columns ahead of each window
    are masked); the caller must not reuse it. ``lengths`` must be NON-NEGATIVE,
    for the same reason as in :func:`_topk_transform_v2_paged`.
    """
    from sglang.kernels.ops.attention.dsv4.topk import (
        topk_transform_packed_v2,
        topk_transform_ragged_v2,
    )

    num_rows = logits.shape[0]
    assert (
        logits.dtype == torch.float32
        and logits.stride(1) == 1
        and logits.stride(0) % 4 == 0
    ), (
        f"v2 top-k expects fp32 scores with unit row stride and 16B-aligned score_stride, got {logits.dtype=} {logits.stride()=}"
    )
    assert 0 < topk <= 2048, f"v2 top-k supports 0 < topk <= 2048, got {topk=}"

    out = logits.new_empty((num_rows, topk), dtype=torch.int32)
    if is_batch_invariant_mode_enabled():
        topk_transform_ragged_v2(
            logits,
            lengths,
            out_offsets=torch.zeros(num_rows, dtype=torch.int32, device=logits.device),
            out_indices=out,
            row_starts=row_starts.to(torch.int32),
            deterministic=True,
        )
        raw = _sort_valid_indices(out)
        pt = attn_metadata.real_page_table
        if pt.shape[1] == 0:
            return torch.full_like(raw, -1)
        req_rows = (
            torch.arange(num_rows, dtype=torch.int64, device=logits.device)
            if row_to_batch is None
            else row_to_batch.to(torch.int64)
        )
        pos = raw.clamp(min=0)
        page_size = attn_metadata.page_size
        slots = pt[req_rows.unsqueeze(1), pos // page_size] * page_size + (
            pos % page_size
        )
        return torch.where(raw >= 0, slots, -1)

    topk_transform_packed_v2(
        logits,
        lengths,
        attn_metadata.real_page_table,
        out,
        attn_metadata.page_size,
        row_starts=row_starts.to(torch.int32),
        row_to_batch=(None if row_to_batch is None else row_to_batch.to(torch.int32)),
    )
    return out


def _ragged_output(
    result: torch.Tensor, offsets: torch.Tensor, want_positions: bool
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    return result, ragged_topk_positions(result, offsets) if want_positions else None


def ragged_topk_positions(
    indices: torch.Tensor, offsets: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Undo the per-row KV offset without shifting the -1 padding sentinel."""
    positions = torch.sub(indices, offsets[:, None], out=out)
    # Offsets are nonnegative, so padding becomes <= -1 and valid positions >= 0.
    return positions.clamp_min_(-1)


def _positions_to_page_indices(
    positions: torch.Tensor,
    page_table: torch.Tensor,
    page_size: int,
    row_to_batch: Optional[torch.Tensor],
) -> torch.Tensor:
    """The page-table transform of the v2 paged and packed kernels: position p of
    row i maps to page_table[row_to_batch[i], p // page_size] * page_size +
    p % page_size, and -1 stays -1."""
    if positions.is_cuda:
        from sglang.kernels.ops.attention.dsa.transform_index import (
            transform_index_page_table_decode,
        )

        return transform_index_page_table_decode(
            page_table, positions, page_size=page_size, row_to_batch=row_to_batch
        )
    p = positions.clamp(min=0)
    if row_to_batch is None:
        pages = page_table.gather(1, (p // page_size).long())
    else:
        pages = page_table[row_to_batch[:, None], (p // page_size).long()]
    slots = pages * page_size + p % page_size
    return slots.masked_fill_(positions < 0, -1)


def _topk_transform_v2_ragged(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    topk_indices_offset: torch.Tensor,
    row_starts: Optional[torch.Tensor],
) -> torch.Tensor:
    """Fused ragged top-k via the DeepSeek-V4 v2 JIT kernel.

    ``logits`` is written in place: the kernel reads from a 16-byte-aligned base
    and masks the <= 3 columns that pulls in ahead of the window. Those columns
    belong to a preceding request of the same row, and the score buffer is dead
    after the top-k (see ``DSAIndexer._get_topk_ragged``).

    Preconditions match the paged helper: fp32 scores with unit row stride and a
    16B-aligned row stride (DeepGEMM's contiguous-KV output satisfies this by
    construction), int32 non-negative lengths, and ``0 < topk <= 2048``.
    """
    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2

    out = logits.new_empty((logits.shape[0], topk), dtype=torch.int32)
    topk_transform_ragged_v2(
        logits,
        lengths,
        out_offsets=topk_indices_offset,
        out_indices=out,
        row_starts=row_starts,
        deterministic=is_batch_invariant_mode_enabled(),
    )
    if is_batch_invariant_mode_enabled():
        return _sort_valid_indices(out)
    return out


def _paged_batch_indices(
    row_starts: Optional[torch.Tensor],
    cu_seqlens_q_topk: Optional[torch.Tensor],
    batch_idx_list: Optional[List[int]],
    device: torch.device,
    num_rows: int,
) -> Optional[torch.Tensor]:
    row_to_batch = (
        torch.as_tensor(batch_idx_list, dtype=torch.int32, device=device)
        if batch_idx_list is not None
        else None
    )

    # Both dynamic mappings contain one entry per logit row. Supplying the known
    # size avoids synchronizing CUDA to infer the sum of the repeat counts.
    if (
        row_to_batch is not None
        and cu_seqlens_q_topk is not None
        and row_to_batch.shape[0] != num_rows
    ):
        q_lens = (cu_seqlens_q_topk[1:] - cu_seqlens_q_topk[:-1]).to(
            dtype=torch.int32, device=device
        )
        row_to_batch = torch.repeat_interleave(
            row_to_batch, q_lens, output_size=num_rows
        )

    if row_to_batch is None and cu_seqlens_q_topk is not None:
        # Decode-like case (one query row per batch) does not need an explicit mapping.
        # Avoid dynamic tensor construction in this branch to keep CUDA graph capture safe.
        num_batches = cu_seqlens_q_topk.shape[0] - 1
        if not (row_starts is None and num_rows == num_batches):
            q_lens = (cu_seqlens_q_topk[1:] - cu_seqlens_q_topk[:-1]).to(
                dtype=torch.int32, device=device
            )
            row_to_batch = torch.repeat_interleave(
                torch.arange(q_lens.shape[0], dtype=torch.int32, device=device),
                q_lens,
                output_size=num_rows,
            )

    if row_starts is not None and row_to_batch is None:
        raise RuntimeError(
            "PAGED topk_transform with row_starts requires cu_seqlens_q metadata."
        )

    return row_to_batch


def _build_flashinfer_paged_args(
    attn_metadata,
    row_starts: Optional[torch.Tensor],
    cu_seqlens_q_topk: Optional[torch.Tensor],
    batch_idx_list: Optional[List[int]],
    device: torch.device,
    num_rows: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    row_to_batch = _paged_batch_indices(
        row_starts, cu_seqlens_q_topk, batch_idx_list, device, num_rows
    )
    page_table_row_starts = row_starts
    if page_table_row_starts is not None and row_to_batch is not None:
        page_table_row_starts = (
            page_table_row_starts - attn_metadata.cu_seqlens_k[:-1][row_to_batch]
        )

    return row_to_batch, page_table_row_starts


def _flashinfer_tie_break_value() -> int:
    mode = envs.SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK.get()
    if mode is None:
        return 0
    mode = mode.lower()
    if mode not in _FLASHINFER_TIE_BREAK_VALUES:
        raise RuntimeError(
            "SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK must be one of "
            f"{tuple(_FLASHINFER_TIE_BREAK_VALUES)} or unset, got {mode!r}."
        )
    return _FLASHINFER_TIE_BREAK_VALUES[mode]
