from __future__ import annotations

import logging

from enum import Enum, IntEnum, auto
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_spec
from sglang.srt.utils.device import is_sail

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

_FLASHINFER_TIE_BREAK_VALUES = {
    "small": 1,
    "large": 2,
}


_DEEPSELECT_DECODE_HIT = "__deepselect_decode_hit__"
# Rows the decode fusion serves: PAGED calls with fewer rows than this are
# decode-shaped and fall through to the fused wheel route.
_DECODE_PAGED_MAX_ROWS = 512
_DEEPSELECT_LOGGED: set = set()
logger = logging.getLogger(__name__)


class TopkTransformMethod(IntEnum):
    # Transform topk indices to indices to the page table (page_size = 1)
    PAGED = auto()
    # Transform topk indices to indices to ragged kv (non-paged)
    RAGGED = auto()


def _sail_topk_fp32(logits: torch.Tensor) -> torch.Tensor:
    """Cast BF16 losslessly with 16-byte row alignment for fused/v2 Top-K."""
    width = logits.shape[1]
    if width % 4 == 0:
        return logits.float()
    aligned_width = (width + 3) // 4 * 4
    output = torch.empty(
        (logits.shape[0], aligned_width), dtype=torch.float32, device=logits.device
    )[:, :width]
    return output.copy_(logits)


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
        if is_sail() and score.dtype == torch.bfloat16 and self.is_sgl_kernel():
            score = _sail_topk_fp32(score)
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

    def _topk_transform_dsv4_bf16(
        self,
        logits: torch.Tensor,
        seq_lens_topk: torch.Tensor,
        page_table_size_1: torch.Tensor,
        cu_seqlens_q_topk: torch.Tensor,
        topk: int,
        ks: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """PAGED topk via dsv4's bf16 per-row prefill kernel.

        Expands NSA per-request page table to dsv4's per-query layout and
        performs topk-select plus page-table gather in a single kernel.

        NOTE(perf): expanding to per-query [B, P] costs B*P*4 bytes extra.
        Gated behind SGLANG_DSA_USE_DSV4_BF16_TOPK (default on).
        """
        from sglang.kernels.ops.attention.dsv4 import top_k_per_row_prefill_bf16

        assert logits.dim() == 2
        assert logits.dtype == torch.bfloat16
        device = logits.device
        num_q = logits.shape[0]
        page_indices = logits.new_full((num_q, topk), -1, dtype=torch.int32)
        if num_q == 0 or page_table_size_1.shape[0] == 0:
            return page_indices

        # row_starts / row_ends (per query). NSA passes ks as row_starts; the dsv4
        # kernel needs an explicit row_ends = row_starts + length.
        row_starts = (
            torch.zeros(num_q, dtype=torch.int32, device=device)
            if ks is None
            else ks.to(torch.int32)
        )
        row_ends = row_starts + seq_lens_topk.to(torch.int32)

        # Expand the per-request page table to per-query rows. Each query block bid
        # belongs to request r where cu_seqlens_q_topk[r] <= bid < cu_seqlens_q_topk[r+1],
        # mirroring topk_transform_prefill_kernel's cu_seqlens_q scan.
        q_ids = torch.arange(num_q, device=device)
        req_idx = torch.searchsorted(
            cu_seqlens_q_topk[1:].contiguous(), q_ids, right=True
        )
        valid_req = req_idx < page_table_size_1.shape[0]
        req_idx = req_idx.clamp_max(page_table_size_1.shape[0] - 1)
        row_ends = torch.where(valid_req, row_ends, row_starts)
        page_table_per_query = page_table_size_1.index_select(
            0, req_idx.to(torch.long)
        ).contiguous()

        # Use new_full(-1) so unfilled slots are safe when logits has fewer positions than topk.
        # page_size = 1 (NSA PAGED uses page_table_1); page_bits = 0 so the dsv4
        # built-in transform reduces to a plain gather, matching the fused kernel.
        top_k_per_row_prefill_bf16(
            logits,
            row_starts,
            row_ends,
            page_table_per_query,
            page_indices,
            1,
            None,
        )
        return page_indices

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
        packed_extend_topk: bool = False,
    ) -> torch.Tensor:
        # Only the PPU fused PAGED specialization consumes BF16 logits here.
        # Preserve the target's FP32 contract for the other legacy backends.
        sail_bf16_paged = (
            is_sail()
            and self.is_sgl_kernel()
            and envs.SGLANG_DSA_FUSE_TOPK.get()
            and not force_unfused_topk
            and topk_transform_method == TopkTransformMethod.PAGED
            and topk in (512, 2048)
            and envs.SGLANG_DSA_USE_DSV4_BF16_TOPK.get()
        )
        if not envs.SGLANG_DSA_FUSE_TOPK.get() or force_unfused_topk:
            return self.topk_func(logits, lengths, topk, row_starts=row_starts)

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
            if is_sail() and logits.dtype == torch.bfloat16:
                logits = _sail_topk_fp32(logits)
            return _topk_transform_v2_paged(logits, lengths, topk, attn_metadata)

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
            return _topk_transform_v2_ragged(
                logits,
                lengths,
                topk,
                topk_indices_offset,
                row_starts,
                attn_metadata=attn_metadata,
            )

        # Packed PAGED extend (DSA prefill with a paged-KV prefill backend, e.g.
        # trtllm with an fp8 KV cache): exact in the default top-k mode, where the
        # legacy fused transform truncates the threshold bin. Unsupported shapes
        # fall back, not raise.
        # The row -> request map is `token_to_batch_idx` for a whole-forward call
        # and the chunk's own `batch_idx_list` when the indexer split the logits.
        # A prefill-CP (interleave) shard, whose rows are the rank's token shard,
        # takes the packed kernel only with `packed_extend_topk`; otherwise it
        # stays on legacy.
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
            and (packed_extend_topk or not attn_metadata.prefill_cp_sharded)
            and 0 < topk <= 2048
            and lengths.shape[0] == logits.shape[0]
            and logits.dtype == torch.float32
            and logits.stride(1) == 1
            and logits.stride(0) % 4 == 0
            and row_starts is not None
            and row_to_batch is not None
            and row_to_batch.shape[0] == logits.shape[0]
        ):
            return _topk_transform_v2_packed(
                logits,
                lengths,
                topk,
                attn_metadata,
                row_starts=row_starts,
                row_to_batch=row_to_batch,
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
                page_table_size_1 = (
                    attn_metadata.page_table_1[batch_idx_list]
                    if batch_idx_list is not None
                    else attn_metadata.page_table_1
                )
                # v2 paged keeps plain decode whenever its row/table contract
                # matches; this route serves the calls that fall through, e.g.
                # MTP rows whose count differs from real_page_table.
                if (
                    row_starts is None
                    and batch_idx_list is None
                    and logits.shape[0] < _DECODE_PAGED_MAX_ROWS
                ):
                    fused = _deepselect_decode_slots(
                        logits,
                        lengths,
                        topk,
                        page_table_size_1,
                        cu_seqlens_q_topk,
                    )
                    if fused is not None:
                        return fused
                # Route PAGED path through dsv4's bf16 topk kernel when gate is on
                # and logits are bf16; falls back to fast_topk_transform_fused otherwise.
                if sail_bf16_paged and logits.dtype == torch.bfloat16:
                    return self._topk_transform_dsv4_bf16(
                        logits=logits,
                        seq_lens_topk=lengths,
                        page_table_size_1=page_table_size_1,
                        cu_seqlens_q_topk=cu_seqlens_q_topk,
                        topk=topk,
                        ks=row_starts,
                    )
                return fast_topk_transform_fused(
                    score=logits,
                    lengths=lengths,
                    page_table_size_1=page_table_size_1,
                    cu_seqlens_q=cu_seqlens_q_topk,
                    topk=topk,
                    row_starts=row_starts,
                )
            if topk_transform_method == TopkTransformMethod.RAGGED:
                if topk_indices_offset is None:
                    raise RuntimeError(
                        "RAGGED topk_transform requires topk_indices_offset; "
                        "expected extend-without-speculative metadata."
                    )
                # fast_topk_transform_ragged_fused requires fp32 scores. An fp8 KV
                # store makes the indexer emit bf16 logits (it previously saw fp32
                # from the bf16 KV path), which fails inside sgl_kernel with
                # "expected scalar type Float but found BFloat16".
                # bf16 -> fp32 is value preserving, so the selected indices are
                # unchanged; this restores the pre-fp8 dtype instead of changing
                # the selection semantics.
                if is_sail() and logits.dtype == torch.bfloat16:
                    score = _sail_topk_fp32(logits)
                else:
                    score = logits if logits.dtype == torch.float32 else logits.float()
                return fast_topk_transform_ragged_fused(
                    score=score,
                    lengths=lengths,
                    topk_indices_offset=topk_indices_offset,
                    topk=topk,
                    row_starts=row_starts,
                )
            raise RuntimeError(f"Unsupported {topk_transform_method = }.")

        if self.is_flashinfer():
            import flashinfer

            if is_sail() and logits.dtype == torch.bfloat16:
                logits = _sail_topk_fp32(logits)
            if topk_transform_method == TopkTransformMethod.PAGED:
                row_to_batch, page_table_row_starts = _build_flashinfer_paged_args(
                    attn_metadata=attn_metadata,
                    row_starts=row_starts,
                    cu_seqlens_q_topk=cu_seqlens_q_topk,
                    batch_idx_list=batch_idx_list,
                    device=logits.device,
                    num_rows=logits.shape[0],
                )
                return flashinfer.top_k_page_table_transform(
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
                )
            if topk_transform_method == TopkTransformMethod.RAGGED:
                if topk_indices_offset is None:
                    raise RuntimeError(
                        "RAGGED topk_transform requires topk_indices_offset; "
                        "expected extend-without-speculative metadata."
                    )
                return flashinfer.top_k_ragged_transform(
                    logits.contiguous(),
                    topk_indices_offset.contiguous(),
                    lengths.contiguous(),
                    topk,
                    deterministic=envs.SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC.get(),
                    tie_break=_flashinfer_tie_break_value(),
                    dsa_graph_safe=True,
                    row_starts=row_starts,
                )
            raise RuntimeError(f"Unsupported {topk_transform_method = }.")

        raise RuntimeError(f"Unsupported {self = } for SGLANG_DSA_FUSE_TOPK.")


def _deepselect_decode_skip_reason(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    page_table_size_1: torch.Tensor,
    cu_seqlens_q_topk: Optional[torch.Tensor],
) -> Optional[str]:
    """Return why the decode fusion cannot serve this call, else None."""
    from sglang.kernels.ops.attention.dsa.deep_select import MAX_TOPK

    if not is_sail():
        return "not a PPU(sail) device"
    if logits.dim() != 2:
        return f"logits rank {logits.dim()} != 2"
    if logits.dtype != torch.bfloat16:
        return f"logits dtype {logits.dtype} != bfloat16"
    if not 0 < topk <= MAX_TOPK:
        return f"topk {topk} outside the deep select contract (1..{MAX_TOPK})"
    rows = logits.shape[0]
    if rows == 0 or lengths.shape[0] != rows:
        return "row count mismatch between logits and lengths"
    if cu_seqlens_q_topk is not None:
        # The gather reads page_table_size_1[req_idx[row]] unconditionally, so a
        # metadata mismatch must be caught here instead of on device.
        if cu_seqlens_q_topk.numel() - 1 > page_table_size_1.shape[0]:
            return "more request owners than page-table rows"
    elif page_table_size_1.shape[0] != rows:
        return "one-shot rows need a per-row page table"
    return None


def _deepselect_decode_slots(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    page_table_size_1: torch.Tensor,
    cu_seqlens_q_topk: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """Decode-shaped PAGED top-k served by the DeepSelect wheel.

    Skips the per-query ``index_select`` expansion of the page_size=1 table:
    the wheel selects the columns and one Triton launch gathers the slots by
    request. Returns None when the switch is off or a precondition is unmet,
    leaving the caller on the dsv4 fused path.
    """
    if not envs.SGLANG_DSA_DEEPSELECT_DECODE.get():
        return None
    reason = _deepselect_decode_skip_reason(
        logits, lengths, topk, page_table_size_1, cu_seqlens_q_topk
    )
    if reason is not None:
        if reason not in _DEEPSELECT_LOGGED:
            _DEEPSELECT_LOGGED.add(reason)
            logger.warning(
                "SGLANG_DSA_DEEPSELECT_DECODE is on but skipped: %s", reason
            )
        return None

    rows = logits.shape[0]
    if cu_seqlens_q_topk is None:
        req_idx = torch.arange(rows, device=logits.device, dtype=torch.int32)
    else:
        q_ids = torch.arange(rows, device=logits.device)
        req_idx = torch.searchsorted(
            cu_seqlens_q_topk[1:].contiguous(), q_ids, right=True
        ).to(torch.int32)

    from sglang.kernels.ops.attention.dsa.deep_select import (
        topk_transform_paged_slots,
    )

    out = topk_transform_paged_slots(
        logits, lengths, topk, page_table_size_1, req_idx
    )
    if out is None:
        reason = "wheel rejected the score layout"
        if reason not in _DEEPSELECT_LOGGED:
            _DEEPSELECT_LOGGED.add(reason)
            logger.warning(
                "SGLANG_DSA_DEEPSELECT_DECODE is on but skipped: %s", reason
            )
        return None
    if _DEEPSELECT_DECODE_HIT not in _DEEPSELECT_LOGGED:
        _DEEPSELECT_LOGGED.add(_DEEPSELECT_DECODE_HIT)
        logger.info(
            "DSA PAGED decode top-k served by PPU deep_select "
            "(rows=%d cols=%d topk=%d)",
            rows,
            logits.shape[1],
            topk,
        )
    return out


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


def _topk_transform_v2_paged(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    attn_metadata,
) -> torch.Tensor:
    """Fused top-k + page-table transform via the DeepSeek-V4 v2 JIT kernel.

    Returns the transformed page indices ``(num_rows, topk)`` int32 (physical
    page_size=1 KV slots, ``-1`` padded) -- identical in meaning to
    ``fast_topk_transform_fused`` / ``flashinfer.top_k_page_table_transform``.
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
    topk_transform_paged_v2(logits, lengths, page_table, out, page_size, plan)
    return out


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
    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_packed_v2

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


def _topk_transform_v2_ragged(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    topk_indices_offset: torch.Tensor,
    row_starts: Optional[torch.Tensor],
    *,
    attn_metadata=None,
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
    if is_sail() and logits.dtype == torch.bfloat16:
        from sglang.kernels.ops.attention.dsa.deep_select import (
            topk_transform_ragged,
        )

        if attn_metadata is not None:
            seq_lens_cpu = attn_metadata.indexer_seq_lens_cpu
            if seq_lens_cpu is not None and seq_lens_cpu.numel() > 0:
                # Ragged K concatenates requests; a single request starts at zero.
                # CPU lengths also bound the packed width without a GPU sync.
                return topk_transform_ragged(
                    logits,
                    lengths,
                    topk,
                    topk_indices_offset,
                    None if seq_lens_cpu.numel() == 1 else row_starts,
                    max_seq_len=int(seq_lens_cpu.max()),
                )

        return topk_transform_ragged(
            logits, lengths, topk, topk_indices_offset, row_starts
        )

    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2

    out = logits.new_empty((logits.shape[0], topk), dtype=torch.int32)
    topk_transform_ragged_v2(
        logits,
        lengths,
        out_offsets=topk_indices_offset,
        out_indices=out,
        row_starts=row_starts,
    )
    return out


def _build_flashinfer_paged_args(
    attn_metadata,
    row_starts: Optional[torch.Tensor],
    cu_seqlens_q_topk: Optional[torch.Tensor],
    batch_idx_list: Optional[List[int]],
    device: torch.device,
    num_rows: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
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
