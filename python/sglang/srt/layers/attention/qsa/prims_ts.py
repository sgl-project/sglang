"""FlashInfer QToken-KvBlock-Sparse-Attention for QSA decode (Qwen4-Exp).

The default QSA decode path gathers the selected K/V rows into a page-aligned
scratch (``fused_kv_prepare``) and runs FlashInfer's dense trtllm-gen paged
decode over the copy, so every selected byte is read, written and read again.
FlashInfer's prims-ts ``QTokenKvBlockSparsePagedTSWrapper`` reads the selected
blocks in place from the paged pool instead: one CuTe-DSL launch per layer plus
a split-KV reducer, no scratch and no gather. It consumes the indexer's deferred
block ids ``[rows, block_topk]`` directly and derives the causal tail of the
open block from the sequence lengths, which is what ``expand_qsa_block_indices``
produces (``count_current_block_in_topk=True``).

Scope: CUDA compute capability 10.0, 10.3 or 10.7 (SM100/SM103/SM107), an
unquantized BF16 ``MHATokenToKVPool`` storage (flat ``[slots, Hkv, D]`` with
``page_size`` slots per physical page), decode with one query row per request,
a power-of-two compress ratio in [4, 128] and ``block_topk <= 512``. Everything
else, speculative draft workers included, keeps the default path. Opt in with
``--qsa-decode-backend prims_ts``.
FP8 pools are left to a follow-up that needs FlashInfer's BF16-query / FP8-KV
route; an FP8 query would change the numerics of the default path.

The kernel loads each selected block whole, so the open block's slots past the
sequence length reach the P@V product with zero weight and must hold finite
values (the prims-ts contract asks the KV writer for zero fill). A pool allocated
up front is zero-filled and only ever overwritten with K/V, which satisfies this
without a per-step fill; the default path's gather zero-fills instead. Memory
mapped without a fill does not, so the backend keeps the default path under
post-capture KV sizing (``SGLANG_ENABLE_POST_CAPTURE_KV_SIZING``) and
``--enable-memory-saver``. Under PD the last prefix page arrives whole from the
prefill node, whose pool needs the same zero fill; the decode node cannot check it.

The wrapper plans capacity per batch size and binds the live tensor ABI on its
first eager run; SGLang's CUDA-graph capture is preceded by two eager warmups,
so every captured batch size is planned before capture. FlashInfer picks the
kernel variant (split-KV fanout, scheduler) from the batch size, so an eager
batch above the graph range can need one that no captured size compiled; it
compiles on that first use and FlashInfer's JIT cache keeps it on disk.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Dict, Tuple

import msgspec
import torch

from sglang.srt.utils import is_cuda, is_sm100_supported

logger = logging.getLogger(__name__)

_MAX_BLOCK_TOPK = 512
_SPARSE_BLOCK_SIZES = (4, 8, 16, 32, 64, 128)
# SM100, SM103 and SM107: the compute capabilities prims-ts compiles for.
PRIMS_TS_DEVICE_CAPABILITIES = ((10, 0), (10, 3), (10, 7))


@lru_cache(maxsize=1)
def resolve_prims_ts():
    """The prims-ts wrapper class and workspace sizer, or None when unavailable.

    ``is_sm100_supported`` admits every major-10 compute capability with
    CUDA >= 12.8; FlashInfer raises on any but 10.0, 10.3 and 10.7 when it
    plans, which would be after the step's K/V store.
    """
    if not is_cuda() or not is_sm100_supported():
        return None
    if torch.cuda.get_device_capability() not in PRIMS_TS_DEVICE_CAPABILITIES:
        return None
    try:
        from flashinfer.attention.prims_ts import (
            QTokenKvBlockSparsePagedTSWrapper,
            get_q_token_kv_block_sparse_workspace_size,
        )
    except ImportError:
        return None
    return QTokenKvBlockSparsePagedTSWrapper, get_q_token_kv_block_sparse_workspace_size


def prims_ts_supports(
    *, compress_ratio: int, block_topk: int, head_dim: int, page_size: int
) -> bool:
    """Whether the prims-ts kernel covers this QSA geometry."""
    return (
        compress_ratio in _SPARSE_BLOCK_SIZES
        and 0 < block_topk <= _MAX_BLOCK_TOPK
        and head_dim in (64, 128, 256)
        and page_size >= 4
        and page_size % 4 == 0
        and page_size % compress_ratio == 0
    )


def plan_rows(rows: int) -> int:
    """Batch-size bucket for eager decode, so plans stay few while padding stays small.

    CUDA-graph batches are already padded to their capture size and plan exactly;
    this ladder covers eager decode above the graph range. Padded rows are
    inactive (length 0) and cost the kernel almost nothing.
    """
    if rows <= 16:
        return rows
    if rows <= 64:
        return -(-rows // 8) * 8
    if rows <= 256:
        return -(-rows // 32) * 32
    return -(-rows // 64) * 64


class _Padded(msgspec.Struct, frozen=True):
    q: torch.Tensor
    seq_lens: torch.Tensor
    block_ids: torch.Tensor


class PrimsTSSparseDecode:
    """Planned prims-ts wrappers, one per (batch size, layer), over the paged pool."""

    def __init__(
        self,
        *,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        compress_ratio: int,
        block_topk: int,
        max_context_len: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        resolved = resolve_prims_ts()
        if resolved is None:
            raise RuntimeError(
                "FlashInfer prims-ts QToken sparse attention is unavailable on this device"
            )
        if not prims_ts_supports(
            compress_ratio=compress_ratio,
            block_topk=block_topk,
            head_dim=head_dim,
            page_size=page_size,
        ):
            raise ValueError(
                "FlashInfer sparse decode does not support this QSA geometry: "
                f"ratio={compress_ratio}, block_topk={block_topk}, head_dim={head_dim}, "
                f"page_size={page_size}"
            )
        if max_context_len <= 0:
            raise ValueError("max_context_len must be positive")
        if dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"FlashInfer sparse decode takes a BF16 or FP16 pool and query, got {dtype}"
            )
        self._wrapper_cls, self._workspace_size = resolved
        self.num_qo_heads = num_qo_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.compress_ratio = compress_ratio
        self.block_topk = block_topk
        self.max_context_len = max_context_len
        self.max_pages = -(-max_context_len // page_size)
        self.device = torch.device(device)
        self.dtype = dtype
        # Each wrapper binds one layer's K/V storage, so wrappers are per (rows, layer).
        self._plans: Dict[Tuple[int, int], object] = {}
        # Layers run one after another on one stream and a run leaves nothing in the
        # workspace for the next one, so the wrappers of a batch size share it.
        self._workspaces: Dict[int, torch.Tensor] = {}
        self._tables: Dict[int, torch.Tensor] = {}
        self._padded: Dict[int, _Padded] = {}

    def _hnd_view(self, buffer: torch.Tensor) -> torch.Tensor:
        """``[slots, Hkv, D]`` pool -> HND ``[pages, Hkv, page_size, D]`` view."""
        return buffer.view(
            -1, self.page_size, self.num_kv_heads, self.head_dim
        ).permute(0, 2, 1, 3)

    def _block_table(self, *, page_table: torch.Tensor, rows: int) -> torch.Tensor:
        """An Int32 ``[rows, >= max_pages]`` table of physical page ids.

        CUDA-graph metadata already holds a full-width table that passes through.
        The eager ``compressed_decode_view`` table is only as wide as the batch's
        longest request and is copied into a cached full-width buffer; entries
        past a request's length are never read.
        """
        if (
            page_table.shape[0] == rows
            and page_table.shape[1] >= self.max_pages
            and page_table.dtype == torch.int32
            and page_table.stride(1) == 1
        ):
            return page_table
        table = self._tables.get(rows)
        if table is None:
            table = torch.zeros(
                (rows, self.max_pages), dtype=torch.int32, device=self.device
            )
            self._tables[rows] = table
        width = min(page_table.shape[1], self.max_pages)
        table[: page_table.shape[0], :width].copy_(page_table[:, :width])
        return table

    def _padded_inputs(
        self,
        *,
        rows: int,
        q5: torch.Tensor,
        block_ids: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pad an eager batch to its plan size; padded rows are inactive."""
        padded = self._padded.get(rows)
        if padded is None:
            padded = _Padded(
                q=torch.zeros(
                    (rows, 1, 1, self.num_qo_heads, self.head_dim),
                    dtype=self.dtype,
                    device=self.device,
                ),
                seq_lens=torch.zeros(rows, dtype=torch.int32, device=self.device),
                block_ids=torch.full(
                    (rows, self.block_topk), -1, dtype=torch.int32, device=self.device
                ),
            )
            self._padded[rows] = padded
        live = q5.shape[0]
        padded.q[:live].copy_(q5)
        padded.seq_lens[:live].copy_(seq_lens)
        padded.seq_lens[live:].zero_()
        padded.block_ids[:live].copy_(block_ids)
        return padded.q, padded.block_ids, padded.seq_lens

    def _workspace(
        self, *, rows: int, q5: torch.Tensor, k_hnd: torch.Tensor, table: torch.Tensor
    ) -> torch.Tensor:
        """The workspace every layer's wrapper for ``rows`` shares."""
        workspace = self._workspaces.get(rows)
        if workspace is not None:
            return workspace
        workspace_bytes = self._workspace_size(
            q5,
            k_hnd,
            table,
            block_topk=self.block_topk,
            max_seq_len_kv=self.max_context_len,
            out_dtype=self.dtype,
            group_size=1,
            kv_block_size=self.compress_ratio,
            split_kv=True,
        )
        # Zeroed once and bound whole to every wrapper: FlashInfer's contract for
        # plans that share a workspace on one stream.
        workspace = torch.zeros(workspace_bytes, dtype=torch.uint8, device=self.device)
        self._workspaces[rows] = workspace
        logger.debug(
            "QSA FlashInfer sparse decode workspace: rows=%d, %d B "
            "(%d B over %d batch sizes)",
            rows,
            workspace_bytes,
            sum(buffer.numel() for buffer in self._workspaces.values()),
            len(self._workspaces),
        )
        return workspace

    def _plan(
        self,
        *,
        rows: int,
        layer_id: int,
        q5: torch.Tensor,
        k_hnd: torch.Tensor,
        table: torch.Tensor,
    ):
        wrapper = self._plans.get((rows, layer_id))
        if wrapper is not None:
            return wrapper
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "FlashInfer sparse decode must run once eagerly for batch size "
                f"{rows} before CUDA-graph capture"
            )
        wrapper = self._wrapper_cls()
        wrapper.plan(
            batch_size=rows,
            num_qo_heads=self.num_qo_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            kv_block_size=self.compress_ratio,
            page_size=self.page_size,
            block_topk=self.block_topk,
            max_seq_len_kv=self.max_context_len,
            device=self.device,
            workspace_buffer=self._workspace(
                rows=rows, q5=q5, k_hnd=k_hnd, table=table
            ),
            group_size=1,
            packed_query=False,
            split_kv=True,
            q_dtype=self.dtype,
            kv_dtype=self.dtype,
            out_dtype=self.dtype,
        )
        self._plans[(rows, layer_id)] = wrapper
        return wrapper

    def forward(
        self,
        *,
        q: torch.Tensor,
        k_buffer: torch.Tensor,
        v_buffer: torch.Tensor,
        page_table: torch.Tensor,
        block_ids: torch.Tensor,
        seq_lens: torch.Tensor,
        sm_scale: float,
        layer_id: int,
        exact_rows: bool = False,
    ) -> torch.Tensor:
        """Sparse decode attention over the pool; returns ``[rows, Hq * D]``.

        ``page_table`` maps each request's logical ``page_size``-token pages to
        physical pool pages, ``block_ids`` are the indexer's compressed block ids
        ``[rows, block_topk]`` (valid ids first, ``-1`` padding after), and
        ``seq_lens`` are the Int32 KV lengths including the query token.
        ``exact_rows`` plans for exactly ``rows`` (CUDA-graph batches); otherwise
        eager batches are padded to :func:`plan_rows`.
        """
        rows = q.shape[0]
        q5 = q.reshape(rows, 1, 1, self.num_qo_heads, self.head_dim)
        planned_rows = rows if exact_rows else plan_rows(rows)
        if planned_rows != rows:
            q5, block_ids, seq_lens = self._padded_inputs(
                rows=planned_rows, q5=q5, block_ids=block_ids, seq_lens=seq_lens
            )
        k_hnd = self._hnd_view(k_buffer)
        v_hnd = self._hnd_view(v_buffer)
        table = self._block_table(page_table=page_table, rows=planned_rows)
        wrapper = self._plan(
            rows=planned_rows, layer_id=layer_id, q5=q5, k_hnd=k_hnd, table=table
        )
        out = torch.empty(
            (planned_rows, 1, 1, self.num_qo_heads, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        wrapper.run(
            q=q5,
            paged_kv_cache=(k_hnd, v_hnd),
            block_table=table,
            indexer_block_ids=block_ids,
            seq_lens=seq_lens,
            sm_scale=sm_scale,
            out=out,
        )
        return out[:rows].view(rows, self.num_qo_heads * self.head_dim)


__all__ = [
    "PRIMS_TS_DEVICE_CAPABILITIES",
    "PrimsTSSparseDecode",
    "prims_ts_supports",
    "plan_rows",
    "resolve_prims_ts",
]
