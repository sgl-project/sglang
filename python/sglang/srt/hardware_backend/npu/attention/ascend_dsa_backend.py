from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.configs.model_config import get_dsa_index_kpool
from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
    AscendAttnBackend,
    AscendAttnMultiStepDraftBackend,
    ForwardMetadata,
)
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import BaseIndexerMetadata
from sglang.srt.layers.attention.dsa.kpool_plan import (
    KPoolExtendPlan,
    KPoolWritePlan,
    init_kpool_extend_metadata,
    init_kpool_write_plan_capture,
    update_kpool_write_plan,
)
from sglang.srt.layers.cp.base import get_cp_strategy
from sglang.srt.layers.cp.interleave import (
    _AsyncH2DRingBuffer,
    interleave_contiguous_runs,
    interleave_rows_per_request,
    is_interleave_extend,
)
from sglang.srt.layers.cp.interleave_kpool import materialize_compression_inputs
from sglang.srt.layers.cp.padding import pad_local_rows
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
from sglang.srt.model_executor.forward_mode import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner


@dataclass(frozen=True)
class AscendDSACPReadMetadata:
    """Vendor query view; full-request KPool metadata remains unchanged.

    Like GPU local_query_inputs, this view only changes reads. Under single-row
    interleave each query is a one-query segment; under block-interleave each
    contiguous stripe (split at request boundaries) is a multi-query segment.
    """

    pool_query_ends: torch.Tensor
    pool_key_lens: torch.Tensor
    pool_tail_lens: torch.Tensor
    pool_page_table: torch.Tensor
    skip_sentinel: bool = False


@dataclass
class AscendDSAForwardMetadata(ForwardMetadata):
    """Attention/read inputs and shared extend or speculative write plans."""

    # ── Core attention ──
    page_size: int = 0  # physical page size
    cache_lens_int32: Optional[torch.Tensor] = (
        None  # [B], int32, kv cache length (include history)
    )
    real_page_table: Optional[torch.Tensor] = None  # [B, Pkv], int32

    # Inputs for pooled_key_indexer (batch-level)
    pool_query_ends: Optional[torch.Tensor] = (
        None  # [B], int64, cumsum of query token lengths
    )
    pool_key_lens: Optional[torch.Tensor] = (
        None  # [B], int64, number of compressed keys, cache_lens // r
    )
    pool_tail_lens: Optional[torch.Tensor] = (
        None  # [B], int64, number of tail tokens, cache_lens % r
    )
    pool_page_table: Optional[torch.Tensor] = (
        None  # [B, Pi], int32, pooled key page table, real_page_table[:, ::r] // r
    )

    # Inputs for compress_write_npu
    kpool_extend_plan: Optional[KPoolExtendPlan] = None
    kpool_write_plan: Optional[KPoolWritePlan] = None
    # None outside PCP; padding is excluded from pooled-indexer queries.
    cp_query_num_tokens: Optional[int] = None
    cp_read_metadata: Optional[AscendDSACPReadMetadata] = None


@dataclass(frozen=True)
class AscendDSAIndexerMetadata(BaseIndexerMetadata):
    """Read-only adapter from Ascend attention metadata to the indexer API."""

    attn_metadata: AscendDSAForwardMetadata

    def get_seqlens_int32(self) -> torch.Tensor:
        assert self.attn_metadata.cache_lens_int32 is not None
        return self.attn_metadata.cache_lens_int32

    def get_page_table_64(self) -> torch.Tensor:
        assert self.attn_metadata.real_page_table is not None
        return self.attn_metadata.real_page_table

    def get_seqlens_expanded(self) -> torch.Tensor:
        raise NotImplementedError("NPU pooled-key reads use request-level lengths")

    def get_page_table_1(self) -> torch.Tensor:
        raise NotImplementedError(
            "NPU kpool path uses get_page_table_64, not get_page_table_1"
        )

    def get_token_to_batch_idx(self) -> torch.Tensor:
        raise NotImplementedError("NPU pooled-key reads use request-level page tables")

    def topk_transform(self, logits: torch.Tensor, topk: int, **_) -> torch.Tensor:
        raise NotImplementedError(
            "NPU KPool uses a vendor indexer instead of topk_transform"
        )


class AscendDSAAttnBackend(AscendAttnBackend):
    """Add the KPool metadata required by Ascend attention for DSA models."""

    def __init__(self, model_runner: ModelRunner, speculative_step_id: int = 0):
        super().__init__(model_runner, speculative_step_id=speculative_step_id)
        # Physical page-table sizing still uses the existing host length mirror.
        self.needs_cpu_seq_lens = True
        hf_config = model_runner.model_config.hf_config
        self.dsa_index_kpool = get_dsa_index_kpool(hf_config)

        if self.dsa_index_kpool > 1:
            assert self.page_size % self.dsa_index_kpool == 0, (
                "Ascend DSA KPool requires a pool size that "
                f"divides page_size; got page_size={self.page_size}, "
                f"index_kpool={self.dsa_index_kpool}."
            )
            # Allocator pages own a whole index page; attention still reads
            # 128-token physical KV pages. Metadata inherits this value.
            self.page_size //= self.dsa_index_kpool

    def _create_forward_metadata(self) -> AscendDSAForwardMetadata:
        return AscendDSAForwardMetadata(page_size=self.page_size)

    def _init_cuda_graph_metadata(
        self,
        bs: int,
        forward_mode: ForwardMode,
        seq_lens: torch.Tensor,
        out_cache_loc: Optional[torch.Tensor] = None,
    ) -> AscendDSAForwardMetadata:
        metadata = super()._init_cuda_graph_metadata(
            bs, forward_mode, seq_lens, out_cache_loc
        )
        # DSA derives effective lengths from the raw graph inputs after the base
        # update. Keep a separate buffer for each backend and capture bucket.
        metadata.seq_lens = seq_lens.clone()
        return metadata

    def _query_lens_device(self, forward_batch: ForwardBatch) -> torch.Tensor:
        """Return per-request query lengths without a device-host round trip."""
        mode = forward_batch.forward_mode
        batch_size = forward_batch.batch_size
        # Target verify and draft extend v2 both use a fixed batch_size * N query layout.
        if mode.is_target_verify() or mode.is_draft_extend_v2():
            query_len = self.speculative_num_draft_tokens
        elif mode.is_extend():
            return forward_batch.extend_seq_lens[:batch_size].to(torch.int32)
        else:
            query_len = 1
        query_lens = torch.full(
            (batch_size,),
            query_len,
            dtype=torch.int32,
            device=forward_batch.seq_lens.device,
        )
        # Replay mode: only part of the batch is non-empty
        real_batch = batch_size - getattr(forward_batch, "num_padding", 0)
        if getattr(forward_batch, "actual_forward_mode", mode).is_idle():
            real_batch = 0
        query_lens[real_batch:] = 0
        return query_lens

    def _cache_lens_device(self, forward_batch: ForwardBatch) -> torch.Tensor:
        cache_seqlens = forward_batch.seq_lens[: forward_batch.batch_size].to(
            torch.int32
        )
        if forward_batch.forward_mode.is_target_verify():
            return cache_seqlens + self.speculative_num_draft_tokens
        if (
            forward_batch.forward_mode.is_decode_or_idle()
            and forward_batch.spec_info is not None
        ):
            return cache_seqlens + self.speculative_step_id + 1
        return cache_seqlens

    def _batch_max_kv_len(self, forward_batch: ForwardBatch) -> int:
        """Return the effective maximum KV length from the existing CPU mirror."""
        max_seq_len = int(
            forward_batch.seq_lens_cpu[: forward_batch.batch_size].max().item()
        )
        if forward_batch.forward_mode.is_target_verify():
            return max_seq_len + self.speculative_num_draft_tokens
        if (
            forward_batch.forward_mode.is_decode_or_idle()
            and forward_batch.spec_info is not None
        ):
            return max_seq_len + self.speculative_step_id + 1
        return max_seq_len

    def _initialize_dsa_metadata(self, forward_batch: ForwardBatch, *, capture=False):
        """Construct complete metadata for eager execution or graph capture."""
        metadata = self.forward_metadata
        assert isinstance(metadata, AscendDSAForwardMetadata)
        cache_lens = self._cache_lens_device(forward_batch)  #
        query_lens = self._query_lens_device(forward_batch)
        batch_max_kv_len = self._batch_max_kv_len(forward_batch)
        batch = forward_batch.batch_size
        device = cache_lens.device

        # prepare page table
        token_table = self.req_to_token_pool.req_to_token[
            forward_batch.req_pool_indices[:batch], : max(1, batch_max_kv_len)
        ]
        page_table = (token_table[:, :: self.page_size] // self.page_size).to(
            torch.int32
        )

        # --- prepare real_page_table metadata ---
        metadata.cache_lens_int32 = cache_lens
        if capture:
            max_num_pages = max(
                page_table.shape[1],
                self.max_kv_len // self.page_size,
            )
            metadata.real_page_table = torch.zeros(
                (batch, max_num_pages), dtype=torch.int32, device=device
            )
            metadata.real_page_table[:, : page_table.shape[1]].copy_(page_table)
        else:
            metadata.real_page_table = page_table

        # --- prepare kpool metadata ---
        if self.dsa_index_kpool > 1:
            ratio = self.dsa_index_kpool

            # --- prepare pooled_key_indexer metadata ---
            metadata.pool_query_ends = query_lens.cumsum(0, dtype=torch.int64)
            metadata.pool_key_lens = (cache_lens // ratio).to(torch.int64)
            metadata.pool_tail_lens = (cache_lens % ratio).to(torch.int64)
            metadata.pool_page_table = metadata.real_page_table[:, ::ratio] // ratio

            # --- prepare compress_write_npu metadata ---
            mode = forward_batch.forward_mode
            if mode.is_extend_without_speculative():  # extend
                plan = init_kpool_extend_metadata(
                    metadata,
                    forward_batch,
                    kpool=ratio,
                    physical_page_size=self.page_size,
                    index_page_size=self.token_to_kv_pool.index_page_size,
                    topk_transform_method=None,
                    full_real_page_table=metadata.real_page_table,
                    build_ragged_metadata=False,
                )
                metadata.kpool_extend_plan = plan.kpool_extend_plan
            elif (
                mode.is_target_verify() or mode.is_draft_extend_v2()
            ):  # target_verify, draft_extend_v2
                plan = init_kpool_write_plan_capture(
                    metadata,
                    max_bs=batch,
                    kpool=ratio,
                    physical_page_size=self.page_size,
                    num_draft_tokens=self.speculative_num_draft_tokens,
                    device=device,
                    is_verify=False,
                    index_page_size=self.token_to_kv_pool.index_page_size,
                    is_v2=mode.is_draft_extend_v2(),
                    build_schedule_metadata=False,
                )
                metadata.kpool_write_plan = plan.kpool_write_plan
                self._mtp_update_metadata(forward_batch)

        if is_interleave_extend(forward_batch):
            self.prepare_dsa_cp_metadata(forward_batch)

    def prepare_dsa_cp_metadata(self, forward_batch: ForwardBatch) -> None:
        if self.dsa_index_kpool <= 1 or not is_interleave_extend(forward_batch):
            return super().prepare_dsa_cp_metadata(forward_batch)

        metadata = self.forward_metadata
        if metadata.cp_query_num_tokens is not None:
            return
        strategy = get_cp_strategy()
        total = sum(forward_batch.extend_seq_lens_cpu)
        device = forward_batch.positions.device
        local_idx = strategy.local_q_indices(total, forward_batch)
        positions = forward_batch.positions.index_select(0, local_idx)
        causal_lens = positions.to(torch.int32) + 1
        metadata.cp_query_num_tokens = local_idx.numel()

        ratio = self.dsa_index_kpool
        cp_metadata = forward_batch.attn_cp_metadata
        cp_block_size = getattr(cp_metadata, "block_size", 1)
        extend_lens_cpu = forward_batch.extend_seq_lens_cpu[: forward_batch.batch_size]
        local_positions = pad_local_rows(positions, cp_metadata, dim=0)

        if cp_block_size > 1:
            # Block-interleave CP: each contiguous stripe (split at request
            # boundaries) is a multi-query causal request for both PoolKeyIndexer
            # (mask_mode=3) and SglSparseFlashAttention (sparse_mode=3).
            runs = interleave_contiguous_runs(
                extend_lens_cpu,
                strategy.cp_rank,
                strategy.cp_size,
                block_size=cp_block_size,
            )
            num_local = local_idx.numel()
            if runs and sum(length for _, length in runs) == num_local:
                n_runs = len(runs)
                run_q_ends_cpu = list(accumulate(length for _, length in runs))
                packed_cpu = [*run_q_ends_cpu, *(req_idx for req_idx, _ in runs)]
                buf = getattr(self, "_cp_h2d_buf", None)
                if buf is None:
                    buf = _AsyncH2DRingBuffer()
                    self._cp_h2d_buf = buf
                packed = buf.copy_to(packed_cpu, device=device, dtype=torch.int64)
                run_q_ends = packed[:n_runs]
                run_req_ids = packed[n_runs:]
                run_end_causal = causal_lens.index_select(0, run_q_ends - 1)
                metadata.cp_read_metadata = AscendDSACPReadMetadata(
                    pool_query_ends=run_q_ends,
                    pool_key_lens=torch.div(
                        run_end_causal.to(torch.int64), ratio, rounding_mode="floor"
                    ),
                    pool_tail_lens=run_end_causal.to(torch.int64) % ratio,
                    pool_page_table=metadata.pool_page_table.index_select(
                        0, run_req_ids
                    ),
                    skip_sentinel=True,
                )

                pad_rows = int(local_positions.numel()) - num_local
                if pad_rows > 0:
                    sfa_req_ids = torch.cat((run_req_ids, run_req_ids.new_zeros(1)))
                    sfa_q_ends = torch.cat(
                        (
                            run_q_ends.to(torch.int32),
                            run_q_ends.new_full(
                                (1,), local_positions.numel(), dtype=torch.int32
                            ),
                        )
                    )
                    sfa_kv_lens = torch.cat(
                        (
                            run_end_causal.clamp(min=1),
                            run_end_causal.new_full(
                                (1,), max(1, pad_rows), dtype=torch.int32
                            ),
                        )
                    )
                else:
                    sfa_req_ids = run_req_ids
                    sfa_q_ends = run_q_ends.to(torch.int32)
                    sfa_kv_lens = run_end_causal.clamp(min=1)
                metadata.block_tables = metadata.block_tables.index_select(
                    0, sfa_req_ids
                )
                metadata.actual_seq_lengths_q = sfa_q_ends
                metadata.actual_seq_lengths_kv = sfa_kv_lens
                forward_batch.dsa_cp_local_positions = local_positions
                forward_batch.dsa_cp_metadata_prepared = True
                return

        # A request-level causal indexer assumes consecutive query positions.
        # Single-row interleave queries have gaps: represent each as a one-query
        # request whose KV endpoint is its original position, including any prefix.
        counts = interleave_rows_per_request(
            extend_lens_cpu,
            strategy.cp_rank,
            strategy.cp_size,
            block_size=cp_block_size,
        )
        buf = getattr(self, "_cp_h2d_buf", None)
        if buf is None:
            buf = _AsyncH2DRingBuffer()
            self._cp_h2d_buf = buf
        batch_ids = buf.copy_to(
            [req_idx for req_idx, count in enumerate(counts) for _ in range(count)],
            device=device,
            dtype=torch.long,
        )
        metadata.cp_read_metadata = AscendDSACPReadMetadata(
            pool_query_ends=torch.arange(
                1, local_idx.numel() + 1, dtype=torch.int64, device=device
            ),
            pool_key_lens=(causal_lens // ratio).to(torch.int64),
            pool_tail_lens=(causal_lens % ratio).to(torch.int64),
            pool_page_table=metadata.pool_page_table.index_select(0, batch_ids),
        )

        # Sparse attention consumes padded local Q rows, whereas compression
        # keeps the original request-level page table and global positions.
        padded_batch_ids = pad_local_rows(batch_ids, cp_metadata, dim=0)
        metadata.block_tables = metadata.block_tables.index_select(0, padded_batch_ids)
        metadata.actual_seq_lengths_q = torch.arange(
            1, local_positions.numel() + 1, dtype=torch.int32, device=device
        )
        metadata.actual_seq_lengths_kv = pad_local_rows(
            causal_lens, cp_metadata, dim=0
        ).clamp(min=1)
        forward_batch.dsa_cp_local_positions = local_positions
        forward_batch.dsa_cp_metadata_prepared = True

    def _replay_dsa_metadata(self, forward_batch: ForwardBatch):
        """Refresh captured metadata in place without replacing its buffers."""
        metadata = self.forward_metadata
        cache_lens = self._cache_lens_device(forward_batch)
        query_lens = self._query_lens_device(forward_batch)
        batch_max_kv_len = self._batch_max_kv_len(forward_batch)
        batch = forward_batch.batch_size

        # prepare page table
        token_table = self.req_to_token_pool.req_to_token[
            forward_batch.req_pool_indices[:batch], : max(1, batch_max_kv_len)
        ]
        page_table = (token_table[:, :: self.page_size] // self.page_size).to(
            torch.int32
        )

        # --- update real_page_table metadata ---
        metadata.cache_lens_int32.copy_(cache_lens)
        metadata.real_page_table[:, : page_table.shape[1]].copy_(page_table)

        # --- update kpool metadata ---
        if self.dsa_index_kpool > 1:
            ratio = self.dsa_index_kpool

            # --- update pooled_key_indexer metadata ---
            metadata.pool_query_ends.copy_(query_lens.cumsum(0, dtype=torch.int64))
            metadata.pool_key_lens.copy_(cache_lens // ratio)
            metadata.pool_tail_lens.copy_(cache_lens % ratio)
            metadata.pool_page_table.copy_(
                metadata.real_page_table[:, ::ratio] // ratio
            )

            # --- update compress_write_npu metadata ---
            mode = forward_batch.forward_mode
            if mode.is_target_verify() or mode.is_draft_extend_v2():
                self._mtp_update_metadata(forward_batch)

    def _mtp_update_metadata(self, forward_batch: ForwardBatch):
        """Refresh the shared MTP plan."""
        batch = forward_batch.batch_size
        mode = forward_batch.forward_mode
        num_draft_tokens = self.speculative_num_draft_tokens

        write_start = forward_batch.seq_lens[:batch].to(torch.int32)
        if mode.is_draft_extend_v2():  # seq_len already includes draft_len
            write_start = write_start - num_draft_tokens
        effective_n = None  # commit length
        if mode.is_draft_extend_v2():
            effective_n = forward_batch.spec_info.num_accept_tokens

        # --- update compress_write_npu metadata ---
        update_kpool_write_plan(
            self.forward_metadata,
            write_start=write_start,
            req_pool_indices=forward_batch.req_pool_indices,
            real_page_table=self.forward_metadata.real_page_table,
            kpool=self.dsa_index_kpool,
            physical_page_size=self.page_size,
            num_draft_tokens=num_draft_tokens,
            forward_mode=mode,
            index_page_size=self.token_to_kv_pool.index_page_size,
            effective_n_per_batch=effective_n,
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        super().init_forward_metadata(forward_batch)
        self._initialize_dsa_metadata(forward_batch)

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ) -> None:
        if is_interleave_extend(forward_batch):
            raise NotImplementedError(
                "Ascend KPool prefill CP currently requires eager prefill; "
                "set --disable-prefill-cuda-graph."
            )
        super().init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)
        if in_capture:
            self._initialize_dsa_metadata(forward_batch, capture=True)
        else:
            self._replay_dsa_metadata(forward_batch)

    def get_indexer_metadata(
        self, layer_id: int, forward_batch: ForwardBatch
    ) -> AscendDSAIndexerMetadata:
        metadata = self.forward_metadata
        if not isinstance(metadata, AscendDSAForwardMetadata):
            raise RuntimeError("Ascend DSA metadata is not initialized")
        return AscendDSAIndexerMetadata(attn_metadata=metadata)


class AscendDSAAttnMultiStepDraftBackend(AscendAttnMultiStepDraftBackend):
    """Create an Ascend backend that generates DSA metadata for each draft decode step."""

    backend_cls = AscendDSAAttnBackend


def _index_k_scale_cache(pool, layer_id: int):
    """Return per-row scales for FP8/INT8 caches."""
    if pool.indexer_quant:
        return pool.get_index_k_scale_buffer(layer_id)
    return None


def _get_topk_npu(
    layer_id: int,
    query: torch.Tensor,
    weights: torch.Tensor,
    positions: torch.Tensor,
    metadata: AscendDSAIndexerMetadata,
    index_topk: int,
    index_kpool: int,
) -> torch.Tensor:
    from sgl_kernel_npu.operators.indexer import (
        pack_pool_key_indexer_indices,
        pool_key_indexer,
        prepare_pool_key_indexer_inputs,
    )

    metadata = metadata.attn_metadata
    read_metadata = metadata.cp_read_metadata or metadata
    output_rows = query.shape[0]
    if metadata.cp_query_num_tokens is not None:
        # CP padding must never participate in index selection or tail packing.
        query = query[: metadata.cp_query_num_tokens]
        weights = weights[: metadata.cp_query_num_tokens]
        positions = positions[: metadata.cp_query_num_tokens]
    if query.shape[0] == 0:
        return torch.full(
            (output_rows, index_topk + index_kpool - 1),
            -1,
            dtype=torch.int32,
            device=query.device,
        )

    pool = get_token_to_kv_pool()
    kv = pool.layer_router.read(layer_id)
    pool, layer_id = kv.view, kv.view_layer_id
    quant_mode = -1  # unquant BF16
    weights_dtype = torch.bfloat16
    if pool.indexer_kv_store_int8:
        quant_mode = 2  # INT8 quant
        weights_dtype = torch.float16
    elif pool.indexer_quant:
        quant_mode = 0  # FP8 per-token-head quant

    pool_key = pool.get_index_k_buffer(layer_id)
    if getattr(read_metadata, "skip_sentinel", False):
        if pool_key.shape[0] == 0:
            indices = torch.full(
                (query.shape[0], index_topk + index_kpool - 1),
                -1,
                dtype=torch.int32,
                device=query.device,
            )
            result = pack_pool_key_indexer_indices(
                indices=indices,
                positions=positions,
                query_ends=read_metadata.pool_query_ends,
                topk=index_topk,
                pool_size=index_kpool,
            )
            if result.shape[0] < output_rows:
                result = torch.nn.functional.pad(
                    result, (0, 0, 0, output_rows - result.shape[0]), value=-1
                )
            return result
        # Block-interleave CP: all runs have actS1 >= 1 and exact ends == T_local;
        # skipping the actS1=1 sentinel preserves arch22's minActS1OverBatches > 4
        # UB/prefetch fast paths (PKI_SORTOUT_MAIN_CACHE_EXCLUSIVE & WROW_PREFETCH).
        query_safe = query.contiguous()
        weights_safe = weights.contiguous()
        query_ends_safe = read_metadata.pool_query_ends
        pool_lens_safe = read_metadata.pool_key_lens.clamp_min(1)
        tail_lens_safe = torch.where(
            read_metadata.pool_key_lens > 0,
            read_metadata.pool_tail_lens,
            torch.zeros_like(read_metadata.pool_tail_lens),
        )
        page_table_safe = read_metadata.pool_page_table
    else:
        (
            query_safe,
            weights_safe,
            query_ends_safe,
            pool_lens_safe,
            tail_lens_safe,
            page_table_safe,
        ) = prepare_pool_key_indexer_inputs(
            query,
            weights,
            read_metadata.pool_query_ends,
            read_metadata.pool_key_lens,
            read_metadata.pool_tail_lens,
            read_metadata.pool_page_table,
        )

    indexer_kwargs = {}
    if quant_mode != -1:
        from sglang.srt.layers.attention.dsa.dsa_npu_indexer import (
            _quantize_npu_indexer_activation,
        )

        query_safe, query_descale = _quantize_npu_indexer_activation(
            query_safe,
            pool.indexer_hadamard_128,
            pool.index_k_store_dtype,
            pool.index_k_scale_dtype,
            kpool_query=True,
        )
        if quant_mode == 2:
            # PI requires positive descales, including padding rows.
            query_descale = torch.where(
                query_descale > 0, query_descale, torch.ones_like(query_descale)
            )
        indexer_kwargs = dict(
            q_descale=query_descale,
            k_descale=pool.get_index_k_scale_buffer(layer_id),
        )
    indices, _ = pool_key_indexer(
        query=query_safe,
        pool_key=pool_key,
        weights=weights_safe.to(weights_dtype),
        pool_tail_k=tail_lens_safe,
        actual_seq_q=query_ends_safe,
        actual_seq_k=pool_lens_safe,
        block_table=page_table_safe,
        layout_q="TND",
        layout_k="PA_BBND",
        topk=index_topk,
        pool_size=index_kpool,
        mask_mode=3,
        quant_mode=quant_mode,
        return_value=False,
        **indexer_kwargs,
    )
    result = pack_pool_key_indexer_indices(
        indices=indices[: query.shape[0]],
        positions=positions,
        query_ends=read_metadata.pool_query_ends,
        topk=index_topk,
        pool_size=index_kpool,
    )
    if result.shape[0] < output_rows:
        result = torch.nn.functional.pad(
            result, (0, 0, 0, output_rows - result.shape[0]), value=-1
        )
    return result


def _compress_write_npu(
    key: torch.Tensor,
    gate_score: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: ForwardBatch,
    layer_id: int,
    metadata: AscendDSAIndexerMetadata,
    compress_ape: torch.Tensor,
    index_kpool: int,
) -> None:
    mode = forward_batch.forward_mode
    if mode.is_target_verify() or mode.is_draft_extend_v2():
        _compress_write_mtp_npu(
            key=key,
            gate_score=gate_score,
            forward_batch=forward_batch,
            layer_id=layer_id,
            metadata=metadata,
            compress_ape=compress_ape,
        )
    elif mode.is_decode_or_idle():
        _compress_write_decode_npu(
            key=key,
            gate_score=gate_score,
            positions=positions,
            forward_batch=forward_batch,
            layer_id=layer_id,
            metadata=metadata,
            compress_ape=compress_ape,
            index_kpool=index_kpool,
        )
    elif mode.is_extend_without_speculative():
        # Adjacent compression groups span CP ranks. All ranks materialize
        # the same ordered inputs and update replicated cache/tail state.
        key, gate_score, _ = materialize_compression_inputs(
            key, gate_score, positions, forward_batch
        )
        _compress_write_extend_npu(
            key=key,
            gate_score=gate_score,
            layer_id=layer_id,
            metadata=metadata,
            compress_ape=compress_ape,
        )
    else:
        raise NotImplementedError(f"NPU KPool does not support {mode}")


def _compress_write_mtp_npu(
    key: torch.Tensor,
    gate_score: torch.Tensor,
    forward_batch: ForwardBatch,
    layer_id: int,
    metadata: AscendDSAIndexerMetadata,
    compress_ape: torch.Tensor,
) -> None:
    from sgl_kernel_npu.operators.mem_cache import (
        kpool_write_tail_and_maybe_compress,
    )

    plan = metadata.attn_metadata.kpool_write_plan
    assert plan is not None, "NPU DSA kpool MTP requires kpool_write_plan"

    pool = get_token_to_kv_pool()
    kv = pool.layer_router.read(layer_id)
    pool, layer_id = kv.view, kv.view_layer_id
    tail_k, tail_score = pool.get_compress_tail_buffers(layer_id)
    kpool_write_tail_and_maybe_compress(
        index_k_cache=pool.get_index_k_buffer(layer_id),
        key=key,
        score=gate_score,
        tail_k=tail_k,
        tail_score=tail_score,
        ape=compress_ape,
        req_pool_indices=plan.req,
        write_start=plan.write_start,
        tail_logical_start=plan.tail_logical_start,
        write_loc=plan.write_loc,
        out_cache_loc=forward_batch.out_cache_loc,
        num_draft_tokens=plan.num_draft_tokens,
        effective_n_per_batch=plan.effective_n_per_batch,
        scale_cache=_index_k_scale_cache(pool, layer_id),
    )


def _compress_write_decode_npu(
    key: torch.Tensor,
    gate_score: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: ForwardBatch,
    layer_id: int,
    metadata: AscendDSAIndexerMetadata,
    compress_ape: torch.Tensor,
    index_kpool: int,
) -> None:
    from sgl_kernel_npu.operators.mem_cache import (
        kpool_decode_update_and_maybe_write_cache,
    )

    pool = get_token_to_kv_pool()
    kv = pool.layer_router.read(layer_id)
    pool, layer_id = kv.view, kv.view_layer_id
    tail_k, tail_score = pool.get_compress_tail_buffers(layer_id)
    kpool_decode_update_and_maybe_write_cache(
        buf=pool.get_index_k_buffer(layer_id),
        tail_k=tail_k,
        tail_score=tail_score,
        key=key,
        slot_score=gate_score,
        ape=compress_ape,
        block_tables=metadata.get_page_table_64(),
        req_pool_indices=forward_batch.req_pool_indices,
        positions=positions,
        seq_lens=metadata.get_seqlens_int32(),
        out_cache_loc=forward_batch.out_cache_loc,
        pool_size=index_kpool,
        slots_per_page=pool.index_page_size,
        scale_cache=_index_k_scale_cache(pool, layer_id),
    )


def _compress_write_extend_npu(
    key: torch.Tensor,
    gate_score: torch.Tensor,
    layer_id: int,
    metadata: AscendDSAIndexerMetadata,
    compress_ape: torch.Tensor,
) -> None:
    from sgl_kernel_npu.operators.mem_cache import (
        kpool_assemble_softmax_rotate_write_cache,
        scatter_kpool_tail_updates,
    )

    pool = get_token_to_kv_pool()
    kv = pool.layer_router.read(layer_id)
    pool, layer_id = kv.view, kv.view_layer_id
    tail_k_buf, tail_score_buf = pool.get_compress_tail_buffers(layer_id)
    plan = metadata.attn_metadata.kpool_extend_plan
    assert plan is not None, "NPU DSA extend requires kpool_extend_plan"

    # Tail rings stay BF16 in quantized mode
    writes, tails = plan.writes, plan.tails
    if not writes.is_empty:
        kpool_assemble_softmax_rotate_write_cache(
            index_k_cache=pool.get_index_k_buffer(layer_id),
            chunk_k=key,
            chunk_score=gate_score,
            tail_k=tail_k_buf,
            tail_score=tail_score_buf,
            req_pool_idx=writes.req,
            n_from_tail=writes.n_from_tail,
            chunk_src_start=writes.chunk_src,
            tail_logical_base=writes.tail_logical_base,
            ape=compress_ape,
            loc=writes.write_loc,
            scale_cache=_index_k_scale_cache(pool, layer_id),
        )
    if not tails.is_empty:
        scatter_kpool_tail_updates(
            pool=pool,
            chunk_k=key,
            chunk_score=gate_score,
            tail_k=tail_k_buf,
            tail_score=tail_score_buf,
            req_pool_idx=tails.req,
            dst_logical_start=tails.dst_logical_start,
            chunk_src_start=tails.chunk_src,
            n_write=tails.n_write,
        )
