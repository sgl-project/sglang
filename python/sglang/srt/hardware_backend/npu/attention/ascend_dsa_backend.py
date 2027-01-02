from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.configs.model_config import get_dsa_index_kpool
from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
    AscendAttnBackend,
    AscendAttnMultiStepDraftBackend,
    ForwardMetadata,
)
from sglang.srt.hardware_backend.npu.attention.hif8_sparse_mla import HiF8SparseMLA
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import BaseIndexerMetadata
from sglang.srt.layers.attention.dsa.dsa_token_shard import (
    dsa_token_shard_cumulative_query_lens,
    dsa_token_shard_key_lens,
    get_dsa_token_shard_plan,
)
from sglang.srt.layers.attention.dsa.kpool_plan import (
    KPoolExtendPlan,
    KPoolWritePlan,
    init_kpool_extend_metadata,
    init_kpool_write_plan_capture,
    update_kpool_write_plan,
)
from sglang.srt.layers.cp.base import get_cp_strategy
from sglang.srt.layers.cp.interleave import is_interleave_extend
from sglang.srt.layers.cp.interleave_kpool import materialize_compression_inputs
from sglang.srt.layers.cp.padding import pad_local_rows
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.model_executor.model_runner import ModelRunner


@dataclass(frozen=True)
class AscendDSACPReadMetadata:
    """Vendor query view; full-request KPool metadata remains unchanged.

    Like GPU local_query_inputs, this view only changes reads. Interleaved
    queries are one-query segments for the Ascend request-level indexer ABI.
    """

    pool_query_ends: torch.Tensor
    pool_key_lens: torch.Tensor
    pool_tail_lens: torch.Tensor
    pool_page_table: torch.Tensor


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
    hif8: Optional[HiF8SparseMLA] = None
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
        if self.dsa_dcp_target:
            raise NotImplementedError("Ascend DSA KPool does not support DCP attention")
        self.needs_cpu_seq_lens = False
        hf_config = model_runner.model_config.hf_config
        self.dsa_index_kpool = get_dsa_index_kpool(hf_config)
        self.use_hif8 = getattr(model_runner, "kv_cache_dtype_str", None) == "hif8"
        if self.use_hif8:
            if self.dcp_size > 1 or self.attn_cp_size > 1:
                raise ValueError("HiF8 DSA does not support PCP or DCP")
            if self.enable_sparsity_driven_kv_offload:
                raise ValueError("HiF8 DSA requires the native KV pool")
            if model_runner.server_args.indexer_kv_cache_dtype is not None:
                raise ValueError("HiF8 DSA uses the FP8 KPool indexer")

        if self.dsa_index_kpool > 1:
            assert self.page_size % self.dsa_index_kpool == 0, (
                "Ascend DSA KPool requires a pool size that "
                f"divides page_size; got page_size={self.page_size}, "
                f"index_kpool={self.dsa_index_kpool}."
            )
            # Allocator pages own a whole index page; attention still reads
            # 128-token physical KV pages. Metadata inherits this value.
            self.page_size //= self.dsa_index_kpool

        if self.use_hif8 and self.is_draft_worker:
            self._hif8_draft_stream = torch.npu.Stream(device=self.device)

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        super().init_forward_metadata_in_graph(forward_batch)
        if not (self.use_hif8 and self.is_draft_worker):
            return
        if not forward_batch.forward_mode.is_decode():
            return
        seed = getattr(forward_batch.spec_info, "dsa_topk_indices", None)
        metadata = self.forward_metadata
        if (
            seed is None
            or metadata.hif8 is None
            or seed.shape
            != (metadata.cache_lens_int32.numel(), HiF8SparseMLA.FUSED_TOPK_WIDTH)
            or seed.dtype != torch.int32
            or not seed.is_contiguous()
        ):
            return
        metadata.hif8.prepare_draft(
            self._hif8_draft_stream,
            seed,
            metadata.pool_query_ends,
            metadata.cache_lens_int32,
            metadata.real_page_table.shape[1] * self.page_size,
            self.kv_lora_rank,
        )

    def _new_hif8_state(self, batch, heads, capacity):
        from sgl_kernel_npu.operators import attention

        return HiF8SparseMLA(attention, self.device, batch, heads, capacity)

    def _forward_hif8_sparse(self, q, cache, indices, layer, forward_batch, is_prefill):
        if q.shape[0] == 0:
            return q
        metadata = self.forward_metadata
        shard = get_dsa_token_shard_plan(forward_batch) if is_prefill else None
        if shard is not None:
            query_ends = dsa_token_shard_cumulative_query_lens(
                forward_batch, shard, q.device
            )
            kv_lens = dsa_token_shard_key_lens(forward_batch, shard, q.device)
            max_q = q.shape[0]
        else:
            query_ends = metadata.pool_query_ends
            kv_lens = metadata.cache_lens_int32
            max_q = q.shape[0] if is_prefill else q.shape[0] // kv_lens.numel()
        if metadata.hif8 is None:
            # Eager prefill can redistribute query heads across TP ranks.
            metadata.hif8 = self._new_hif8_state(
                kv_lens.numel(), q.shape[1], q.shape[0]
            )
        return metadata.hif8.forward(
            layer,
            q,
            cache,
            self._pad_topk_indices(indices, q.shape[0]),
            metadata.real_page_table,
            query_ends,
            kv_lens,
            max_q,
            fixed_width=not is_prefill,
        )

    def forward_mtp(
        self,
        q,
        k,
        v,
        layer,
        forward_batch: ForwardBatch,
        save_kv_cache: bool,
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
        q_descale: Optional[torch.Tensor] = None,
    ):
        raise NotImplementedError(
            "Ascend DSA KPool requires sparse attention (topk_indices); "
            "dense MTP paths are not supported."
        )

    def _create_forward_metadata(self) -> AscendDSAForwardMetadata:
        return AscendDSAForwardMetadata(page_size=self.page_size)

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        """Build live metadata for eager prefill/decode/speculative.

        Graph runners also use this entry point when metadata is prepared eagerly.
        """
        metadata = self._create_forward_metadata()
        self.forward_metadata = metadata
        self.graph_mode = False
        self._update_dsa_metadata(forward_batch, metadata, in_capture=False)

        if is_interleave_extend(forward_batch):
            self.prepare_dsa_cp_metadata(forward_batch)

    def _alloc_graph_metadata(
        self,
        bs: int,
        forward_mode: ForwardMode,
        seq_lens: torch.Tensor,
        out_cache_loc: Optional[torch.Tensor] = None,
    ) -> AscendDSAForwardMetadata:
        metadata = self._create_forward_metadata()
        metadata.block_tables = self.graph_metadata["block_tables"][:bs, :]
        metadata.real_page_table = metadata.block_tables
        metadata.cache_lens_int32 = torch.empty_like(seq_lens[:bs], dtype=torch.int32)
        metadata.seq_lens = metadata.cache_lens_int32
        width = (
            self.speculative_num_draft_tokens
            if forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2()
            else 1
        )
        metadata.actual_seq_lengths_q = torch.arange(
            width,
            (bs + 1) * width,
            width,
            dtype=torch.int32,
            device=seq_lens.device,
        )
        if self.use_hif8:
            capacity = max(
                bs * width,
                out_cache_loc.shape[0] if out_cache_loc is not None else 0,
            )
            metadata.hif8 = self._new_hif8_state(bs, self.tp_q_head_num, capacity)
        self.graph_metadata[bs] = metadata
        return metadata

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ) -> None:
        """Prepare metadata outside the captured attention graph.

        Bind buffers at capture time and refresh their contents in place before replay.
        """
        if forward_batch.forward_mode.is_extend_without_speculative():
            raise NotImplementedError(
                "Ascend DSA KPool requires eager prefill; "
                "set --disable-prefill-cuda-graph."
            )
        bs = forward_batch.batch_size
        # --- Graph capture and replay buffers ---
        if in_capture:
            metadata = self._alloc_graph_metadata(
                bs,
                forward_batch.forward_mode,
                forward_batch.seq_lens,
                forward_batch.out_cache_loc,
            )
        else:
            metadata = self.graph_metadata[bs]
        self.forward_metadata = metadata
        self.graph_mode = True
        self._update_dsa_metadata(forward_batch, metadata, in_capture=in_capture)

    def _update_dsa_metadata(
        self,
        forward_batch: ForwardBatch,
        metadata: AscendDSAForwardMetadata,
        *,
        in_capture: bool,
    ) -> None:
        bs = forward_batch.batch_size
        mode = forward_batch.forward_mode
        is_verify = mode.is_target_verify()
        is_draft_extend = mode.is_draft_extend_v2()
        is_prefill = mode.is_extend_without_speculative()
        is_decode_or_idle = mode.is_decode_or_idle()
        seq_lens = forward_batch.seq_lens[:bs].int()
        seq_lens_cpu = forward_batch.seq_lens_cpu
        draft_width = self.speculative_num_draft_tokens
        width = draft_width if is_verify or is_draft_extend else 1
        # --- KV visibility by forward mode ---
        if is_verify:
            offset = width
        elif is_decode_or_idle and forward_batch.spec_info is not None:
            offset = self.speculative_step_id + 1
        else:
            offset = 0
        cache_lens = seq_lens + offset if offset else seq_lens

        # --- Physical page table and shared KV lengths ---
        # Only a host scalar can bound a Python slice. The device lengths still
        # determine which entries the attention and indexer may read.
        row_width = self.req_to_token.shape[1]
        if (
            seq_lens_cpu is not None and bs
        ):  # seq_len already in cpu and non-empty batch
            bound = int(seq_lens_cpu[:bs].max().item()) + offset
        elif (
            host_bound := getattr(forward_batch, "max_seq_len_host", None)
        ) is not None:
            bound = host_bound + (draft_width if is_draft_extend else offset)
        else:
            bound = row_width
        bound = min(row_width, max(1, bound))
        page_locs = self.req_to_token[
            forward_batch.req_pool_indices[:bs], : bound : self.page_size
        ]
        page_table = page_locs // self.page_size

        if self.graph_mode:
            self._copy_page_table(metadata.block_tables, page_table)
            metadata.cache_lens_int32.copy_(cache_lens)
        else:
            metadata.block_tables = metadata.real_page_table = page_table
            metadata.cache_lens_int32 = cache_lens

        # --- Query boundaries for prefill and uniform decode ---
        # Capture initializes uniform query ends once. The pooled reader uses
        # the same endpoints with padded/idle requests masked to zero queries.
        if is_prefill:
            query_ends = forward_batch.extend_seq_lens[:bs].cumsum(0, dtype=torch.int32)
            metadata.actual_seq_lengths_q = query_ends
        elif self.graph_mode:
            query_ends = metadata.actual_seq_lengths_q
        else:
            query_ends = torch.arange(
                width,
                (bs + 1) * width,
                width,
                dtype=torch.int32,
                device=seq_lens.device,
            )
            metadata.actual_seq_lengths_q = query_ends

        ratio = self.dsa_index_kpool
        if ratio > 1:
            self._update_kpool_metadata(
                forward_batch,
                metadata,
                query_ends,
                seq_lens,
                width=width,
                is_prefill=is_prefill,
                is_verify=is_verify,
                is_draft_extend=is_draft_extend,
                in_capture=in_capture,
            )

        metadata.seq_lens = metadata.cache_lens_int32

    @staticmethod
    def _copy_page_table(dst: torch.Tensor, src: torch.Tensor) -> None:
        pages = src.shape[1]
        dst[:, :pages].copy_(src)
        if pages < dst.shape[1]:
            dst[:, pages:].zero_()

    def _update_kpool_metadata(
        self,
        forward_batch: ForwardBatch,
        metadata: AscendDSAForwardMetadata,
        query_ends: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        width: int,
        is_prefill: bool,
        is_verify: bool,
        is_draft_extend: bool,
        in_capture: bool,
    ) -> None:
        bs = forward_batch.batch_size
        mode = forward_batch.forward_mode
        ratio = self.dsa_index_kpool
        real_bs = bs - getattr(forward_batch, "num_padding", 0)
        if getattr(forward_batch, "actual_forward_mode", mode).is_idle():
            query_ends = torch.zeros_like(query_ends)
        elif not is_prefill and real_bs < bs:
            query_ends = query_ends.clamp_max(real_bs * width)
        lens = metadata.cache_lens_int32
        pooled_pages = metadata.real_page_table[:, ::ratio] // ratio
        if self.graph_mode and not in_capture:
            metadata.pool_query_ends.copy_(query_ends)
            metadata.pool_key_lens.copy_(lens // ratio)
            metadata.pool_tail_lens.copy_(lens % ratio)
            metadata.pool_page_table.copy_(pooled_pages)
        else:
            metadata.pool_query_ends = query_ends.to(torch.int64)
            metadata.pool_key_lens = (lens // ratio).to(torch.int64)
            metadata.pool_tail_lens = (lens % ratio).to(torch.int64)
            metadata.pool_page_table = pooled_pages

        # --- Prefill / mixed KPool write plan ---
        if is_prefill:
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
        # --- Verify / draft extend KPool write plan ---
        elif is_verify or is_draft_extend:
            draft_width = self.speculative_num_draft_tokens
            index_page_size = self.token_to_kv_pool.index_page_size
            if not self.graph_mode or in_capture:
                plan = init_kpool_write_plan_capture(
                    metadata,
                    max_bs=bs,
                    kpool=ratio,
                    physical_page_size=self.page_size,
                    num_draft_tokens=draft_width,
                    device=seq_lens.device,
                    is_verify=False,
                    index_page_size=index_page_size,
                    is_v2=is_draft_extend,
                    build_schedule_metadata=False,
                )
                metadata.kpool_write_plan = plan.kpool_write_plan
            update_kpool_write_plan(
                metadata,
                write_start=seq_lens - draft_width if is_draft_extend else seq_lens,
                req_pool_indices=forward_batch.req_pool_indices,
                real_page_table=metadata.real_page_table,
                kpool=ratio,
                physical_page_size=self.page_size,
                num_draft_tokens=draft_width,
                forward_mode=mode,
                index_page_size=index_page_size,
                effective_n_per_batch=(
                    forward_batch.spec_info.num_accept_tokens
                    if is_draft_extend
                    else None
                ),
            )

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
        batch_ids = torch.repeat_interleave(
            torch.arange(forward_batch.batch_size, device=device),
            forward_batch.extend_seq_lens[: forward_batch.batch_size],
            output_size=total,
        ).index_select(0, local_idx)
        positions = forward_batch.positions.index_select(0, local_idx)
        causal_lens = positions.to(torch.int32) + 1
        metadata.cp_query_num_tokens = local_idx.numel()

        # A request-level causal indexer assumes consecutive query positions.
        # Interleave queries have gaps: represent each as a one-query request
        # whose KV endpoint is its original position, including any prefix.
        ratio = self.dsa_index_kpool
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
        cp_metadata = forward_batch.attn_cp_metadata
        padded_batch_ids = pad_local_rows(batch_ids, cp_metadata, dim=0)
        metadata.block_tables = metadata.block_tables.index_select(0, padded_batch_ids)
        local_positions = pad_local_rows(positions, cp_metadata, dim=0)
        metadata.actual_seq_lengths_q = torch.arange(
            1, local_positions.numel() + 1, dtype=torch.int32, device=device
        )
        metadata.actual_seq_lengths_kv = pad_local_rows(
            causal_lens, cp_metadata, dim=0
        ).clamp(min=1)
        forward_batch.dsa_cp_local_positions = local_positions
        forward_batch.dsa_cp_metadata_prepared = True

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

    pool = get_token_to_kv_pool()
    kv = pool.layer_router.read(layer_id)
    pool, layer_id = kv.view, kv.view_layer_id
    from sglang.srt.mem_cache.kv_cache_dtype import (
        QUANT_MODE_MXFP4,
        QUANT_MODE_MXFP8,
        QUANT_MODE_TOKEN_FP8,
        QUANT_MODE_TOKEN_INT8,
    )

    # Drive the recipe off the pool's resolved quant mode. Relying on the
    # _quantize_npu_indexer_activation default (added for the v2 path) would
    # silently re-quantize this legacy pool_key_indexer path with MXFP8.
    pool_quant_mode = getattr(pool, "indexer_quant_mode", None)
    if pool_quant_mode in (QUANT_MODE_MXFP8, QUANT_MODE_MXFP4):
        raise NotImplementedError(
            "The kpool-compressed DSA indexer (pool_key_indexer) does not "
            "support the v2 MX quantized-indexer recipes (mxfp8 / fp4_e2m1). "
            "Use a token-wise recipe (--indexer-kv-cache-dtype=fp8_e4m3 or "
            "int8) or disable the quantized indexer."
        )

    quant_mode = -1  # unquant BF16
    weights_dtype = torch.bfloat16
    if pool_quant_mode == QUANT_MODE_TOKEN_INT8:
        quant_mode = 2  # INT8 quant
        weights_dtype = torch.float16
    elif pool_quant_mode == QUANT_MODE_TOKEN_FP8:
        quant_mode = 0  # FP8 per-token-head quant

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
            quant_mode=pool_quant_mode,
        )
        if quant_mode == 0:
            # PoolKeyIndexer expects one FP8 Q descale per token and head [T, H].
            query_descale = query_descale.squeeze(-1)
        elif quant_mode == 2:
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
        pool_key=pool.get_index_k_buffer(layer_id),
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

    # Only complete requests in the plan may update KPool state. DP/TP
    # synchronization can append token rows that do not form a request.
    num_write_tokens = plan.req.shape[0] * plan.num_draft_tokens
    assert key.shape[0] >= num_write_tokens and gate_score.shape[0] >= num_write_tokens

    pool = get_token_to_kv_pool()
    kv = pool.layer_router.read(layer_id)
    pool, layer_id = kv.view, kv.view_layer_id
    tail_k, tail_score = pool.get_compress_tail_buffers(layer_id)
    kpool_write_tail_and_maybe_compress(
        index_k_cache=pool.get_index_k_buffer(layer_id),
        key=key[:num_write_tokens],
        score=gate_score[:num_write_tokens],
        tail_k=tail_k,
        tail_score=tail_score,
        ape=compress_ape,
        req_pool_indices=plan.req,
        write_start=plan.write_start,
        tail_logical_start=plan.tail_logical_start,
        write_loc=plan.write_loc,
        out_cache_loc=forward_batch.out_cache_loc[:num_write_tokens],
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
