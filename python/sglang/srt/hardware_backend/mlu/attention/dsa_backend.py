"""DSA indexer metadata and sparse attention preparation for MLU."""

from __future__ import annotations

from abc import ABCMeta
from typing import TYPE_CHECKING, Callable

import msgspec
import torch
import torch_mlu_ops

from sglang.kernels.ops.attention.topk_page_table_mlu import topk_page_table_transform_
from sglang.srt.configs.model_config import get_dsa_index_n_heads
from sglang.srt.hardware_backend.mlu.attention.metadata import (
    ForwardMetadata,
    build_forward_metadata,
)
from sglang.srt.hardware_backend.mlu.attention.mla_backend import MLUMLABackend
from sglang.srt.hardware_backend.mlu.attention.utils import validate_attention
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import BaseIndexerMetadata
from sglang.srt.layers.attention.dsa.utils import compute_dsa_seqlens
from sglang.srt.layers.attention.graph_utils import pad_with_zero_rows
from sglang.srt.layers.attention.mqa_logits_utils import (
    mqa_logits_needs_budget_check,
    mqa_logits_row_bytes,
    mqa_logits_rows_per_chunk,
    mqa_logits_static_budget_bytes,
)
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_mode import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.mem_cache.memory_pool import KVCache
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner


MLUDSAPagedScheduleChunks = list[tuple[int, int, torch.Tensor]]


def _paged_mqa_rows_per_chunk(
    *,
    num_rows: int,
    page_table: torch.Tensor,
    page_size: int,
    get_budget_bytes: Callable[[int], int] | None = None,
) -> int:
    max_context_len = page_table.shape[1] * page_size
    if not mqa_logits_needs_budget_check(num_rows=num_rows, num_cols=max_context_len):
        return num_rows

    device_index = page_table.device.index
    if device_index is None:
        device_index = torch.mlu.current_device()
    # Graph buckets need a fixed budget. Eager batches can use current free memory.
    budget = (
        mqa_logits_static_budget_bytes(device_index=device_index)
        if get_budget_bytes is None
        else get_budget_bytes(device_index)
    )
    rows_per_chunk = mqa_logits_rows_per_chunk(
        num_rows=num_rows,
        row_bytes=mqa_logits_row_bytes(max_context_len),
        budget_bytes=budget,
    )
    return rows_per_chunk or num_rows


def _build_dsa_paged_mqa_schedule_metadata(
    seq_lens: torch.Tensor,
    *,
    page_size: int,
    head_num: int,
    q_dtype: torch.dtype,
) -> torch.Tensor:
    return torch_mlu_ops.get_indexer_paged_mqa_logits_metadata(
        context_lens=seq_lens.reshape(-1, 1),
        block_kv=page_size,
        head_num=head_num,
        q_dtype=q_dtype,
        scale_dtype=torch.float32,
        logits_dtype=torch.float32,
    )


class MLUDSAForwardMetadata(ForwardMetadata, kw_only=True):
    """Mutable MLU attention metadata and kernel scheduling state."""

    page_size: int = 64
    # Prefill shares lengths and page indices across layers, but not the keys.
    seq_lens_cpu: torch.Tensor | None = None
    index_k_gather: list[tuple[int, torch.Tensor]] | None = None
    index_k_groups: list[tuple[slice, MLUDSAIndexerMetadata]] | None = None
    # When every visible key fits, all Indexer layers select the same slots.
    k_only_slots: torch.Tensor | None = None
    indexer_positions: torch.Tensor | None = None
    slot_mapping: torch.Tensor | None = None
    extend_lens_cpu: list[int] = msgspec.field(default_factory=list)
    query_len_sum: int = 0
    min_prefill_context_len: int = 0
    request_rows: torch.Tensor | None = None
    row_starts: torch.Tensor | None = None
    row_ends: torch.Tensor | None = None
    row_lengths: torch.Tensor | None = None
    topk_indices_offset: torch.Tensor | None = None
    # Scored Indexer layers select min(visible length, topk) slots per row.
    scored_layer_id: int | None = None
    scored_topk: int = 0
    scored_context_lens: torch.Tensor | None = None
    # Adjacent IndexShare layers consume the same selection and valid lengths.
    sparse_context_lens: torch.Tensor | None = None
    sparse_context_lens_layer_id: int = -1
    sparse_context_lens_layout: (
        tuple[torch.device, torch.dtype, torch.Size, tuple[int, ...]] | None
    ) = None
    # Fixed per capture bucket; eager batches retain their existing budget policy.
    graph_schedule_chunks: MLUDSAPagedScheduleChunks | None = None
    graph_chunk_size: int | None = None
    paged_mqa_schedule_metadata: torch.Tensor | None = None
    paged_mqa_schedule_chunk_metadata: dict[
        tuple[int, int, int, int, torch.dtype],
        MLUDSAPagedScheduleChunks,
    ] = msgspec.field(default_factory=dict)

    def prepare_paged_mqa_schedule(
        self,
        *,
        num_rows: int,
        rows_per_chunk: int,
        page_size: int,
        head_num: int,
        q_dtype: torch.dtype,
        seq_lens: torch.Tensor,
    ) -> MLUDSAPagedScheduleChunks | None:
        """Cache MQA schedules across layers and return None for a single chunk."""
        if rows_per_chunk >= num_rows:
            if self.paged_mqa_schedule_metadata is None:
                self.paged_mqa_schedule_metadata = (
                    _build_dsa_paged_mqa_schedule_metadata(
                        seq_lens[:num_rows],
                        page_size=page_size,
                        head_num=head_num,
                        q_dtype=q_dtype,
                    )
                )
            return None
        key = (num_rows, rows_per_chunk, page_size, head_num, q_dtype)
        cache = self.paged_mqa_schedule_chunk_metadata
        if key not in cache:
            chunks = []
            for start in range(0, num_rows, rows_per_chunk):
                end = min(start + rows_per_chunk, num_rows)
                schedule = _build_dsa_paged_mqa_schedule_metadata(
                    seq_lens[start:end],
                    page_size=page_size,
                    head_num=head_num,
                    q_dtype=q_dtype,
                )
                chunks.append((start, end, schedule))
            cache[key] = chunks
        return cache[key]

    def get_active_token_count(self, num_tokens: int, *, is_prefill: bool) -> int:
        # Index K and latent KV must skip the same DP padding rows.
        return (
            self.query_len_sum if is_prefill else min(num_tokens, self.seq_lens.numel())
        )

    def get_slot_mapping(
        self, out_cache_loc: torch.Tensor, num_tokens: int
    ) -> torch.Tensor:
        # Index K and latent KV writes use the same physical token slots.
        if self.slot_mapping is None:
            self.slot_mapping = out_cache_loc[:num_tokens].to(torch.int32).contiguous()
        return self.slot_mapping


class _IndexerMetadataMeta(type(msgspec.Struct), ABCMeta):
    """Combine Struct fields with the shared Indexer ABC's inherited interface."""


class MLUDSAIndexerMetadata(
    msgspec.Struct,
    BaseIndexerMetadata,
    metaclass=_IndexerMetadataMeta,
    frozen=True,
):
    """Indexer access to batch-owned MLU metadata and TMO schedules."""

    attn_metadata: MLUDSAForwardMetadata

    def get_seqlens_int32(self) -> torch.Tensor:
        return self.attn_metadata.seq_lens

    def get_page_table_64(self) -> torch.Tensor:
        return self.attn_metadata.block_tables

    def get_page_table_1(self) -> torch.Tensor:
        raise NotImplementedError(
            "MLU DSA does not materialize token-level page tables."
        )

    def get_seqlens_expanded(self) -> torch.Tensor:
        lengths = self.attn_metadata.row_lengths
        return lengths if lengths is not None else self.attn_metadata.seq_lens

    def prepare_scored_context_lens(self, layer_id: int, topk: int) -> None:
        meta = self.attn_metadata
        if meta.scored_context_lens is None or meta.scored_topk != topk:
            meta.scored_context_lens = compute_dsa_seqlens(
                self.get_seqlens_expanded(), dsa_index_topk=topk
            )
            meta.scored_topk = topk
        meta.scored_layer_id = layer_id

    def get_indexer_kvcache_range(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.attn_metadata.row_starts, self.attn_metadata.row_ends

    def get_indexer_seq_len(self) -> torch.Tensor:
        """MLU cache gathering consumes the existing host-side lengths."""
        return self.get_indexer_seq_len_cpu()

    def get_indexer_seq_len_cpu(self) -> torch.Tensor:
        return self.attn_metadata.seq_lens_cpu

    def prepare_ragged_groups(
        self,
        pool: KVCache,
        get_budget_bytes: Callable[[int], int],
        prefix_lens_cpu: list[int],
    ) -> list[tuple[slice, MLUDSAIndexerMetadata]] | None:
        """Bound packed K before logits chunking, keeping each request intact."""
        meta = self.attn_metadata
        if meta.index_k_gather is not None:
            return meta.index_k_groups

        # Each request's first query sees its cached prefix and itself.
        meta.min_prefill_context_len = min(prefix_lens_cpu, default=-1) + 1
        pool = pool.layer_router.view(IdSpaceKind.FULL)
        lengths = self.get_indexer_seq_len().tolist()
        meta.index_k_gather = pool.index_key_cache.prepare_gather(
            lengths=lengths, page_indices=self.get_logical_page_table()
        )
        if len(lengths) < 2:
            return None

        # Allow for the last partial page written by gather().
        budget = get_budget_bytes(meta.block_tables.device.index)
        max_tokens = budget // pool.index_bytes_per_token - (pool.index_page_size - 1)
        if sum(lengths) <= max_tokens:
            return None

        groups = []
        start = row_start = key_start = 0
        while start < len(lengths):
            end = start + 1
            tokens = lengths[start]
            while end < len(lengths) and tokens + lengths[end] <= max_tokens:
                tokens += lengths[end]
                end += 1
            row_end = row_start + sum(meta.extend_lens_cpu[start:end])
            rows = slice(row_start, row_end)
            # K bounds are group-relative. Slot lookup still uses the full page table.
            group = msgspec.structs.replace(
                meta,
                index_k_gather=meta.index_k_gather[start:end],
                row_starts=meta.row_starts[rows] - key_start,
                row_ends=meta.row_ends[rows] - key_start,
                row_lengths=meta.row_lengths[rows],
                request_rows=meta.request_rows[rows],
            )
            groups.append((rows, MLUDSAIndexerMetadata(attn_metadata=group)))
            start, row_start = end, row_end
            key_start += tokens
        meta.index_k_groups = groups
        return groups

    def gather_index_k(self, pool: KVCache, layer_id: int) -> torch.Tensor:
        kv = pool.layer_router.read(layer_id)
        return kv.view.index_key_cache.gather(
            kv.view_layer_id, self.attn_metadata.index_k_gather
        )

    def get_dsa_extend_len_cpu(self) -> list[int]:
        return self.attn_metadata.extend_lens_cpu

    def get_token_to_batch_idx(self) -> torch.Tensor:
        return self.attn_metadata.request_rows

    @property
    def paged_mqa_schedule_metadata(self) -> torch.Tensor | None:
        return self.attn_metadata.paged_mqa_schedule_metadata

    def get_paged_mqa_schedule_chunks(
        self,
        *,
        row_count: int,
        page_size: int,
        head_num: int,
        q_dtype: torch.dtype,
        get_budget_bytes: Callable[[int], int],
    ) -> MLUDSAPagedScheduleChunks | None:
        """Return schedules only when the memory policy requires multiple chunks.

        The forward metadata owns these tensors. Graph refresh updates them
        in place, so this adapter must keep returning the same cached buffers.
        """
        if row_count == 0:
            return None
        if self.attn_metadata.graph_chunk_size is not None:
            return self.attn_metadata.graph_schedule_chunks
        rows_per_chunk = _paged_mqa_rows_per_chunk(
            num_rows=row_count,
            page_table=self.get_page_table_64(),
            page_size=page_size,
            get_budget_bytes=get_budget_bytes,
        )
        return self.attn_metadata.prepare_paged_mqa_schedule(
            num_rows=row_count,
            rows_per_chunk=rows_per_chunk,
            page_size=page_size,
            head_num=head_num,
            q_dtype=q_dtype,
            seq_lens=self.get_seqlens_int32(),
        )

    def topk_transform(
        self,
        logits: torch.Tensor,
        topk: int,
        *,
        query_row_start: int = 0,
        ks: torch.Tensor | None = None,
        ke_offset: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Select packed ragged or request-relative paged scores into physical slots.

        Ragged scoring supplies packed K starts through ks; TMO top-k returns
        indices relative to each interval. Both ragged and paged chunks use
        query_row_start to slice the batch metadata.
        """
        query_row_end = query_row_start + logits.shape[0]
        row_slice = slice(query_row_start, query_row_end)
        if ks is not None:
            indices = torch_mlu_ops.indexer_top_k(
                logits.contiguous(),
                topk,
                row_starts=ks.contiguous(),
                row_ends=self.attn_metadata.row_ends[row_slice],
            )
        else:
            lengths = (
                self.get_seqlens_expanded()[row_slice]
                if ke_offset is None
                else ke_offset
            )
            indices = torch_mlu_ops.indexer_top_k(
                logits, topk, seq_lens=lengths, next_n=1
            )
        # Decode has one query per request. Prefill groups keep global request IDs.
        table = self.get_page_table_64()
        rows = self.get_token_to_batch_idx()
        if rows is None:
            table = table[row_slice]
        else:
            rows = rows[row_slice]
        # TMO only pads rows with fewer than topk visible keys.
        needs_mask = ks is None or self.attn_metadata.min_prefill_context_len < topk
        return topk_page_table_transform_(
            indices=indices,
            page_table=table,
            row_batch=rows,
            page_size=self.attn_metadata.page_size,
            mask_padding=needs_mask,
        )


class MLUDSABackend(MLUMLABackend):
    """Prepare DSA metadata while reusing the MLA backend infrastructure."""

    metadata_cls = MLUDSAForwardMetadata
    needs_cpu_seq_lens = True

    def __init__(self, model_runner: ModelRunner) -> None:
        super().__init__(model_runner)
        if self.page_size not in (1, 16, 32, 64, 128):
            raise NotImplementedError(
                "MLU DSA supports page sizes 1, 16, 32, 64 or 128."
            )
        self.indexer_q_dtype = torch.bfloat16
        self.indexer_n_heads = get_dsa_index_n_heads(
            model_runner.model_config.hf_config
        )
        if self.indexer_n_heads not in (32, 64):
            raise NotImplementedError(
                f"MLU DSA supports 32 or 64 Indexer heads, got {self.indexer_n_heads}."
            )

    def _use_grouped_verify(self, forward_batch: ForwardBatch) -> bool:
        # Each verify query selects its own sparse KV slots.
        return False

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        mode = forward_batch.forward_mode
        if mode.is_idle():
            return
        if mode.is_target_verify() or mode.is_draft_extend_v2():
            width = forward_batch.spec_info.num_tokens_per_req
            # Bound eager indexer logits without syncing device-only lengths.
            req_to_token = self.req_to_token
            seq_lens_cpu = forward_batch.seq_lens_cpu
            if seq_lens_cpu is not None and seq_lens_cpu.numel():
                max_seq_len_kv = int(seq_lens_cpu.max())
                # Draft extend already includes the draft tokens in seq_lens.
                if mode.is_target_verify():
                    max_seq_len_kv += width
                req_to_token = req_to_token[:, :max_seq_len_kv]
            self.forward_metadata = build_forward_metadata(
                forward_batch,
                req_to_token,
                self.page_size,
                metadata_cls=self.metadata_cls,
            )
            self.forward_metadata.page_size = self.page_size
            self.forward_metadata.extend_lens_cpu = [width] * forward_batch.batch_size
            return
        if not (mode.is_decode() or mode == ForwardMode.EXTEND):
            raise NotImplementedError(
                f"MLU DSA attention does not support forward mode {mode!r}."
            )
        seq_lens_cpu = torch.as_tensor(
            forward_batch.seq_lens_cpu
            if forward_batch.seq_lens_cpu is not None
            else forward_batch.seq_lens,
            dtype=torch.int32,
            device="cpu",
        )
        seq_lens_list = seq_lens_cpu.tolist()
        max_seq_len_kv = max(seq_lens_list, default=0)
        metadata = build_forward_metadata(
            forward_batch=forward_batch,
            req_to_token=self.req_to_token[:, :max_seq_len_kv],
            page_size=self.page_size,
            metadata_cls=MLUDSAForwardMetadata,
        )
        metadata.seq_lens_cpu = seq_lens_cpu
        metadata.extend_lens_cpu = (
            forward_batch.extend_seq_lens_cpu
            if mode.is_extend_without_speculative()
            else [1] * forward_batch.batch_size
        )
        metadata.page_size = self.page_size
        seq_lens = metadata.seq_lens
        if mode.is_extend_without_speculative():
            metadata.query_len_sum = sum(forward_batch.extend_seq_lens_cpu)
            lengths = forward_batch.extend_seq_lens
            request_rows = torch.repeat_interleave(
                torch.arange(
                    seq_lens.numel(), dtype=torch.int64, device=seq_lens.device
                ),
                lengths,
                output_size=metadata.query_len_sum,
            )
            query_starts = forward_batch.extend_start_loc
            local_query_rows = (
                torch.arange(
                    metadata.query_len_sum,
                    dtype=torch.int64,
                    device=seq_lens.device,
                )
                - query_starts[request_rows]
            )
            row_starts = metadata.cu_seqlens_kv[:-1][request_rows]
            row_lengths = (
                seq_lens[request_rows].to(torch.int64)
                - lengths[request_rows].to(torch.int64)
                + local_query_rows
                + 1
            )
            metadata.request_rows = request_rows
            metadata.row_starts = row_starts.to(torch.int32).contiguous()
            metadata.row_lengths = row_lengths.to(torch.int32).contiguous()
            metadata.row_ends = metadata.row_starts + metadata.row_lengths
        self.forward_metadata = metadata

    def get_indexer_metadata(
        self, layer_id: int, forward_batch: ForwardBatch
    ) -> MLUDSAIndexerMetadata:
        # A new Indexer selection invalidates lengths, even with the same layout.
        self.forward_metadata.scored_layer_id = None
        self.forward_metadata.sparse_context_lens = None
        return MLUDSAIndexerMetadata(attn_metadata=self.forward_metadata)

    def _build_dsa_paged_mqa_schedule_metadata(
        self, seq_lens: torch.Tensor
    ) -> torch.Tensor:
        return _build_dsa_paged_mqa_schedule_metadata(
            seq_lens,
            page_size=self.page_size,
            head_num=self.indexer_n_heads,
            q_dtype=self.indexer_q_dtype,
        )

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ) -> None:
        if forward_batch.forward_mode.is_idle():
            return
        # Bind batch-sized views; device metadata updates run inside the graph.
        super().init_forward_metadata_out_graph(
            forward_batch=forward_batch, in_capture=in_capture
        )
        self.bind_dsa_graph_metadata(forward_batch.batch_size)

    def bind_dsa_graph_metadata(
        self, batch_size: int, *, reuse_topk: bool = False
    ) -> None:
        """Reserve schedule buffers per capture bucket for in-place replay updates."""
        metadata = self.forward_metadata
        metadata.page_size = self.page_size
        # Persistent graph buckets must not retain a previous forward's lengths.
        metadata.sparse_context_lens = None

        if reuse_topk or metadata.graph_chunk_size is not None:
            return

        num_rows = metadata.seq_lens.numel()
        metadata.extend_lens_cpu = [num_rows // batch_size] * batch_size
        metadata.graph_chunk_size = _paged_mqa_rows_per_chunk(
            num_rows=num_rows,
            page_table=metadata.block_tables,
            page_size=self.page_size,
        )
        metadata.graph_schedule_chunks = metadata.prepare_paged_mqa_schedule(
            num_rows=num_rows,
            rows_per_chunk=metadata.graph_chunk_size,
            page_size=self.page_size,
            head_num=self.indexer_n_heads,
            q_dtype=self.indexer_q_dtype,
            seq_lens=torch.ones_like(metadata.seq_lens),
        )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        if forward_batch.forward_mode.is_idle():
            return
        super().init_forward_metadata_in_graph(forward_batch)
        self.refresh_dsa_graph_metadata()

    def refresh_dsa_graph_metadata(self) -> None:
        # Capture must recreate these tensors after the per-query lengths are filled.
        metadata = self.forward_metadata
        metadata.sparse_context_lens = None
        metadata.scored_context_lens = None
        metadata.indexer_positions = None
        metadata.slot_mapping = None
        # A seeded draft still writes KV, but never runs the paged indexer.
        if metadata.graph_chunk_size is None:
            return
        seq_lens = metadata.seq_lens
        # The captured indexer reads schedules at fixed addresses.
        if metadata.graph_schedule_chunks is None:
            metadata.paged_mqa_schedule_metadata.copy_(
                self._build_dsa_paged_mqa_schedule_metadata(seq_lens)
            )
        else:
            for start, end, schedule in metadata.graph_schedule_chunks:
                schedule.copy_(
                    self._build_dsa_paged_mqa_schedule_metadata(seq_lens[start:end])
                )

    def _forward_with_dp_padding(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        num_tokens: int,
        save_kv_cache: bool,
        **kwargs,
    ) -> torch.Tensor:
        assert k is not None
        # Trim queries and topk_indices together using the indexer's KV rows.
        return self._forward_sparse(
            q, k, v, layer, forward_batch, save_kv_cache, **kwargs
        )

    def _forward_sparse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor | None,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        validate_attention(layer=layer, sinks=kwargs.get("sinks"))
        topk_indices = kwargs.get("topk_indices")

        is_prefill = forward_batch.forward_mode.is_extend_without_speculative()

        metadata = self.forward_metadata
        q = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        k = k.view(-1, layer.tp_k_head_num, layer.qk_head_dim)
        v = None
        output_token_count = q.shape[0]
        active_token_count = metadata.get_active_token_count(
            output_token_count, is_prefill=is_prefill
        )
        if active_token_count == 0:
            return q.new_zeros(
                (output_token_count, layer.tp_q_head_num * layer.v_head_dim)
            )
        if is_prefill or active_token_count < output_token_count:
            q = q[:active_token_count]
            k = k[:active_token_count]
            topk_indices = topk_indices[:active_token_count]
        out_buffer = None
        if is_prefill:
            # Write directly into the active rows of the BCG output buffer.
            attn_out = getattr(forward_batch, "_attn_output", None)
            heads, head_dim = layer.tp_q_head_num, layer.v_head_dim
            if (
                attn_out is not None
                and attn_out.shape == (active_token_count, heads * head_dim)
                and attn_out.dtype == q.dtype
                and attn_out.is_contiguous()
            ):
                out_buffer = attn_out.view(active_token_count, 1, heads, head_dim)
        if save_kv_cache:
            self.token_to_kv_pool.set_kv_buffer(
                layer=layer,
                loc_info=metadata.get_slot_mapping(
                    forward_batch.out_cache_loc, active_token_count
                ),
                cache_k=k,
                cache_v=v,
            )

        physical_slots = topk_indices
        # Adjacent IndexShare layers reuse the producer's valid slot counts.
        slot_layout = (
            physical_slots.device,
            physical_slots.dtype,
            physical_slots.shape,
            physical_slots.stride(),
        )
        if (
            metadata.sparse_context_lens is None
            or layer.layer_id != metadata.sparse_context_lens_layer_id + 1
            or slot_layout != metadata.sparse_context_lens_layout
        ):
            # BCG copies K-only slots into a fixed buffer, so compare active shapes.
            is_k_only = (
                is_prefill
                and metadata.k_only_slots is not None
                and physical_slots.shape == metadata.k_only_slots.shape
            )
            scored_lens = metadata.scored_context_lens
            if is_k_only:
                metadata.sparse_context_lens = metadata.row_lengths
            elif (
                metadata.scored_layer_id == layer.layer_id
                and scored_lens is not None
                and physical_slots.shape == (scored_lens.numel(), metadata.scored_topk)
            ):
                metadata.sparse_context_lens = scored_lens
            else:
                metadata.sparse_context_lens = (physical_slots >= 0).sum(
                    dim=1, dtype=torch.int32
                )
            metadata.sparse_context_lens_layout = slot_layout
        metadata.sparse_context_lens_layer_id = layer.layer_id
        sparse_context_lens = metadata.sparse_context_lens

        # Each physical token slot is a block of size one for sparse attention.
        k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id).view(
            -1, 1, 1, layer.qk_head_dim
        )

        out = self._forward_mla_cached_kv_attention(
            q=q,
            layer=layer,
            k_cache=k_cache,
            block_tables=physical_slots,
            context_lens=sparse_context_lens,
            max_context_len=physical_slots.shape[1],
            out=out_buffer,
        )
        if active_token_count == output_token_count:
            return out

        return pad_with_zero_rows(out, output_token_count)

    # HybridLinearAttnBackend calls these entry points directly.
    forward_decode = _forward_sparse
    forward_extend = _forward_sparse
