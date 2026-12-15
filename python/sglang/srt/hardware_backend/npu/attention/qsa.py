# SPDX-License-Identifier: Apache-2.0
# FIA page handling is adapted from vllm_ascend/models/qwen4_exp/fia.py.
# Prefill routing and the indexer's request layout follow attention_dispatch.py
# and lightning_indexer.py in the same directory.
"""Qwen sparse attention with logical block IDs throughout the NPU path."""

from functools import lru_cache
from itertools import accumulate, groupby

import torch
import torch.nn.functional as F
from sgl_kernel_npu.operators import attention
from sgl_kernel_npu.operators.indexer import (
    lightning_indexer_v2,
    lightning_indexer_v2_metadata,
)
from sgl_kernel_npu.operators.norm import can_use_qsa_rmsnorm_mrope, qsa_rmsnorm_mrope

from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.attention.qsa.metadata import compressed_decode_view
from sglang.srt.layers.attention.qsa.tp_shard import QSAPrefillTPLayout, qsa_all_to_all
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QSAMTPSharedSparseIndices,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.common import round_up

# Path selection (token counts).
_ROPE_LOOKUP_MAX_ROWS = 128
_INDEXER_TP_MIN_QUERY_ROWS = 1024
_GBSA_PREFILL_MIN_PREFIX_TOKENS = 24 * 1024
_MAX_TESTED_DIRECT_VERIFY_TOKENS = 8

# FIA mask workspace. Each row may also update one incomplete tail block.
_FIA_MAX_ROWS = 4096
_FIA_MASK_BYTES = 64 << 20
_FIA_TAIL_UPDATE_SLOTS = 1
_FIA_UPDATE_ALIGNMENT = 8

# CANN mode IDs are specific to each operator.
_GBSA_LAYOUT_KV_HEAD_QUERY_BLOCK_TOPK = 4
_GBSA_CAUSAL_MASK = 1
_GBSA_INCLUDE_PARTIAL_TAIL = 1
_GBSA_FP32_SOFTMAX = 0
_FIA_FULL_MASK = 0
_FIA_HIGH_PRECISION = 0
_INDEXER_RIGHT_ALIGNED_CAUSAL_MASK = 3

_GBSA_QUERY_BLOCK_SIZE = 1
_GBSA_MIN_KV_LENGTH = 1
_INDEXER_MIN_BLOCK_COUNT = 1
_PADDING_PAGE_ID = 0
_INVALID_BLOCK_ID = -1


def norm_rope(tensor, positions, norm, rotary):
    """Normalize and rotate indexer Q or K in one call, or return None to fall back."""
    if not (
        # The fused rotation uses NeoX pairs and interleaves axes for image positions.
        rotary.is_neox_style
        and (positions.ndim == 1 or getattr(rotary, "mrope_interleaved", False))
        and not getattr(rotary, "mrope_interleaved_glm", False)
        and can_use_qsa_rmsnorm_mrope(
            tensor.dtype,
            norm.weight.dtype,
            rotary.rotary_dim,
            head_dim=tensor.shape[-1],
        )
    ):
        return None
    cache = rotary.cos_sin_cache
    # For short batches, let the fused kernel look up RoPE values itself.
    lookup = positions.ndim == 2 and positions.size(-1) <= _ROPE_LOOKUP_MAX_ROWS
    return qsa_rmsnorm_mrope(
        tensor,
        norm.weight,
        cache if lookup else cache[positions.long()].to(tensor.dtype),
        norm.variance_epsilon,
        getattr(rotary, "mrope_section", None) or (),
        rotary.rotary_dim,
        positions=positions if lookup else None,
    )


class GBSAMetadata:
    def __init__(
        self, pages, cu_q, lengths, visible, heads, max_query, *, profile, page_size
    ):
        """Prepare the page table, lengths and work schedule that QSA layers share."""
        self.pages = pages
        self.profile = profile
        self.page_size = page_size
        self.options = dict(
            cu_seqlens_q=cu_q,
            seqused_kv=lengths,
            layout_q="TND",
            layout_kv="PA_BBND",
            layout_sparse_pattern=_GBSA_LAYOUT_KV_HEAD_QUERY_BLOCK_TOPK,
            mask_mode=_GBSA_CAUSAL_MASK,
            residual_block_mode=_GBSA_INCLUDE_PARTIAL_TAIL,
            is_consistent_topk=False,
            softmax_precision=_GBSA_FP32_SOFTMAX,
        )
        counts = (visible // profile.compress_ratio).clamp_max(profile.block_topk)
        self.counts = counts.expand(heads[1], -1).contiguous()
        # Only the index shape and counts enter the schedule. IDs are layer-local.
        self.shape = self.counts.new_empty((*self.counts.shape, profile.block_topk))
        self.heads = heads
        self.max_query = max_query
        self.schedule = self.build()

    def build(self):
        """Split GBSA work across cores based on the block count for each query."""
        return attention.generic_block_sparse_attention_metadata(
            self.shape,
            self.counts,
            *self.heads,
            [_GBSA_QUERY_BLOCK_SIZE, self.profile.compress_ratio],
            max_seqlen_q=self.max_query,
            max_seqlen_kv=self.pages.shape[1] * self.page_size,
            **self.options,
        )

    def refresh_graph(self, lengths):
        """Update lengths and the schedule at the addresses recorded in the graph."""
        self.options["seqused_kv"].copy_(lengths.clamp_min(_GBSA_MIN_KV_LENGTH))
        counts = (lengths // self.profile.compress_ratio).clamp_max(
            self.profile.block_topk
        )
        self.counts.copy_(counts)
        self.schedule.copy_(self.build())

    def attend(self, q, k, v, blocks, scale):
        """Run GBSA with this layer's selected block IDs and the shared schedule."""
        ids, counts = attention.qsa_sort_count_groups(blocks.contiguous())
        num_kv_heads = k.size(2)
        ids = ids.expand(num_kv_heads, -1, -1).contiguous()
        counts = counts.expand(num_kv_heads, -1).contiguous()
        out, _ = attention.generic_block_sparse_attention(
            q.contiguous(),
            k,
            v,
            ids,
            counts,
            [_GBSA_QUERY_BLOCK_SIZE, self.profile.compress_ratio],
            metadata=self.schedule,
            block_table=self.pages,
            softmax_scale=scale,
            **self.options,
        )
        return out


@lru_cache(maxsize=1)
def _fia_workspace(device, stream, block_topk):
    """Reuse the buffer that holds FIA's attention mask on this stream."""
    update_width = round_up(block_topk + _FIA_TAIL_UPDATE_SLOTS, _FIA_UPDATE_ALIGNMENT)
    return attention.QSAFIAMaskWorkspace(
        device, _FIA_MAX_ROWS, _FIA_MASK_BYTES, update_width
    )


def _fia(q, k, v, blocks, visible, pages, length, scale, out):
    """Turn the selected blocks into a token mask and write FIA's result into out."""
    n, h, d = q.shape
    page_size = k.size(1)
    width = round_up(length, page_size)
    pages = pages[:, : width // page_size]
    # FIA expects dense physical pages. Descriptor-backed KV can have whole
    # unused pages between consecutive logical pages.
    page_elements = page_size * k.shape[2] * d
    stride, remainder = divmod(k.stride(0), page_elements)
    if remainder or k.stride() != v.stride() or k.stride(1) != k.shape[2] * d:
        raise ValueError("FIA requires dense KV pages with whole-page strides")
    shape = ((k.shape[0] - 1) * stride + 1, page_size, k.shape[2] * d)
    strides = (page_elements, shape[-1], 1)
    num_kv_heads = k.shape[2]
    k, v = k.as_strided(shape, strides), v.as_strided(shape, strides)
    pages = (pages * stride if stride != 1 else pages).contiguous()
    tile = min(_FIA_MAX_ROWS, max(1, _FIA_MASK_BYTES // width))
    for start in range(0, n, tile):
        rows = slice(start, min(start + tile, n))
        size = rows.stop - start
        mask, selected = attention.build_qsa_fia_mask(
            blocks[rows],
            visible[rows],
            length,
            width,
            _fia_workspace(
                q.device, torch.npu.current_stream(q.device), blocks.size(-1)
            ),
        )
        result, _ = attention.fused_infer_attention_score_v2(
            q[rows].reshape(1, size, h * d).contiguous(),
            k,
            v,
            atten_mask=mask.view(1, 1, size, width),
            actual_seq_qlen=[size],
            actual_seq_kvlen=[length],
            num_query_heads=h,
            num_key_value_heads=num_kv_heads,
            softmax_scale=scale,
            input_layout="BSH",
            sparse_mode=_FIA_FULL_MASK,
            inner_precise=_FIA_HIGH_PRECISION,
            block_table=pages,
            block_size=page_size,
        )
        attention.copy_qsa_fia_output(result.reshape(size, h, d), selected, out[rows])


class LightningIndexerMetadata:
    """Request-level indexer inputs, shared by all layers in a batch."""

    def __init__(
        self,
        pages,
        lengths,
        visible,
        cu_q,
        profile,
        *,
        query_rows=None,
        short_blocks=None,
    ):
        """Allocate the page, length and mask buffers used to score this batch."""
        self.profile = profile
        self.cu_q = cu_q
        self.query_rows = query_rows
        self.short_blocks = short_blocks
        self.ranks = torch.arange(
            profile.block_topk, device=pages.device, dtype=torch.int32
        )
        self.weights = torch.full(
            (visible.numel(), profile.n_heads),
            profile.head_dim**-0.5,
            dtype=torch.float32,
            device=pages.device,
        )
        self.pages = torch.empty_like(pages, memory_format=torch.contiguous_format)
        self.blocks = torch.empty_like(lengths)
        self.residual = torch.empty_like(lengths)
        self.valid = torch.empty(
            (visible.numel(), profile.block_topk), dtype=torch.bool, device=pages.device
        )
        self.options = dict(
            cu_seqlens_q=self.cu_q,
            seqused_k=self.blocks,
            cmp_residual_k=self.residual,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=_INDEXER_RIGHT_ALIGNED_CAUSAL_MASK,
            cmp_ratio=profile.compress_ratio,
        )
        self.meta = None
        self.refresh(pages, lengths, visible)

    def refresh(self, pages, lengths, visible):
        """Split visible history into blocks and a tail (10 tokens = 2 blocks + 2 tokens)."""
        # A graph padding row may have no complete block. Score one safe key
        # on page zero and discard its result using the real visibility below.
        ratio = self.profile.compress_ratio
        self.pages.copy_(
            torch.where(lengths[:, None] >= ratio, pages, _PADDING_PAGE_ID)
        )
        self.blocks.copy_((lengths // ratio).clamp_min(_INDEXER_MIN_BLOCK_COUNT))
        self.residual.copy_(lengths % ratio)
        self.valid.copy_(self.ranks < (visible // ratio)[:, None])
        if is_npu_arch35():
            meta = lightning_indexer_v2_metadata(
                self.profile.n_heads,
                self.profile.kv_heads,
                self.profile.head_dim,
                self.profile.block_topk,
                batch_size=pages.size(0),
                **self.options,
            )
            if self.meta is None:
                self.meta = meta
            else:
                self.meta.copy_(meta)

    def select(self, q, cache):
        """Score the rows that need top-k and return block IDs in query order."""
        if self.query_rows is not None:
            q = q.index_select(0, self.query_rows)
        blocks, _ = lightning_indexer_v2(
            q.contiguous(),
            cache,
            self.weights,
            self.profile.block_topk,
            block_table=self.pages,
            metadata=self.meta,
            **self.options,
        )
        blocks = torch.where(self.valid, blocks.squeeze(1), _INVALID_BLOCK_ID)
        if self.query_rows is not None:
            blocks = self.short_blocks.index_copy(0, self.query_rows, blocks)
        return blocks


def _slice_prefill_requests(sizes, lengths, rows):
    """Count local queries and trim each request to its last local query."""
    local_sizes, local_lengths = [], []
    for start, size, length in zip(accumulate(sizes, initial=0), sizes, lengths):
        end = start + size
        stop = min(end, rows.stop)
        count = max(0, stop - max(start, rows.start))
        local_sizes.append(count)
        local_lengths.append(length - (end - stop) if count else 0)
    return local_sizes, local_lengths


def prepare_qsa_metadata(backend, indexer_metadata, batch, mode, spec_info):
    """Use one page table and one set of lengths to prepare both NPU operators."""
    config = backend.runner.model_config
    attn_tp_size = get_parallel().attn_tp_size
    heads = (
        config.get_num_attention_heads(attn_tp_size),
        config.get_num_kv_heads(attn_tp_size),
        config.head_dim,
    )
    profile = backend.qsa_profile
    page_size = indexer_metadata.token_to_kv_pool.page_size
    pages = (
        indexer_metadata.graph_compressed_page_table
        if indexer_metadata.is_cuda_graph
        else indexer_metadata.decode_page_table
    )
    if pages is None:
        pages, _ = compressed_decode_view(
            compressed_page_size=(
                indexer_metadata.token_to_kv_pool.qsa_compressed_page_size
            ),
            compress_ratio=indexer_metadata.compress_ratio,
            sequence_lengths=indexer_metadata.sequence_lengths,
            token_slot_table=indexer_metadata.token_slot_table,
        )
    # Two requests, A and B. Each pages row holds physical page IDs.
    #             Prefill (A:3, B:4)       Decode (A:1, B:1)    Verify (A:4, B:4)
    # pages       [[5, 9, 2],              [[5, 9, 2],          [[5, 9, 2],
    #              [8, 3, 7]]               [8, 3, 7]]           [5, 9, 2],
    #                                                            [5, 9, 2],
    #                                                            [5, 9, 2],
    #                                                            [8, 3, 7],
    #                                                            [8, 3, 7],
    #                                                            [8, 3, 7],
    #                                                            [8, 3, 7]]
    # token_to_batch_idx (one page-table row index per query):
    #             [0,0,0,1,1,1,1]          [0,1]                [0,1,2,3,4,5,6,7]
    # sequence_lengths
    #             [300,350]                [298,347]            [298,299,300,301,
    #                                                            347,348,349,350]
    page_table_already_per_query = (
        indexer_metadata.decode_logical_positions is not None
        or indexer_metadata.is_cuda_graph
    )
    use_per_query_page_table = (
        page_table_already_per_query
        # Grouped prefill needs both the new and total lengths per request.
        or batch.extend_seq_lens_cpu is None
        or indexer_metadata.prefill_sequence_lengths_cpu is None
        # DP padding can present a decode batch as extend.
        or (
            batch._original_forward_mode is not None
            and batch._original_forward_mode.is_decode()
        )
    )
    if page_table_already_per_query:
        visible = indexer_metadata.sequence_lengths
    else:
        pos = batch.positions[0] if batch.positions.ndim == 2 else batch.positions
        visible = pos[: indexer_metadata.token_to_batch_idx.numel()].int() + 1
    if use_per_query_page_table and not page_table_already_per_query:
        pages = pages.index_select(0, indexer_metadata.token_to_batch_idx.long())
        visible = torch.minimum(visible, indexer_metadata.get_seqlens_expanded())
    selection = NPUQSAIndexerMetadata(indexer_metadata.is_cuda_graph, mode, spec_info)
    attention_plan = NPUQSAAttentionMetadata(page_size, visible)
    if use_per_query_page_table:
        cu_q = torch.arange(
            visible.numel() + 1, device=visible.device, dtype=torch.int64
        )
        attention_plan.per_query_gbsa_metadata = GBSAMetadata(
            pages,
            cu_q,
            visible.clamp_min(_GBSA_MIN_KV_LENGTH),
            visible,
            heads,
            max_query=1,
            profile=profile,
            page_size=page_size,
        )
        if not (mode.is_decode() and backend._mtp_shared_sparse_indices is not None):
            # In a verify graph, one indexer page-table row serves the request's queries.
            if indexer_metadata.is_cuda_graph and mode.is_target_verify():
                selection.width = int(spec_info.draft_token_num)
            last = slice(selection.width - 1, None, selection.width)
            selection.indexer = LightningIndexerMetadata(
                pages[last],
                visible[last],
                visible,
                cu_q[:: selection.width].int(),
                profile,
            )
    else:
        sizes = batch.extend_seq_lens_cpu
        ends = list(accumulate(sizes, initial=0))
        layout = (
            indexer_metadata.prefill_tp_layout if mode == ForwardMode.EXTEND else None
        )
        selection.prepare_prefill(
            indexer_metadata, sizes, ends, pages, visible, profile, layout=layout
        )
        layout = selection.prefill_layout
        lengths = indexer_metadata.prefill_sequence_lengths_cpu
        gbsa_sizes = [
            size if length - size >= _GBSA_PREFILL_MIN_PREFIX_TOKENS else 0
            for size, length in zip(sizes, lengths)
        ]
        num_gbsa = sum(gbsa_sizes)
        if layout is not None and num_gbsa < ends[-1]:
            # FIA consumes every query on each rank, even with a sharded indexer.
            selection.gather_all_blocks = True
            if num_gbsa and layout.ranks_per_kv_group > 1:
                # Pack GBSA queries together. FIA keeps the original row offsets.
                indices = torch.arange(ends[-1], device=pages.device)
                spans = zip(gbsa_sizes, ends, ends[1:])
                rows = torch.cat([indices[start:end] for n, start, end in spans if n])
                rank = get_parallel().attn_tp_rank
                shard = QSAPrefillTPLayout.build(
                    num_gbsa, attn_tp_size, rank, layout.num_kv_groups
                )
                gbsa = NPUQSAAttentionMetadata(page_size, visible[rows])
                gbsa.prepare_prefill(
                    indexer_metadata,
                    gbsa_sizes,
                    list(accumulate(gbsa_sizes, initial=0)),
                    pages,
                    heads,
                    profile,
                    layout=shard,
                )
                attention_plan.mixed_gbsa = rows, gbsa
                sizes = [size - gbsa_size for size, gbsa_size in zip(sizes, gbsa_sizes)]
            layout = None
        attention_plan.prepare_prefill(
            indexer_metadata,
            sizes,
            ends,
            pages,
            heads,
            profile,
            layout=layout,
        )
    return selection, attention_plan


class NPUQSAIndexerMetadata:
    """NPU inputs for writing index keys and selecting blocks."""

    def __init__(self, is_graph, mode, spec_info):
        # The ring holds the unfinished block and the whole verify window.
        # For example, 3 pending keys plus 8 new keys fit in 16 slots.
        self.direct_ring_store = is_graph and (
            mode.is_decode()
            or (
                mode.is_target_verify()
                and spec_info.draft_token_num <= _MAX_TESTED_DIRECT_VERIFY_TOKENS
            )
        )
        self.indexer = None
        self.short_blocks = None
        self.width = 1
        self.prefill_layout = None
        self.num_prefill_rows = 0
        self.gather_all_blocks = False

    def prepare_prefill(
        self, indexer_metadata, sizes, ends, pages, visible, profile, *, layout=None
    ):
        """Only score query rows with more visible blocks than top-k."""
        lengths = indexer_metadata.prefill_sequence_lengths_cpu
        # Ranking starts when one more complete block is visible than we can keep.
        first_scored_length = (profile.block_topk + 1) * profile.compress_ratio
        # Skip the collective for small batches or when nobody needs to rank blocks.
        if (
            layout is not None
            and visible.numel() >= _INDEXER_TP_MIN_QUERY_ROWS
            and any(
                size and length >= first_scored_length
                for size, length in zip(sizes, lengths)
            )
        ):
            self.prefill_layout = layout
            self.num_prefill_rows = visible.numel()
            rows = layout.indexer_slice
            sizes, lengths = _slice_prefill_requests(sizes, lengths, rows)
            ends = list(accumulate(sizes, initial=0))
            visible = visible[rows]
        scoring_rows, requests, scoring_sizes = [], [], []
        for i, (size, length) in enumerate(zip(sizes, lengths)):
            count = min(size, max(0, length - first_scored_length + 1))
            if count:
                requests.append(i)
                scoring_sizes.append(count)
                scoring_rows.append(range(ends[i + 1] - count, ends[i + 1]))
        total = sum(scoring_sizes)
        if total < ends[-1] or not total:
            ranks = torch.arange(
                profile.block_topk, device=pages.device, dtype=torch.int32
            )
            self.short_blocks = torch.where(
                ranks < (visible // profile.compress_ratio)[:, None],
                ranks,
                _INVALID_BLOCK_ID,
            )
        if total:
            rows = None
            if total < ends[-1]:
                rows = torch.cat(
                    [
                        torch.arange(span.start, span.stop, device=pages.device)
                        for span in scoring_rows
                    ]
                )
                visible = visible.index_select(0, rows)
            req = torch.tensor(requests, device=pages.device)
            cu_q = torch.tensor(
                list(accumulate(scoring_sizes, initial=0)),
                device=pages.device,
                dtype=torch.int32,
            )
            if self.prefill_layout is None:
                key_lengths = indexer_metadata.sequence_lengths.index_select(0, req)
            else:
                key_lengths = torch.tensor(
                    [lengths[i] for i in requests],
                    device=pages.device,
                    dtype=torch.int32,
                )
            self.indexer = LightningIndexerMetadata(
                pages.index_select(0, req),
                key_lengths,
                visible,
                cu_q,
                profile,
                query_rows=rows,
                short_blocks=self.short_blocks,
            )

    def refresh_graph(self, indexer_metadata):
        """Refresh the indexer unless this draft step reuses its block IDs."""
        lengths = indexer_metadata.sequence_lengths
        if self.indexer is not None:
            last = slice(self.width - 1, None, self.width)
            self.indexer.refresh(
                indexer_metadata.graph_compressed_page_table[last],
                lengths[last],
                lengths,
            )

    @staticmethod
    def store_ring(pool, layer_id, slots, keys, positions):
        """Keep token keys and positions until their four-token block is complete."""
        from sgl_kernel_npu.operators.mem_cache import qsa_store_cache_rows

        from sglang.srt.layers.attention.qsa.metadata import build_rope_position_matrix

        key_cache = pool.get_qsa_key_state_buffer(layer_id).unsqueeze(1)
        rope_cache = pool.qsa_rope_position_buffer[:, None, None, :]
        qsa_store_cache_rows(key_cache, slots, keys)
        qsa_store_cache_rows(
            rope_cache, slots, build_rope_position_matrix(positions, keys.size(0))
        )

    def select(self, q, pool, layer_id):
        """Keep all blocks when they fit, or let the indexer choose up to 512."""
        blocks = self.short_blocks
        if self.indexer is not None:
            cache = pool.get_qsa_compressed_k_buffer(layer_id).view(
                -1,
                pool.qsa_compressed_page_size,
                pool.qsa_index_kv_heads,
                pool.qsa_index_head_dim,
            )
            blocks = self.indexer.select(q, cache)
        layout = self.prefill_layout
        if layout is None:
            return blocks

        if self.gather_all_blocks:
            width = layout.rows_per_rank
            padding = width - blocks.size(0)
            if padding:
                blocks = F.pad(blocks, (0, 0, 0, padding), value=_INVALID_BLOCK_ID)
            group = get_parallel().attn_tp_group
            gathered = group.all_gather(blocks.contiguous(), dim=0)
            # TP ranks are grouped by KV head. Restore the original query order.
            return (
                gathered.view(layout.num_kv_groups, -1, width, blocks.size(1))
                .transpose(0, 1)
                .reshape(-1, blocks.size(1))[: self.num_prefill_rows]
            )

        rows = layout.attention_slice
        num_rows = min(self.num_prefill_rows, rows.stop) - min(
            self.num_prefill_rows, rows.start
        )
        return layout.exchange_blocks(blocks, num_rows)


class NPUQSAAttentionMetadata:
    """FIA and GBSA inputs for attending to the selected blocks."""

    def __init__(self, page_size, visible):
        self.page_size = page_size
        self.visible = visible
        self.per_query_gbsa_metadata = None
        self.prefill_layout = None
        self.prefill = []
        self.mixed_gbsa = None

    def prepare_prefill(
        self, indexer_metadata, sizes, ends, pages, heads, profile, *, layout=None
    ):
        """Prepare FIA/GBSA for the queries attended by this rank."""
        lengths = indexer_metadata.prefill_sequence_lengths_cpu
        # Choose the kernel from the original cached prefix, before slicing queries.
        long_prefix = [
            length - size >= _GBSA_PREFILL_MIN_PREFIX_TOKENS
            for size, length in zip(sizes, lengths)
        ]
        if layout is not None and layout.ranks_per_kv_group > 1:
            self.prefill_layout = layout
            rows = layout.attention_slice
            sizes, lengths = _slice_prefill_requests(sizes, lengths, rows)
            ends = list(accumulate(sizes, initial=0))
            self.visible = self.visible[rows]
            heads = (heads[0] * layout.ranks_per_kv_group, *heads[1:])

        live = (i for i, size in enumerate(sizes) if size)
        for use_gbsa, group in groupby(live, key=long_prefix.__getitem__):
            group = list(group)
            if use_gbsa:
                rows = slice(ends[group[0]], ends[group[-1] + 1])
                req = torch.tensor(group, device=pages.device)
                cu_q = torch.tensor(
                    list(accumulate((sizes[i] for i in group), initial=0)),
                    device=pages.device,
                    dtype=torch.int64,
                )
                if self.prefill_layout is None:
                    key_lengths = indexer_metadata.sequence_lengths.index_select(0, req)
                else:
                    key_lengths = pages.new_tensor([lengths[i] for i in group])
                plan = GBSAMetadata(
                    pages.index_select(0, req),
                    cu_q,
                    key_lengths,
                    self.visible[rows],
                    heads,
                    max(sizes[i] for i in group),
                    profile=profile,
                    page_size=self.page_size,
                )
                self.prefill.append((rows, None, None, plan))
            else:
                for i in group:
                    self.prefill.append(
                        (
                            slice(ends[i], ends[i + 1]),
                            pages[i : i + 1],
                            lengths[i],
                            None,
                        )
                    )

    def attend(self, q, k, v, blocks, scale):
        """Run each group's attention kernel and return results in query order."""
        k = k.view(-1, self.page_size, *k.shape[-2:])
        v = v.view(-1, self.page_size, *v.shape[-2:])
        if self.per_query_gbsa_metadata is not None:
            return self.per_query_gbsa_metadata.attend(q, k, v, blocks, scale)
        layout = self.prefill_layout
        if layout is not None:
            local_rows = layout.num_kv_groups * layout.rows_per_rank
            _, heads, dim = q.shape
            # The forward all-to-all packs by sender. Group heads by query row.
            q = (
                q.view(-1, local_rows, heads, dim)
                .transpose(0, 1)
                .reshape(local_rows, -1, dim)[: self.visible.numel()]
            )
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        for rows, pages, length, plan in self.prefill:
            if plan is None:
                _fia(
                    q[rows],
                    k,
                    v,
                    blocks[rows],
                    self.visible[rows],
                    pages,
                    length,
                    scale,
                    out[rows],
                )
            else:
                out[rows] = plan.attend(q[rows], k, v, blocks[rows], scale)
        if self.mixed_gbsa is not None:
            rows, gbsa = self.mixed_gbsa
            splits = gbsa.prefill_layout.attention_splits
            packed = q.index_select(0, rows)
            padding = sum(splits) - rows.numel()
            if padding:
                packed = F.pad(packed, (0, 0, 0, 0, 0, padding))
            local = rows[gbsa.prefill_layout.attention_slice]
            local_blocks = blocks.index_select(0, local)
            local_q = qsa_all_to_all(packed, splits)
            result = gbsa.attend(local_q, k, v, local_blocks, scale)
            out.index_copy_(0, rows, qsa_all_to_all(result, splits)[: rows.numel()])
        if layout is not None:
            if out.size(0) < local_rows:
                out = F.pad(out, (0, 0, 0, 0, 0, local_rows - out.size(0)))
            # Restore sender order for the reverse all-to-all.
            out = (
                out.view(local_rows, -1, heads, dim)
                .transpose(0, 1)
                .reshape(-1, heads, dim)
            )
        return out


class DraftBlockIndices(QSAMTPSharedSparseIndices):
    """Reuse the captured block IDs during draft decode. GBSA reads the partial tail."""

    def __init__(
        self, *, layer_ids, num_requests, tail_width, device, token_topk, compress_ratio
    ):
        """Cache row for one request, e.g. token_topk=2051 and tail_width=4:

            Token cache: [2051 saved token positions | 4 slots for new draft tokens]
            Block cache: [ 512 saved block IDs       | 0 extra slots]

        A newly completed block goes on the left. If the last block has only
        3 of its 4 tokens, GBSA includes those 3 automatically (see
        residual_block_mode=1 in the GBSA API docs).
        """
        super().__init__(
            layer_ids=layer_ids,
            num_requests=num_requests,
            token_topk=token_topk // compress_ratio,
            tail_width=0,
            device=device,
        )
        self.indices.fill_(_INVALID_BLOCK_ID)
        self.compress_ratio = compress_ratio
        self.max_new_blocks = (tail_width + compress_ratio - 1) // compress_ratio

    def lookup(self, req_pool_indices, current_positions, layer_id):
        """Reuse saved blocks and add any completed by the latest draft tokens."""
        slot = self.layer_slots[int(layer_id)]
        rows = req_pool_indices.long()
        blocks = self.indices[slot, rows]
        first = self.captured_len[slot, rows] // self.compress_ratio
        end = (current_positions + 1) // self.compress_ratio
        for offset in range(self.max_new_blocks):
            block = first + offset
            # argmin picks an empty slot (-1) first, then the oldest block (lowest ID).
            dst = blocks.argmin(dim=1, keepdim=True)
            blocks.scatter_(
                1,
                dst,
                torch.where(
                    (block < end)[:, None], block[:, None], blocks.gather(1, dst)
                ),
            )
        return blocks
