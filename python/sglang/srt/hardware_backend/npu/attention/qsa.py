# SPDX-License-Identifier: Apache-2.0
# FIA page handling is adapted from vllm_ascend/models/qwen4_exp/fia.py.
# Prefill routing and the indexer's request layout follow attention_dispatch.py
# and lightning_indexer.py in the same directory.
"""Qwen sparse attention with logical block IDs throughout the NPU path."""

from functools import lru_cache
from itertools import accumulate, groupby

import torch
from sgl_kernel_npu.operators import attention
from sgl_kernel_npu.operators.indexer import (
    lightning_indexer_v2,
    lightning_indexer_v2_metadata,
)
from sgl_kernel_npu.operators.norm import can_use_qsa_rmsnorm_mrope, qsa_rmsnorm_mrope

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.attention.qsa.metadata import compressed_decode_view
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QSAMTPSharedSparseIndices,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.common import round_up

# Path selection (token counts).
_ROPE_LOOKUP_MAX_ROWS = 128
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

_QSA_PREFILL_COMPRESS_RATIO = 4
_QSA_PREFILL_BLOCK_TOPK = 512
_QSA_PREFILL_HEAD_DIM = 256


def _can_use_qsa_prefill(
    heads, profile, kv_dtype, token_slot_table, sizes, lengths_cpu
) -> bool:
    """Check whether the Ascend C QSA prefill operator can serve this batch."""
    if not envs.SGLANG_NPU_QSA_PREFILL_KERNEL.get() or is_npu_arch35():
        return False
    # Older wheels may omit the operator or only support exact sharing.
    op = getattr(attention, "qsa_prefill", None)
    if not getattr(op, "supports_block_union", False):
        return False
    from sgl_kernel_npu.operators.attention.qsa_prefill import SUPPORTED_HEAD_LAYOUTS

    q_heads, kv_heads, head_dim = heads
    if (
        kv_dtype != torch.bfloat16
        or profile.compress_ratio != _QSA_PREFILL_COMPRESS_RATIO
        or profile.block_topk != _QSA_PREFILL_BLOCK_TOPK
        or head_dim != _QSA_PREFILL_HEAD_DIM
        or (q_heads, kv_heads) not in SUPPORTED_HEAD_LAYOUTS
    ):
        return False
    if (
        len(sizes) != len(lengths_cpu)
        or token_slot_table is None
        or token_slot_table.ndim != 2
        or token_slot_table.dtype != torch.int32
        or token_slot_table.stride(1) != 1
        or token_slot_table.shape[0] < len(sizes)
    ):
        return False
    max_len = token_slot_table.shape[1]
    for size, length in zip(sizes, lengths_cpu):
        if size and (
            size < 0
            or length - size < _GBSA_PREFILL_MIN_PREFIX_TOKENS
            or length > max_len
        ):
            return False
    return True


def try_fused_norm_rope(tensor, rope_positions, norm, rotary):
    """Normalize and rotate indexer Q or K in one call, or return None to fall back."""
    if not (
        # The fused rotation uses NeoX pairs and interleaves axes for image positions.
        rotary.is_neox_style
        and (rope_positions.ndim == 1 or getattr(rotary, "mrope_interleaved", False))
        and not getattr(rotary, "mrope_interleaved_glm", False)
        and can_use_qsa_rmsnorm_mrope(
            tensor.dtype,
            norm.weight.dtype,
            rotary.rotary_dim,
            head_dim=tensor.shape[-1],
        )
    ):
        return None
    cos_sin_cache = rotary.cos_sin_cache
    # For short batches, let the fused kernel look up RoPE values itself.
    lookup_positions = (
        rope_positions.ndim == 2 and rope_positions.size(-1) <= _ROPE_LOOKUP_MAX_ROWS
    )
    return qsa_rmsnorm_mrope(
        tensor,
        norm.weight,
        cos_sin_cache
        if lookup_positions
        else cos_sin_cache[rope_positions.long()].to(tensor.dtype),
        norm.variance_epsilon,
        getattr(rotary, "mrope_section", None) or (),
        rotary.rotary_dim,
        positions=rope_positions if lookup_positions else None,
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
        schedule_counts = (visible // profile.compress_ratio).clamp_max(
            profile.block_topk
        )
        self.schedule_counts = schedule_counts.expand(heads[1], -1).contiguous()
        # Only the index shape and counts enter the schedule. IDs are layer-local.
        self.block_ids_template = self.schedule_counts.new_empty(
            (*self.schedule_counts.shape, profile.block_topk)
        )
        self.heads = heads
        self.max_query = max_query
        self.schedule = self._build_schedule()

    def _build_schedule(self):
        """Split GBSA work across cores based on the block count for each query."""
        return attention.generic_block_sparse_attention_metadata(
            self.block_ids_template,
            self.schedule_counts,
            *self.heads,
            [_GBSA_QUERY_BLOCK_SIZE, self.profile.compress_ratio],
            max_seqlen_q=self.max_query,
            max_seqlen_kv=self.pages.shape[1] * self.page_size,
            **self.options,
        )

    def refresh_graph(self, visible):
        """Update lengths and the schedule at the addresses recorded in the graph."""
        self.options["seqused_kv"].copy_(visible.clamp_min(_GBSA_MIN_KV_LENGTH))
        schedule_counts = (visible // self.profile.compress_ratio).clamp_max(
            self.profile.block_topk
        )
        self.schedule_counts.copy_(schedule_counts)
        self.schedule.copy_(self._build_schedule())


def _gbsa(q, k, v, blocks, scale, metadata: GBSAMetadata):
    """Run GBSA with this layer's selected block IDs and the shared schedule."""
    sorted_blocks, valid_counts = attention.qsa_sort_count_groups(blocks.contiguous())
    num_kv_heads = k.size(2)
    sorted_blocks = sorted_blocks.expand(num_kv_heads, -1, -1).contiguous()
    valid_counts = valid_counts.expand(num_kv_heads, -1).contiguous()
    out, _ = attention.generic_block_sparse_attention(
        q.contiguous(),
        k,
        v,
        sorted_blocks,
        valid_counts,
        [_GBSA_QUERY_BLOCK_SIZE, metadata.profile.compress_ratio],
        metadata=metadata.schedule,
        block_table=metadata.pages,
        softmax_scale=scale,
        **metadata.options,
    )
    return out


@lru_cache(maxsize=1)
def _get_fia_mask_workspace(device, stream, block_topk):
    """Reuse the buffer that holds FIA's attention mask on this stream."""
    update_width = round_up(block_topk + _FIA_TAIL_UPDATE_SLOTS, _FIA_UPDATE_ALIGNMENT)
    return attention.QSAFIAMaskWorkspace(
        device, _FIA_MAX_ROWS, _FIA_MASK_BYTES, update_width
    )


def _fia(q, k, v, blocks, visible, pages, length, scale, out):
    """Turn the selected blocks into a token mask and write FIA's result into out."""
    n, h, d = q.shape
    page_size = k.size(1)
    mask_width = round_up(length, page_size)
    pages = pages[:, : mask_width // page_size]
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
    max_rows = min(_FIA_MAX_ROWS, max(1, _FIA_MASK_BYTES // mask_width))
    for start in range(0, n, max_rows):
        tile_rows = slice(start, min(start + max_rows, n))
        tile_size = tile_rows.stop - start
        mask, has_selection = attention.build_qsa_fia_mask(
            blocks[tile_rows],
            visible[tile_rows],
            length,
            mask_width,
            _get_fia_mask_workspace(
                q.device, torch.npu.current_stream(q.device), blocks.size(-1)
            ),
        )
        result, _ = attention.fused_infer_attention_score_v2(
            q[tile_rows].reshape(1, tile_size, h * d).contiguous(),
            k,
            v,
            atten_mask=mask.view(1, 1, tile_size, mask_width),
            actual_seq_qlen=[tile_size],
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
        attention.copy_qsa_fia_output(
            result.reshape(tile_size, h, d), has_selection, out[tile_rows]
        )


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
        self.topk_columns = torch.arange(
            profile.block_topk, device=pages.device, dtype=torch.int32
        )
        self.weights = torch.full(
            (visible.numel(), profile.n_heads),
            profile.head_dim**-0.5,
            dtype=torch.float32,
            device=pages.device,
        )
        self.pages = torch.empty_like(pages, memory_format=torch.contiguous_format)
        self.block_counts = torch.empty_like(lengths)
        self.residual = torch.empty_like(lengths)
        self.valid = torch.empty(
            (visible.numel(), profile.block_topk), dtype=torch.bool, device=pages.device
        )
        self.options = dict(
            cu_seqlens_q=self.cu_q,
            seqused_k=self.block_counts,
            cmp_residual_k=self.residual,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=_INDEXER_RIGHT_ALIGNED_CAUSAL_MASK,
            cmp_ratio=profile.compress_ratio,
        )
        self.schedule = None
        self.refresh(pages, lengths, visible)

    def refresh(self, pages, lengths, visible):
        """Split visible history into blocks and a tail (10 tokens = 2 blocks + 2 tokens)."""
        # A graph padding row may have no complete block. Score one safe key
        # on page zero and discard its result using the real visibility below.
        compress_ratio = self.profile.compress_ratio
        self.pages.copy_(
            torch.where(lengths[:, None] >= compress_ratio, pages, _PADDING_PAGE_ID)
        )
        self.block_counts.copy_(
            (lengths // compress_ratio).clamp_min(_INDEXER_MIN_BLOCK_COUNT)
        )
        self.residual.copy_(lengths % compress_ratio)
        self.valid.copy_(self.topk_columns < (visible // compress_ratio)[:, None])
        # arch35 requires a schedule. On arch22, only the fast path uses it,
        # which requires the number of query heads to be a multiple of 8.
        # This model has only 4 indexer heads, so generating it would be wasted work.
        if is_npu_arch35():
            schedule = lightning_indexer_v2_metadata(
                self.profile.n_heads,
                self.profile.kv_heads,
                self.profile.head_dim,
                self.profile.block_topk,
                batch_size=pages.size(0),
                **self.options,
            )
            if self.schedule is None:
                self.schedule = schedule
            else:
                self.schedule.copy_(schedule)


def _lightning_indexer(index_q, compressed_k, metadata: LightningIndexerMetadata):
    """Score the rows that need top-k and return block IDs in query order."""
    if metadata.query_rows is not None:
        index_q = index_q.index_select(0, metadata.query_rows)
    blocks, _ = lightning_indexer_v2(
        index_q.contiguous(),
        compressed_k,
        metadata.weights,
        metadata.profile.block_topk,
        block_table=metadata.pages,
        metadata=metadata.schedule,
        **metadata.options,
    )
    blocks = torch.where(metadata.valid, blocks.squeeze(1), _INVALID_BLOCK_ID)
    if metadata.query_rows is not None:
        blocks = metadata.short_blocks.index_copy(0, metadata.query_rows, blocks)
    return blocks


def build_indexer_and_attention_metadata(
    backend, indexer_metadata, batch, mode, spec_info
):
    """Prepare the indexer and attention inputs from the same batch.

    A and B have 300 and 320 cached tokens. Each new token is one query.
    The page table (pages) and sequence_lengths have one row per request in prefill
    and one row per query in decode and verify. visible is always per query.

    Example shapes without padding (eager mode, 128 tokens per page):

                              Prefill           Decode          Verify
        Rows in pages         Per request       Per query       Per query
        New queries (A, B)    (3, 5)            (1, 1)          (4, 4)
        Inputs
          token_slot_table    [2, 325]          [2, 321]        [8, 324]
          sequence_lengths    [2]               [2]             [8]
          token_to_batch_idx  [8]               [2]             [8]
          batch.positions     [8]               [2]             [8]
        Used by NPU
          pages (page table)  [2, 3]            [2, 3]          [8, 3]
          visible             [8]               [2]             [8]
          cu_q (GBSA)         -                 [3]             [9]
        Per-request prefill inputs on CPU
          sizes, lengths_cpu  [2] each          -               -
          cu_q_cpu            [3]               -               -

    Prefill: token_to_batch_idx maps each query to a row in pages.
        sizes              = [3, 5]          (new tokens per request)
        lengths_cpu        = [303, 325]      (sequence_lengths on CPU)
        cu_q_cpu           = [0, 3, 8]       (A uses Q[0:3], B uses Q[3:8])
        pages              = [[5, 9, 2], [8, 3, 7]]
        token_to_batch_idx = [0, 0, 0, 1, 1, 1, 1, 1]
        logical_positions  = [300, 301, 302, 320, 321, 322, 323, 324]
        visible            = [301, 302, 303, 321, 322, 323, 324, 325]

    Here visible = logical_positions + 1 because each query sees itself.
    token_slot_table stores one physical slot ID per token. To build pages,
    read the first slot of each page and divide its ID by the page size.
        token_slot_table[1, ::128] = [1024, 384, 896]  (B's tokens 0, 128, 256)
        pages[1]                   = [8, 3, 7]         (each slot ID // 128)

    Decode and verify: sequence_lengths already gives visible. Decode has
    one query per request. In this verify example, each page row repeats 4 times.
                             Decode        Verify
        token_to_batch_idx   [0, 1]        [0, 1, 2, 3, 4, 5, 6, 7]
        sequence_lengths     [301, 321]    [301, 302, 303, 304, 321, 322, 323, 324]
        cu_q (GBSA)          [0, 1, 2]     [0, 1, 2, 3, 4, 5, 6, 7, 8]
    """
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
    page_table_already_per_query = (
        indexer_metadata.decode_logical_positions is not None
        or indexer_metadata.is_cuda_graph
    )
    if page_table_already_per_query:
        visible = indexer_metadata.sequence_lengths
        use_per_request_prefill = False
    else:
        logical_positions = (
            batch.positions[0] if batch.positions.ndim == 2 else batch.positions
        )
        visible = (
            logical_positions[: indexer_metadata.token_to_batch_idx.numel()].int() + 1
        )
        use_per_request_prefill = (
            # We need each request's new token count and total length on CPU.
            batch.extend_seq_lens_cpu is not None
            and indexer_metadata.prefill_sequence_lengths_cpu is not None
            # DP padding can present a decode batch as extend.
            and (
                batch._original_forward_mode is None
                or not batch._original_forward_mode.is_decode()
            )
        )
        if not use_per_request_prefill:
            # Expand pages from one row per request to one row per query.
            pages = pages.index_select(0, indexer_metadata.token_to_batch_idx.long())
            # Limit visible (position + 1) to the request's total length.
            visible = torch.minimum(visible, indexer_metadata.get_seqlens_expanded())

    # In both layouts, visible now holds one KV length per query.
    npu_qsa = NPUQSAIndexerMetadata(indexer_metadata.is_cuda_graph, mode, spec_info)
    npu_attention = NPUQSAAttentionMetadata(page_size, visible)
    if use_per_request_prefill:
        sizes = batch.extend_seq_lens_cpu
        cu_q_cpu = list(accumulate(sizes, initial=0))
        npu_qsa.prepare_prefill(
            indexer_metadata, sizes, cu_q_cpu, pages, visible, profile
        )
        npu_attention.prepare_prefill(
            indexer_metadata, sizes, cu_q_cpu, pages, heads, profile
        )
    else:
        cu_q = torch.arange(
            visible.numel() + 1, device=visible.device, dtype=torch.int64
        )
        npu_attention.prepare_per_query(cu_q, pages, heads, profile)
        # Draft decode can reuse the selected blocks and skip the indexer.
        if not (mode.is_decode() and backend._mtp_shared_sparse_indices is not None):
            npu_qsa.prepare_per_query(cu_q, pages, visible, profile)
    return npu_qsa, npu_attention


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
        self.queries_per_row = (
            int(spec_info.draft_token_num)
            if is_graph and mode.is_target_verify()
            else 1
        )

    def prepare_prefill(
        self, indexer_metadata, sizes, cu_q_cpu, pages, visible, profile
    ):
        """Only score query rows with more visible blocks than top-k."""
        lengths_cpu = indexer_metadata.prefill_sequence_lengths_cpu
        scoring_ranges, req_rows_cpu, scoring_sizes = [], [], []
        # Ranking starts when one more complete block is visible than we can keep.
        first_scored_length = (profile.block_topk + 1) * profile.compress_ratio
        for i, (size, length) in enumerate(zip(sizes, lengths_cpu)):
            scoring_size = min(size, max(0, length - first_scored_length + 1))
            if scoring_size:
                req_rows_cpu.append(i)
                scoring_sizes.append(scoring_size)
                scoring_ranges.append(
                    range(cu_q_cpu[i + 1] - scoring_size, cu_q_cpu[i + 1])
                )
        num_scored = sum(scoring_sizes)
        if num_scored < cu_q_cpu[-1]:
            block_ids = torch.arange(
                profile.block_topk, device=pages.device, dtype=torch.int32
            )
            self.short_blocks = torch.where(
                block_ids < (visible // profile.compress_ratio)[:, None],
                block_ids,
                _INVALID_BLOCK_ID,
            )
        if num_scored:
            query_rows = None
            if num_scored < cu_q_cpu[-1]:
                query_rows = torch.cat(
                    [
                        torch.arange(span.start, span.stop, device=pages.device)
                        for span in scoring_ranges
                    ]
                )
                visible = visible.index_select(0, query_rows)
            # Suppose A adds 3 tokens to 300 and B adds 5 to 2052.
            # Only B needs scoring with top-k 512 and 4 tokens per block.
            # req_rows   = [1]             picks B's row in pages.
            # query_rows = [3, 4, 5, 6, 7] picks B's five rows in Q.
            # cu_q       = [0, 5]          B now occupies rows 0 through 4.
            req_rows = torch.tensor(req_rows_cpu, device=pages.device)
            cu_q = torch.tensor(
                list(accumulate(scoring_sizes, initial=0)),
                device=pages.device,
                dtype=torch.int32,
            )
            self.indexer = LightningIndexerMetadata(
                pages.index_select(0, req_rows),
                indexer_metadata.sequence_lengths.index_select(0, req_rows),
                visible,
                cu_q,
                profile,
                query_rows=query_rows,
                short_blocks=self.short_blocks,
            )

    def prepare_per_query(self, cu_q, pages, visible, profile):
        """Share the page table across each request's queries in a verify graph."""
        # In a verify graph, the indexer uses the last row of each request.
        # With 4 queries each, take rows 3 and 7 and use cu_q = [0, 4, 8].
        last_query_rows = slice(self.queries_per_row - 1, None, self.queries_per_row)
        self.indexer = LightningIndexerMetadata(
            pages[last_query_rows],
            visible[last_query_rows],
            visible,
            cu_q[:: self.queries_per_row].int(),
            profile,
        )

    def refresh_graph(self, indexer_metadata):
        """Refresh the indexer unless this draft step reuses its block IDs."""
        visible = indexer_metadata.sequence_lengths
        if self.indexer is not None:
            last_query_rows = slice(
                self.queries_per_row - 1, None, self.queries_per_row
            )
            self.indexer.refresh(
                indexer_metadata.graph_compressed_page_table[last_query_rows],
                visible[last_query_rows],
                visible,
            )


def store_pending_ring(pool, layer_id, state_slots, token_k, rope_positions):
    """Keep token keys and positions until their four-token block is complete."""
    from sgl_kernel_npu.operators.mem_cache import qsa_store_cache_rows

    from sglang.srt.layers.attention.qsa.metadata import build_rope_position_matrix

    key_cache = pool.get_qsa_key_state_buffer(layer_id).unsqueeze(1)
    rope_cache = pool.qsa_rope_position_buffer[:, None, None, :]
    qsa_store_cache_rows(key_cache, state_slots, token_k)
    qsa_store_cache_rows(
        rope_cache,
        state_slots,
        build_rope_position_matrix(rope_positions, token_k.size(0)),
    )


def select_blocks(index_q, pool, layer_id, metadata: NPUQSAIndexerMetadata):
    """Keep all blocks when they fit, or let the indexer choose up to 512."""
    if metadata.indexer is None:
        return metadata.short_blocks
    compressed_k = pool.get_qsa_compressed_k_buffer(layer_id).view(
        -1,
        pool.qsa_compressed_page_size,
        pool.qsa_index_kv_heads,
        pool.qsa_index_head_dim,
    )
    return _lightning_indexer(index_q, compressed_k, metadata.indexer)


class NPUQSAAttentionMetadata:
    """FIA, GBSA, and Ascend C QSA prefill inputs for attending to selected blocks."""

    def __init__(self, page_size, visible):
        self.page_size = page_size
        self.visible = visible
        self.per_query_gbsa_metadata = None
        self.prefill = []
        self.prefill_qsa = []
        self.prefill_qsa_table = None

    def prepare_prefill(self, indexer_metadata, sizes, cu_q_cpu, pages, heads, profile):
        """Prepare FIA or GBSA and optionally accelerate long-prefix batches."""
        lengths_cpu = indexer_metadata.prefill_sequence_lengths_cpu
        live = [i for i, size in enumerate(sizes) if size]
        kv_dtype = getattr(indexer_metadata.token_to_kv_pool, "dtype", None)
        token_slot_table = indexer_metadata.token_slot_table
        if live and _can_use_qsa_prefill(
            heads, profile, kv_dtype, token_slot_table, sizes, lengths_cpu
        ):
            self.prefill_qsa_table = token_slot_table
            req_rows = torch.arange(
                len(sizes), device=token_slot_table.device, dtype=torch.int64
            )
            for i in live:
                length = int(lengths_cpu[i])
                base = length - int(sizes[i])
                self.prefill_qsa.append(
                    (
                        slice(cu_q_cpu[i], cu_q_cpu[i + 1]),
                        req_rows[i : i + 1],
                        length,
                        base,
                    )
                )

        # Keep the normal plan for layers with strided or non-BF16 KV storage.
        # Follow vLLM: choose by the cached prefix before this prefill chunk.
        for long_prefix, req_rows_cpu in groupby(
            live, lambda i: lengths_cpu[i] - sizes[i] >= _GBSA_PREFILL_MIN_PREFIX_TOKENS
        ):
            req_rows_cpu = list(req_rows_cpu)
            if long_prefix:
                query_rows = slice(
                    cu_q_cpu[req_rows_cpu[0]], cu_q_cpu[req_rows_cpu[-1] + 1]
                )
                req_rows = torch.tensor(req_rows_cpu, device=pages.device)
                cu_q = torch.tensor(
                    list(accumulate((sizes[i] for i in req_rows_cpu), initial=0)),
                    device=pages.device,
                    dtype=torch.int64,
                )
                gbsa_metadata = GBSAMetadata(
                    pages.index_select(0, req_rows),
                    cu_q,
                    indexer_metadata.sequence_lengths.index_select(0, req_rows),
                    self.visible[query_rows],
                    heads,
                    max(sizes[i] for i in req_rows_cpu),
                    profile=profile,
                    page_size=self.page_size,
                )
                self.prefill.append((query_rows, None, None, gbsa_metadata))
            else:
                for i in req_rows_cpu:
                    self.prefill.append(
                        (
                            slice(cu_q_cpu[i], cu_q_cpu[i + 1]),
                            pages[i : i + 1],
                            lengths_cpu[i],
                            None,
                        )
                    )

    def prepare_per_query(self, cu_q, pages, heads, profile):
        """Give GBSA one page table row per query, including every verify token."""
        self.per_query_gbsa_metadata = GBSAMetadata(
            pages,
            cu_q,
            self.visible.clamp_min(_GBSA_MIN_KV_LENGTH),
            self.visible,
            heads,
            max_query=1,
            profile=profile,
            page_size=self.page_size,
        )


def forward_npu_qsa_block_path(
    q, k, v, blocks, scale, metadata: NPUQSAAttentionMetadata
):
    """Run each group's attention kernel and return results in query order."""
    if (
        metadata.prefill_qsa
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and k.is_contiguous()
        and v.is_contiguous()
    ):
        out = torch.zeros_like(q, memory_format=torch.contiguous_format)
        k_flat = k.view(-1, *k.shape[-2:])
        v_flat = v.view(-1, *v.shape[-2:])
        table = metadata.prefill_qsa_table
        for query_rows, req_row, length, base in metadata.prefill_qsa:
            out[query_rows] = attention.qsa_prefill(
                q[query_rows].contiguous(),
                k_flat,
                v_flat,
                blocks[query_rows].to(torch.int32).contiguous(),
                table,
                req_row,
                length,
                base,
                scale,
            )
        return out
    k = k.view(-1, metadata.page_size, *k.shape[-2:])
    v = v.view(-1, metadata.page_size, *v.shape[-2:])
    if metadata.per_query_gbsa_metadata is not None:
        return _gbsa(q, k, v, blocks, scale, metadata.per_query_gbsa_metadata)
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    for query_rows, pages, length, gbsa_metadata in metadata.prefill:
        if gbsa_metadata is None:
            _fia(
                q[query_rows],
                k,
                v,
                blocks[query_rows],
                metadata.visible[query_rows],
                pages,
                length,
                scale,
                out[query_rows],
            )
        else:
            out[query_rows] = _gbsa(
                q[query_rows], k, v, blocks[query_rows], scale, gbsa_metadata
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
        pool_rows = req_pool_indices.long()
        blocks = self.indices[slot, pool_rows]
        first = self.captured_len[slot, pool_rows] // self.compress_ratio
        # current_positions gives the zero-based logical position of each draft token.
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
