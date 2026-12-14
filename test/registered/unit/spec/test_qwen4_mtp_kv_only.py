"""CPU unit tests for single-layer Qwen4 QSA MTP KV-only row selection.

Covers both decode ``DRAFT_EXTEND_V2`` and prefill ``EXTEND`` through the same
``query_select_index`` primitive: non-selected tokens still populate the KV
cache and QSA indexer key-state/compressed-K buffers identically to a full
forward, while scoring, sparse attention, output projection, hyper-connection
updates, MoE FFN, and final stream mixing run only on the selected rows.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from sglang.kernels.fused_op import get_fused_op_backend, set_fused_op_backend
from sglang.kernels.spec import KernelBackend
from sglang.srt.layers.attention.qsa import metadata as qsa_metadata
from sglang.srt.layers.attention.qsa.kernel import (
    gather_qsa_1d_metadata,
    gather_qsa_decode_select_metadata,
    gather_qsa_rows,
    gather_qsa_rows_pair,
)
from sglang.srt.layers.attention.qsa.metadata import (
    QSAIndexerMetadata,
    build_group_ring_slots,
    build_pending_ring_slots,
    build_rope_position_matrix,
    compressed_decode_view,
)
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QwenSparseAttnBackend,
    QwenSparseAttnMetadata,
)
from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
from sglang.srt.layers.layer_boundary import GatedResidualState, layer_stack
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.layers.rotary_embedding import base as rotary_base
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.models import qwen4_exp, qwen4_exp_mtp
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpAttentionDecoderLayer,
    Qwen4ExpLinearDecoderLayer,
    Qwen4ExpModel,
)
from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mem_cache_utils import routed

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

COMPRESS_RATIO = 4
BLOCK_TOPK = 512
TOKEN_TOPK = BLOCK_TOPK * COMPRESS_RATIO
PAGE_SIZE = 16
COMPRESSED_PAGE_SIZE = PAGE_SIZE // COMPRESS_RATIO
RING_SIZE = 8
HEAD_DIM = 32
NUM_Q_HEADS = 4
NUM_KV_HEADS = 2
INDEX_N_HEADS = 2
HIDDEN_SIZE = 32
HC_COUNT = 4
VOCAB_SIZE = 64
EPS = 1e-6


@pytest.fixture(autouse=True)
def runtime_context(monkeypatch):
    prev_backend = get_fused_op_backend()
    set_fused_op_backend(KernelBackend.TORCH)
    monkeypatch.setattr(rotary_base, "_is_cpu", True)
    publish(ServerArgs(model_path="dummy"), role="test")
    monkeypatch.setattr(
        qsa_metadata, "gather_qsa_compressed_keys", _cpu_gather_qsa_compressed_keys
    )
    try:
        yield
    finally:
        set_fused_op_backend(prev_backend)
        reset_context()


class _FakeQSAPool:
    """In-memory KV + QSA indexer pool for deterministic CPU parity checks."""

    index_state_dtype = torch.float32

    def __init__(
        self,
        num_kv_slots: int,
        num_reqs: int,
        *,
        num_kv_heads: int = NUM_KV_HEADS,
        head_dim: int = HEAD_DIM,
        index_head_dim: int = HEAD_DIM,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.qsa_compress_ratio = COMPRESS_RATIO
        self.qsa_block_topk = BLOCK_TOPK
        self.qsa_token_topk = TOKEN_TOPK
        self.qsa_compressed_page_size = COMPRESSED_PAGE_SIZE
        self.qsa_ring_size = RING_SIZE
        self.qsa_compressed_dtype = dtype
        self.qsa_index_kv_heads = 1
        self.qsa_index_head_dim = index_head_dim

        self.k_buffer = torch.zeros(num_kv_slots, num_kv_heads, head_dim, dtype=dtype)
        self.v_buffer = torch.zeros(num_kv_slots, num_kv_heads, head_dim, dtype=dtype)
        ring_slots = (num_reqs + 1) * RING_SIZE
        self.key_state = torch.zeros(ring_slots, 1, index_head_dim, dtype=dtype)
        self.qsa_rope_position_buffer = torch.zeros(ring_slots, 3, dtype=torch.int64)
        num_compressed = (num_kv_slots + COMPRESS_RATIO - 1) // COMPRESS_RATIO + 4
        self.compressed = torch.zeros(num_compressed, 1, index_head_dim, dtype=dtype)
        routed(self)

    def clone(self) -> _FakeQSAPool:
        copy_pool = _FakeQSAPool(
            self.k_buffer.shape[0],
            self.key_state.shape[0] // RING_SIZE - 1,
            num_kv_heads=self.k_buffer.shape[1],
            head_dim=self.k_buffer.shape[2],
            index_head_dim=self.key_state.shape[2],
            dtype=self.k_buffer.dtype,
        )
        copy_pool.k_buffer.copy_(self.k_buffer)
        copy_pool.v_buffer.copy_(self.v_buffer)
        copy_pool.key_state.copy_(self.key_state)
        copy_pool.qsa_rope_position_buffer.copy_(self.qsa_rope_position_buffer)
        copy_pool.compressed.copy_(self.compressed)
        return copy_pool

    def set_kv_buffer(self, layer, loc, cache_k, cache_v):
        self.k_buffer[loc.long()] = cache_k.to(self.k_buffer.dtype)
        self.v_buffer[loc.long()] = cache_v.to(self.v_buffer.dtype)

    def get_key_buffer(self, layer_id):
        return self.k_buffer

    def get_value_buffer(self, layer_id):
        return self.v_buffer

    def get_qsa_key_state_buffer(self, layer_id):
        return self.key_state

    def set_qsa_key_state_buffer(self, layer_id, loc, token_k):
        self.key_state[loc.long()] = token_k.to(self.key_state.dtype)

    def set_qsa_rope_position_buffer(self, loc, positions):
        positions = positions.long()
        if positions.ndim == 1:
            positions = positions.unsqueeze(0).expand(3, -1)
        self.qsa_rope_position_buffer[loc.long()] = positions.transpose(0, 1)

    def get_qsa_rope_position_buffer(self, loc):
        return self.qsa_rope_position_buffer[loc.long()]

    def get_qsa_compressed_k_buffer(self, layer_id):
        return self.compressed

    def set_qsa_compressed_k_buffer(self, layer_id, loc, compressed_k):
        self.compressed[loc.long()] = compressed_k.to(self.compressed.dtype)


def _assert_pools_identical(actual: _FakeQSAPool, expected: _FakeQSAPool) -> None:
    torch.testing.assert_close(actual.k_buffer, expected.k_buffer, rtol=0, atol=0)
    torch.testing.assert_close(actual.v_buffer, expected.v_buffer, rtol=0, atol=0)
    torch.testing.assert_close(actual.key_state, expected.key_state, rtol=0, atol=0)
    torch.testing.assert_close(
        actual.qsa_rope_position_buffer,
        expected.qsa_rope_position_buffer,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(actual.compressed, expected.compressed, rtol=0, atol=0)


def _make_rotary(head_dim: int = HEAD_DIM) -> MRotaryEmbedding:
    return MRotaryEmbedding(
        head_size=head_dim,
        rotary_dim=head_dim,
        max_position_embeddings=4096,
        base=1000000,
        is_neox_style=True,
        dtype=torch.float32,
        mrope_section=None,
        mrope_interleaved=False,
    )


def _make_indexer(
    rotary: MRotaryEmbedding, *, hidden_size: int = HIDDEN_SIZE, seed: int = 0
) -> QSAIndexer:
    gen = torch.Generator().manual_seed(seed)
    config = SimpleNamespace(
        indexer_n_heads=INDEX_N_HEADS,
        indexer_kv_heads=1,
        indexer_head_dim=HEAD_DIM,
        indexer_budget=TOKEN_TOPK,
        indexer_compress_ratio=COMPRESS_RATIO,
        hidden_size=hidden_size,
        rms_norm_eps=EPS,
    )
    indexer = QSAIndexer(config, layer_id=0, quant_config=None, rotary_emb=rotary)
    with torch.no_grad():
        out_features = (INDEX_N_HEADS + 1) * HEAD_DIM
        indexer.index_qk_proj.weight.data.copy_(
            torch.randn(out_features, hidden_size, generator=gen) * 0.1
        )
        for norm in (indexer.q_layernorm, indexer.k_layernorm):
            w = torch.randn(HEAD_DIM, generator=gen) * 0.1
            norm._weight_loader(norm.weight, w)
    return indexer


def _cpu_gather_qsa_compressed_keys(
    compressed: torch.Tensor,
    token_slot_table: torch.Tensor,
    cu_blocks: torch.Tensor,
    total_blocks: int,
    max_blocks: int,
    compress_ratio: int,
) -> torch.Tensor:
    """Pure-Torch CPU reference matching qsa.kernel.gather_qsa_compressed_keys."""
    del max_blocks
    heads, dim = compressed.shape[1:]
    if total_blocks == 0:
        return compressed.new_empty((0, heads, dim))
    parts = []
    for req_idx in range(cu_blocks.numel() - 1):
        count = int(cu_blocks[req_idx + 1] - cu_blocks[req_idx])
        if count <= 0:
            continue
        first_slots = token_slot_table[
            req_idx, : count * compress_ratio : compress_ratio
        ]
        parts.append(compressed[(first_slots.long() // compress_ratio)])
    return torch.cat(parts, dim=0)


def _make_backend(
    pool: _FakeQSAPool, req_to_token: torch.Tensor
) -> QwenSparseAttnBackend:
    backend = object.__new__(QwenSparseAttnBackend)
    backend.token_to_kv_pool = pool
    backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
    backend.req_to_token = req_to_token
    backend.compress_ratio = COMPRESS_RATIO
    backend.qsa_profile = SimpleNamespace(
        budget=TOKEN_TOPK, block_topk=BLOCK_TOPK, compress_ratio=COMPRESS_RATIO
    )
    backend.forward_metadata = None
    backend._mtp_shared_sparse_indices = None
    backend._kv_shard_pool = None
    backend._cp_kv_pending = None
    backend._fused_kv_pool_eligible = False
    backend._cuda_graph_max_tokens = 0
    return backend


def _seed_pool_prefixes(
    pool: _FakeQSAPool,
    req_to_token: torch.Tensor,
    req_ids: list[int],
    prefix_lens: list[int],
    extend_lens: list[int],
    *,
    seed: int = 11,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Allocate page-aligned slots per request and pre-fill prefix KV + QSA state."""
    gen = torch.Generator().manual_seed(seed)
    next_page = 1  # page 0 is reserved trash
    out_cache_locs = []
    for req_id, prefix_len, extend_len in zip(req_ids, prefix_lens, extend_lens):
        total_len = prefix_len + extend_len
        num_pages = (total_len + PAGE_SIZE - 1) // PAGE_SIZE
        pages = torch.arange(next_page, next_page + num_pages, dtype=torch.int32)
        next_page += num_pages
        slots = (
            pages[:, None] * PAGE_SIZE
            + torch.arange(PAGE_SIZE, dtype=torch.int32)[None, :]
        ).reshape(-1)[:total_len]
        req_to_token[req_id, :total_len] = slots
        if prefix_len > 0:
            prefix_slots = slots[:prefix_len].long()
            pool.k_buffer[prefix_slots] = torch.randn(
                prefix_len, NUM_KV_HEADS, HEAD_DIM, generator=gen
            )
            pool.v_buffer[prefix_slots] = torch.randn(
                prefix_len, NUM_KV_HEADS, HEAD_DIM, generator=gen
            )
            num_blocks = prefix_len // COMPRESS_RATIO
            for b in range(num_blocks):
                block_slot = (
                    int(slots[b * COMPRESS_RATIO + COMPRESS_RATIO - 1])
                    // COMPRESS_RATIO
                )
                pool.compressed[block_slot] = torch.randn(1, HEAD_DIM, generator=gen)
            tail_start = num_blocks * COMPRESS_RATIO
            for pos in range(tail_start, prefix_len):
                ring_slot = req_id * RING_SIZE + (pos % RING_SIZE)
                pool.key_state[ring_slot] = torch.randn(1, HEAD_DIM, generator=gen)
                pool.qsa_rope_position_buffer[ring_slot] = pos
        out_cache_locs.append(slots[prefix_len:])
    return torch.cat(out_cache_locs), out_cache_locs


def _as_forward_batch(ns: SimpleNamespace) -> ForwardBatch:
    batch = object.__new__(ForwardBatch)
    batch.__dict__.update(vars(ns))
    return batch


def _build_draft_extend_batch(
    pool: _FakeQSAPool,
    req_to_token: torch.Tensor,
    *,
    req_ids: list[int],
    prefix_lens: list[int],
    accept_lens: list[int],
    width: int,
    is_cuda_graph: bool,
) -> tuple[SimpleNamespace, QwenSparseAttnMetadata, torch.Tensor]:
    """Build a DRAFT_EXTEND_V2 batch with per-request accept_lens padded to width."""
    bs = len(req_ids)
    num_tokens = bs * width
    out_cache_loc, _ = _seed_pool_prefixes(
        pool, req_to_token, req_ids, prefix_lens, accept_lens
    )

    real_tokens = sum(accept_lens)
    pad_tokens = num_tokens - real_tokens
    full_out_cache_loc = torch.cat(
        [out_cache_loc, torch.zeros(pad_tokens, dtype=torch.int32)]
    )

    row_seq_lens = []
    row_req_ids = []
    logical_positions = []
    select_indices = []
    offset = 0
    for req_id, prefix_len, accept_len in zip(req_ids, prefix_lens, accept_lens):
        for step in range(accept_len):
            pos = prefix_len + step
            logical_positions.append(pos)
            row_seq_lens.append(pos + 1)
            row_req_ids.append(req_id)
        select_indices.append(offset + accept_len - 1)
        offset += accept_len
    for _ in range(pad_tokens):
        logical_positions.append(0)
        row_seq_lens.append(1)
        row_req_ids.append(0)

    seq_lens_rows = torch.tensor(row_seq_lens, dtype=torch.int32)
    req_ids_rows = torch.tensor(row_req_ids, dtype=torch.int32)
    logical_pos_t = torch.tensor(logical_positions, dtype=torch.int32)
    select_index = torch.tensor(select_indices, dtype=torch.int64)
    token_to_batch = torch.arange(num_tokens, dtype=torch.int32)
    max_len = int(seq_lens_rows.max())
    token_slot_table = req_to_token[req_ids_rows.long(), :max_len].to(torch.int32)

    decode_page_table, decode_lengths = compressed_decode_view(
        compressed_page_size=COMPRESSED_PAGE_SIZE,
        compress_ratio=COMPRESS_RATIO,
        sequence_lengths=seq_lens_rows,
        token_slot_table=token_slot_table,
    )
    pending_ring_slots = build_pending_ring_slots(
        token_to_batch_idx=token_to_batch,
        req_pool_indices=req_ids_rows,
        sequence_lengths=seq_lens_rows,
        logical_positions=logical_pos_t,
        compress_ratio=COMPRESS_RATIO,
        ring_size=RING_SIZE,
        is_extend=False,
    )

    boundary_mask = (seq_lens_rows % COMPRESS_RATIO == 0) & (seq_lens_rows > 0)
    boundary_rows = torch.nonzero(boundary_mask, as_tuple=False).flatten()
    if boundary_rows.numel():
        group_positions = logical_pos_t[boundary_rows]
        group_seq_ids = boundary_rows.to(torch.int32)
        write_locs = (
            req_to_token[
                req_ids_rows[boundary_rows].long(), group_positions.long()
            ].long()
            // COMPRESS_RATIO
        ).to(torch.int32)
        compress_group_ring_locs = build_group_ring_slots(
            req_pool_indices=req_ids_rows,
            group_end_positions=group_positions.long(),
            sequence_ids=group_seq_ids.long(),
            compress_ratio=COMPRESS_RATIO,
            ring_size=RING_SIZE,
        )
    else:
        group_positions = torch.empty(0, dtype=torch.int32)
        group_seq_ids = torch.empty(0, dtype=torch.int32)
        write_locs = torch.empty(0, dtype=torch.int32)
        compress_group_ring_locs = None

    if is_cuda_graph:
        last_locs = req_to_token[req_ids_rows.long(), logical_pos_t.long()].long()
        graph_write_locs = torch.where(
            boundary_mask, last_locs // COMPRESS_RATIO, torch.zeros_like(last_locs)
        ).to(torch.int32)
        graph_ring_group_locs = build_group_ring_slots(
            req_pool_indices=req_ids_rows,
            group_end_positions=logical_pos_t.long(),
            sequence_ids=token_to_batch.long(),
            compress_ratio=COMPRESS_RATIO,
            ring_size=RING_SIZE,
        ).to(torch.int32)
        dummy_slot_table = torch.zeros(num_tokens, 1, dtype=torch.int32)
        indexer_meta = QSAIndexerMetadata(
            sequence_lengths=seq_lens_rows,
            token_to_batch_idx=token_to_batch,
            token_slot_table=dummy_slot_table,
            out_cache_loc=full_out_cache_loc,
            token_to_kv_pool=pool,
            compress_ratio=COMPRESS_RATIO,
            block_topk=BLOCK_TOPK,
            req_pool_indices=req_ids_rows,
            is_cuda_graph=True,
            graph_write_locs=graph_write_locs,
            graph_compressed_page_table=decode_page_table,
            graph_compressed_lengths=decode_lengths,
            decode_logical_positions=logical_pos_t,
            pending_ring_slots=pending_ring_slots,
            graph_ring_group_locs=graph_ring_group_locs,
        )
        metadata = QwenSparseAttnMetadata(
            sequence_lengths=seq_lens_rows,
            token_to_batch_idx=token_to_batch,
            token_slot_table=dummy_slot_table,
            indexer_metadata=indexer_meta,
            row_req_pool_indices=req_ids_rows,
            is_cuda_graph=True,
            topk_valid_counts=torch.zeros(num_tokens, dtype=torch.int32),
            fa2_cu_seqlens_k=torch.zeros(num_tokens + 1, dtype=torch.int32),
            fa2_cu_seqlens_q=torch.arange(num_tokens + 1, dtype=torch.int32),
            req_to_token=req_to_token,
        )
    else:
        indexer_meta = QSAIndexerMetadata(
            sequence_lengths=seq_lens_rows,
            token_to_batch_idx=token_to_batch,
            token_slot_table=token_slot_table,
            out_cache_loc=full_out_cache_loc,
            token_to_kv_pool=pool,
            compress_ratio=COMPRESS_RATIO,
            block_topk=BLOCK_TOPK,
            req_pool_indices=req_ids_rows,
            write_locs=write_locs,
            compress_group_positions=group_positions,
            compress_sequence_ids=group_seq_ids,
            decode_page_table=decode_page_table,
            decode_lengths=decode_lengths,
            decode_logical_positions=logical_pos_t,
            pending_ring_slots=pending_ring_slots,
            compress_group_ring_locs=compress_group_ring_locs,
        )
        metadata = QwenSparseAttnMetadata(
            sequence_lengths=seq_lens_rows,
            token_to_batch_idx=token_to_batch,
            token_slot_table=token_slot_table,
            indexer_metadata=indexer_meta,
            row_req_pool_indices=req_ids_rows,
        )

    batch = SimpleNamespace(
        forward_mode=ForwardMode.DRAFT_EXTEND_V2,
        batch_size=bs,
        input_ids=torch.arange(num_tokens, dtype=torch.int64) % VOCAB_SIZE,
        positions=logical_pos_t.long(),
        out_cache_loc=full_out_cache_loc,
        req_pool_indices=torch.tensor(req_ids, dtype=torch.int32),
        seq_lens=torch.tensor(
            [p + a for p, a in zip(prefix_lens, accept_lens)], dtype=torch.int32
        ),
        seq_lens_cpu=torch.tensor(
            [p + a for p, a in zip(prefix_lens, accept_lens)], dtype=torch.int32
        ),
        extend_seq_lens=torch.tensor(accept_lens, dtype=torch.int32),
        extend_seq_lens_cpu=list(accept_lens),
        spec_info=SimpleNamespace(
            select_index=select_index,
            hidden_states=None,
            dsa_seed_topk_capture=None,
        ),
        mm_input_embeds=None,
        contains_mm_inputs=lambda: False,
        return_logprob=False,
        capture_hidden_mode=CaptureHiddenMode.LAST,
        token_indices_to_pool=None,
        multi_item_delimiter_indices=None,
        is_prefill_only=False,
        attn_tp_sequence_sharded=False,
        global_num_token_non_padded_cpu=None,
        _original_forward_mode=None,
        attn_cp_metadata=None,
        residual_stream=None,
        next_token_logits_buffer=None,
        extend_logprob_start_lens_cpu=None,
        top_logprobs_nums=None,
        input_candidate_selectors=None,
        extend_prefix_lens_cpu=list(prefix_lens),
        token_ids_logprobs=None,
        extend_input_logprob_token_ids_gpu=None,
        beam=None,
        global_num_tokens_gpu=None,
        dp_local_start_pos=None,
        dp_local_num_tokens=None,
        global_dp_buffer_len=None,
        global_num_tokens_for_logprob_cpu=None,
        global_num_tokens_for_logprob_gpu=None,
    )
    return _as_forward_batch(batch), metadata, select_index


def _build_prefill_extend_batch(
    pool: _FakeQSAPool,
    req_to_token: torch.Tensor,
    *,
    req_ids: list[int],
    prefix_lens: list[int],
    extend_lens: list[int],
) -> tuple[SimpleNamespace, QwenSparseAttnMetadata, torch.Tensor]:
    """Build a prefill EXTEND batch with mixed cold and cached-prefix requests."""
    out_cache_loc, _ = _seed_pool_prefixes(
        pool, req_to_token, req_ids, prefix_lens, extend_lens
    )
    seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
    num_tokens = sum(extend_lens)
    positions_list = []
    token_to_batch_list = []
    for req_idx, (prefix_len, extend_len) in enumerate(zip(prefix_lens, extend_lens)):
        positions_list.extend(range(prefix_len, prefix_len + extend_len))
        token_to_batch_list.extend([req_idx] * extend_len)

    positions = torch.tensor(positions_list, dtype=torch.int64)
    token_to_batch = torch.tensor(token_to_batch_list, dtype=torch.int32)
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32)
    req_ids_t = torch.tensor(req_ids, dtype=torch.int32)
    extend_lens_t = torch.tensor(extend_lens, dtype=torch.int32)
    last_index = torch.cumsum(extend_lens_t.to(torch.int64), dim=0) - 1
    max_len = max(seq_lens)
    token_slot_table = req_to_token[req_ids_t.long(), :max_len].to(torch.int32)

    # Plan groups whose last member falls inside this extend chunk.
    write_locs_list = []
    group_positions_list = []
    group_seq_ids_list = []
    member_rows_list = []
    row_offset = 0
    for req_idx, (prefix_len, extend_len) in enumerate(zip(prefix_lens, extend_lens)):
        for local_i in range(extend_len):
            pos = prefix_len + local_i
            if (pos + 1) % COMPRESS_RATIO == 0:
                slot = int(token_slot_table[req_idx, pos]) // COMPRESS_RATIO
                write_locs_list.append(slot)
                group_positions_list.append(pos)
                group_seq_ids_list.append(req_idx)
                if local_i >= COMPRESS_RATIO - 1:
                    member_rows_list.append(row_offset + local_i - (COMPRESS_RATIO - 1))
                else:
                    member_rows_list.append(-1)
        row_offset += extend_len

    # Only use in-chunk member_rows when all groups fit inside the chunk;
    # otherwise use the pending ring (mirrors QwenSparseAttnBackend._qsa_build_write_plan).
    all_in_chunk = bool(member_rows_list) and all(r >= 0 for r in member_rows_list)
    write_locs = torch.tensor(write_locs_list, dtype=torch.int32)
    group_positions = torch.tensor(group_positions_list, dtype=torch.int32)
    group_seq_ids = torch.tensor(group_seq_ids_list, dtype=torch.int32)
    member_rows = (
        torch.tensor(member_rows_list, dtype=torch.int32) if all_in_chunk else None
    )
    pending_ring_slots = build_pending_ring_slots(
        token_to_batch_idx=token_to_batch,
        req_pool_indices=req_ids_t,
        sequence_lengths=seq_lens_t,
        logical_positions=positions.to(torch.int32),
        compress_ratio=COMPRESS_RATIO,
        ring_size=RING_SIZE,
        is_extend=member_rows is not None,
    )
    compress_group_ring_locs = (
        build_group_ring_slots(
            req_pool_indices=req_ids_t,
            group_end_positions=group_positions.long(),
            sequence_ids=group_seq_ids.long(),
            compress_ratio=COMPRESS_RATIO,
            ring_size=RING_SIZE,
        )
        if write_locs.numel() and member_rows is None
        else None
    )
    extend_rope_matrix = (
        build_rope_position_matrix(positions, num_tokens)
        if write_locs.numel() and member_rows is not None
        else None
    )

    indexer_meta = QSAIndexerMetadata(
        sequence_lengths=seq_lens_t,
        token_to_batch_idx=token_to_batch,
        token_slot_table=token_slot_table,
        out_cache_loc=out_cache_loc,
        token_to_kv_pool=pool,
        compress_ratio=COMPRESS_RATIO,
        block_topk=BLOCK_TOPK,
        req_pool_indices=req_ids_t,
        write_locs=write_locs,
        compress_group_positions=group_positions,
        compress_sequence_ids=group_seq_ids,
        compress_member_rows=member_rows,
        pending_ring_slots=pending_ring_slots,
        compress_group_ring_locs=compress_group_ring_locs,
        extend_rope_matrix=extend_rope_matrix,
        prefill_sequence_lengths_cpu=tuple(seq_lens),
    )
    metadata = QwenSparseAttnMetadata(
        sequence_lengths=seq_lens_t,
        token_to_batch_idx=token_to_batch,
        token_slot_table=token_slot_table,
        indexer_metadata=indexer_meta,
        row_req_pool_indices=req_ids_t,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        batch_size=len(req_ids),
        input_ids=torch.arange(num_tokens, dtype=torch.int64) % VOCAB_SIZE,
        positions=positions,
        out_cache_loc=out_cache_loc,
        req_pool_indices=req_ids_t,
        seq_lens=seq_lens_t,
        seq_lens_cpu=seq_lens_t.clone(),
        extend_seq_lens=extend_lens_t,
        extend_seq_lens_cpu=list(extend_lens),
        spec_info=SimpleNamespace(
            select_index=None,
            hidden_states=None,
            dsa_seed_topk_capture=None,
        ),
        mm_input_embeds=None,
        contains_mm_inputs=lambda: False,
        return_logprob=False,
        capture_hidden_mode=CaptureHiddenMode.LAST,
        token_indices_to_pool=None,
        multi_item_delimiter_indices=None,
        is_prefill_only=False,
        attn_tp_sequence_sharded=False,
        global_num_token_non_padded_cpu=None,
        _original_forward_mode=None,
        attn_cp_metadata=None,
        residual_stream=None,
        next_token_logits_buffer=None,
        extend_logprob_start_lens_cpu=None,
        top_logprobs_nums=None,
        input_candidate_selectors=None,
        extend_prefix_lens_cpu=list(prefix_lens),
        token_ids_logprobs=None,
        extend_input_logprob_token_ids_gpu=None,
        beam=None,
        global_num_tokens_gpu=None,
        dp_local_start_pos=None,
        dp_local_num_tokens=None,
        global_dp_buffer_len=None,
        global_num_tokens_for_logprob_cpu=None,
        global_num_tokens_for_logprob_gpu=None,
    )
    return _as_forward_batch(batch), metadata, last_index


class _LinearWrapper(nn.Module):
    """Wraps nn.Linear with SGLang's (output, bias) tuple convention and row spy."""

    def __init__(self, in_features: int, out_features: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.linear = nn.Linear(in_features, out_features, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(
                torch.randn(out_features, in_features, generator=gen) * 0.05
            )
        self.seen_rows: list[int] = []

    def forward(self, x: torch.Tensor):
        self.seen_rows.append(x.shape[0])
        return self.linear(x), None


class _SpyMLP(nn.Module):
    def __init__(self, hidden_size: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.w1 = nn.Linear(hidden_size, hidden_size * 2, bias=False)
        self.w2 = nn.Linear(hidden_size * 2, hidden_size, bias=False)
        with torch.no_grad():
            self.w1.weight.copy_(
                torch.randn(hidden_size * 2, hidden_size, generator=gen) * 0.05
            )
            self.w2.weight.copy_(
                torch.randn(hidden_size, hidden_size * 2, generator=gen) * 0.05
            )
        self._use_mega_moe = False
        self.seen_rows: list[int] = []

    def forward(self, x: torch.Tensor):
        self.seen_rows.append(x.shape[0])
        return self.w2(torch.nn.functional.silu(self.w1(x)))


class _CPUAttentionModule(nn.Module):
    """Minimal RadixAttention stand-in forwarding into real QwenSparseAttnBackend."""

    def __init__(self, backend: QwenSparseAttnBackend) -> None:
        super().__init__()
        self.layer_id = 0
        self.tp_q_head_num = NUM_Q_HEADS
        self.tp_k_head_num = NUM_KV_HEADS
        self.tp_v_head_num = NUM_KV_HEADS
        self.head_dim = HEAD_DIM
        self.qk_head_dim = HEAD_DIM
        self.v_head_dim = HEAD_DIM
        self.scaling = HEAD_DIM**-0.5
        self.backend = backend

    def forward(self, q, k, v, forward_batch, save_kv_cache=True, **kwargs):
        k_3d = k.view(-1, self.tp_k_head_num, self.qk_head_dim)
        v_3d = v.view(-1, self.tp_v_head_num, self.v_head_dim)
        return self.backend.forward_extend(
            q,
            k_3d,
            v_3d,
            self,
            forward_batch,
            save_kv_cache=save_kv_cache,
            **kwargs,
        )


def _build_mini_qwen4_mtp(
    backend: QwenSparseAttnBackend,
    *,
    draft_extend_hidden_only: bool,
    seed: int = 100,
) -> tuple[Qwen4ExpForCausalLMMTP, Qwen4ExpAttentionDecoderLayer, _SpyMLP]:
    """Construct a real single-layer QSA Qwen4ExpForCausalLMMTP harness on CPU."""
    gen = torch.Generator().manual_seed(seed)
    rotary = _make_rotary(HEAD_DIM)
    indexer = _make_indexer(rotary, hidden_size=HIDDEN_SIZE, seed=seed + 1)
    # MultiPlatformOp dispatches to forward_cpu -> forward_native on CPU;
    # bind forward_native to _forward_impl so self.indexer(...) executes on CPU.
    indexer.forward_native = indexer._forward_impl

    layer = object.__new__(Qwen4ExpAttentionDecoderLayer)
    nn.Module.__init__(layer)
    layer.layer_id = 0
    layer.is_qsa = True
    layer.ple = None
    layer.alt_stream = None
    layer.kv_fp4_quant = False
    layer.attn_output_gate = True
    layer.num_heads = NUM_Q_HEADS
    layer.num_kv_heads = NUM_KV_HEADS
    layer.head_dim = HEAD_DIM
    layer.q_size = NUM_Q_HEADS * HEAD_DIM
    layer.kv_size = NUM_KV_HEADS * HEAD_DIM
    layer.hc_count = HC_COUNT
    layer.hidden_size = HIDDEN_SIZE
    layer._hc_norms = None
    layer._ple_forward_batch = None
    layer._ple_batch = None
    layer._decode_moe_comm = None
    layer._qsa_prefill_topk_bridges = []
    layer.rotary_emb = rotary
    layer.indexer = indexer
    layer.qkv_proj = _LinearWrapper(
        HIDDEN_SIZE, 2 * layer.q_size + 2 * layer.kv_size, seed=seed + 2
    )
    layer.q_norm = GemmaRMSNorm(HEAD_DIM, eps=EPS)
    layer.k_norm = GemmaRMSNorm(HEAD_DIM, eps=EPS)
    layer.attn = _CPUAttentionModule(backend)
    layer.o_proj = _LinearWrapper(layer.q_size, HIDDEN_SIZE, seed=seed + 3)
    mlp = _SpyMLP(HIDDEN_SIZE, seed=seed + 4)
    layer.mlp = mlp

    hc_config = HyperConnectionConfig(
        hc_count=HC_COUNT,
        hidden_size=HIDDEN_SIZE,
        params_dtype=torch.float32,
        hc_lowrank=8,
        rms_norm_eps=EPS,
        hc_per_branch_norm=True,
    )
    layer.attn_hyper_connection = GatedResidual(
        hc_config, use_mix=True, use_combine=True
    )
    layer.mlp_hyper_connection = GatedResidual(
        hc_config, use_mix=True, use_combine=True
    )
    with torch.no_grad():
        for hc in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
            hc._mix_compute = getattr(hc._mix_compute, "__wrapped__", hc._mix_compute)
            hc._combine_compute = getattr(
                hc._combine_compute, "__wrapped__", hc._combine_compute
            )
            for p in hc.parameters():
                p.copy_(torch.randn(p.shape, generator=gen) * 0.05)

    layer._gated_residual_state = GatedResidualState(
        expand=layer._widen_streams,
        attn_mix=layer._attn_mix,
        ffn_mix=layer._ffn_mix,
        attn_combine=layer._attn_combine,
        ffn_combine=layer._ffn_combine,
        attn_reads_every_row=False,
    )
    stage_cfg = SimpleNamespace(
        model_type="qwen4_exp_text",
        ple_layer_ids=[],
        num_experts=0,
        mlp_only_layers=[],
        decoder_sparse_step=1,
    )
    with layer_stack():
        layer.attn_boundary, layer.ffn_boundary = qwen4_exp._build_qwen4_exp_stages(
            stage_cfg,
            0,
            layer._gated_residual_state.residual_ops(),
            linear_attention=False,
        )

    # Use native CPU Q/K/V/gate preparation (avoids CUDA-only fused QK norm kernel).
    layer._prepare_qkv_gate = lambda positions, hidden_states, forward_batch: (
        layer.forward_prepare_native(positions, hidden_states)
    )

    pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    model = object.__new__(Qwen4ExpModel)
    nn.Module.__init__(model)
    model.pp_group = pp_group
    model._start_layer = 0
    model._end_layer = 1
    model.layers = nn.ModuleList([layer])
    model.has_ple = False
    model.ple_ngram_size = None
    model.ple_ngram_eos_token_id = None
    model.hc_count = HC_COUNT
    model.hidden_size = HIDDEN_SIZE
    model.capture_final_mix = False
    model.embed_tokens = nn.Embedding(VOCAB_SIZE, HIDDEN_SIZE)
    with torch.no_grad():
        model.embed_tokens.weight.copy_(
            torch.randn(VOCAB_SIZE, HIDDEN_SIZE, generator=gen) * 0.1
        )
    model.hyper_connection_mixer = GatedResidual(hc_config, use_combine=False)
    model.hyper_connection_mixer._mix_compute = getattr(
        model.hyper_connection_mixer._mix_compute,
        "__wrapped__",
        model.hyper_connection_mixer._mix_compute,
    )
    with torch.no_grad():
        for p in model.hyper_connection_mixer.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * 0.05)

    mtp = object.__new__(Qwen4ExpForCausalLMMTP)
    nn.Module.__init__(mtp)
    mtp.draft_extend_hidden_only = draft_extend_hidden_only
    mtp.pp_group = pp_group
    mtp.hidden_size = HIDDEN_SIZE
    mtp.hc_count = HC_COUNT
    mtp.model = model
    mtp.pre_fc_norm_embedding = GemmaRMSNorm(HIDDEN_SIZE, eps=EPS)
    mtp.pre_fc_norm_hidden = GemmaRMSNorm(HC_COUNT * HIDDEN_SIZE, eps=EPS)
    mtp.fc_embedding = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE, bias=False)
    mtp.fc_hidden = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE, bias=False)
    with torch.no_grad():
        mtp.fc_embedding.weight.copy_(
            torch.randn(HIDDEN_SIZE, HIDDEN_SIZE, generator=gen) * 0.05
        )
        mtp.fc_hidden.weight.copy_(
            torch.randn(HIDDEN_SIZE, HIDDEN_SIZE, generator=gen) * 0.05
        )
    mtp._mtp_input_fusion = mtp._fuse_residual_linear_shared
    mtp.lm_head = nn.Linear(HIDDEN_SIZE, VOCAB_SIZE, bias=False)
    with torch.no_grad():
        mtp.lm_head.weight.copy_(
            torch.randn(VOCAB_SIZE, HIDDEN_SIZE, generator=gen) * 0.05
        )
    mtp.logits_processor = LogitsProcessor(
        SimpleNamespace(
            vocab_size=VOCAB_SIZE,
            final_logit_softcapping=None,
            logit_scale=None,
        )
    )
    # Bypass TP/DP gather wrappers for single-rank CPU nn.Linear lm_head.
    mtp.logits_processor._get_logits = lambda hs, lm_head, meta, **kw: lm_head(hs)
    return mtp, layer, mlp


@contextmanager
def _patched_qsa_context(backend: QwenSparseAttnBackend):
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(qwen4_exp, "get_attn_backend", lambda: backend)
        )
        stack.enter_context(
            patch.object(qwen4_exp_mtp, "get_attn_backend", lambda: backend)
        )
        stack.enter_context(
            patch.object(qwen4_exp, "_shards_rows_over_cp", lambda _: False)
        )
        stack.enter_context(
            patch.object(qwen4_exp, "get_is_capture_mode", lambda: False)
        )
        stack.enter_context(
            patch.object(qwen4_exp, "is_in_breakable_cuda_graph", lambda: False)
        )
        stack.enter_context(
            patch.object(qwen4_exp_mtp, "is_in_breakable_cuda_graph", lambda: False)
        )
        stack.enter_context(
            patch.object(qwen4_exp_mtp, "is_in_full_prefill_graph", lambda: False)
        )
        yield


# ---------------------------------------------------------------------------
# 1. QSAIndexer parity (decode DRAFT_EXTEND_V2 + prefill EXTEND + empty select)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_cuda_graph", [False, True])
def test_qsa_indexer_draft_extend_selected_rows_parity(is_cuda_graph: bool):
    rotary = _make_rotary()
    indexer = _make_indexer(rotary, seed=1)
    req_ids = [1, 2, 3, 4]
    prefix_lens = [10, 7, 15, 4]
    accept_lens = [1, 3, 5, 8]
    width = 8

    req_to_token = torch.zeros(8, 64, dtype=torch.int32)
    pool_full = _FakeQSAPool(num_kv_slots=512, num_reqs=7)
    batch, metadata_full, select_index = _build_draft_extend_batch(
        pool_full,
        req_to_token,
        req_ids=req_ids,
        prefix_lens=prefix_lens,
        accept_lens=accept_lens,
        width=width,
        is_cuda_graph=is_cuda_graph,
    )
    pool_sel = pool_full.clone()
    metadata_sel = QwenSparseAttnMetadata(
        sequence_lengths=metadata_full.sequence_lengths,
        token_to_batch_idx=metadata_full.token_to_batch_idx,
        token_slot_table=metadata_full.token_slot_table,
        indexer_metadata=QSAIndexerMetadata(
            **{
                f: getattr(metadata_full.indexer_metadata, f)
                for f in metadata_full.indexer_metadata.__struct_fields__
                if f != "token_to_kv_pool"
            },
            token_to_kv_pool=pool_sel,
        ),
        row_req_pool_indices=metadata_full.row_req_pool_indices,
        is_cuda_graph=metadata_full.is_cuda_graph,
        topk_valid_counts=metadata_full.topk_valid_counts,
        fa2_cu_seqlens_k=metadata_full.fa2_cu_seqlens_k,
        fa2_cu_seqlens_q=metadata_full.fa2_cu_seqlens_q,
        req_to_token=metadata_full.req_to_token,
    )

    gen = torch.Generator().manual_seed(7)
    hidden = torch.randn(width * len(req_ids), HIDDEN_SIZE, generator=gen)

    topk_full = indexer._forward_impl(
        hidden, batch.positions, batch, metadata_full.indexer_metadata
    )

    scored_rows = []
    orig_select = indexer.select_decode_tokens

    def spy_select(q, *args, **kwargs):
        scored_rows.append(q.shape[0])
        return orig_select(q, *args, **kwargs)

    with patch.object(indexer, "select_decode_tokens", side_effect=spy_select):
        topk_sel = indexer._forward_impl(
            hidden,
            batch.positions,
            batch,
            metadata_sel.indexer_metadata,
            query_select_index=select_index,
        )

    assert scored_rows == [len(req_ids)]
    torch.testing.assert_close(topk_sel, topk_full[select_index], rtol=0, atol=0)
    _assert_pools_identical(pool_sel, pool_full)


def test_qsa_indexer_prefill_extend_selected_rows_parity_and_empty_select():
    rotary = _make_rotary()
    indexer = _make_indexer(rotary, seed=2)
    req_ids = [1, 2, 3]
    prefix_lens = [0, 8, 13]
    extend_lens = [7, 9, 6]

    req_to_token = torch.zeros(8, 64, dtype=torch.int32)
    pool_full = _FakeQSAPool(num_kv_slots=512, num_reqs=7)
    batch, metadata_full, last_index = _build_prefill_extend_batch(
        pool_full,
        req_to_token,
        req_ids=req_ids,
        prefix_lens=prefix_lens,
        extend_lens=extend_lens,
    )
    pool_sel = pool_full.clone()
    pool_empty = pool_full.clone()

    def _with_pool(p):
        return QSAIndexerMetadata(
            **{
                f: getattr(metadata_full.indexer_metadata, f)
                for f in metadata_full.indexer_metadata.__struct_fields__
                if f != "token_to_kv_pool"
            },
            token_to_kv_pool=p,
        )

    gen = torch.Generator().manual_seed(9)
    hidden = torch.randn(sum(extend_lens), HIDDEN_SIZE, generator=gen)

    topk_full = indexer._forward_impl(
        hidden, batch.positions, batch, metadata_full.indexer_metadata
    )

    scored_rows = []
    orig_select = indexer.select_prefill_tokens

    def spy_select(q, *args, **kwargs):
        scored_rows.append(q.shape[0])
        return orig_select(q, *args, **kwargs)

    with patch.object(indexer, "select_prefill_tokens", side_effect=spy_select):
        topk_sel = indexer._forward_impl(
            hidden,
            batch.positions,
            batch,
            _with_pool(pool_sel),
            query_select_index=last_index,
        )

    assert scored_rows == [len(req_ids)]
    torch.testing.assert_close(topk_sel, topk_full[last_index], rtol=0, atol=0)
    _assert_pools_identical(pool_sel, pool_full)

    # Empty selection writes identical persistent state without calling prefill MQA.
    empty_idx = torch.empty(0, dtype=torch.long)
    empty_meta = _with_pool(pool_empty)
    with patch.object(
        QSAIndexerMetadata,
        "get_prefill_mqa_inputs",
        side_effect=AssertionError("empty query_select_index must skip MQA gather"),
    ):
        topk_empty = indexer._forward_impl(
            hidden,
            batch.positions,
            batch,
            empty_meta,
            query_select_index=empty_idx,
        )
    assert topk_empty.shape == (0, TOKEN_TOPK + COMPRESS_RATIO - 1)
    _assert_pools_identical(pool_empty, pool_full)


# ---------------------------------------------------------------------------
# 2. QwenSparseAttnBackend metadata slicing + KV-only sparse attention parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_cuda_graph", [False, True])
def test_qsa_backend_draft_extend_selected_rows_parity(is_cuda_graph: bool):
    req_ids = [1, 2, 3, 4]
    prefix_lens = [10, 7, 15, 4]
    accept_lens = [1, 3, 5, 8]
    width = 8
    num_tokens = len(req_ids) * width

    req_to_token = torch.zeros(8, 64, dtype=torch.int32)
    pool_full = _FakeQSAPool(num_kv_slots=512, num_reqs=7)
    batch, metadata_full, select_index = _build_draft_extend_batch(
        pool_full,
        req_to_token,
        req_ids=req_ids,
        prefix_lens=prefix_lens,
        accept_lens=accept_lens,
        width=width,
        is_cuda_graph=is_cuda_graph,
    )
    pool_sel = pool_full.clone()

    backend_full = _make_backend(pool_full, req_to_token)
    backend_full.forward_metadata = metadata_full
    backend_sel = _make_backend(pool_sel, req_to_token)
    backend_sel.forward_metadata = metadata_full

    gen = torch.Generator().manual_seed(21)
    q = torch.randn(num_tokens, NUM_Q_HEADS * HEAD_DIM, generator=gen)
    k = torch.randn(num_tokens, NUM_KV_HEADS, HEAD_DIM, generator=gen)
    v = torch.randn(num_tokens, NUM_KV_HEADS, HEAD_DIM, generator=gen)
    topk_full = torch.arange(32, dtype=torch.int32).unsqueeze(0).expand(num_tokens, -1)
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=NUM_Q_HEADS,
        head_dim=HEAD_DIM,
        scaling=HEAD_DIM**-0.5,
    )

    out_full = backend_full.forward_extend(
        q, k, v, layer, batch, save_kv_cache=True, topk_indices=topk_full
    )

    captured_meta = []
    orig_paged = backend_sel._forward_paged_attention

    def spy_paged(q_in, layer_in, fb_in, topk_in, metadata=None):
        captured_meta.append((q_in.shape[0], metadata))
        return orig_paged(q_in, layer_in, fb_in, topk_in, metadata=metadata)

    with patch.object(backend_sel, "_forward_paged_attention", side_effect=spy_paged):
        out_sel = backend_sel.forward_extend(
            q.index_select(0, select_index),
            k,
            v,
            layer,
            batch,
            save_kv_cache=True,
            topk_indices=topk_full.index_select(0, select_index),
            selected_rows=select_index,
        )

    assert len(captured_meta) == 1
    q_rows, sel_meta = captured_meta[0]
    bs = len(req_ids)
    assert q_rows == bs
    assert sel_meta.sequence_lengths.shape == (bs,)
    assert sel_meta.token_to_batch_idx.tolist() == list(range(bs))
    assert sel_meta.row_req_pool_indices.tolist() == req_ids
    if is_cuda_graph:
        assert sel_meta.topk_valid_counts.shape == (bs,)
        assert sel_meta.fa2_cu_seqlens_k.shape == (bs + 1,)
        assert sel_meta.fa2_cu_seqlens_q.shape == (bs + 1,)
        assert sel_meta.token_slot_table.shape[0] == bs
    else:
        torch.testing.assert_close(
            sel_meta.token_slot_table,
            metadata_full.token_slot_table.index_select(0, select_index),
            rtol=0,
            atol=0,
        )

    torch.testing.assert_close(out_sel, out_full.index_select(0, select_index))
    _assert_pools_identical(pool_sel, pool_full)


@pytest.mark.parametrize("select_interior", [False, True])
def test_qsa_backend_prefill_extend_selected_rows_parity(select_interior: bool):
    req_ids = [1, 2, 3]
    prefix_lens = [0, 8, 13]
    extend_lens = [7, 9, 6]
    num_tokens = sum(extend_lens)

    req_to_token = torch.zeros(8, 64, dtype=torch.int32)
    pool_full = _FakeQSAPool(num_kv_slots=512, num_reqs=7)
    batch, metadata_full, last_index = _build_prefill_extend_batch(
        pool_full,
        req_to_token,
        req_ids=req_ids,
        prefix_lens=prefix_lens,
        extend_lens=extend_lens,
    )
    pool_sel = pool_full.clone()
    selected = (
        torch.tensor([2, 10, 18], dtype=torch.int64) if select_interior else last_index
    )

    backend_full = _make_backend(pool_full, req_to_token)
    backend_full.forward_metadata = metadata_full
    backend_sel = _make_backend(pool_sel, req_to_token)
    backend_sel.forward_metadata = metadata_full

    gen = torch.Generator().manual_seed(23)
    q = torch.randn(num_tokens, NUM_Q_HEADS * HEAD_DIM, generator=gen)
    k = torch.randn(num_tokens, NUM_KV_HEADS, HEAD_DIM, generator=gen)
    v = torch.randn(num_tokens, NUM_KV_HEADS, HEAD_DIM, generator=gen)
    # Per-row causal logical indices (mirrors QSAIndexer output).
    pos = batch.positions.to(torch.int32)
    cols = torch.arange(32, dtype=torch.int32).unsqueeze(0)
    topk_full = torch.where(cols <= pos.unsqueeze(1), cols, torch.full_like(cols, -1))
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=NUM_Q_HEADS,
        head_dim=HEAD_DIM,
        scaling=HEAD_DIM**-0.5,
    )

    out_full = backend_full.forward_extend(
        q, k, v, layer, batch, save_kv_cache=True, topk_indices=topk_full
    )
    out_sel = backend_sel.forward_extend(
        q.index_select(0, selected),
        k,
        v,
        layer,
        batch,
        save_kv_cache=True,
        topk_indices=topk_full.index_select(0, selected),
        selected_rows=selected,
    )

    torch.testing.assert_close(out_sel, out_full.index_select(0, selected))
    _assert_pools_identical(pool_sel, pool_full)


# ---------------------------------------------------------------------------
# 3. End-to-end Qwen4ExpForCausalLMMTP parity (DRAFT_EXTEND_V2 + EXTEND)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode_case",
    [
        "draft_extend_hidden_only",
        "draft_extend_with_logits",
        "prefill_extend_with_logits",
    ],
)
def test_qwen4_mtp_end_to_end_kv_only_matches_full_forward(mode_case: str):
    req_to_token = torch.zeros(8, 64, dtype=torch.int32)
    pool_full = _FakeQSAPool(num_kv_slots=512, num_reqs=7)

    if mode_case == "prefill_extend_with_logits":
        batch_full, meta_full, expected_select = _build_prefill_extend_batch(
            pool_full,
            req_to_token,
            req_ids=[1, 2, 3],
            prefix_lens=[0, 8, 13],
            extend_lens=[7, 9, 6],
        )
        draft_extend_hidden_only = False
    else:
        batch_full, meta_full, expected_select = _build_draft_extend_batch(
            pool_full,
            req_to_token,
            req_ids=[1, 2, 3, 4],
            prefix_lens=[10, 7, 15, 4],
            accept_lens=[1, 3, 5, 8],
            width=8,
            is_cuda_graph=True,
        )
        draft_extend_hidden_only = mode_case == "draft_extend_hidden_only"

    num_tokens = batch_full.input_ids.numel()
    bs = expected_select.numel()
    gen = torch.Generator().manual_seed(77)
    target_hc_hidden = torch.randn(num_tokens, HC_COUNT * HIDDEN_SIZE, generator=gen)
    batch_full.spec_info.hidden_states = target_hc_hidden

    pool_sel = pool_full.clone()
    meta_sel = QwenSparseAttnMetadata(
        **{
            f: getattr(meta_full, f)
            for f in meta_full.__struct_fields__
            if f != "indexer_metadata"
        },
        indexer_metadata=QSAIndexerMetadata(
            **{
                f: getattr(meta_full.indexer_metadata, f)
                for f in meta_full.indexer_metadata.__struct_fields__
                if f != "token_to_kv_pool"
            },
            token_to_kv_pool=pool_sel,
        ),
    )

    backend_full = _make_backend(pool_full, req_to_token)
    backend_full.forward_metadata = meta_full
    backend_sel = _make_backend(pool_sel, req_to_token)
    backend_sel.forward_metadata = meta_sel

    mtp_full, layer_full, mlp_full = _build_mini_qwen4_mtp(
        backend_full, draft_extend_hidden_only=draft_extend_hidden_only, seed=100
    )
    mtp_sel, layer_sel, mlp_sel = _build_mini_qwen4_mtp(
        backend_sel, draft_extend_hidden_only=draft_extend_hidden_only, seed=100
    )

    # Full baseline: force _query_select_index -> None so all N rows run.
    with (
        _patched_qsa_context(backend_full),
        patch.object(mtp_full, "_query_select_index", return_value=None),
    ):
        out_full = mtp_full(batch_full.input_ids, batch_full.positions, batch_full)

    # KV-only fast path: real _query_select_index runs automatically.
    batch_sel = _as_forward_batch(SimpleNamespace(**vars(batch_full)))
    batch_sel.residual_stream = None
    with _patched_qsa_context(backend_sel):
        out_sel = mtp_sel(batch_sel.input_ids, batch_sel.positions, batch_sel)

    # Verify full baseline processed all N rows while KV-only pruned post-KV ops to bs.
    assert layer_full.o_proj.seen_rows == [num_tokens]
    assert mlp_full.seen_rows == [num_tokens]
    assert layer_sel.qkv_proj.seen_rows == [num_tokens]
    assert layer_sel.o_proj.seen_rows == [bs]
    assert mlp_sel.seen_rows == [bs]

    # Persistent KV + QSA buffers must match bit-for-bit.
    _assert_pools_identical(pool_sel, pool_full)

    # Outputs must match closely on both HC hidden states and logits.
    torch.testing.assert_close(out_sel.hidden_states, out_full.hidden_states)
    if draft_extend_hidden_only:
        assert out_full.next_token_logits is None
        assert out_sel.next_token_logits is None
    else:
        assert out_sel.next_token_logits is not None
        torch.testing.assert_close(
            out_sel.next_token_logits, out_full.next_token_logits
        )


# ---------------------------------------------------------------------------
# 4. GatedResidualState, LogitsProcessor, guards, and error contracts
# ---------------------------------------------------------------------------


def test_gated_residual_state_select_rows():
    state = GatedResidualState(
        expand=lambda x: x,
        attn_mix=lambda x: x,
        ffn_mix=lambda x: x,
        attn_combine=lambda x, r: x,
        ffn_combine=lambda x, r: x,
        normed=torch.arange(24, dtype=torch.float32).reshape(6, 4),
        gate_partials=torch.arange(18, dtype=torch.float32).reshape(6, 3),
    )
    idx = torch.tensor([1, 4], dtype=torch.long)
    state.select_rows(idx)
    torch.testing.assert_close(
        state.normed,
        torch.tensor([[4, 5, 6, 7], [16, 17, 18, 19]], dtype=torch.float32),
    )
    torch.testing.assert_close(
        state.gate_partials,
        torch.tensor([[3, 4, 5], [12, 13, 14]], dtype=torch.float32),
    )


@pytest.mark.parametrize("mode", [ForwardMode.DRAFT_EXTEND_V2, ForwardMode.EXTEND])
def test_logits_processor_rows_already_pruned_skips_reindexing(mode: ForwardMode):
    pruned_in = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    metadata = LogitsMetadata(
        forward_mode=mode,
        capture_hidden_mode=CaptureHiddenMode.LAST,
        draft_extend_select_index=torch.tensor([7, 15], dtype=torch.int64),
        extend_seq_lens=torch.tensor([8, 8], dtype=torch.int32),
        rows_already_pruned=True,
    )
    pruned, before_norm, aux, sample_idx, input_idx, tok_seq = (
        LogitsProcessor._get_pruned_states(None, pruned_in, None, None, metadata)
    )
    assert pruned is pruned_in
    assert before_norm is None and aux is None
    assert sample_idx is None and input_idx is None and tok_seq == []


@pytest.mark.parametrize(
    "case",
    [
        "eager_draft_extend_no_select_index",
        "select_index_equals_num_tokens",
        "extend_return_logprob",
        "extend_full_capture",
        "extend_prefill_only",
        "extend_token_indices_to_pool",
        "extend_zero_len",
        "extend_padded_tokens",
        "capture_mtp_sparse_indices",
        "reuse_mtp_sparse_indices",
        "kv_shard_pool",
        "dsa_seed_topk_capture",
        "dp_enabled",
        "sp_active",
        "breakable_graph",
        "multi_layer",
        "non_qsa_layer",
        "has_ple",
    ],
)
def test_query_select_index_guards_fallback_to_none(case: str):
    req_to_token = torch.zeros(8, 64, dtype=torch.int32)
    pool = _FakeQSAPool(num_kv_slots=512, num_reqs=7)
    backend = _make_backend(pool, req_to_token)
    mtp, layer, _ = _build_mini_qwen4_mtp(
        backend, draft_extend_hidden_only=False, seed=300
    )

    if case.startswith("extend_"):
        batch, _, _ = _build_prefill_extend_batch(
            pool, req_to_token, req_ids=[1, 2], prefix_lens=[0, 4], extend_lens=[5, 6]
        )
        num_tokens = 11
    else:
        batch, _, _ = _build_draft_extend_batch(
            pool,
            req_to_token,
            req_ids=[1, 2],
            prefix_lens=[4, 4],
            accept_lens=[2, 3],
            width=4,
            is_cuda_graph=True,
        )
        num_tokens = 8

    with ExitStack() as stack:
        stack.enter_context(_patched_qsa_context(backend))
        if case == "eager_draft_extend_no_select_index":
            batch.spec_info.select_index = None
        elif case == "select_index_equals_num_tokens":
            batch.spec_info.select_index = torch.arange(num_tokens, dtype=torch.int64)
        elif case == "extend_return_logprob":
            batch.return_logprob = True
        elif case == "extend_full_capture":
            batch.capture_hidden_mode = CaptureHiddenMode.FULL
        elif case == "extend_prefill_only":
            batch.is_prefill_only = True
        elif case == "extend_token_indices_to_pool":
            batch.token_indices_to_pool = torch.tensor([0, 1])
        elif case == "extend_zero_len":
            batch.extend_seq_lens_cpu = [0, num_tokens]
        elif case == "extend_padded_tokens":
            batch.global_num_token_non_padded_cpu = num_tokens - 1
        elif case == "capture_mtp_sparse_indices":
            stack.enter_context(
                patch.object(
                    backend, "should_capture_mtp_sparse_indices", return_value=True
                )
            )
        elif case == "reuse_mtp_sparse_indices":
            stack.enter_context(
                patch.object(
                    backend, "should_reuse_mtp_sparse_indices", return_value=True
                )
            )
        elif case == "kv_shard_pool":
            backend._kv_shard_pool = object()
        elif case == "dsa_seed_topk_capture":
            batch.spec_info.dsa_seed_topk_capture = torch.empty(1)
        elif case == "dp_enabled":
            stack.enter_context(
                patch.object(
                    qwen4_exp_mtp,
                    "get_parallel",
                    lambda: SimpleNamespace(
                        attn_dp_size=2, attn_cp_size=1, moe_ep_size=1
                    ),
                )
            )
        elif case == "sp_active":
            stack.enter_context(
                patch.object(
                    qwen4_exp_mtp,
                    "get_forward",
                    lambda: SimpleNamespace(sp_active=True),
                )
            )
        elif case == "breakable_graph":
            stack.enter_context(
                patch.object(qwen4_exp_mtp, "is_in_breakable_cuda_graph", lambda: True)
            )
        elif case == "multi_layer":
            mtp.model._end_layer = 2
        elif case == "non_qsa_layer":
            layer.is_qsa = False
        elif case == "has_ple":
            layer.ple = object()

        assert mtp._query_select_index(batch, num_tokens) is None


def test_query_select_index_accepts_unpadded_global_token_count():
    req_to_token = torch.zeros(8, 64, dtype=torch.int32)
    pool = _FakeQSAPool(num_kv_slots=512, num_reqs=7)
    backend = _make_backend(pool, req_to_token)
    mtp, _, _ = _build_mini_qwen4_mtp(backend, draft_extend_hidden_only=False, seed=301)
    batch, _, expected = _build_prefill_extend_batch(
        pool, req_to_token, req_ids=[1, 2], prefix_lens=[0, 4], extend_lens=[5, 6]
    )
    # ForwardBatch.init_new stamps global_num_token_non_padded_cpu = num_tokens
    # on unpadded EXTEND batches; KV-only must remain enabled.
    batch.global_num_token_non_padded_cpu = 11
    with _patched_qsa_context(backend):
        actual = mtp._query_select_index(batch, 11)
    assert actual is not None
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_qsa_row_gather_helpers_match_index_select(device: str):
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(42)
    indices = torch.tensor([0, 7, 15, 23, 31, 63, 127], dtype=torch.int64, device=dev)

    x = torch.randn(128, 16, 128, generator=gen, dtype=torch.bfloat16).to(dev)
    y = torch.randn(128, 16, 128, generator=gen, dtype=torch.bfloat16).to(dev)
    torch.testing.assert_close(
        gather_qsa_rows(x, indices), x.index_select(0, indices), rtol=0, atol=0
    )
    ga, gb = gather_qsa_rows_pair(x, y, indices)
    torch.testing.assert_close(ga, x.index_select(0, indices), rtol=0, atol=0)
    torch.testing.assert_close(gb, y.index_select(0, indices), rtol=0, atol=0)

    # Test strided (sliced) 2D page_table + mixed int32/int64 1D metadata.
    full_pt = torch.randint(0, 1000, (128, 600), generator=gen, dtype=torch.int32).to(
        dev
    )
    page_table = full_pt[:, :333]
    comp_len = torch.randint(1, 333, (128,), generator=gen, dtype=torch.int32).to(dev)
    pos = torch.randint(0, 4096, (128,), generator=gen, dtype=torch.int64).to(dev)
    seq_lens = torch.randint(1, 4096, (128,), generator=gen, dtype=torch.int32).to(dev)
    pt_out, comp_out, pos_out, seq_out = gather_qsa_decode_select_metadata(
        page_table, comp_len, pos, seq_lens, indices
    )
    torch.testing.assert_close(
        pt_out, page_table.index_select(0, indices), rtol=0, atol=0
    )
    torch.testing.assert_close(
        comp_out, comp_len.index_select(0, indices), rtol=0, atol=0
    )
    torch.testing.assert_close(pos_out, pos.index_select(0, indices), rtol=0, atol=0)
    torch.testing.assert_close(
        seq_out, seq_lens.index_select(0, indices), rtol=0, atol=0
    )

    # Test 0-column page_table edge case.
    empty_pt = torch.empty((128, 0), dtype=torch.int32, device=dev)
    pt0, comp0, pos0, seq0 = gather_qsa_decode_select_metadata(
        empty_pt, comp_len, pos, seq_lens, indices
    )
    assert pt0.shape == (indices.numel(), 0)
    torch.testing.assert_close(comp0, comp_len.index_select(0, indices), rtol=0, atol=0)
    torch.testing.assert_close(pos0, pos.index_select(0, indices), rtol=0, atol=0)
    torch.testing.assert_close(seq0, seq_lens.index_select(0, indices), rtol=0, atol=0)

    # Test 1D metadata gather with 2 and 3 tensors.
    a2, b2, c2 = gather_qsa_1d_metadata(seq_lens, comp_len, indices)
    torch.testing.assert_close(a2, seq_lens.index_select(0, indices), rtol=0, atol=0)
    torch.testing.assert_close(b2, comp_len.index_select(0, indices), rtol=0, atol=0)
    assert c2 is None

    a3, b3, c3 = gather_qsa_1d_metadata(seq_lens, comp_len, indices, third=pos)
    torch.testing.assert_close(a3, seq_lens.index_select(0, indices), rtol=0, atol=0)
    torch.testing.assert_close(b3, comp_len.index_select(0, indices), rtol=0, atol=0)
    torch.testing.assert_close(c3, pos.index_select(0, indices), rtol=0, atol=0)


def test_contract_violations_raise_value_error():
    rotary = _make_rotary()
    indexer = _make_indexer(rotary, seed=4)
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)

    with pytest.raises(ValueError, match="prefill context parallelism"):
        indexer._forward_impl(
            torch.randn(4, HIDDEN_SIZE),
            torch.arange(4),
            batch,
            None,
            cp_global_rope_positions=torch.arange(4),
            query_select_index=torch.tensor([3]),
        )

    with pytest.raises(ValueError, match="must be 1D"):
        QSAIndexer._normalize_query_select_index(
            torch.zeros(1, 2, dtype=torch.long), 4, torch.device("cpu")
        )

    req_to_token = torch.zeros(4, 32, dtype=torch.int32)
    pool = _FakeQSAPool(num_kv_slots=128, num_reqs=3)
    backend = _make_backend(pool, req_to_token)
    ext_batch, ext_meta, last_idx = _build_prefill_extend_batch(
        pool, req_to_token, req_ids=[1, 2], prefix_lens=[0, 0], extend_lens=[4, 4]
    )
    backend.forward_metadata = ext_meta
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=NUM_Q_HEADS,
        head_dim=HEAD_DIM,
        scaling=HEAD_DIM**-0.5,
    )
    q = torch.randn(2, NUM_Q_HEADS * HEAD_DIM)
    k = torch.randn(8, NUM_KV_HEADS, HEAD_DIM)
    v = torch.randn(8, NUM_KV_HEADS, HEAD_DIM)
    topk = torch.zeros(2, 8, dtype=torch.int32)

    with pytest.raises(ValueError, match="save_kv_cache=True"):
        backend.forward_extend(
            q,
            k,
            v,
            layer,
            ext_batch,
            save_kv_cache=False,
            topk_indices=topk,
            selected_rows=last_idx,
        )

    backend._kv_shard_pool = object()
    with pytest.raises(ValueError, match="KV-sharded extend"):
        backend.forward_extend(
            q,
            k,
            v,
            layer,
            ext_batch,
            save_kv_cache=True,
            topk_indices=topk,
            selected_rows=last_idx,
        )

    lin_layer = object.__new__(Qwen4ExpLinearDecoderLayer)
    with pytest.raises(ValueError, match="linear attention"):
        lin_layer.forward(
            torch.randn(4, HIDDEN_SIZE), query_select_index=torch.tensor([3])
        )

    multi_model = object.__new__(Qwen4ExpModel)
    multi_model.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    multi_model._start_layer = 0
    multi_model._end_layer = 2
    with pytest.raises(ValueError, match="single-layer models"):
        multi_model.forward(
            torch.arange(4),
            torch.arange(4),
            ext_batch,
            query_select_index=torch.tensor([3]),
        )
