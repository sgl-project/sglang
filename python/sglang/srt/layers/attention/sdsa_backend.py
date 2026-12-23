# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""SDSA sparse attention for Nemotron Shortcut, on FlashInfer's SDSA kernels.

An indexer selects each query's Top-K keys (``index_topk``, by the plain dot
product of its one-head index query with the cached index keys), and an MQA
core attends to them:

1. ``flashinfer.sdsa.indexer_scores``: FP32 scores against ``[pages, 64, d]``
   index keys, BF16 or NVFP4, one query row per group.
2. ``flashinfer.top_k_page_table_transform``: top-k positions mapped through
   ``req_to_token`` to KV slots (-1 padded).
3. ``trtllm_batch_decode_with_kv_cache(sparse_top_k=...)``: token-sparse MQA,
   one query row per request over one-token KV pages, in BF16 or FP8. An NVFP4
   cache is first converted into FP8 one-token pages: per row at its top-k
   positions for decode and verify
   (``flashinfer.sdsa.token_sparse.gather_nvfp4_kv_cache_by_position``), and once
   per group of a request's extend rows for the union of their top-k positions
   (``flashinfer.sdsa.token_sparse.compact_nvfp4_kv_cache``).

With at most ``index_topk`` causal keys every key is kept, so this is exact for
short contexts too. Decode always takes the sparse path (one graph-safe
program); extend runs the dense TRT-LLM path unless some row sees more keys.

Large extends skip steps 1-2 for a fused selector that never writes a row's full
scores: with an NVFP4 KV cache when the extend's rows times their keys are
big enough to pay for its launches (``_use_sampled_select``), and with BF16 or
FP8 KV under a similar static rule (``_fused_select_pays``).
Rows sit in 128-row tiles of one
request. SAMPLES keys of every PAGES 64-key pages are scored, each at a random
offset drawn once per step; a row's RANK-th largest sampled score is its
threshold. One sweep (``flashinfer.sdsa.indexer_threshold_select``) keeps the
keys above it and up to top-k keys equal to it, and sweeps a row again inside
the same launch, at most at its top-k-th score, when that leaves it short of
top-k or over capacity; ``top_k_from_candidates`` then takes the exact top-k.
Smaller extends keep steps 1-2, which cost less there.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

import msgspec
import numpy as np
import torch

from sglang.srt.layers.attention.trtllm_mha_backend import (
    TRTLLMHAAttnBackend,
    _trtllm_native_nvfp4_kv_buffer,
)
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs
from sglang.srt.mem_cache.sdsa_kv_pool import SDSA_INDEX_PAGE, SdsaTokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_disagg, get_parallel
from sglang.srt.utils.device import async_h2d, async_h2d_tensor

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

# Bound on the FP32 score matrix of one sparse-prefill chunk; arbitrary.
_SCORE_CHUNK_BYTES = 1 << 30
# Query rows per attention launch over converted NVFP4 K/V, and the most rows of
# an extend group. Measured on GB300: 32 rows halved prefill throughput.
_NVFP4_ATTENTION_ROWS = 1024
# The FP8 workspace, in rows of top-k tokens;
# decode and verify convert this many rows per launch.
_NVFP4_CONVERTED_ROWS = 256
# The conversion's launch shape; not tuned for this model.
_NVFP4_GATHER_TOKENS_PER_PROGRAM = 16
_NVFP4_GATHER_WARPS = 4
# The gathered FP8 values are NVFP4 values over E2M1's max, 6 (see the gather).
_NVFP4_GATHER_DESCALE = 6.0
# The fused extend selector's tiles: FlashInfer's threshold select takes 128
# query rows of one request, and its scorer 8 rows per job (the MMA's N).
_SELECT_TILE = 128
_SELECT_GROUP = 8
# Threshold samples: SAMPLES keys at independent random offsets into each run of
# PAGES index pages (1.5 per page).
_SAMPLES, _SAMPLE_PAGES = 3, 2
# Per top-k: the threshold's rank among a row's samples, and the candidate slots
# after the top-k tie slots. Per row, a sweep comes up short of top-k about once
# in 10^9 rows and overflows far less often (Poisson / Chernoff bound); a row
# that misses is swept again in the same launch, so the result stays exact.
_RANK_AND_CAPACITY = {2048: (96, 9216), 512: (39, 4608)}
# Rows per slot lookup and attention launch after the fused selector.
_SLOT_CHUNK_ROWS = 8192
# With BF16/FP8 KV, the fused selector runs only when the
# extend's new rows times their context reach this (its launches cost about
# 0.5 ms; on B300 the dense scorer breaks even at about 2^25 and wins below) and
# 128-row tile padding is at most this factor in rows (measured up to 4x).
_SELECT_MIN_WORK = 1 << 26
_SELECT_MAX_PADDING = 4
# Bound on one select panel's per-row scratch; arbitrary, like _SCORE_CHUNK_BYTES.
_SELECT_PANEL_BYTES = 1 << 30
# The fused selector costs at least ~0.3 ms per layer, mostly its launches'
# host time; scoring every key costs ~0.15 ms plus ~0.01 ms per million
# (extend row, context key) pairs. Measured per layer on GB300 at the
# checkpoint's index top-k (166 batches of 1-64 requests, 2k-1M keys, 1-4096
# new rows each), they cross between 2e7 and 2.5e7 pairs; on either side of
# 2e7 the other selector is at most 0.1 ms faster.
_SAMPLED_SELECT_MIN_ROW_KEYS = 20_000_000


class SdsaRows(msgspec.Struct, frozen=True):
    """One query row per token: its request (row of the batch's page tables)
    and its number of causal keys."""

    requests: torch.Tensor  # int32 [rows]
    context_lens: torch.Tensor  # int32 [rows]


def create_sdsa_backend(runner: ModelRunner, full_attn_backend):
    """Full-attention backend for a Nemotron Shortcut hybrid: SDSA for the target
    model, the configured one for the dense MTP draft."""
    from sglang.srt.configs.nemotron_shortcut import sdsa_index_head_dim

    if sdsa_index_head_dim(runner.model_config.hf_config) is None:
        return full_attn_backend
    if not isinstance(full_attn_backend, TRTLLMHAAttnBackend):
        raise ValueError(
            "Nemotron Shortcut SDSA attention runs on FlashInfer's TRT-LLM kernels; "
            f"use --attention-backend trtllm_mha (got {type(full_attn_backend).__name__})."
        )
    # The index-key cache is not part of PD transfer. HiCache offload carries it
    # as the INDEXER sidecar (SdsaTokenToKVPool.get_device_pool_infos).
    if get_disagg().disaggregation_mode != "null":
        raise NotImplementedError("SDSA does not support PD disaggregation yet.")
    return SdsaAttnBackend(runner)


class SdsaAttnBackend(TRTLLMHAAttnBackend):
    """TRT-LLM MHA backend whose layers attend to their SDSA top-k keys."""

    def __init__(self, model_runner: ModelRunner):
        super().__init__(model_runner)
        model_config = model_runner.model_config
        self.kv_is_nvfp4 = self.is_nvfp4_kvcache and not self.is_xqa_impl
        if (
            self.data_type not in (model_config.dtype, torch.float8_e4m3fn)
            and not self.kv_is_nvfp4
        ):
            raise NotImplementedError(
                f"SDSA needs a {model_config.dtype}, fp8_e4m3 or (SM100) nvfp4 "
                f"KV cache, got {self.data_type}."
            )
        # Top-k slots index one-token pages of a single KV head.
        num_kv_heads = model_config.get_num_kv_heads(get_parallel().attn_tp_size)
        if num_kv_heads != 1:
            raise NotImplementedError(
                f"SDSA needs one KV head per rank, got {num_kv_heads}."
            )
        self.index_topk = model_config.hf_text_config.index_topk
        if self.index_topk % 4 != 0:
            raise ValueError(
                f"SDSA index_topk must be a multiple of 4, got {self.index_topk}"
            )
        # The NVFP4 gather converts whole programs of a power-of-two top-k.
        if self.kv_is_nvfp4 and self.index_topk not in (512, 2048):
            raise NotImplementedError(
                f"SDSA with an nvfp4 KV cache needs index_topk 512 or 2048, "
                f"got {self.index_topk}"
            )
        pool = model_runner.token_to_kv_pool
        if not isinstance(pool, SdsaTokenToKVPool):
            raise TypeError(
                f"SDSA needs an SdsaTokenToKVPool, got {type(pool).__name__}"
            )
        self.index_pool = pool
        self.index_is_nvfp4 = pool.sdsa_index_dtype == "nvfp4"
        self.nvfp4_workspace = (
            _Nvfp4Workspace.allocate(
                converted_rows=_NVFP4_CONVERTED_ROWS,
                attention_rows=_NVFP4_ATTENTION_ROWS,
                top_k=self.index_topk,
                head_dim=model_config.head_dim,
                device=model_runner.device,
            )
            if self.kv_is_nvfp4
            else None
        )
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        # Score columns covered by the 64-key page table of a req_to_token row.
        self.score_width = (
            -(-self.req_to_token.shape[1] // SDSA_INDEX_PAGE) * SDSA_INDEX_PAGE
        )
        self.extend_rows: Optional[SdsaRows] = None
        self.extend_is_sparse = False
        self.extend_score_width = self.score_width
        self.extend_union: Optional[_UnionPlan] = None
        # The fused extend selector serves NVFP4 or BF16 index keys with any KV cache.
        self.extend_select_enabled = self.index_topk in _RANK_AND_CAPACITY
        self.extend_select: Optional[_SelectPlan] = None
        if self.extend_select_enabled:
            from flashinfer.topk_varlen.kernels.gvr2_topk_host import workspace_bytes

            # The sample offsets come from an OS entropy seed, so no input can
            # anticipate them. The Top-RANK scratch is zeroed once; every call
            # leaves it zeroed.
            self.sample_generator = torch.Generator(model_runner.device).manual_seed(
                int.from_bytes(os.urandom(8), "little")
            )
            self.select_topk_workspace = torch.zeros(
                workspace_bytes() // 4, dtype=torch.int32, device=model_runner.device
            )
            self.index_head_dim = pool.sdsa_index_head_dim

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    def init_forward_metadata(self, forward_batch: ForwardBatch):
        super().init_forward_metadata(forward_batch)
        mode = forward_batch.forward_mode
        self.extend_rows = None
        self.extend_is_sparse = False
        self.extend_union = None
        self.extend_select = None
        self.extend_score_width = self.score_width
        if not mode.is_extend() or mode.is_target_verify():
            return
        seq_lens = forward_batch.seq_lens_cpu.tolist()
        max_seq_len = max(seq_lens, default=0)
        self.extend_is_sparse = max_seq_len > self.index_topk
        if not self.extend_is_sparse:
            return
        # Extend runs eagerly, so its scores only span the batch's longest
        # context: narrower rows let more of them share one scoring chunk and
        # keep the top-k launch sized to the real lengths.
        self.extend_score_width = min(
            self.score_width,
            -(-max_seq_len // SDSA_INDEX_PAGE) * SDSA_INDEX_PAGE,
        )
        self.extend_rows = self._extend_rows(forward_batch)
        # GPU-only batches carry no host lengths; they convert per row and
        # take the dense selector.
        extend_lens = forward_batch.extend_seq_lens_cpu
        if extend_lens is None:
            return
        # The dense scorer wins on small extends (static rules).
        if self.extend_select_enabled and (
            _use_sampled_select(seq_lens=seq_lens, extend_lens=extend_lens)
            if self.kv_is_nvfp4
            else _fused_select_pays(seq_lens=seq_lens, extend_lens=extend_lens)
        ):
            self.extend_select = _SelectPlan.build(
                seq_lens=seq_lens,
                extend_lens=extend_lens,
                top_k=self.index_topk,
                index_head_dim=self.index_head_dim,
                generator=self.sample_generator,
                device=forward_batch.seq_lens.device,
                nvfp4=self.index_is_nvfp4,
            )
        if self.kv_is_nvfp4:
            num_rows = sum(extend_lens)
            self.extend_union = self._union_plan(
                spans=_extend_spans(seq_lens=seq_lens, extend_lens=extend_lens),
                # The fused selector writes no scores, so all rows are one chunk.
                chunk_rows=(
                    num_rows
                    if self.extend_select is not None
                    else self._score_chunk_rows(num_rows, self.extend_score_width)
                ),
            )

    @staticmethod
    def _extend_rows(forward_batch: ForwardBatch) -> SdsaRows:
        batch = torch.arange(
            forward_batch.batch_size,
            dtype=torch.int32,
            device=forward_batch.seq_lens.device,
        )
        # With the host lengths known, output_size keeps repeat_interleave free of a
        # device sync (it would wait for all queued GPU work before every extend).
        lens_cpu = forward_batch.extend_seq_lens_cpu
        requests = torch.repeat_interleave(
            batch,
            forward_batch.extend_seq_lens,
            output_size=None if lens_cpu is None else sum(lens_cpu),
        )
        # Positions are token indices (NoPE), so position + 1 keys are causal.
        context_lens = (forward_batch.positions + 1).to(torch.int32)
        return SdsaRows(requests=requests, context_lens=context_lens)

    @staticmethod
    def _verify_rows(forward_batch: ForwardBatch, num_rows: int) -> SdsaRows:
        # Chain drafts: each request's draft_token_num rows are contiguous; the
        # integer division keeps this free of host syncs for CUDA graphs.
        draft_tokens = forward_batch.spec_info.draft_token_num
        rows = torch.arange(
            num_rows, dtype=torch.int32, device=forward_batch.positions.device
        )
        return SdsaRows(
            requests=rows // draft_tokens,
            context_lens=(forward_batch.positions[:num_rows] + 1).to(torch.int32),
        )

    @staticmethod
    def _decode_rows(forward_batch: ForwardBatch) -> SdsaRows:
        seq_lens = forward_batch.seq_lens
        return SdsaRows(
            requests=torch.arange(
                seq_lens.shape[0], dtype=torch.int32, device=seq_lens.device
            ),
            context_lens=seq_lens.to(torch.int32),
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        *,
        sdsa_index_q: torch.Tensor,
        sdsa_index_k: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if save_kv_cache:
            self._store(layer, forward_batch, k, v, sdsa_index_k)
        return self._sparse_attention(
            q, layer, forward_batch, sdsa_index_q, self._decode_rows(forward_batch)
        )

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        *,
        sdsa_index_q: torch.Tensor,
        sdsa_index_k: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_target_verify():
            # Always sparse: verify runs under a captured graph, and the sparse
            # path is exact for short contexts too.
            if save_kv_cache:
                self._store(layer, forward_batch, k, v, sdsa_index_k)
            return self._sparse_attention(
                q,
                layer,
                forward_batch,
                sdsa_index_q,
                self._verify_rows(forward_batch, q.shape[0]),
            )
        if not self.extend_is_sparse:
            # Every row sees at most index_topk keys: dense attention is exact.
            if save_kv_cache:
                self._store_index_keys(layer, forward_batch.out_cache_loc, sdsa_index_k)
            return super().forward_extend(
                q, k, v, layer, forward_batch, save_kv_cache, **kwargs
            )
        if save_kv_cache:
            self._store(layer, forward_batch, k, v, sdsa_index_k)
        return self._sparse_attention(
            q,
            layer,
            forward_batch,
            sdsa_index_q,
            self.extend_rows,
            union=self.extend_union,
        )

    def _store(self, layer, forward_batch, k, v, index_k) -> None:
        # The current tokens are causal keys of their own rows: write them first.
        self.kv_layers.layer(layer.layer_id).store(
            layer,
            KVWriteLoc.for_batch(
                forward_batch,
                window_locs=window_write_locs(
                    self.runner_ids, self.forward_metadata.swa_out_cache_loc
                ),
            ),
            k,
            v,
            *self._kv_write_scales(layer),
        )
        self._store_index_keys(layer, forward_batch.out_cache_loc, index_k)

    def _store_index_keys(self, layer, loc: torch.Tensor, index_k) -> None:
        if not self.index_is_nvfp4:
            self.index_pool.set_index_k_buffer(layer.layer_id, loc, index_k)
            return
        from flashinfer.sdsa import quantize_write_index_qk_nvfp4

        keys, scales = self._nvfp4_index_pages(layer)
        no_query = index_k[:0]
        quantize_write_index_qk_nvfp4(
            index_k.contiguous(),
            loc.long(),
            no_query,
            loc.new_empty(0, dtype=torch.int64),
            key_cache=keys,
            key_scales=scales,
            packed_query=keys.new_empty(0, keys.shape[-1]),
            query_scales=scales.new_empty(0, scales.shape[-1]),
        )

    def _nvfp4_index_pages(self, layer) -> tuple[torch.Tensor, torch.Tensor]:
        keys = self.index_pool.get_index_k_buffer(layer.layer_id)
        scales = self.index_pool.get_index_k_scale_buffer(layer.layer_id)
        return (
            keys.view(-1, SDSA_INDEX_PAGE, keys.shape[-1]),
            scales.view(-1, SDSA_INDEX_PAGE, scales.shape[-1]),
        )

    def _index_queries(
        self,
        layer,
        index_q: torch.Tensor,
        out: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """The indexer's query rows in the keys' format, and their NVFP4 scales.
        ``out`` = (rows, packed, scales) writes query i to row rows[i] of them."""
        if not self.index_is_nvfp4:
            return index_q, None
        from flashinfer.sdsa import quantize_write_index_qk_nvfp4

        # The kernel takes the key pages for their shapes; no key is written.
        keys, scales = self._nvfp4_index_pages(layer)
        rows, device = index_q.shape[0], index_q.device
        if out is None:
            query_rows = torch.arange(rows, dtype=torch.int64, device=device)
            packed = torch.empty(rows, keys.shape[-1], dtype=torch.uint8, device=device)
            query_scales = torch.empty(
                rows, scales.shape[-1], dtype=torch.float8_e4m3fn, device=device
            )
        else:
            query_rows, packed, query_scales = out
        quantize_write_index_qk_nvfp4(
            index_q[:0],
            torch.empty(0, dtype=torch.int64, device=device),
            index_q.contiguous(),
            query_rows,
            key_cache=keys,
            key_scales=scales,
            packed_query=packed,
            query_scales=query_scales,
        )
        return packed, query_scales

    def _sparse_attention(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        index_q: torch.Tensor,
        rows: SdsaRows,
        union: Optional[_UnionPlan] = None,
    ) -> torch.Tensor:
        from flashinfer import top_k_page_table_transform
        from flashinfer.sdsa import indexer_scores

        num_rows = q.shape[0]
        num_heads, head_dim = layer.tp_q_head_num, layer.head_dim
        out_dtype = q.dtype
        q = q.reshape(num_rows, num_heads, head_dim)
        if self.data_type == torch.float8_e4m3fn or self.kv_is_nvfp4:
            # trtllm-gen takes an FP8 query for FP8 or NVFP4 KV.
            q = q.to(torch.float8_e4m3fn)
        # Only the page column is gathered per layer; top-k maps positions through
        # the pool's req_to_token rows in place.
        page_table = (
            self.req_to_token[:, ::SDSA_INDEX_PAGE][forward_batch.req_pool_indices]
            // SDSA_INDEX_PAGE
        )
        selected = None
        if rows is self.extend_rows and self.extend_select is not None:
            selected = self._select_extend(layer, index_q, page_table)
        if selected is not None and self.kv_is_nvfp4:
            out = self._nvfp4_attention(
                q,
                layer,
                launches=union.chunks[0],
                positions=selected,
                rows=rows,
                page_table=page_table,
                out_dtype=out_dtype,
            )
            return out.reshape(num_rows, -1)
        index_q, index_q_scales = self._index_queries(layer, index_q)
        if self.index_is_nvfp4:
            index_keys, index_key_scales = self._nvfp4_index_pages(layer)
        else:
            index_keys = self.index_pool.get_index_k_buffer(layer.layer_id).view(
                -1, SDSA_INDEX_PAGE, index_q.shape[-1]
            )
            index_key_scales = None
        out = torch.empty(
            num_rows, num_heads * head_dim, dtype=out_dtype, device=q.device
        )
        score_width = (
            self.extend_score_width
            if rows is self.extend_rows and not torch.cuda.is_current_stream_capturing()
            else self.score_width
        )
        chunk = self._score_chunk_rows(num_rows, score_width)
        if selected is not None:
            # No scores to bound; the slot lookup holds int64 indices per row.
            chunk = min(chunk, _SLOT_CHUNK_ROWS)
        for start in range(0, num_rows, chunk):
            end = min(num_rows, start + chunk)
            chunk_rows = SdsaRows(
                requests=rows.requests[start:end],
                context_lens=rows.context_lens[start:end],
            )
            batch_rows = forward_batch.req_pool_indices[chunk_rows.requests].to(
                torch.int32
            )
            if selected is not None:
                scores = None
                slots = self._positions_to_slots(selected[start:end], batch_rows)
            else:
                slots = None
                scores = torch.empty(
                    (end - start, score_width), dtype=torch.float32, device=q.device
                )
                indexer_scores(
                    index_q[start:end].contiguous(),
                    index_keys,
                    page_table,
                    chunk_rows.context_lens,
                    requests=chunk_rows.requests,
                    scores=scores,
                    query_scales=(
                        None if index_q_scales is None else index_q_scales[start:end]
                    ),
                    key_scales=index_key_scales,
                )
            if self.kv_is_nvfp4:
                positions = torch.empty(
                    end - start, self.index_topk, dtype=torch.int32, device=q.device
                )
                top_k_page_table_transform(
                    scores,
                    self.req_to_token,
                    chunk_rows.context_lens,
                    self.index_topk,
                    row_to_batch=batch_rows,
                    dsa_graph_safe=True,
                    out_raw_indices=positions,
                )
                o = self._nvfp4_attention(
                    q[start:end],
                    layer,
                    launches=None if union is None else union.chunks[start // chunk],
                    positions=positions,
                    rows=chunk_rows,
                    page_table=page_table,
                    out_dtype=out_dtype,
                )
            else:
                o = self._attention(
                    q[start:end],
                    layer,
                    scores=scores,
                    slots=slots,
                    rows=chunk_rows,
                    batch_rows=batch_rows,
                    out_dtype=out_dtype,
                )
            out[start:end] = o.reshape(end - start, -1)
        return out

    def _select_extend(self, layer, index_q, page_table) -> torch.Tensor:
        """Each extend row's top-k key positions (-1 padded), in token order, by
        the fused selector (module docstring)."""
        plan = self.extend_select
        if self.index_is_nvfp4:
            key_cache, key_scales = self._nvfp4_index_pages(layer)
            self._index_queries(
                layer, index_q, out=(plan.token_rows, plan.query, plan.query_scales)
            )
        else:
            key_scales = None
            key_cache = self.index_pool.get_index_k_buffer(layer.layer_id).view(
                -1, SDSA_INDEX_PAGE, index_q.shape[-1]
            )
            plan.query.index_copy_(0, plan.token_rows, index_q)
        return plan.select(
            key_cache=key_cache,
            key_scales=key_scales,
            page_table=page_table,
            topk_workspace=self.select_topk_workspace,
        )

    def _positions_to_slots(self, positions, batch_rows) -> torch.Tensor:
        """KV slots of the selected key positions (-1 stays -1)."""
        rows = self.req_to_token[
            batch_rows.long()[:, None], positions.clamp(min=0).long()
        ]
        return rows.masked_fill_(positions < 0, -1)

    def _score_chunk_rows(self, num_rows: int, score_width: int) -> int:
        return max(1, min(num_rows, _SCORE_CHUNK_BYTES // (4 * score_width)))

    def _union_plan(
        self, *, spans: list[tuple[int, int, int]], chunk_rows: int
    ) -> _UnionPlan:
        """Groups of extend rows whose top-k unions are converted once, packed
        into launches that fit the attention rows and the FP8 workspace; per
        chunk of ``chunk_rows`` rows."""
        workspace = self.nvfp4_workspace
        return _UnionPlan.build(
            spans=spans,
            chunk_rows=chunk_rows,
            max_rows=workspace.attention_rows,
            top_k=self.index_topk,
            capacity=workspace.capacity,
            device=workspace.kv.device,
        )

    def _attention(
        self, q, layer, *, scores, slots, rows, batch_rows, out_dtype
    ) -> torch.Tensor:
        """Token-sparse attention over the BF16 or FP8 cache's top-k slots: given,
        or taken from ``scores``."""
        from flashinfer import top_k_page_table_transform
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache

        head_dim, topk = layer.head_dim, self.index_topk
        k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()
        # One-token HND pages of the single KV head.
        kv_cache = (
            k_cache.view(-1, 1, 1, head_dim),
            v_cache.view(-1, 1, 1, head_dim),
        )
        if slots is None:
            slots = top_k_page_table_transform(
                scores,
                self.req_to_token,
                rows.context_lens,
                topk,
                row_to_batch=batch_rows,
                dsa_graph_safe=True,
            )
        bmm1_scale, bmm2_scale = self._get_bmm_scales(layer, 1.0)
        return trtllm_batch_decode_with_kv_cache(
            query=q,
            kv_cache=kv_cache,
            workspace_buffer=self.workspace_buffer,
            block_tables=torch.stack([slots, slots], dim=1),
            seq_lens=rows.context_lens.clamp(max=topk),
            max_seq_len=topk,
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
            out_dtype=out_dtype,
            kv_layout="HND",
            backend="trtllm-gen",
            uses_shared_paged_kv_idx=False,
            sparse_top_k=topk,
        )

    def _nvfp4_attention(
        self,
        q,
        layer,
        *,
        launches: Optional[tuple[_UnionLaunch, ...]],
        positions,
        rows,
        page_table,
        out_dtype,
    ) -> torch.Tensor:
        """Token-sparse attention over the NVFP4 cache to each row's top-k key
        ``positions`` (-1 padded): each launch of rows has its top-k K/V
        converted into FP8 one-token pages, then attends to them. ``launches``
        groups extend rows by request to convert each key once; None converts
        every row's top-k."""
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache

        num_rows, topk = q.shape[0], self.index_topk
        k_fp4, v_fp4, k_sf, v_sf = _trtllm_native_nvfp4_kv_buffer(
            self.token_to_kv_pool, layer.layer_id
        )
        # One KV head: the pool's pages read as 64-token HND pages, like page_table.
        k_fp4, v_fp4, k_sf, v_sf = (
            t.view(-1, 1, SDSA_INDEX_PAGE, t.shape[-1])
            for t in (k_fp4, v_fp4, k_sf, v_sf)
        )
        cache = dict(
            paged_kv_cache=(k_fp4.view(torch.uint8), v_fp4.view(torch.uint8)),
            kv_cache_sf=(k_sf, v_sf),
            positions=positions,
            block_table=page_table,
        )
        k_scale, v_scale = self._get_nvfp4_bmm_scales(layer)
        bmm1_scale = layer.scaling * k_scale * _NVFP4_GATHER_DESCALE
        bmm2_scale = v_scale * _NVFP4_GATHER_DESCALE

        workspace = self.nvfp4_workspace
        out = torch.empty(q.shape, dtype=out_dtype, device=q.device)
        if launches is None:
            step = workspace.converted_rows
            spans = [(s, min(num_rows, s + step)) for s in range(0, num_rows, step)]
        else:
            spans = [(launch.start, launch.end) for launch in launches]
        for i, (start, end) in enumerate(spans):
            if launches is None:
                workspace.gather(requests=rows.requests, start=start, end=end, **cache)
            else:
                workspace.compact(launch=launches[i], **cache)
            out[start:end] = trtllm_batch_decode_with_kv_cache(
                query=q[start:end],
                kv_cache=workspace.kv.chunk(2, dim=-1),
                workspace_buffer=self.workspace_buffer,
                block_tables=workspace.block_tables[: end - start],
                seq_lens=workspace.seq_lens[: end - start],
                max_seq_len=topk,
                bmm1_scale=bmm1_scale,
                bmm2_scale=bmm2_scale,
                out_dtype=out_dtype,
                kv_layout="HND",
                backend="trtllm-gen",
                uses_shared_paged_kv_idx=False,
                sparse_top_k=topk,
            )
        return out


class _SelectLayout(msgspec.Struct, frozen=True):
    """The fused selector's host plan: extend rows in 128-row tiles of one
    request, each tile's rows in token order, padding rows last."""

    tile_requests: np.ndarray  # [tiles], rows of the batch
    row_ends: np.ndarray  # [tiles * 128]: causal keys of each row, 0 if padding
    token_rows: np.ndarray  # [rows]: tiled row of each extend row
    sample_ends: np.ndarray  # [requests]: samples gathered per request
    sample_row_ends: np.ndarray  # [tiles * 128]: samples wholly before each row's end
    group_sample_ends: np.ndarray  # [tiles * 16]: an 8-row group's largest
    group_requests: np.ndarray  # [tiles * 16]
    sample_capacity: int  # sample slots per request, whole 128-key tiles
    max_context: int
    panels: tuple[tuple[int, int], ...]  # tile ranges run in one scratch


def _select_layout(
    *, seq_lens: list[int], extend_lens: list[int], top_k: int
) -> _SelectLayout:
    tile_rows, run = _SELECT_TILE, SDSA_INDEX_PAGE * _SAMPLE_PAGES
    seq = np.asarray(seq_lens, dtype=np.int64)
    ext = np.asarray(extend_lens, dtype=np.int64)
    tiles = -(-ext // tile_rows)
    tile_requests = np.repeat(np.arange(len(ext)), tiles)
    first_row = tile_rows * (
        np.arange(len(tile_requests)) - np.repeat(np.cumsum(tiles) - tiles, tiles)
    )
    row = np.arange(tile_rows)
    is_row = row < (ext[tile_requests] - first_row)[:, None]
    first_end = (seq - ext)[tile_requests] + first_row + 1
    row_ends = np.where(is_row, first_end[:, None] + row, 0).ravel()
    max_context = int(seq.max())
    # A sample slot per SAMPLES of every run of PAGES pages, in whole tiles.
    sample_capacity = tile_rows * -(-max_context * _SAMPLES // (tile_rows * run))
    sample_row_ends = row_ends // run * _SAMPLES
    rank, capacity = _RANK_AND_CAPACITY[top_k]
    # Sample scores and Top-RANK, threshold, counters, ranges, candidates.
    row_bytes = 4 * (sample_capacity + rank + 1 + 2 + 2 + 2 * (top_k + capacity))
    panel_tiles = max(1, _SELECT_PANEL_BYTES // (tile_rows * row_bytes))
    return _SelectLayout(
        tile_requests=tile_requests,
        row_ends=row_ends,
        # Tiles run in request order, so real rows are in token order.
        token_rows=np.flatnonzero(is_row),
        sample_ends=seq // run * _SAMPLES,
        sample_row_ends=sample_row_ends,
        group_sample_ends=sample_row_ends.reshape(-1, _SELECT_GROUP).max(1),
        group_requests=np.repeat(tile_requests, tile_rows // _SELECT_GROUP),
        sample_capacity=sample_capacity,
        max_context=max_context,
        panels=tuple(
            (b, min(b + panel_tiles, len(tile_requests)))
            for b in range(0, len(tile_requests), panel_tiles)
        ),
    )


class _SelectPlan(msgspec.Struct, frozen=True):
    """A step's _SelectLayout on the device, its sample offsets, and the buffers
    every layer of the step rewrites."""

    tile_requests: torch.Tensor  # int32
    row_ends: torch.Tensor  # int32
    token_rows: torch.Tensor  # int64
    sample_ends: torch.Tensor  # int32
    sample_row_ends: torch.Tensor  # int32
    group_sample_ends: torch.Tensor  # int32
    group_requests: torch.Tensor  # int32
    sample_table: torch.Tensor  # int32 [requests, sample pages]
    sample_offsets: torch.Tensor  # uint8 [sample_capacity]
    arrivals: torch.Tensor  # int32, zeroed; every select leaves it zeroed
    # Query rows in the keys' format; padding rows stay zero, so they score 0.
    # NVFP4: uint8 [tiled rows, index_head_dim / 2] with E4M3 scales
    # [tiled rows, index_head_dim / 16]. BF16: [tiled rows, index_head_dim], no scales.
    query: torch.Tensor
    query_scales: Optional[torch.Tensor]
    sample_keys: torch.Tensor  # [requests, sample_capacity, query.shape[1]]
    sample_scales: Optional[torch.Tensor]  # E4M3 [requests, sample_capacity, / 16]
    top_k: int
    sample_capacity: int
    max_context: int
    panels: tuple[tuple[int, int], ...]

    @property
    def num_tiled_rows(self) -> int:
        return self.row_ends.shape[0]

    @classmethod
    def build(
        cls,
        *,
        seq_lens: list[int],
        extend_lens: list[int],
        top_k: int,
        index_head_dim: int,
        generator: torch.Generator,
        device,
        nvfp4: bool = True,
    ) -> _SelectPlan:
        layout = _select_layout(seq_lens=seq_lens, extend_lens=extend_lens, top_k=top_k)
        # One host-to-device copy for the int32 fields.
        fields = (
            layout.tile_requests,
            layout.row_ends,
            layout.sample_ends,
            layout.sample_row_ends,
            layout.group_sample_ends,
            layout.group_requests,
        )
        packed = async_h2d_tensor(
            torch.from_numpy(np.concatenate(fields).astype(np.int32)), device
        )
        (
            tile_requests,
            row_ends,
            sample_ends,
            sample_row_ends,
            group_sample_ends,
            group_requests,
        ) = torch.split(packed, [len(f) for f in fields])
        capacity, requests = layout.sample_capacity, len(seq_lens)
        tiled_rows = len(layout.row_ends)
        key_dim = index_head_dim // 2 if nvfp4 else index_head_dim
        key_dtype = torch.uint8 if nvfp4 else torch.bfloat16
        scales = index_head_dim // 16
        return cls(
            tile_requests=tile_requests,
            row_ends=row_ends,
            token_rows=async_h2d_tensor(torch.from_numpy(layout.token_rows), device),
            sample_ends=sample_ends,
            sample_row_ends=sample_row_ends,
            group_sample_ends=group_sample_ends,
            group_requests=group_requests,
            sample_table=torch.arange(
                requests * capacity // SDSA_INDEX_PAGE, dtype=torch.int32, device=device
            ).view(requests, -1),
            sample_offsets=torch.randint(
                SDSA_INDEX_PAGE * _SAMPLE_PAGES,
                (capacity,),
                generator=generator,
                dtype=torch.uint8,
                device=device,
            ),
            arrivals=torch.zeros(
                max(end - begin for begin, end in layout.panels),
                dtype=torch.int32,
                device=device,
            ),
            query=torch.zeros(tiled_rows, key_dim, dtype=key_dtype, device=device),
            query_scales=(
                torch.zeros(
                    tiled_rows, scales, dtype=torch.float8_e4m3fn, device=device
                )
                if nvfp4
                else None
            ),
            sample_keys=torch.empty(
                requests, capacity, key_dim, dtype=key_dtype, device=device
            ),
            sample_scales=(
                torch.empty(
                    requests, capacity, scales, dtype=torch.float8_e4m3fn, device=device
                )
                if nvfp4
                else None
            ),
            top_k=top_k,
            sample_capacity=capacity,
            max_context=layout.max_context,
            panels=layout.panels,
        )

    def select(
        self, *, key_cache, key_scales, page_table, topk_workspace
    ) -> torch.Tensor:
        """Each row's top-k key positions (-1 padded), in token order, for the
        NVFP4 query rows written to ``query`` and ``query_scales``.
        ``page_table`` holds the requests' index pages, and ``topk_workspace``
        is gvr_2's Top-K scratch: zeroed once, left zeroed by every call."""
        from flashinfer.sdsa import (
            indexer_scores,
            indexer_threshold_select,
            thresholds_from_sample,
            top_k_from_candidates,
        )
        from flashinfer.topk_varlen.kernels.gvr2_topk_host import run_varlen

        top_k = self.top_k
        rank, capacity = _RANK_AND_CAPACITY[top_k]
        query, query_scales = self.query, self.query_scales
        sample_keys, sample_scales = self._gather_sample(
            key_cache=key_cache, key_scales=key_scales, page_table=page_table
        )
        device = query.device
        positions = torch.empty(
            self.num_tiled_rows, top_k, dtype=torch.int32, device=device
        )
        for begin, end in self.panels:
            rows = slice(_SELECT_TILE * begin, _SELECT_TILE * end)
            groups = slice(rows.start // _SELECT_GROUP, rows.stop // _SELECT_GROUP)
            n = rows.stop - rows.start
            # The threshold: the least of each row's Top-RANK sampled scores.
            sample_scores = torch.empty(
                n, self.sample_capacity, dtype=torch.float32, device=device
            )
            indexer_scores(
                query[rows],
                sample_keys,
                self.sample_table,
                self.group_sample_ends[groups],
                requests=self.group_requests[groups],
                scores=sample_scores,
                query_scales=None if query_scales is None else query_scales[rows],
                key_scales=sample_scales,
            )
            sample_top = torch.empty(n, rank, dtype=torch.int32, device=device)
            run_varlen(
                sample_scores,
                None,
                self.sample_row_ends[rows],
                sample_top,
                max_seq_len=self.sample_capacity,
                workspace=topk_workspace,
                top_k=rank,
            )
            thresholds = torch.empty(n, dtype=torch.float32, device=device)
            counters = torch.empty(n, 2, dtype=torch.int32, device=device)
            thresholds_from_sample(
                sample_scores, sample_top, thresholds=thresholds, counters=counters
            )
            candidates = torch.empty(
                n, top_k + capacity, 2, dtype=torch.int32, device=device
            )
            ranges = torch.empty(2, n, dtype=torch.int32, device=device)
            indexer_threshold_select(
                query[rows],
                key_cache,
                self.row_ends[rows],
                self.tile_requests[begin:end],
                page_table,
                thresholds=thresholds,
                counters=counters,
                candidates=candidates,
                max_context=self.max_context,
                top_k=top_k,
                query_scales=None if query_scales is None else query_scales[rows],
                key_scales=key_scales,
                arrivals=self.arrivals[: end - begin],
                ranges=ranges,
            )
            top_k_from_candidates(candidates, ranges, top_keys=positions[rows])
        return positions[self.token_rows]

    def _gather_sample(
        self, *, key_cache, key_scales, page_table
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Every request's sampled index keys and their scales, as 64-key pages
        of ``sample_table``; ``page_table`` holds the requests' index pages."""
        from flashinfer.sdsa import gather_key_sample

        sample_keys, sample_scales = self.sample_keys, self.sample_scales
        gather_key_sample(
            key_cache,
            page_table,
            self.sample_offsets,
            self.sample_ends,
            sample_keys=sample_keys,
            samples_per_run=_SAMPLES,
            pages_per_run=_SAMPLE_PAGES,
            key_scales=key_scales,
            sample_scales=sample_scales,
        )
        return (
            sample_keys.view(-1, SDSA_INDEX_PAGE, key_cache.shape[-1]),
            None
            if sample_scales is None
            else sample_scales.view(-1, SDSA_INDEX_PAGE, key_scales.shape[-1]),
        )


def _use_sampled_select(*, seq_lens: list[int], extend_lens: list[int]) -> bool:
    """Whether the batch's extend rows see enough keys in all to repay the
    fused selector's fixed cost (_SAMPLED_SELECT_MIN_ROW_KEYS)."""
    row_keys = sum(rows * keys for rows, keys in zip(extend_lens, seq_lens))
    return row_keys >= _SAMPLED_SELECT_MIN_ROW_KEYS


def _fused_select_pays(*, seq_lens: list[int], extend_lens: list[int]) -> bool:
    """Whether the fused selector beats the dense scorer for this extend: the
    new rows times their context must cover its fixed launches, and few rows may
    be 128-row tile padding."""
    work = sum(n * k for n, k in zip(extend_lens, seq_lens))
    padded = sum(
        -(-n // _SELECT_TILE) * _SELECT_TILE * k for n, k in zip(extend_lens, seq_lens)
    )
    return work >= _SELECT_MIN_WORK and padded <= _SELECT_MAX_PADDING * work


def _extend_spans(
    *, seq_lens: list[int], extend_lens: list[int]
) -> list[tuple[int, int, int]]:
    """Each request's extend rows: (first row, rows, first row's causal keys)."""
    spans, row = [], 0
    for seq_len, extend_len in zip(seq_lens, extend_lens):
        spans.append((row, extend_len, seq_len - extend_len + 1))
        row += extend_len
    return spans


# Triton compiles a variant of the compaction kernels per argument pattern
# (16-byte pointer alignment, integers divisible by 16, constexprs). Launches
# keep one pattern: tensors start at multiples of 4 elements, group counts are
# multiples of 4 (padded with empty groups), and max_keys and max_capacity are
# powers of two of at least 512 (max_keys then fills whole 16-word bitmap rows).
_UNION_ALIGN = 4
_UNION_MIN_BUCKET = 512


class _UnionLaunch(msgspec.Struct, frozen=True):
    """One conversion + attention launch over whole groups of a score chunk's
    rows; a group is consecutive rows of one request."""

    start: int  # rows [start, end) of the chunk
    end: int
    row_groups: torch.Tensor  # int32 [end - start]
    group_requests: torch.Tensor  # int32 [groups], rows of the batch
    group_offsets: torch.Tensor  # int64 [groups], first row of the FP8 workspace
    group_dense: torch.Tensor  # int32 [groups]
    max_keys: int
    max_capacity: int
    bitmap: torch.Tensor  # int32, all zero between launches; shared by all
    scratch: torch.Tensor  # int32; shared by all


class _UnionPlan(msgspec.Struct, frozen=True):
    chunks: tuple[tuple[_UnionLaunch, ...], ...]  # per score chunk

    @classmethod
    def build(
        cls,
        *,
        spans: list[tuple[int, int, int]],
        chunk_rows: int,
        max_rows: int,
        top_k: int,
        capacity: int,
        device,
    ) -> _UnionPlan:
        from flashinfer.sdsa.token_sparse import (
            compact_nvfp4_bitmap_numel,
            compact_nvfp4_scratch_numel,
        )

        host = _plan_union_groups(
            spans=spans,
            chunk_rows=chunk_rows,
            max_rows=max_rows,
            top_k=top_k,
            capacity=capacity,
        )
        # One host-to-device copy per field for the whole plan.
        row_groups, requests, offsets, dense = [], [], [], []
        # Per launch: rows, row and group offsets, max_keys, max_capacity, groups.
        layouts = []
        for chunk in host:
            for groups in chunk:
                row, group, offset = len(row_groups), len(requests), 0
                for g, (_, rows, request, keys) in enumerate(groups):
                    row_groups += [g] * rows
                    requests.append(request)
                    offsets.append(offset)
                    dense.append(int(rows * top_k > keys))
                    offset += min(rows * top_k, keys)
                # Empty padding groups: no rows select them, so they convert nothing.
                num_groups = _round_up(len(groups), _UNION_ALIGN)
                pad = num_groups - len(groups)
                requests += [0] * pad
                offsets += [offset] * pad
                dense += [0] * pad
                row_groups += [0] * (
                    _round_up(len(row_groups), _UNION_ALIGN) - len(row_groups)
                )
                layouts.append(
                    (
                        groups[0][0],
                        groups[-1][0] + groups[-1][1],
                        row,
                        group,
                        _bucket(max(g[3] for g in groups)),
                        min(
                            capacity,
                            _bucket(max(min(g[1] * top_k, g[3]) for g in groups)),
                        ),
                        num_groups,
                    )
                )

        row_groups = async_h2d(row_groups, dtype=torch.int32, device=device)
        requests = async_h2d(requests, dtype=torch.int32, device=device)
        offsets = async_h2d(offsets, dtype=torch.int64, device=device)
        dense = async_h2d(dense, dtype=torch.int32, device=device)
        bitmap = torch.zeros(
            max(
                (compact_nvfp4_bitmap_numel(n, keys) for *_, keys, _, n in layouts),
                default=1,
            ),
            dtype=torch.int32,
            device=device,
        )
        scratch = torch.empty(
            max(
                (
                    compact_nvfp4_scratch_numel(n, keys, capacity + 1)
                    for *_, keys, _, n in layouts
                ),
                default=1,
            ),
            dtype=torch.int32,
            device=device,
        )

        launches = iter(layouts)
        chunks = []
        for chunk in host:
            built = []
            for _ in chunk:
                start, end, row, group, max_keys, max_capacity, n = next(launches)
                built.append(
                    _UnionLaunch(
                        start=start,
                        end=end,
                        row_groups=row_groups[row : row + end - start],
                        group_requests=requests[group : group + n],
                        group_offsets=offsets[group : group + n],
                        group_dense=dense[group : group + n],
                        max_keys=max_keys,
                        max_capacity=max_capacity,
                        bitmap=bitmap,
                        scratch=scratch,
                    )
                )
            chunks.append(tuple(built))
        return cls(chunks=tuple(chunks))


def _round_up(n: int, multiple: int) -> int:
    return -(-n // multiple) * multiple


def _bucket(n: int) -> int:
    return max(_UNION_MIN_BUCKET, 1 << (n - 1).bit_length())


def _plan_union_groups(
    *,
    spans: list[tuple[int, int, int]],
    chunk_rows: int,
    max_rows: int,
    top_k: int,
    capacity: int,
) -> list[list[list[tuple[int, int, int, int]]]]:
    """Per score chunk, launches of groups (first row in the chunk, rows,
    request, last row's causal keys). A group holds at most ``max_rows`` rows,
    and few enough that ``min(rows * top_k, keys)`` converted tokens fit
    ``capacity``; a launch packs whole groups up to ``max_rows`` rows and
    ``capacity`` tokens."""
    num_rows = sum(rows for _, rows, _ in spans)
    chunks = []
    for chunk_start in range(0, num_rows, chunk_rows):
        chunk_end = min(num_rows, chunk_start + chunk_rows)
        launches, groups, rows_used, tokens_used = [], [], 0, 0
        for request, (first, rows, first_keys) in enumerate(spans):
            row, end = max(first, chunk_start), min(first + rows, chunk_end)
            # Too many keys for a full group to fit: cap its rows instead.
            last_keys = first_keys + (end - 1 - first)
            group_rows = (
                max_rows if last_keys <= capacity else min(max_rows, capacity // top_k)
            )
            while row < end:
                n = min(group_rows, end - row)
                keys = first_keys + (row + n - 1 - first)
                tokens = min(n * top_k, keys)
                if groups and (
                    rows_used + n > max_rows or tokens_used + tokens > capacity
                ):
                    launches.append(groups)
                    groups, rows_used, tokens_used = [], 0, 0
                groups.append((row - chunk_start, n, request, keys))
                rows_used += n
                tokens_used += tokens
                row += n
        if groups:
            launches.append(groups)
        chunks.append(launches)
    return chunks


class _Nvfp4Workspace(msgspec.Struct, frozen=True):
    """FP8 K/V converted from the NVFP4 cache and their attention index lists,
    for one attention launch; reused by every layer."""

    converted_rows: int  # decode / verify rows converted per launch
    attention_rows: int
    kv: torch.Tensor  # E4M3 [capacity + 1, 1, 1, 2 * head_dim], K then V
    block_tables: torch.Tensor  # int32 [attention_rows, 2, top_k]
    seq_lens: torch.Tensor  # int32 [attention_rows]

    @property
    def capacity(self) -> int:
        """Converted tokens per launch; the row after them is the zero row."""
        return self.kv.shape[0] - 1

    @classmethod
    def allocate(
        cls,
        *,
        converted_rows: int,
        attention_rows: int,
        top_k: int,
        head_dim: int,
        device,
    ):
        return cls(
            converted_rows=min(converted_rows, attention_rows),
            attention_rows=attention_rows,
            kv=torch.empty(
                converted_rows * top_k + 1,
                1,
                1,
                2 * head_dim,
                dtype=torch.float8_e4m3fn,
                device=device,
            ),
            block_tables=torch.empty(
                attention_rows, 2, top_k, dtype=torch.int32, device=device
            ),
            seq_lens=torch.empty(attention_rows, dtype=torch.int32, device=device),
        )

    def gather(
        self,
        *,
        paged_kv_cache,
        kv_cache_sf,
        positions,
        requests,
        block_table,
        start,
        end,
    ) -> None:
        """Convert rows [start, end)'s top-k, each into its own region."""
        from flashinfer.sdsa.token_sparse import gather_nvfp4_kv_cache_by_position

        gather_nvfp4_kv_cache_by_position(
            paged_kv_cache,
            kv_cache_sf,
            positions[start:end],
            requests[start:end],
            block_table,
            out=self.kv,
            block_tables=self.block_tables[: end - start],
            seq_lens=self.seq_lens[: end - start],
            tokens_per_program=_NVFP4_GATHER_TOKENS_PER_PROGRAM,
            num_warps=_NVFP4_GATHER_WARPS,
        )

    def compact(
        self, *, paged_kv_cache, kv_cache_sf, positions, block_table, launch
    ) -> None:
        """Convert each of the launch's groups' union of top-k keys once."""
        from flashinfer.sdsa.token_sparse import compact_nvfp4_kv_cache

        rows = launch.end - launch.start
        compact_nvfp4_kv_cache(
            paged_kv_cache,
            kv_cache_sf,
            positions[launch.start : launch.end],
            launch.row_groups,
            launch.group_requests,
            block_table,
            launch.group_offsets,
            out=self.kv,
            block_tables=self.block_tables[:rows],
            seq_lens=self.seq_lens[:rows],
            scratch=launch.scratch,
            bitmap=launch.bitmap,
            max_keys=launch.max_keys,
            max_capacity=launch.max_capacity,
            zero_row=self.capacity,
            group_dense=launch.group_dense,
            tokens_per_program=_NVFP4_GATHER_TOKENS_PER_PROGRAM,
            num_warps=_NVFP4_GATHER_WARPS,
        )
