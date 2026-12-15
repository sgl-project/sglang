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
   cache is first gathered into FP8 one-token pages at the top-k positions
   (``flashinfer.sdsa.token_sparse.gather_nvfp4_kv_cache_by_position``).

With at most ``index_topk`` causal keys every key is kept, so this is exact for
short contexts too. Decode always takes the sparse path (one graph-safe
program); extend runs the dense TRT-LLM path unless some row sees more keys.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.srt.layers.attention.trtllm_mha_backend import (
    TRTLLMHAAttnBackend,
    _trtllm_native_nvfp4_kv_buffer,
)
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs
from sglang.srt.mem_cache.sdsa_kv_pool import SDSA_INDEX_PAGE, SdsaTokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_disagg, get_memory, get_parallel

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

# Bound on the FP32 score matrix of one sparse-prefill chunk; arbitrary.
_SCORE_CHUNK_BYTES = 1 << 30
# Rows per NVFP4 gather + attention launch pair. Measured on GB300 (top-2048):
# 32 rows halved prefill throughput, 1024 is within 5% of a BF16 KV cache.
# The FP8 workspace is 1 MiB per row at top-2048.
_NVFP4_GATHER_ROWS = 1024
# The gather's launch shape; not tuned for this model.
_NVFP4_GATHER_TOKENS_PER_PROGRAM = 16
_NVFP4_GATHER_WARPS = 4
# The gathered FP8 values are NVFP4 values over E2M1's max, 6 (see the gather).
_NVFP4_GATHER_DESCALE = 6.0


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
    # The index-key cache is not part of PD transfer or HiCache offload.
    if get_disagg().disaggregation_mode != "null":
        raise NotImplementedError("SDSA does not support PD disaggregation yet.")
    if get_memory().enable_hierarchical_cache:
        raise NotImplementedError("SDSA does not support --enable-hierarchical-cache.")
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
        self.nvfp4_gather = (
            _Nvfp4GatherWorkspace.allocate(
                rows=_NVFP4_GATHER_ROWS,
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

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    def init_forward_metadata(self, forward_batch: ForwardBatch):
        super().init_forward_metadata(forward_batch)
        mode = forward_batch.forward_mode
        self.extend_rows = None
        self.extend_is_sparse = False
        if not mode.is_extend() or mode.is_target_verify():
            return
        max_len = max(forward_batch.seq_lens_cpu.tolist(), default=0)
        self.extend_is_sparse = max_len > self.index_topk
        if self.extend_is_sparse:
            self.extend_rows = self._extend_rows(forward_batch)

    @staticmethod
    def _extend_rows(forward_batch: ForwardBatch) -> SdsaRows:
        batch = torch.arange(
            forward_batch.batch_size,
            dtype=torch.int32,
            device=forward_batch.seq_lens.device,
        )
        requests = torch.repeat_interleave(batch, forward_batch.extend_seq_lens)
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
            q, layer, forward_batch, sdsa_index_q, self.extend_rows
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
        self, layer, index_q: torch.Tensor
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """The indexer's query rows in the keys' format, and their NVFP4 scales."""
        if not self.index_is_nvfp4:
            return index_q, None
        from flashinfer.sdsa import quantize_write_index_qk_nvfp4

        # The kernel takes the key pages for their shapes; no key is written.
        keys, scales = self._nvfp4_index_pages(layer)
        rows, device = index_q.shape[0], index_q.device
        packed = torch.empty(rows, keys.shape[-1], dtype=torch.uint8, device=device)
        query_scales = torch.empty(
            rows, scales.shape[-1], dtype=torch.float8_e4m3fn, device=device
        )
        quantize_write_index_qk_nvfp4(
            index_q[:0],
            torch.empty(0, dtype=torch.int64, device=device),
            index_q.contiguous(),
            torch.arange(rows, dtype=torch.int64, device=device),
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
    ) -> torch.Tensor:
        from flashinfer.sdsa import indexer_scores

        num_rows = q.shape[0]
        num_heads, head_dim = layer.tp_q_head_num, layer.head_dim
        out_dtype = q.dtype
        q = q.reshape(num_rows, num_heads, head_dim)
        if self.data_type == torch.float8_e4m3fn or self.kv_is_nvfp4:
            # trtllm-gen takes an FP8 query for FP8 or NVFP4 KV.
            q = q.to(torch.float8_e4m3fn)
        index_q, index_q_scales = self._index_queries(layer, index_q)
        if self.index_is_nvfp4:
            index_keys, index_key_scales = self._nvfp4_index_pages(layer)
        else:
            index_keys = self.index_pool.get_index_k_buffer(layer.layer_id).view(
                -1, SDSA_INDEX_PAGE, index_q.shape[-1]
            )
            index_key_scales = None
        # Only the page column is gathered per layer; top-k maps positions through
        # the pool's req_to_token rows in place.
        page_table = (
            self.req_to_token[:, ::SDSA_INDEX_PAGE][forward_batch.req_pool_indices]
            // SDSA_INDEX_PAGE
        )
        attend = self._nvfp4_attention if self.kv_is_nvfp4 else self._attention

        out = torch.empty(
            num_rows, num_heads * head_dim, dtype=out_dtype, device=q.device
        )
        chunk = max(1, min(num_rows, _SCORE_CHUNK_BYTES // (4 * self.score_width)))
        for start in range(0, num_rows, chunk):
            end = min(num_rows, start + chunk)
            chunk_rows = SdsaRows(
                requests=rows.requests[start:end],
                context_lens=rows.context_lens[start:end],
            )
            scores = torch.empty(
                (end - start, self.score_width), dtype=torch.float32, device=q.device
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
            o = attend(
                q[start:end],
                layer,
                scores=scores,
                rows=chunk_rows,
                batch_rows=forward_batch.req_pool_indices[chunk_rows.requests].to(
                    torch.int32
                ),
                page_table=page_table,
                out_dtype=out_dtype,
            )
            out[start:end] = o.reshape(end - start, -1)
        return out

    def _attention(
        self, q, layer, *, scores, rows, batch_rows, page_table, out_dtype
    ) -> torch.Tensor:
        """Token-sparse attention over the BF16 or FP8 cache's top-k slots."""
        from flashinfer import top_k_page_table_transform
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache

        head_dim, topk = layer.head_dim, self.index_topk
        k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()
        # One-token HND pages of the single KV head.
        kv_cache = (
            k_cache.view(-1, 1, 1, head_dim),
            v_cache.view(-1, 1, 1, head_dim),
        )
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
        self, q, layer, *, scores, rows, batch_rows, page_table, out_dtype
    ) -> torch.Tensor:
        """Token-sparse attention over the NVFP4 cache: each launch of rows has
        its top-k K/V gathered into FP8 one-token pages, then attends to them."""
        from flashinfer import top_k_page_table_transform
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
        from flashinfer.sdsa.token_sparse import gather_nvfp4_kv_cache_by_position

        num_rows, topk = q.shape[0], self.index_topk
        positions = torch.empty(num_rows, topk, dtype=torch.int32, device=q.device)
        top_k_page_table_transform(
            scores,
            self.req_to_token,
            rows.context_lens,
            topk,
            row_to_batch=batch_rows,
            dsa_graph_safe=True,
            out_raw_indices=positions,
        )
        k_fp4, v_fp4, k_sf, v_sf = _trtllm_native_nvfp4_kv_buffer(
            self.token_to_kv_pool, layer.layer_id
        )
        # One KV head: the pool's pages read as 64-token HND pages, like page_table.
        k_fp4, v_fp4, k_sf, v_sf = (
            t.view(-1, 1, SDSA_INDEX_PAGE, t.shape[-1])
            for t in (k_fp4, v_fp4, k_sf, v_sf)
        )
        k_scale, v_scale = self._get_nvfp4_bmm_scales(layer)
        bmm1_scale = layer.scaling * k_scale * _NVFP4_GATHER_DESCALE
        bmm2_scale = v_scale * _NVFP4_GATHER_DESCALE

        workspace = self.nvfp4_gather
        out = torch.empty(q.shape, dtype=out_dtype, device=q.device)
        for start in range(0, num_rows, workspace.rows):
            end = min(num_rows, start + workspace.rows)
            block_tables = workspace.block_tables[: end - start]
            seq_lens = workspace.seq_lens[: end - start]
            gather_nvfp4_kv_cache_by_position(
                (k_fp4.view(torch.uint8), v_fp4.view(torch.uint8)),
                (k_sf, v_sf),
                positions[start:end],
                rows.requests[start:end],
                page_table,
                out=workspace.kv,
                block_tables=block_tables,
                seq_lens=seq_lens,
                tokens_per_program=_NVFP4_GATHER_TOKENS_PER_PROGRAM,
                num_warps=_NVFP4_GATHER_WARPS,
            )
            keys, values = workspace.kv[: (end - start) * topk].chunk(2, dim=-1)
            out[start:end] = trtllm_batch_decode_with_kv_cache(
                query=q[start:end],
                kv_cache=(keys, values),
                workspace_buffer=self.workspace_buffer,
                block_tables=block_tables,
                seq_lens=seq_lens,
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


class _Nvfp4GatherWorkspace(msgspec.Struct, frozen=True):
    """FP8 K/V of the gathered top-k tokens and their attention index lists,
    for one launch of up to `rows` query rows; reused by every layer."""

    rows: int
    kv: torch.Tensor  # E4M3 [rows * top_k, 1, 1, 2 * head_dim], K then V
    block_tables: torch.Tensor  # int32 [rows, 2, top_k]
    seq_lens: torch.Tensor  # int32 [rows]

    @classmethod
    def allocate(cls, *, rows: int, top_k: int, head_dim: int, device):
        return cls(
            rows=rows,
            kv=torch.empty(
                rows * top_k,
                1,
                1,
                2 * head_dim,
                dtype=torch.float8_e4m3fn,
                device=device,
            ),
            block_tables=torch.empty(rows, 2, top_k, dtype=torch.int32, device=device),
            seq_lens=torch.empty(rows, dtype=torch.int32, device=device),
        )
