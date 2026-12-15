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
"""Fused-glue Top-K selection for SDSA decode and target-verify rows.

The generic path per layer gathers ``req_to_token[req_pool_indices]`` (a
``[B, context_len]`` int32 copy, ~64 MB at a 1M-token pool row), launches one scorer
group per row (each verify row re-reads its request's keys) and runs a generic Top-K
whose cost scales with the full score width. This path:

1. builds the per-forward tables once (page table = strided columns of ``req_to_token``,
   group lengths, flat-table offsets) and shares them across layers;
2. scores with ONE group per request (R = 1..8 rows share one key stream): the group
   length is the longest row, per-row lengths mask the extra causal keys in step 3;
3. takes the exact Top-K with FlashInfer's length-aware cluster radix kernel in ragged
   mode, with ``offset = slot * row_width`` so that its output indexes the flat
   ``req_to_token``;
4. maps flat index -> KV slot (-1 padded) with one tiny Triton kernel.

Everything is device-side and graph-capture safe (fixed shapes, no host sync). Scoring
and Top-K run over chunks of whole requests, each chunk's FP32 scores bounded by the
generic path's score-chunk byte budget (one reusable score buffer per call), plus a
persistent Top-K overflow buffer of ``TOPK_CHUNK_ROWS`` rows. The selected set is exact up to the order of ties at the cutoff. ``applicable`` returns
False when its conditions are not met and the caller falls back to the generic path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# Rows per cluster Top-K launch; bounds the overflow buffer (96 rows = 1.5 GB at a 1M
# score width). The kernel is bound by cluster-sync latency, so one launch of up to 96
# rows with 4 clusters beats several smaller launches.
TOPK_CHUNK_ROWS = 96
NUM_CLUSTERS = 4
# The grouped scorer and the key layout are specialised for 1..8 rows per request.
MAX_ROWS_PER_REQUEST = 8


@triton.jit
def _map_slots_kernel(flat_ptr, table_ptr, out_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    f = tl.load(flat_ptr + i, mask=m, other=-1)
    v = tl.load(table_ptr + f, mask=m & (f >= 0), other=-1)
    tl.store(out_ptr + i, v, mask=m)


class SdsaDecodeSelect:
    def __init__(
        self,
        req_to_token: torch.Tensor,
        score_width: int,
        top_k: int,
        device,
        score_chunk_bytes: int,
    ):
        self.req_to_token = req_to_token
        self.table_flat = req_to_token.view(-1)
        self.row_width = req_to_token.shape[1]
        self.score_width = score_width
        self.top_k = top_k
        self.device = device
        self.score_chunk_bytes = score_chunk_bytes
        self.num_cached = None
        # int32 flat offsets slot * row_width must not overflow.
        self.ok = req_to_token.numel() < 2**31 and top_k <= 2048
        self._overflow = None
        self._warm = set()

    def _overflow_buf(self):
        if self._overflow is None:
            self._overflow = torch.empty(
                TOPK_CHUNK_ROWS,
                4 * self.score_width,
                dtype=torch.int32,
                device=self.device,
            )
        return self._overflow

    def requests_per_chunk(self, r: int) -> int:
        """Whole requests (r rows each) scored and selected per chunk."""
        return max(1, self.score_chunk_bytes // (4 * self.score_width * r))

    def applicable(
        self,
        index_q: torch.Tensor,
        index_keys: torch.Tensor,
        num_rows: int,
        batch: int,
    ) -> bool:
        """Pure function of static facts (rows per request, dtypes, index dim, pool
        config): eager warmup, graph capture and every replay take the same path. Runtime
        values (sequence lengths) are deliberately not consulted: the fused path is valid
        for any length because ``prep`` clamps device-side and the Top-K pads with -1."""
        if not self.ok or batch <= 0 or num_rows % batch:
            return False
        if not index_q.is_contiguous() or index_q.shape[0] != num_rows:
            return False
        r = num_rows // batch
        if not (
            1 <= r <= MAX_ROWS_PER_REQUEST
            and index_q.dtype == torch.bfloat16
            and index_keys.dtype == torch.bfloat16
            and index_q.shape[-1] == 128
        ):
            return False
        if not torch.cuda.is_current_stream_capturing():
            self._warm_up(index_q, index_keys, r)
        return True

    def _warm_up(self, index_q, index_keys, r: int) -> None:
        """Compile the grouped scorer variant (and the Top-K / map kernels) once per group
        size, eagerly: CUDA graph capture cannot compile, and the eager warmup before it
        may take the generic path, which compiles a different scorer variant."""
        if (
            r in self._warm
            or not 1 <= r <= MAX_ROWS_PER_REQUEST
            or index_q.dtype != torch.bfloat16
        ):
            return
        self._warm.add(r)
        dev = index_q.device
        page_table = torch.zeros(
            1, (self.row_width + 63) // 64, dtype=torch.int32, device=dev
        )
        one = torch.ones(1, dtype=torch.int32, device=dev)
        prep = (
            page_table,
            one,
            torch.zeros(1, dtype=torch.int32, device=dev),
            torch.zeros(r, dtype=torch.int32, device=dev),
            torch.ones(r, dtype=torch.int32, device=dev),
        )
        self.select(index_q[:r].contiguous(), index_keys, prep, r)

    def prep(self, req_pool_indices: torch.Tensor, context_lens: torch.Tensor, r: int):
        """Per-forward tables shared by all layers."""
        batch = req_pool_indices.shape[0]
        slots = req_pool_indices.to(torch.int64)
        page_table = (self.req_to_token[:, ::64][slots] // 64).contiguous()
        # Padded / dummy graph rows can carry arbitrary lengths: keep every length in range.
        context_lens = context_lens.clamp(0, self.row_width)
        group_lens = context_lens.view(batch, r).amax(dim=1)
        group_req = torch.arange(batch, dtype=torch.int32, device=self.device)
        offsets = (slots * self.row_width).to(torch.int32).repeat_interleave(r)
        return page_table, group_lens, group_req, offsets, context_lens

    def get_prep(self, forward_batch: ForwardBatch, rows, r: int, cache):
        """``prep`` once per forward, shared by the layers: returns the ``(key, prep)``
        cache entry to store (``cache`` is the previous entry or None). The key holds the
        capture flag so the eager warmup never leaks tables into the graph capture of the
        same ForwardBatch (the captured graph would read stale tables that are never
        recomputed on replay), and tensor versions so in-place updates invalidate it."""
        rpi = forward_batch.req_pool_indices
        key = (
            rows.context_lens.shape[0],
            torch.cuda.is_current_stream_capturing(),
            tuple(
                (t.data_ptr(), t._version)
                for t in (rpi, forward_batch.seq_lens, forward_batch.positions)
                if t is not None
            ),
        )
        if cache is None or cache[0] != key:
            cache = (key, self.prep(rpi, rows.context_lens, r))
        return cache

    def select(self, index_q, index_keys, prep, r: int) -> torch.Tensor:
        """Exact Top-K KV slots of every row: int32 ``[rows, top_k]``, -1 padded."""
        from flashinfer.sdsa import indexer_scores
        from flashinfer.topk import get_num_cached_for_topk, get_topk_module

        if self.num_cached is None:
            self.num_cached = get_num_cached_for_topk(self.device, self.top_k)
        page_table, group_lens, group_req, offsets, context_lens = prep
        rows = index_q.shape[0]
        k = self.top_k
        batch = rows // r
        step = self.requests_per_chunk(r)
        scores = torch.empty(
            min(batch, step) * r,
            self.score_width,
            dtype=torch.float32,
            device=index_q.device,
        )
        flat = torch.empty(rows, k, dtype=torch.int32, device=index_q.device)
        ov = self._overflow_buf()
        mod = get_topk_module()
        for b0 in range(0, batch, step):
            b1 = min(batch, b0 + step)
            s0, s1 = b0 * r, b1 * r
            sc = scores[: s1 - s0]
            indexer_scores(
                index_q[s0:s1],
                index_keys,
                page_table[b0:b1],
                group_lens[b0:b1],
                requests=group_req[: b1 - b0],
                scores=sc,
            )
            for s in range(s0, s1, TOPK_CHUNK_ROWS):
                e = min(s1, s + TOPK_CHUNK_ROWS)
                mod.fast_topk_clusters_exact_ragged_transform(
                    sc[s - s0 : e - s0],
                    flat[s:e],
                    context_lens[s:e],
                    offsets[s:e],
                    None,
                    ov[: e - s],
                    k,
                    self.num_cached,
                    NUM_CLUSTERS,
                    False,
                )
        out = torch.empty_like(flat)
        n = flat.numel()
        _map_slots_kernel[(triton.cdiv(n, 1024),)](
            flat, self.table_flat, out, n, BLOCK=1024
        )
        return out
