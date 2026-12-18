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
"""Multi-head FP8 DSA sparse attention over MQA (n_kv_heads=1, head_dim=256)
for Mistral 5 Nano and Flash.

Each full-attention layer stores quantized FP8 index keys (head_dim=128 + FP32
scale) indexed by KV cache slot. For contexts within ``index_topk`` (2048),
extend runs the dense TRT-LLM path (mathematically identical since all causal
keys survive top-k). Above ``index_topk``, and for graph-safe decode/verify,
multi-head ReLU-gated FP8 scores are computed via DeepGEMM
``fp8_paged_mqa_logits`` (with a flat-slot fallback when ``page_size % 64 != 0``),
mapped through ``flashinfer.top_k_page_table_transform`` to KV slots, and
attended with ``trtllm_batch_decode_with_kv_cache(sparse_top_k=...)``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import msgspec
import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
from sglang.srt.layers.mistral5_kernels import (
    fused_indexer_k_norm_quant_store,
    fused_store_fp8_kv_block128,
    gather_dequant_fp8_kv_block128,
    gather_paged_index_k,
    sparse_mqa_prefill_triton,
)
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs
from sglang.srt.mem_cache.mistral5_dsa_kv_pool import (
    MISTRAL5_DSA_INDEX_PAGE,
    Mistral5DsaTokenToKVPool,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

# DeepGEMM fp8_paged_mqa_logits requires 64-token pages and >= 32 query heads.
_DSA_INDEX_PAGE = MISTRAL5_DSA_INDEX_PAGE
_DEEPGEMM_MIN_HEADS = 32
# Bound on the FP32 score matrix per chunk during long-context sparse extend.
_SCORE_CHUNK_BYTES = 1 << 30
# Target per-group contiguous KV token budget for deep_gemm.fp8_mqa_logits
# during multi-request sparse extend (keeps score matrices compact without
# cross-request column bloat).
_CONTIGUOUS_KV_GROUP_BUDGET = 16384
# Prefill crossover (context rows per query) and cap (256K tokens = 256 MB BF16)
# for dequantizing FP8 KV rows once into a contiguous BF16 workspace before
# sparse attention, matching Mistral 5 reference sparse_mqa.py.
_FP8_PREFILL_ROWS_PER_QUERY = 256
_FP8_PREFILL_WS_MAX_TOKENS = 262144


class Mistral5DsaRows(msgspec.Struct, frozen=True):
    """Per-query-row request index (into forward_batch) and causal KV length."""

    requests: torch.Tensor  # int32 [rows]
    context_lens: torch.Tensor  # int32 [rows]
    identity_requests: bool = False


class Mistral5Fp8DenseExtendPlan(msgspec.Struct, frozen=True):
    """Per-batch BF16 workspace plan for dense (<=index_topk) FP8 KV extend."""

    ws_slots: torch.Tensor  # int64 [total_pages * page_size]
    ws_page_table: torch.Tensor  # int32 [batch_size, max_pages]
    total_pages: int


class Mistral5Fp8SparseExtendPlan(msgspec.Struct, frozen=True):
    """Per-batch page-aligned BF16 workspace plan for sparse (>index_topk) FP8 KV extend."""

    ws_slots: torch.Tensor  # int64 [total_pages * page_size]
    ws_req_to_token: torch.Tensor  # int32 [batch_size, score_width]
    ws_page_table: Optional[torch.Tensor] = None  # int32 [batch_size, max_pages]


class _ContiguousExtendGroup(msgspec.Struct, frozen=True):
    """Hoisted contiguous-KV group plan for deep_gemm.fp8_mqa_logits extend."""

    q_start: int
    q_end: int
    kv_slots: torch.Tensor  # int32 [total_kv]
    padded_kv: int
    ks: torch.Tensor  # int32 [q_end - q_start]
    ke: torch.Tensor  # int32 [q_end - q_start]
    context_lens: torch.Tensor  # int32 [q_end - q_start]
    clamped_seq_lens: torch.Tensor  # int32 [q_end - q_start]
    requests: torch.Tensor  # int32 [q_end - q_start]
    req_pool_rows: torch.Tensor  # int32 [q_end - q_start]


class _DensePrefixPlan(msgspec.Struct, frozen=True):
    """Hoisted dense causal TRT-LLM prefill plan for sparse-extend rows with
    ``context_len <= index_topk`` (mathematically exact without top-k)."""

    dense_slice: Optional[
        tuple[int, int]
    ]  # contiguous [start, end) slice if single range
    total_dense_q: int
    dense_row_indices: Optional[torch.Tensor]  # int64 [total_dense_q] if non-contiguous
    batch_size: int
    cu_seqlens_q: torch.Tensor  # int32 [batch_size + 1]
    cu_seqlens_k: torch.Tensor  # int32 [batch_size + 1]
    cache_seqlens: torch.Tensor  # int32 [batch_size]
    max_q_len: int
    max_kv_len: int
    page_table: torch.Tensor  # int32 [batch_size, max_pages]


def _resolve_mistral5_kv_cache_dtype(runner: ModelRunner) -> bool:
    """Validate Mistral 5 KV cache dtype; return True iff block-128 FP8 KV is active."""
    model_dtype = runner.model_config.dtype
    kv_cache_dtype = getattr(runner, "kv_cache_dtype", model_dtype)
    kv_cache_dtype_str = getattr(runner, "kv_cache_dtype_str", None)
    if kv_cache_dtype == model_dtype and kv_cache_dtype_str != "mxfp8":
        return False
    if kv_cache_dtype == torch.float8_e4m3fn and kv_cache_dtype_str != "mxfp8":
        return True
    raise NotImplementedError(
        f"Mistral 5 supports {model_dtype} and fp8_e4m3 (block-128 pow2-scaled) "
        f"KV caches; got kv_cache_dtype={kv_cache_dtype} "
        f"(kv_cache_dtype_str={kv_cache_dtype_str!r}). "
        f"Launch with --kv-cache-dtype auto or --kv-cache-dtype fp8_e4m3."
    )


def create_mistral5_dsa_backend(runner: ModelRunner, full_attn_backend):
    """Full-attention backend factory for Mistral 5 hybrid models.

    Uses ``Mistral5DsaAttnBackend`` for the target model when DSA is configured
    and ``trtllm_mha`` is active; falls back to ``Mistral5DsaTritonBackend`` on
    non-TRTLLM backends (and dense ``full_attn_backend`` for the MTP draft or
    short-context BF16 runs).
    """
    is_fp8_kv = _resolve_mistral5_kv_cache_dtype(runner)
    hf_config = runner.model_config.hf_config
    arch = (getattr(hf_config, "architectures", None) or [None])[0]
    text_config = (
        hf_config.get_text_config()
        if hasattr(hf_config, "get_text_config")
        else hf_config
    )
    index_topk = getattr(text_config, "index_topk", None)
    if arch == "Mistral5ForCausalLMMTP" or not index_topk:
        return full_attn_backend
    if not isinstance(full_attn_backend, TRTLLMHAAttnBackend):
        context_len = int(getattr(runner.model_config, "context_len", 0) or 0)
        if not is_fp8_kv and context_len <= index_topk:
            logger.warning(
                "Mistral 5 using dense %s (exact because context_len=%d <= index_topk=%d).",
                type(full_attn_backend).__name__,
                context_len,
                index_topk,
            )
            return full_attn_backend
        logger.info(
            "Mistral 5 using Triton sparse-MQA DSA fallback over %s "
            "(context_len=%d, index_topk=%d, fp8_kv=%s).",
            type(full_attn_backend).__name__,
            context_len,
            index_topk,
            is_fp8_kv,
        )
        return Mistral5DsaTritonBackend(runner, full_attn_backend)
    return Mistral5DsaAttnBackend(runner)


def _pad_heads_for_deepgemm(
    q_fp8: torch.Tensor, weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad query heads and head weights to 32 for DeepGEMM MQA logits."""
    num_heads = q_fp8.shape[-2]
    if num_heads >= _DEEPGEMM_MIN_HEADS:
        return q_fp8, weights
    pad = _DEEPGEMM_MIN_HEADS - num_heads
    q_pad = F.pad(q_fp8, (0, 0, 0, pad))
    w_pad = F.pad(weights, (0, pad))
    return q_pad, w_pad


class _Mistral5DsaMixin:
    """Shared multi-head FP8 DSA indexer cache, DeepGEMM scoring, and top-k routing."""

    supports_mistral5_dsa: bool = True
    _use_trtllm_sparse: bool = True

    def _init_dsa_state(self, model_runner: ModelRunner) -> None:
        model_config = model_runner.model_config
        text_config = model_config.hf_text_config
        self.is_fp8_kv = _resolve_mistral5_kv_cache_dtype(model_runner)
        self.fp8_kv_scale_floor = float(
            getattr(text_config, "dsa_fp8_kv_cache_scale_floor", 0.0)
        )
        num_kv_heads = model_config.get_num_kv_heads(get_parallel().attn_tp_size)
        if num_kv_heads != 1:
            raise NotImplementedError(
                f"Mistral 5 DSA MQA requires 1 KV head per rank, got {num_kv_heads}."
            )
        self.index_topk = int(text_config.index_topk)
        if self.index_topk % 4 != 0:
            raise ValueError(
                f"Mistral 5 index_topk must be a multiple of 4, got {self.index_topk}."
            )
        self.index_head_dim = int(text_config.index_head_dim)
        self.index_n_heads = int(text_config.index_n_heads)
        self.page_size = int(getattr(self, "page_size", None) or model_runner.page_size)
        if self.page_size % _DSA_INDEX_PAGE != 0:
            raise ValueError(
                f"Mistral 5 DSA requires --page-size to be a multiple of "
                f"{_DSA_INDEX_PAGE} for CUDA-graph-safe paged DeepGEMM indexing; "
                f"got {self.page_size}."
            )

        kv_pool = model_runner.token_to_kv_pool
        if not isinstance(kv_pool, Mistral5DsaTokenToKVPool):
            raise TypeError(
                f"Mistral 5 DSA requires Mistral5DsaTokenToKVPool, got {type(kv_pool).__name__}."
            )
        self._kv_pool = kv_pool
        self.full_layer_to_idx = dict(kv_pool.full_attention_layer_id_mapping)
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.score_width = (
            -(-self.req_to_token.shape[1] // _DSA_INDEX_PAGE) * _DSA_INDEX_PAGE
        )
        self.num_sms = torch.cuda.get_device_properties(
            model_runner.device
        ).multi_processor_count

        # Bind to the pool-owned block-128 UE8M0 FP32 scales [sk0, sk1, sv0, sv1]
        # so all attention backends sharing this KV pool (e.g. --speculative-adaptive)
        # observe identical live prefix scales.
        if self.is_fp8_kv:
            if kv_pool.kv_scales is None:
                raise RuntimeError(
                    f"Mistral 5 FP8 KV cache requires {type(kv_pool).__name__}.kv_scales "
                    f"to be allocated (got None for pool dtype={kv_pool.dtype})."
                )
            self.kv_scales: Optional[torch.Tensor] = kv_pool.kv_scales
        else:
            self.kv_scales = None
        self.extend_rows: Optional[Mistral5DsaRows] = None
        self.extend_is_sparse = False
        self.extend_score_width = self.score_width
        self.extend_max_len = 0
        self._fp8_dense_extend_plan: Optional[Mistral5Fp8DenseExtendPlan] = None
        self._fp8_sparse_extend_plan: Optional[Mistral5Fp8SparseExtendPlan] = None
        self._dense_prefix_plan: Optional[_DensePrefixPlan] = None
        self._contiguous_extend_groups: tuple[_ContiguousExtendGroup, ...] = ()
        self._sparse_prefill_counter_buffer: Optional[torch.Tensor] = None
        self._use_topk_v2: bool = True
        self._page_table_fb: Optional[ForwardBatch] = None
        self._page_table_batch: Optional[torch.Tensor] = None
        self._page_table_pages: int = 0
        self._cached_rows_fb: Optional[ForwardBatch] = None
        self._cached_rows_key: Optional[tuple[str, int]] = None
        self._cached_rows: Optional[Mistral5DsaRows] = None
        self._sparse_chunk_cache: dict[
            tuple[int, int, int],
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                Optional[torch.Tensor],
            ],
        ] = {}

    def _reset_page_table_cache(self) -> None:
        # Clear cached page_table_batch and per-chunk metadata before each
        # warmup/capture/extend run so CUDA graph capture records live gathers.
        self._page_table_fb = None
        self._page_table_batch = None
        self._page_table_pages = 0
        self._cached_rows_fb = None
        self._cached_rows_key = None
        self._cached_rows = None
        self._sparse_chunk_cache.clear()

    def _init_dsa_extend_metadata(self, forward_batch: ForwardBatch) -> None:
        mode = forward_batch.forward_mode
        self.extend_rows = None
        self.extend_is_sparse = False
        self.extend_score_width = self.score_width
        self.extend_max_len = 0
        self._fp8_dense_extend_plan = None
        self._fp8_sparse_extend_plan = None
        self._dense_prefix_plan = None
        self._contiguous_extend_groups = ()
        self._reset_page_table_cache()
        if not mode.is_extend() or mode.is_target_verify():
            return
        seq_lens_list = forward_batch.seq_lens_cpu.tolist()
        max_len = max(seq_lens_list, default=0)
        self.extend_max_len = max_len
        self.extend_is_sparse = max_len > self.index_topk
        if self.extend_is_sparse:
            self.extend_rows = self._extend_rows(forward_batch)
            self.extend_score_width = min(
                self.score_width,
                max(
                    _DSA_INDEX_PAGE,
                    -(-max_len // _DSA_INDEX_PAGE) * _DSA_INDEX_PAGE,
                ),
            )
            if self.is_fp8_kv and seq_lens_list:
                ps = self.page_size
                pages_per_req = [(s + ps - 1) // ps for s in seq_lens_list]
                total_pages = sum(pages_per_req)
                total_ctx = total_pages * ps
                num_q = (
                    sum(forward_batch.extend_seq_lens_cpu)
                    if forward_batch.extend_seq_lens_cpu is not None
                    else int(forward_batch.extend_seq_lens.sum().item())
                )
                if (
                    0 < total_ctx <= _FP8_PREFILL_WS_MAX_TOKENS
                    and num_q * _FP8_PREFILL_ROWS_PER_QUERY >= total_ctx
                ):
                    device = forward_batch.seq_lens.device
                    bs = len(seq_lens_list)
                    page_offsets: list[int] = []
                    starts_list: list[int] = []
                    req_ids: list[int] = []
                    col_ids: list[int] = []
                    off_p = 0
                    for r, p_r in enumerate(pages_per_req):
                        page_offsets.append(off_p)
                        starts_list.append(off_p * ps)
                        req_ids.extend([r] * p_r)
                        col_ids.extend(range(p_r))
                        off_p += p_r
                    ws_starts = torch.tensor(
                        starts_list, dtype=torch.int32, device=device
                    )
                    max_pages = max(pages_per_req)
                    offsets_t = torch.tensor(
                        page_offsets, dtype=torch.int32, device=device
                    )
                    ws_page_table = (
                        offsets_t[:, None]
                        + torch.arange(max_pages, dtype=torch.int32, device=device)[
                            None, :
                        ]
                    ).clamp_(max=total_pages - 1)
                    if (
                        getattr(self, "forward_metadata", None) is not None
                        and self.forward_metadata.page_table is not None
                    ):
                        req_t = torch.tensor(req_ids, dtype=torch.int64, device=device)
                        col_t = torch.tensor(col_ids, dtype=torch.int64, device=device)
                        phys_pages = self.forward_metadata.page_table[req_t, col_t].to(
                            torch.int64
                        )
                        ws_slots = (
                            phys_pages[:, None] * ps
                            + torch.arange(ps, dtype=torch.int64, device=device)[
                                None, :
                            ]
                        ).reshape(-1)
                    else:
                        padded_lens = torch.tensor(
                            [p_r * ps for p_r in pages_per_req],
                            dtype=torch.int64,
                            device=device,
                        )
                        req_idx = torch.repeat_interleave(
                            torch.arange(bs, dtype=torch.int64, device=device),
                            padded_lens,
                            output_size=total_ctx,
                        )
                        pos_idx = torch.arange(
                            total_ctx, dtype=torch.int64, device=device
                        ) - ws_starts[req_idx].to(torch.int64)
                        valid_pos = pos_idx < forward_batch.seq_lens[req_idx].to(
                            torch.int64
                        )
                        safe_pos = pos_idx.clamp_(max=self.req_to_token.shape[1] - 1)
                        ws_slots = torch.where(
                            valid_pos,
                            self.req_to_token[
                                forward_batch.req_pool_indices[req_idx].long(),
                                safe_pos,
                            ].to(torch.int64),
                            -1,
                        )
                    ws_req_to_token = (
                        ws_starts[:, None]
                        + torch.arange(
                            self.extend_score_width, dtype=torch.int32, device=device
                        )[None, :]
                    ).clamp_(max=total_ctx - 1)
                    self._fp8_sparse_extend_plan = Mistral5Fp8SparseExtendPlan(
                        ws_slots=ws_slots,
                        ws_req_to_token=ws_req_to_token,
                        ws_page_table=ws_page_table,
                    )
            dense_q_lens: Optional[list[int]] = None
            # Skip dense-prefix splitting when FMHA-v2 is active: its separate-KV
            # copy fallback indexes block_tables with full-batch copy columns that
            # exceed the compact <=index_topk page table. For FP8 KV, reuse the
            # page-aligned BF16 workspace table so <=index_topk rows skip scoring.
            dense_page_table_src = (
                self._fp8_sparse_extend_plan.ws_page_table
                if self.is_fp8_kv and self._fp8_sparse_extend_plan is not None
                else (
                    self.forward_metadata.page_table
                    if not self.is_fp8_kv
                    and getattr(self, "forward_metadata", None) is not None
                    else None
                )
            )
            if (
                self._use_trtllm_sparse
                and not getattr(self, "use_fmha_v2", False)
                and seq_lens_list
                and forward_batch.seq_lens.is_cuda
                and dense_page_table_src is not None
            ):
                dense_q_lens, self._dense_prefix_plan = self._build_dense_prefix_plan(
                    forward_batch,
                    seq_lens_list,
                    page_table_src=dense_page_table_src,
                )
            self._contiguous_extend_groups = self._build_contiguous_extend_groups(
                forward_batch,
                seq_lens_list,
                self.extend_rows,
                dense_q_lens=dense_q_lens,
            )
            if not self._contiguous_extend_groups:
                # Fall back cleanly to the paged sparse path for all rows.
                self._dense_prefix_plan = None
        elif self.is_fp8_kv and max_len > 0:
            if self._use_trtllm_sparse:
                ps = self.page_size
                pages_per_req = [(s + ps - 1) // ps for s in seq_lens_list]
                total_pages = sum(pages_per_req)
                if total_pages > 0:
                    device = forward_batch.seq_lens.device
                    max_pages = max(pages_per_req)
                    req_ids: list[int] = []
                    col_ids: list[int] = []
                    page_offsets: list[int] = []
                    off = 0
                    for r, p_r in enumerate(pages_per_req):
                        page_offsets.append(off)
                        req_ids.extend([r] * p_r)
                        col_ids.extend(range(p_r))
                        off += p_r
                    req_t = torch.tensor(req_ids, dtype=torch.int64, device=device)
                    col_t = torch.tensor(col_ids, dtype=torch.int64, device=device)
                    phys_pages = self.forward_metadata.page_table[req_t, col_t].to(
                        torch.int64
                    )
                    ws_slots = (
                        phys_pages[:, None] * ps
                        + torch.arange(ps, dtype=torch.int64, device=device)[None, :]
                    ).reshape(-1)
                    offsets_t = torch.tensor(
                        page_offsets, dtype=torch.int32, device=device
                    )
                    ws_page_table = (
                        offsets_t[:, None]
                        + torch.arange(max_pages, dtype=torch.int32, device=device)[
                            None, :
                        ]
                    ).clamp_(max=total_pages - 1)
                    self._fp8_dense_extend_plan = Mistral5Fp8DenseExtendPlan(
                        ws_slots=ws_slots,
                        ws_page_table=ws_page_table,
                        total_pages=total_pages,
                    )
            else:
                self.extend_rows = self._extend_rows(forward_batch)

    def _build_dense_prefix_plan(
        self,
        forward_batch: ForwardBatch,
        seq_lens_list: list[int],
        *,
        page_table_src: Optional[torch.Tensor] = None,
    ) -> tuple[Optional[list[int]], Optional[_DensePrefixPlan]]:
        """Split rows with ``context_len <= index_topk`` into an exact dense
        causal TRT-LLM prefill plan so they skip indexer scoring, top-k, and
        decode-kernel sparse attention."""
        extend_lens_list = (
            list(forward_batch.extend_seq_lens_cpu)
            if forward_batch.extend_seq_lens_cpu is not None
            else forward_batch.extend_seq_lens.tolist()
        )
        topk = self.index_topk
        dense_q_lens: list[int] = []
        total_dense = 0
        total_sparse = 0
        for s_len, e_len in zip(seq_lens_list, extend_lens_list):
            p_len = s_len - e_len
            d_q = max(0, min(e_len, topk - p_len))
            dense_q_lens.append(d_q)
            total_dense += d_q
            total_sparse += e_len - d_q

        if total_dense == 0 or total_sparse < 64:
            return None, None

        device = forward_batch.seq_lens.device
        dense_req_ids: list[int] = []
        cu_q_list: list[int] = [0]
        cu_k_list: list[int] = [0]
        cache_seqlens_list: list[int] = []
        q_cursor = 0
        row_ranges: list[tuple[int, int]] = []
        for r, (s_len, e_len, d_q) in enumerate(
            zip(seq_lens_list, extend_lens_list, dense_q_lens)
        ):
            if d_q > 0:
                p_len = s_len - e_len
                k_len = p_len + d_q
                dense_req_ids.append(r)
                cu_q_list.append(cu_q_list[-1] + d_q)
                cu_k_list.append(cu_k_list[-1] + k_len)
                cache_seqlens_list.append(k_len)
                row_ranges.append((q_cursor, q_cursor + d_q))
            q_cursor += e_len

        dense_slice = row_ranges[0] if len(row_ranges) == 1 else None
        if dense_slice is not None:
            dense_row_indices = None
        else:
            dense_row_indices = torch.cat(
                [
                    torch.arange(a, b, dtype=torch.int64, device=device)
                    for a, b in row_ranges
                ]
            )

        max_q_len = max(dense_q_lens[r] for r in dense_req_ids)
        max_k_len = max(cache_seqlens_list)
        max_pages = -(-max_k_len // self.page_size)
        max_kv_len = max_pages * self.page_size
        req_ids_t = torch.tensor(dense_req_ids, dtype=torch.int64, device=device)
        pt_src = (
            page_table_src
            if page_table_src is not None
            else self.forward_metadata.page_table
        )
        page_table = pt_src[req_ids_t, :max_pages].contiguous()
        plan = _DensePrefixPlan(
            dense_slice=dense_slice,
            total_dense_q=total_dense,
            dense_row_indices=dense_row_indices,
            batch_size=len(dense_req_ids),
            cu_seqlens_q=torch.tensor(cu_q_list, dtype=torch.int32, device=device),
            cu_seqlens_k=torch.tensor(cu_k_list, dtype=torch.int32, device=device),
            cache_seqlens=torch.tensor(
                cache_seqlens_list, dtype=torch.int32, device=device
            ),
            max_q_len=max_q_len,
            max_kv_len=max_kv_len,
            page_table=page_table,
        )
        return dense_q_lens, plan

    def _build_contiguous_extend_groups(
        self,
        forward_batch: ForwardBatch,
        seq_lens_list: list[int],
        rows: Mistral5DsaRows,
        *,
        dense_q_lens: Optional[list[int]] = None,
    ) -> tuple[_ContiguousExtendGroup, ...]:
        """Group extend requests into compact contiguous-KV spans for Tensor-Core
        ``deep_gemm.fp8_mqa_logits`` (reused across all DSA layers)."""
        if not seq_lens_list or not forward_batch.seq_lens.is_cuda:
            return ()
        extend_lens_list = (
            list(forward_batch.extend_seq_lens_cpu)
            if forward_batch.extend_seq_lens_cpu is not None
            else forward_batch.extend_seq_lens.tolist()
        )
        if dense_q_lens is None:
            dense_q_lens = [0] * len(seq_lens_list)
        total_q = sum(e - d for e, d in zip(extend_lens_list, dense_q_lens))
        if total_q < 64:
            return ()

        device = forward_batch.seq_lens.device
        req_pool_indices = forward_batch.req_pool_indices
        # Precompute per-request sparse row spans [sparse_start, sparse_end).
        req_spans: list[tuple[int, int, int, int]] = []
        q_cursor = 0
        for r, (s_len, e_len, d_q) in enumerate(
            zip(seq_lens_list, extend_lens_list, dense_q_lens)
        ):
            s_q = e_len - d_q
            if s_q > 0 and s_len > 0:
                req_spans.append((r, s_len, q_cursor + d_q, q_cursor + e_len))
            q_cursor += e_len

        groups: list[_ContiguousExtendGroup] = []
        n_spans = len(req_spans)
        idx = 0
        while idx < n_spans:
            g_start_idx = idx
            _, first_s_len, q_start, q_end = req_spans[idx]
            kv_acc = first_s_len
            idx += 1
            while idx < n_spans:
                _, s_len, next_q_start, next_q_end = req_spans[idx]
                # Keep every group a contiguous query-row slice [q_start:q_end]
                # within the KV budget (zero gather/scatter on q/index_q/out).
                if (
                    next_q_start != q_end
                    or kv_acc + s_len > _CONTIGUOUS_KV_GROUP_BUDGET
                ):
                    break
                kv_acc += s_len
                q_end = next_q_end
                idx += 1

            span_slice = req_spans[g_start_idx:idx]
            if q_end == q_start or kv_acc == 0:
                continue

            # Gather flat KV slot indices for requests in this contiguous group.
            grp_req_ids = [item[0] for item in span_slice]
            grp_seq_lens = [item[1] for item in span_slice]
            grp_ext_lens = [item[3] - item[2] for item in span_slice]
            kv_starts_list: list[int] = []
            off = 0
            for s_len in grp_seq_lens:
                kv_starts_list.append(off)
                off += s_len
            if len(grp_seq_lens) == 1:
                req_id = req_pool_indices[grp_req_ids[0]].long()
                kv_slots = self.req_to_token[req_id, :kv_acc].to(torch.int32)
                ks = torch.zeros(q_end - q_start, dtype=torch.int32, device=device)
            else:
                kv_starts_t = torch.tensor(
                    kv_starts_list, dtype=torch.int64, device=device
                )
                grp_req_t = torch.tensor(grp_req_ids, dtype=torch.int64, device=device)
                grp_seq_t = forward_batch.seq_lens[grp_req_t].to(torch.int64)
                local_req = torch.repeat_interleave(
                    torch.arange(len(grp_seq_lens), dtype=torch.int64, device=device),
                    grp_seq_t,
                    output_size=kv_acc,
                )
                pos_idx = (
                    torch.arange(kv_acc, dtype=torch.int64, device=device)
                    - kv_starts_t[local_req]
                )
                kv_slots = self.req_to_token[
                    req_pool_indices[grp_req_t[local_req]].long(), pos_idx
                ].to(torch.int32)
                grp_ext_t = torch.tensor(grp_ext_lens, dtype=torch.int64, device=device)
                ks = torch.repeat_interleave(
                    kv_starts_t.to(torch.int32), grp_ext_t, output_size=q_end - q_start
                )

            context_lens = rows.context_lens[q_start:q_end].contiguous()
            ke = (ks + context_lens).contiguous()
            requests = rows.requests[q_start:q_end].contiguous()
            req_pool_rows = req_pool_indices[requests].to(torch.int32).contiguous()
            clamped_seq_lens = context_lens.clamp(max=self.index_topk)
            padded_kv = ((kv_acc + 3) // 4) * 4
            groups.append(
                _ContiguousExtendGroup(
                    q_start=q_start,
                    q_end=q_end,
                    kv_slots=kv_slots.contiguous(),
                    padded_kv=padded_kv,
                    ks=ks,
                    ke=ke,
                    context_lens=context_lens,
                    clamped_seq_lens=clamped_seq_lens,
                    requests=requests,
                    req_pool_rows=req_pool_rows,
                )
            )
        return tuple(groups)

    def _topk_transform_packed(
        self,
        scores: torch.Tensor,
        context_lens: torch.Tensor,
        row_starts: torch.Tensor,
        page_tables: torch.Tensor,
        page_size: int,
        row_to_batch: torch.Tensor,
        fallback_page_table: torch.Tensor,
        fallback_row_to_batch: torch.Tensor,
    ) -> torch.Tensor:
        """Select top-k physical KV slots using DeepSeek-V4 warp-radix v2 kernel
        with clean fallback to ``flashinfer.top_k_page_table_transform``."""
        topk = self.index_topk
        if self._use_topk_v2 and scores.stride(0) % 4 == 0 and scores.stride(1) == 1:
            try:
                from sglang.kernels.ops.attention.dsv4.topk import (
                    topk_transform_packed_v2,
                )

                slots = scores.new_empty((scores.shape[0], topk), dtype=torch.int32)
                topk_transform_packed_v2(
                    scores,
                    context_lens,
                    page_tables,
                    slots,
                    page_size,
                    row_starts=row_starts,
                    row_to_batch=row_to_batch,
                )
                return slots
            except Exception as exc:
                logger.warning(
                    "Disabling topk_transform_packed_v2 for Mistral 5 DSA (%s); "
                    "falling back to flashinfer.top_k_page_table_transform.",
                    exc,
                )
                self._use_topk_v2 = False

        from flashinfer import top_k_page_table_transform

        return top_k_page_table_transform(
            scores,
            fallback_page_table,
            context_lens,
            topk,
            row_to_batch=fallback_row_to_batch,
            row_starts=row_starts,
            page_table_row_starts=torch.zeros_like(row_starts),
            dsa_graph_safe=True,
        )

    @staticmethod
    def _extend_rows(forward_batch: ForwardBatch) -> Mistral5DsaRows:
        batch = torch.arange(
            forward_batch.batch_size,
            dtype=torch.int32,
            device=forward_batch.seq_lens.device,
        )
        requests = torch.repeat_interleave(batch, forward_batch.extend_seq_lens)
        context_lens = (forward_batch.positions + 1).to(torch.int32)
        return Mistral5DsaRows(requests=requests, context_lens=context_lens)

    def _verify_rows(
        self, forward_batch: ForwardBatch, num_rows: int
    ) -> Mistral5DsaRows:
        key = ("verify", num_rows)
        if (
            self._cached_rows_fb is forward_batch
            and self._cached_rows_key == key
            and self._cached_rows is not None
        ):
            return self._cached_rows
        draft_tokens = forward_batch.spec_info.draft_token_num
        rows = torch.arange(
            num_rows, dtype=torch.int32, device=forward_batch.positions.device
        )
        res = Mistral5DsaRows(
            requests=rows // draft_tokens,
            context_lens=(forward_batch.positions[:num_rows] + 1).to(torch.int32),
        )
        self._cached_rows_fb = forward_batch
        self._cached_rows_key = key
        self._cached_rows = res
        return res

    def _decode_rows(self, forward_batch: ForwardBatch) -> Mistral5DsaRows:
        seq_lens = forward_batch.seq_lens
        key = ("decode", seq_lens.shape[0])
        if (
            self._cached_rows_fb is forward_batch
            and self._cached_rows_key == key
            and self._cached_rows is not None
        ):
            return self._cached_rows
        res = Mistral5DsaRows(
            requests=torch.arange(
                seq_lens.shape[0], dtype=torch.int32, device=seq_lens.device
            ),
            context_lens=(
                seq_lens if seq_lens.dtype == torch.int32 else seq_lens.to(torch.int32)
            ),
            identity_requests=True,
        )
        self._cached_rows_fb = forward_batch
        self._cached_rows_key = key
        self._cached_rows = res
        return res

    def _store_index_k(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k_fp8: Optional[torch.Tensor] = None,
        index_k_scale: Optional[torch.Tensor] = None,
        *,
        index_k_raw: Optional[torch.Tensor] = None,
        index_k_norm_weight: Optional[torch.Tensor] = None,
        index_k_norm_bias: Optional[torch.Tensor] = None,
        index_k_norm_eps: float = 1e-6,
    ) -> None:
        buf = self._kv_pool.get_index_k_packed_buffer(layer_id)
        if index_k_raw is not None:
            fused_indexer_k_norm_quant_store(
                index_k_raw,
                index_k_norm_weight,
                index_k_norm_bias,
                loc,
                buf,
                eps=index_k_norm_eps,
                page_size=_DSA_INDEX_PAGE,
            )
            return
        loc_long = loc.view(-1).long()
        num_pages = buf.shape[0]
        key_bytes = _DSA_INDEX_PAGE * self.index_head_dim
        page = loc_long // _DSA_INDEX_PAGE
        offset = loc_long % _DSA_INDEX_PAGE
        keys = buf[:, :key_bytes].view(num_pages, _DSA_INDEX_PAGE, self.index_head_dim)
        scales = buf[:, key_bytes:].view(num_pages, _DSA_INDEX_PAGE, 4)
        keys[page, offset] = index_k_fp8.view(torch.uint8)
        scales[page, offset] = (
            index_k_scale.to(torch.float32).contiguous().view(-1, 1).view(torch.uint8)
        )

    @staticmethod
    def _slice_dsa_inputs(
        num_rows: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        k_fp8: Optional[torch.Tensor],
        k_scale: Optional[torch.Tensor],
        k_raw: Optional[torch.Tensor],
    ):
        """Trim padded Breakable-CUDA-Graph indexer tensors to real query/KV rows."""
        if q_fp8.shape[0] > num_rows:
            q_fp8 = q_fp8[:num_rows]
            weights = weights[:num_rows]
        if k_fp8 is not None and k_fp8.shape[0] > num_rows:
            k_fp8 = k_fp8[:num_rows]
        if k_scale is not None and k_scale.shape[0] > num_rows:
            k_scale = k_scale[:num_rows]
        if k_raw is not None and k_raw.shape[0] > num_rows:
            k_raw = k_raw[:num_rows]
        return q_fp8, weights, k_fp8, k_scale, k_raw

    def _compute_scores_paged(
        self,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        page_table: torch.Tensor,
        ctx_2d: torch.Tensor,
        sched: torch.Tensor,
        score_width: int,
    ) -> torch.Tensor:
        import deep_gemm

        q_pad, w_pad = _pad_heads_for_deepgemm(q_fp8, weights)
        kv_packed = self._kv_pool.get_index_k_packed_buffer(layer_id).view(
            -1, _DSA_INDEX_PAGE, 1, self.index_head_dim + 4
        )
        return deep_gemm.fp8_paged_mqa_logits(
            q_pad.unsqueeze(1).contiguous(),
            kv_packed,
            w_pad.to(torch.float32).contiguous(),
            ctx_2d,
            page_table,
            sched,
            score_width,
            clean_logits=False,
        )

    def _reusable_trtllm_page_table(
        self, forward_batch: ForwardBatch
    ) -> Optional[torch.Tensor]:
        """Return TRT-LLM's already-built ``[bs, max_num_pages]`` int32 page
        table when its page size matches ``_DSA_INDEX_PAGE`` (64) and no ID
        translation or draft KV ring is active."""
        if not self._use_trtllm_sparse or self.page_size != _DSA_INDEX_PAGE:
            return None
        metadata = getattr(self, "forward_metadata", None)
        if metadata is None or metadata.page_table is None:
            return None
        pt = metadata.page_table
        runner_ids = getattr(self, "runner_ids", None)
        if (
            not pt.is_contiguous()
            or pt.dtype != torch.int32
            or pt.shape[0] != forward_batch.req_pool_indices.shape[0]
            or (runner_ids is not None and runner_ids.is_translating)
            or getattr(self, "_draft_kv_ring", None) is not None
        ):
            return None
        return pt

    def _get_page_table_batch(
        self, forward_batch: ForwardBatch, num_pages: int
    ) -> torch.Tensor:
        if (
            self._page_table_fb is not forward_batch
            or self._page_table_batch is None
            or self._page_table_pages != num_pages
        ):
            reusable = self._reusable_trtllm_page_table(forward_batch)
            if reusable is not None and reusable.shape[1] == num_pages:
                self._page_table_batch = reusable
            else:
                max_cols = num_pages * _DSA_INDEX_PAGE
                self._page_table_batch = (
                    self.req_to_token[:, :max_cols:_DSA_INDEX_PAGE][
                        forward_batch.req_pool_indices
                    ]
                    // _DSA_INDEX_PAGE
                ).to(torch.int32)
            self._page_table_fb = forward_batch
            self._page_table_pages = num_pages
            self._sparse_chunk_cache.clear()
        return self._page_table_batch

    def _get_sparse_chunk_metadata(
        self,
        forward_batch: ForwardBatch,
        rows: Mistral5DsaRows,
        page_table_batch: torch.Tensor,
        start: int,
        end: int,
        width: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
    ]:
        """Compute and cache per-chunk DeepGEMM/top-k metadata across DSA layers."""
        key = (start, end, width)
        cached = self._sparse_chunk_cache.get(key)
        if cached is not None:
            return cached
        import deep_gemm

        context_lens = rows.context_lens[start:end].clamp(min=0).contiguous()
        ctx_2d = (
            context_lens
            if context_lens.dtype == torch.int32
            else context_lens.to(torch.int32)
        ).view(-1, 1)
        sched = deep_gemm.get_paged_mqa_logits_metadata(
            ctx_2d, _DSA_INDEX_PAGE, self.num_sms
        )
        if rows.identity_requests:
            page_table_chunk = (
                page_table_batch
                if (start == 0 and end == page_table_batch.shape[0])
                else page_table_batch[start:end]
            )
            r_idx = (
                forward_batch.req_pool_indices
                if (start == 0 and end == forward_batch.req_pool_indices.shape[0])
                else forward_batch.req_pool_indices[start:end]
            )
            row_to_batch = (
                r_idx if r_idx.dtype == torch.int32 else r_idx.to(torch.int32)
            )
        else:
            requests = rows.requests[start:end]
            page_table_chunk = page_table_batch[requests].contiguous()
            row_to_batch = forward_batch.req_pool_indices[requests].to(torch.int32)
        clamped_seq_lens = context_lens.clamp(max=self.index_topk)
        topk_plan: Optional[torch.Tensor] = None
        if self._use_topk_v2 and context_lens.is_cuda:
            try:
                from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2

                topk_plan = plan_topk_v2(context_lens)
            except Exception as exc:
                logger.warning(
                    "Disabling topk_transform_paged_v2 for Mistral 5 DSA (%s); "
                    "falling back to flashinfer.top_k_page_table_transform.",
                    exc,
                )
                self._use_topk_v2 = False
        entry = (
            context_lens,
            ctx_2d,
            sched,
            page_table_chunk,
            row_to_batch,
            clamped_seq_lens,
            topk_plan,
        )
        self._sparse_chunk_cache[key] = entry
        return entry

    def _read_kv_buffers(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self, "kv_layers"):
            return self.kv_layers.read(layer_id).kv()
        return self._kv_pool.get_kv_buffer(layer_id)

    def _get_sparse_kv_counter_buffer(
        self, device: torch.device, num_q_heads: int, batch_size: int
    ) -> torch.Tensor:
        """Return a reusable zero-initialized multi-CTA KV counter buffer.

        Decode/verify CUDA graphs always bind the persistent
        ``self._multi_ctas_kv_counter_buffer`` (stable address, zero memset);
        larger sparse-prefill chunks grow and reuse a separate cached buffer.
        """
        from sglang.srt.layers.attention.trtllm_mla_backend import (
            _multi_ctas_kv_counter_bytes,
        )

        required = _multi_ctas_kv_counter_bytes(device, num_q_heads, batch_size)
        base = getattr(self, "_multi_ctas_kv_counter_buffer", None)
        if base is not None and base.numel() >= required:
            return base
        cached = self._sparse_prefill_counter_buffer
        if cached is None or cached.numel() < required:
            cached = torch.zeros(required, dtype=torch.uint8, device=device)
            self._sparse_prefill_counter_buffer = cached
        return cached

    def _run_dense_prefix_extend(
        self,
        plan: _DensePrefixPlan,
        q: torch.Tensor,
        layer: RadixAttention,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        """Execute exact dense causal TRT-LLM prefill for the ``<= index_topk``
        prefix rows of a sparse extend batch, writing directly into ``out``."""
        import flashinfer

        num_heads, head_dim = layer.tp_q_head_num, layer.head_dim
        if self.is_fp8_kv:
            # Dequantized BF16 workspace: scale is simply layer.scaling, 1.0.
            bmm1_scale, bmm2_scale = layer.scaling, 1.0
        else:
            bmm1_scale, bmm2_scale = self._get_bmm_scales(layer, 1.0)
        if plan.dense_slice is not None:
            ds, de = plan.dense_slice
            q_dense = q[ds:de].contiguous()
            out_dense = out[ds:de].view(de - ds, num_heads, head_dim)
            dense_idx = None
        else:
            dense_idx = plan.dense_row_indices
            if dense_idx is None:
                raise RuntimeError(
                    "Non-contiguous dense prefix plan missing dense_row_indices."
                )
            q_dense = q[dense_idx].contiguous()
            out_dense = torch.empty_like(q_dense)

        k_hnd = k_cache.view(-1, 1, self.page_size, head_dim)
        v_hnd = v_cache.view(-1, 1, self.page_size, head_dim)
        multi_ctas_kv_counter = self._get_sparse_kv_counter_buffer(
            q.device, num_heads, plan.batch_size
        )
        flashinfer.prefill.trtllm_batch_context_with_kv_cache(
            query=q_dense,
            kv_cache=(k_hnd, v_hnd),
            workspace_buffer=self.workspace_buffer,
            block_tables=plan.page_table,
            seq_lens=plan.cache_seqlens,
            max_q_len=plan.max_q_len,
            max_kv_len=plan.max_kv_len,
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
            batch_size=plan.batch_size,
            cum_seq_lens_q=plan.cu_seqlens_q,
            cum_seq_lens_kv=plan.cu_seqlens_k,
            window_left=layer.sliding_window_size,
            multi_ctas_kv_counter_buffer=multi_ctas_kv_counter,
            out=out_dense,
            out_dtype=q.dtype,
            causal=True,
        )

        if dense_idx is not None:
            out[dense_idx] = out_dense.reshape(plan.total_dense_q, -1)

    def _sparse_attention(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        index_q_fp8: torch.Tensor,
        index_weights: torch.Tensor,
        rows: Mistral5DsaRows,
        *,
        score_width: Optional[int] = None,
        use_fp8_ws: bool = False,
    ) -> torch.Tensor:
        from flashinfer import top_k_page_table_transform

        num_rows = q.shape[0]
        num_heads, head_dim = layer.tp_q_head_num, layer.head_dim
        out_dtype = q.dtype
        if num_rows == 0:
            return q.new_empty((0, num_heads * head_dim), dtype=out_dtype)
        q = q.reshape(num_rows, num_heads, head_dim)
        k_cache, v_cache = self._read_kv_buffers(layer.layer_id)
        layer_idx = self.full_layer_to_idx[layer.layer_id]
        ws_plan = (
            self._fp8_sparse_extend_plan if (self.is_fp8_kv and use_fp8_ws) else None
        )
        if ws_plan is not None:
            assert self.kv_scales is not None
            ws_k, ws_v = gather_dequant_fp8_kv_block128(
                k_cache,
                v_cache,
                self.kv_scales[layer_idx],
                ws_plan.ws_slots,
                out_dtype=out_dtype,
            )
            attn_k, attn_v = ws_k, ws_v
            use_direct_fp8 = False
            src_page_table = ws_plan.ws_req_to_token
        else:
            attn_k, attn_v = k_cache, v_cache
            use_direct_fp8 = self.is_fp8_kv
            src_page_table = self.req_to_token

        use_trtllm_call = self._use_trtllm_sparse and not use_direct_fp8
        if use_trtllm_call:
            from flashinfer.decode import trtllm_batch_decode_with_kv_cache

            kv_cache = (
                attn_k.view(-1, 1, 1, head_dim),
                attn_v.view(-1, 1, 1, head_dim),
            )
            if self.is_fp8_kv:
                # Dequantized BF16 workspace: scale is simply layer.scaling, 1.0.
                bmm1_scale, bmm2_scale = layer.scaling, 1.0
            else:
                bmm1_scale, bmm2_scale = self._get_bmm_scales(layer, 1.0)
        layer_id = layer.layer_id
        layer_scales = self.kv_scales[layer_idx] if use_direct_fp8 else None
        topk = self.index_topk
        width = self.score_width if score_width is None else score_width
        if score_width is None:
            reusable_pt = self._reusable_trtllm_page_table(forward_batch)
            if reusable_pt is not None:
                width = min(width, reusable_pt.shape[1] * _DSA_INDEX_PAGE)
        num_pages = -(-width // _DSA_INDEX_PAGE)
        page_table_batch = self._get_page_table_batch(forward_batch, num_pages)

        out = torch.empty(
            num_rows, num_heads * head_dim, dtype=out_dtype, device=q.device
        )
        if self._contiguous_extend_groups and rows is self.extend_rows:
            import deep_gemm

            if self._dense_prefix_plan is not None:
                self._run_dense_prefix_extend(
                    self._dense_prefix_plan, q, layer, attn_k, attn_v, out
                )

            kv_packed = self._kv_pool.get_index_k_packed_buffer(layer_id)
            pt_v2 = ws_plan.ws_req_to_token if ws_plan is not None else page_table_batch
            pt_page_size = 1 if ws_plan is not None else _DSA_INDEX_PAGE
            for grp in self._contiguous_extend_groups:
                k_fp8, k_scale = gather_paged_index_k(
                    kv_packed,
                    grp.kv_slots,
                    head_dim=self.index_head_dim,
                    page_size=_DSA_INDEX_PAGE,
                    pad_align=4,
                )
                grp_q = grp.q_end - grp.q_start
                chunk = max(1, min(grp_q, _SCORE_CHUNK_BYTES // (4 * grp.padded_kv)))
                for s in range(0, grp_q, chunk):
                    e = min(grp_q, s + chunk)
                    qs, qe = grp.q_start + s, grp.q_start + e
                    q_pad, w_pad = _pad_heads_for_deepgemm(
                        index_q_fp8[qs:qe], index_weights[qs:qe]
                    )
                    scores = deep_gemm.fp8_mqa_logits(
                        q_pad.contiguous(),
                        (k_fp8, k_scale),
                        w_pad.to(torch.float32).contiguous(),
                        grp.ks[s:e],
                        grp.ke[s:e],
                        clean_logits=False,
                    )
                    fb_r2b = (
                        grp.requests[s:e]
                        if ws_plan is not None
                        else grp.req_pool_rows[s:e]
                    )
                    slots = self._topk_transform_packed(
                        scores,
                        grp.context_lens[s:e],
                        grp.ks[s:e],
                        pt_v2,
                        pt_page_size,
                        grp.requests[s:e],
                        src_page_table,
                        fb_r2b,
                    )
                    if use_trtllm_call:
                        trtllm_batch_decode_with_kv_cache(
                            query=q[qs:qe],
                            kv_cache=kv_cache,
                            workspace_buffer=self.workspace_buffer,
                            block_tables=torch.stack([slots, slots], dim=1),
                            seq_lens=grp.clamped_seq_lens[s:e],
                            max_seq_len=topk,
                            bmm1_scale=bmm1_scale,
                            bmm2_scale=bmm2_scale,
                            out=out[qs:qe].view(e - s, num_heads, head_dim),
                            out_dtype=out_dtype,
                            kv_layout="HND",
                            backend="trtllm-gen",
                            uses_shared_paged_kv_idx=False,
                            multi_ctas_kv_counter_buffer=self._get_sparse_kv_counter_buffer(
                                q.device, num_heads, e - s
                            ),
                            sparse_top_k=topk,
                        )
                    else:
                        o = sparse_mqa_prefill_triton(
                            q[qs:qe],
                            attn_k,
                            attn_v,
                            slots,
                            sm_scale=layer.scaling,
                            topk_length=grp.clamped_seq_lens[s:e],
                            kv_scales=layer_scales,
                        )
                        out[qs:qe] = o.reshape(e - s, -1)
            return out

        chunk = max(1, min(num_rows, _SCORE_CHUNK_BYTES // (4 * width)))
        for start in range(0, num_rows, chunk):
            end = min(num_rows, start + chunk)
            (
                context_lens,
                ctx_2d,
                sched,
                page_table_chunk,
                cached_row_to_batch,
                clamped_seq_lens,
                topk_plan,
            ) = self._get_sparse_chunk_metadata(
                forward_batch, rows, page_table_batch, start, end, width
            )
            row_to_batch = (
                rows.requests[start:end] if ws_plan is not None else cached_row_to_batch
            )
            scores = self._compute_scores_paged(
                layer_id,
                index_q_fp8[start:end],
                index_weights[start:end],
                page_table_chunk,
                ctx_2d,
                sched,
                width,
            )
            if (
                topk_plan is not None
                and ws_plan is None
                and scores.stride(0) % 4 == 0
                and scores.stride(1) == 1
            ):
                from sglang.kernels.ops.attention.dsv4.topk import (
                    topk_transform_paged_v2,
                )

                slots = scores.new_empty((scores.shape[0], topk), dtype=torch.int32)
                topk_transform_paged_v2(
                    scores,
                    context_lens,
                    page_table_chunk,
                    slots,
                    _DSA_INDEX_PAGE,
                    topk_plan,
                )
            else:
                slots = top_k_page_table_transform(
                    scores,
                    src_page_table,
                    context_lens,
                    topk,
                    row_to_batch=row_to_batch,
                    dsa_graph_safe=True,
                )
            if use_trtllm_call:
                trtllm_batch_decode_with_kv_cache(
                    query=q[start:end],
                    kv_cache=kv_cache,
                    workspace_buffer=self.workspace_buffer,
                    block_tables=torch.stack([slots, slots], dim=1),
                    seq_lens=clamped_seq_lens,
                    max_seq_len=topk,
                    bmm1_scale=bmm1_scale,
                    bmm2_scale=bmm2_scale,
                    out=out[start:end].view(end - start, num_heads, head_dim),
                    out_dtype=out_dtype,
                    kv_layout="HND",
                    backend="trtllm-gen",
                    uses_shared_paged_kv_idx=False,
                    multi_ctas_kv_counter_buffer=self._get_sparse_kv_counter_buffer(
                        q.device, num_heads, end - start
                    ),
                    sparse_top_k=topk,
                )
            else:
                o = sparse_mqa_prefill_triton(
                    q[start:end],
                    attn_k,
                    attn_v,
                    slots,
                    sm_scale=layer.scaling,
                    topk_length=clamped_seq_lens,
                    kv_scales=layer_scales,
                )
                out[start:end] = o.reshape(end - start, -1)
        return out


class Mistral5DsaAttnBackend(_Mistral5DsaMixin, TRTLLMHAAttnBackend):
    """Blackwell TRT-LLM MQA backend with multi-head FP8 DSA indexer and top-k selection."""

    _use_trtllm_sparse: bool = True

    def __init__(self, model_runner: ModelRunner):
        super().__init__(model_runner)
        self._init_dsa_state(model_runner)

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        super().init_forward_metadata_in_graph(forward_batch)
        self._reset_page_table_cache()

    def init_forward_metadata_capture_cuda_graph(self, *args, **kwargs):
        self._reset_page_table_cache()
        return super().init_forward_metadata_capture_cuda_graph(*args, **kwargs)

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        super().init_forward_metadata(forward_batch)
        self._init_dsa_extend_metadata(forward_batch)

    def fused_kv_write_target(self, layer: RadixAttention, forward_batch: ForwardBatch):
        if self.is_fp8_kv:
            return None
        return super().fused_kv_write_target(layer, forward_batch)

    def _dense_extend_fp8(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        num_rows = q.shape[0]
        num_heads, head_dim = layer.tp_q_head_num, layer.head_dim
        if num_rows == 0 or self._fp8_dense_extend_plan is None:
            return q.new_empty((num_rows, num_heads * head_dim))
        plan = self._fp8_dense_extend_plan
        k_cache, v_cache = self._read_kv_buffers(layer.layer_id)
        layer_idx = self.full_layer_to_idx[layer.layer_id]
        assert self.kv_scales is not None
        ws_k, ws_v = gather_dequant_fp8_kv_block128(
            k_cache,
            v_cache,
            self.kv_scales[layer_idx],
            plan.ws_slots,
            out_dtype=q.dtype,
        )
        metadata = self.forward_metadata
        q_3d = q.reshape(-1, num_heads, head_dim)
        import flashinfer

        ws_max_kv_len = plan.ws_page_table.shape[1] * self.page_size
        if self.use_fmha_v2:
            ws_k_nhd = ws_k.view(plan.total_pages, self.page_size, 1, head_dim)
            ws_v_nhd = ws_v.view(plan.total_pages, self.page_size, 1, head_dim)
            paged_kv = torch.stack([ws_k_nhd, ws_v_nhd], dim=1)
            o = flashinfer.prefill.trtllm_fmha_v2_prefill(
                (q_3d.contiguous(), paged_kv),
                input_layout="Q_PAGED_KV_NHD",
                workspace_buffer=self.fmha_v2_workspace_buffer,
                seq_lens=metadata.cache_seqlens_int32,
                max_q_len=metadata.max_seq_len_q,
                max_kv_len=ws_max_kv_len,
                bmm1_scale=layer.scaling,
                bmm2_scale=1.0,
                batch_size=forward_batch.batch_size,
                cum_seq_lens_q=metadata.cu_seqlens_q,
                cum_seq_lens_kv=metadata.cu_seqlens_k,
                block_tables=plan.ws_page_table,
                out_dtype=q.dtype,
                mask_mode="causal",
                window_left=layer.sliding_window_size,
            )
        else:
            from sglang.srt.layers.attention.trtllm_mha_backend import (
                grow_multi_ctas_kv_counter_buffer_if_needed,
            )

            ws_k_hnd = ws_k.view(plan.total_pages, 1, self.page_size, head_dim)
            ws_v_hnd = ws_v.view(plan.total_pages, 1, self.page_size, head_dim)
            multi_ctas_kv_counter = grow_multi_ctas_kv_counter_buffer_if_needed(
                buffer=self._multi_ctas_kv_counter_buffer,
                device=q_3d.device,
                num_q_heads=num_heads,
                batch_size=forward_batch.batch_size,
            )
            o = flashinfer.prefill.trtllm_batch_context_with_kv_cache(
                query=q_3d,
                kv_cache=(ws_k_hnd, ws_v_hnd),
                workspace_buffer=self.workspace_buffer,
                block_tables=plan.ws_page_table,
                seq_lens=metadata.cache_seqlens_int32,
                max_q_len=metadata.max_seq_len_q,
                max_kv_len=ws_max_kv_len,
                bmm1_scale=layer.scaling,
                bmm2_scale=1.0,
                batch_size=forward_batch.batch_size,
                cum_seq_lens_q=metadata.cu_seqlens_q,
                cum_seq_lens_kv=metadata.cu_seqlens_k,
                window_left=layer.sliding_window_size,
                multi_ctas_kv_counter_buffer=multi_ctas_kv_counter,
                out_dtype=q.dtype,
                causal=True,
            )
        return o.reshape(-1, num_heads * head_dim)

    def _store_kv_and_index(
        self,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        k: torch.Tensor,
        v: torch.Tensor,
        index_k_fp8: Optional[torch.Tensor] = None,
        index_k_scale: Optional[torch.Tensor] = None,
        *,
        index_k_raw: Optional[torch.Tensor] = None,
        index_k_norm_weight: Optional[torch.Tensor] = None,
        index_k_norm_bias: Optional[torch.Tensor] = None,
        index_k_norm_eps: float = 1e-6,
    ) -> None:
        if self.is_fp8_kv:
            k_cache, v_cache = self._read_kv_buffers(layer.layer_id)
            layer_idx = self.full_layer_to_idx[layer.layer_id]
            assert self.kv_scales is not None
            fused_store_fp8_kv_block128(
                k,
                v,
                forward_batch.out_cache_loc,
                k_cache,
                v_cache,
                self.kv_scales[layer_idx],
                scale_floor=self.fp8_kv_scale_floor,
            )
        else:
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
        self._store_index_k(
            layer.layer_id,
            forward_batch.out_cache_loc,
            index_k_fp8,
            index_k_scale,
            index_k_raw=index_k_raw,
            index_k_norm_weight=index_k_norm_weight,
            index_k_norm_bias=index_k_norm_bias,
            index_k_norm_eps=index_k_norm_eps,
        )

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        *,
        dsa_index_q_fp8: Optional[torch.Tensor] = None,
        dsa_index_weights: Optional[torch.Tensor] = None,
        dsa_index_k_fp8: Optional[torch.Tensor] = None,
        dsa_index_k_scale: Optional[torch.Tensor] = None,
        dsa_index_k_raw: Optional[torch.Tensor] = None,
        dsa_index_k_norm_weight: Optional[torch.Tensor] = None,
        dsa_index_k_norm_bias: Optional[torch.Tensor] = None,
        dsa_index_k_norm_eps: float = 1e-6,
        **kwargs,
    ) -> torch.Tensor:
        if dsa_index_q_fp8 is None:
            if self.is_fp8_kv:
                raise NotImplementedError(
                    "Mistral 5 block-128 FP8 KV cache requires DSA indexer inputs."
                )
            return super().forward_decode(q, k, v, layer, forward_batch, save_kv_cache)
        if save_kv_cache:
            self._store_kv_and_index(
                layer,
                forward_batch,
                k,
                v,
                dsa_index_k_fp8,
                dsa_index_k_scale,
                index_k_raw=dsa_index_k_raw,
                index_k_norm_weight=dsa_index_k_norm_weight,
                index_k_norm_bias=dsa_index_k_norm_bias,
                index_k_norm_eps=dsa_index_k_norm_eps,
            )
        return self._sparse_attention(
            q,
            layer,
            forward_batch,
            dsa_index_q_fp8,
            dsa_index_weights,
            self._decode_rows(forward_batch),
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
        dsa_index_q_fp8: Optional[torch.Tensor] = None,
        dsa_index_weights: Optional[torch.Tensor] = None,
        dsa_index_k_fp8: Optional[torch.Tensor] = None,
        dsa_index_k_scale: Optional[torch.Tensor] = None,
        dsa_index_k_raw: Optional[torch.Tensor] = None,
        dsa_index_k_norm_weight: Optional[torch.Tensor] = None,
        dsa_index_k_norm_bias: Optional[torch.Tensor] = None,
        dsa_index_k_norm_eps: float = 1e-6,
        **kwargs,
    ) -> torch.Tensor:
        if dsa_index_q_fp8 is None:
            if self.is_fp8_kv:
                raise NotImplementedError(
                    "Mistral 5 block-128 FP8 KV cache requires DSA indexer inputs."
                )
            return super().forward_extend(q, k, v, layer, forward_batch, save_kv_cache)
        (
            dsa_index_q_fp8,
            dsa_index_weights,
            dsa_index_k_fp8,
            dsa_index_k_scale,
            dsa_index_k_raw,
        ) = self._slice_dsa_inputs(
            q.shape[0],
            dsa_index_q_fp8,
            dsa_index_weights,
            dsa_index_k_fp8,
            dsa_index_k_scale,
            dsa_index_k_raw,
        )
        if forward_batch.forward_mode.is_target_verify():
            if save_kv_cache:
                self._store_kv_and_index(
                    layer,
                    forward_batch,
                    k,
                    v,
                    dsa_index_k_fp8,
                    dsa_index_k_scale,
                    index_k_raw=dsa_index_k_raw,
                    index_k_norm_weight=dsa_index_k_norm_weight,
                    index_k_norm_bias=dsa_index_k_norm_bias,
                    index_k_norm_eps=dsa_index_k_norm_eps,
                )
            return self._sparse_attention(
                q,
                layer,
                forward_batch,
                dsa_index_q_fp8,
                dsa_index_weights,
                self._verify_rows(forward_batch, q.shape[0]),
            )
        if not self.extend_is_sparse:
            # Every causal row sees <= index_topk keys: dense attention is exact.
            if self.is_fp8_kv:
                if save_kv_cache:
                    self._store_kv_and_index(
                        layer,
                        forward_batch,
                        k,
                        v,
                        dsa_index_k_fp8,
                        dsa_index_k_scale,
                        index_k_raw=dsa_index_k_raw,
                        index_k_norm_weight=dsa_index_k_norm_weight,
                        index_k_norm_bias=dsa_index_k_norm_bias,
                        index_k_norm_eps=dsa_index_k_norm_eps,
                    )
                return self._dense_extend_fp8(q, layer, forward_batch)
            if save_kv_cache:
                self._store_index_k(
                    layer.layer_id,
                    forward_batch.out_cache_loc,
                    dsa_index_k_fp8,
                    dsa_index_k_scale,
                    index_k_raw=dsa_index_k_raw,
                    index_k_norm_weight=dsa_index_k_norm_weight,
                    index_k_norm_bias=dsa_index_k_norm_bias,
                    index_k_norm_eps=dsa_index_k_norm_eps,
                )
            return super().forward_extend(q, k, v, layer, forward_batch, save_kv_cache)
        if save_kv_cache:
            self._store_kv_and_index(
                layer,
                forward_batch,
                k,
                v,
                dsa_index_k_fp8,
                dsa_index_k_scale,
                index_k_raw=dsa_index_k_raw,
                index_k_norm_weight=dsa_index_k_norm_weight,
                index_k_norm_bias=dsa_index_k_norm_bias,
                index_k_norm_eps=dsa_index_k_norm_eps,
            )
        return self._sparse_attention(
            q,
            layer,
            forward_batch,
            dsa_index_q_fp8,
            dsa_index_weights,
            self.extend_rows,
            score_width=self.extend_score_width,
            use_fp8_ws=True,
        )


class Mistral5DsaTritonBackend(_Mistral5DsaMixin, AttentionBackend):
    """Non-TRTLLM (e.g. SM90/H200 flashinfer/fa3) Mistral 5 DSA fallback using
    ``sparse_mqa_prefill_triton`` for >index_topk sparse attention."""

    _use_trtllm_sparse: bool = False

    def __init__(self, model_runner: ModelRunner, dense_backend: AttentionBackend):
        self._dense_backend = dense_backend
        self.device = model_runner.device
        self._init_dsa_state(model_runner)

    def __getattr__(self, name: str):
        return getattr(self._dense_backend, name)

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        self._dense_backend.init_forward_metadata_in_graph(forward_batch)
        self._reset_page_table_cache()

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        self._dense_backend.init_forward_metadata(forward_batch)
        self._init_dsa_extend_metadata(forward_batch)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        return self._dense_backend.init_cuda_graph_state(max_bs, max_num_tokens)

    def init_forward_metadata_capture_cuda_graph(self, *args, **kwargs):
        self._reset_page_table_cache()
        return self._dense_backend.init_forward_metadata_capture_cuda_graph(
            *args, **kwargs
        )

    def init_forward_metadata_replay_cuda_graph(self, *args, **kwargs):
        return self._dense_backend.init_forward_metadata_replay_cuda_graph(
            *args, **kwargs
        )

    def get_cuda_graph_seq_len_fill_value(self):
        return self._dense_backend.get_cuda_graph_seq_len_fill_value()

    def _dense_extend_fp8_triton(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        num_rows = q.shape[0]
        num_heads, head_dim = layer.tp_q_head_num, layer.head_dim
        if num_rows == 0 or self.extend_max_len == 0 or self.extend_rows is None:
            return q.new_empty((num_rows, num_heads * head_dim))
        k_cache, v_cache = self._read_kv_buffers(layer.layer_id)
        layer_idx = self.full_layer_to_idx[layer.layer_id]
        assert self.kv_scales is not None
        req_indices = forward_batch.req_pool_indices[self.extend_rows.requests].long()
        slots = self.req_to_token[req_indices, : self.extend_max_len].contiguous()
        o = sparse_mqa_prefill_triton(
            q.reshape(num_rows, num_heads, head_dim),
            k_cache,
            v_cache,
            slots,
            sm_scale=layer.scaling,
            topk_length=self.extend_rows.context_lens,
            kv_scales=self.kv_scales[layer_idx],
        )
        return o.reshape(num_rows, num_heads * head_dim)

    def _store_kv_and_index(
        self,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        k: torch.Tensor,
        v: torch.Tensor,
        index_k_fp8: Optional[torch.Tensor] = None,
        index_k_scale: Optional[torch.Tensor] = None,
        *,
        index_k_raw: Optional[torch.Tensor] = None,
        index_k_norm_weight: Optional[torch.Tensor] = None,
        index_k_norm_bias: Optional[torch.Tensor] = None,
        index_k_norm_eps: float = 1e-6,
    ) -> None:
        if self.is_fp8_kv:
            k_cache, v_cache = self._read_kv_buffers(layer.layer_id)
            layer_idx = self.full_layer_to_idx[layer.layer_id]
            assert self.kv_scales is not None
            fused_store_fp8_kv_block128(
                k,
                v,
                forward_batch.out_cache_loc,
                k_cache,
                v_cache,
                self.kv_scales[layer_idx],
                scale_floor=self.fp8_kv_scale_floor,
            )
        else:
            self._kv_pool.set_kv_buffer(layer, forward_batch.out_cache_loc, k, v)
        self._store_index_k(
            layer.layer_id,
            forward_batch.out_cache_loc,
            index_k_fp8,
            index_k_scale,
            index_k_raw=index_k_raw,
            index_k_norm_weight=index_k_norm_weight,
            index_k_norm_bias=index_k_norm_bias,
            index_k_norm_eps=index_k_norm_eps,
        )

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        *,
        dsa_index_q_fp8: Optional[torch.Tensor] = None,
        dsa_index_weights: Optional[torch.Tensor] = None,
        dsa_index_k_fp8: Optional[torch.Tensor] = None,
        dsa_index_k_scale: Optional[torch.Tensor] = None,
        dsa_index_k_raw: Optional[torch.Tensor] = None,
        dsa_index_k_norm_weight: Optional[torch.Tensor] = None,
        dsa_index_k_norm_bias: Optional[torch.Tensor] = None,
        dsa_index_k_norm_eps: float = 1e-6,
        **kwargs,
    ) -> torch.Tensor:
        if dsa_index_q_fp8 is None:
            if self.is_fp8_kv:
                raise NotImplementedError(
                    "Mistral 5 block-128 FP8 KV cache requires DSA indexer inputs."
                )
            return self._dense_backend.forward_decode(
                q, k, v, layer, forward_batch, save_kv_cache
            )
        if save_kv_cache:
            self._store_kv_and_index(
                layer,
                forward_batch,
                k,
                v,
                dsa_index_k_fp8,
                dsa_index_k_scale,
                index_k_raw=dsa_index_k_raw,
                index_k_norm_weight=dsa_index_k_norm_weight,
                index_k_norm_bias=dsa_index_k_norm_bias,
                index_k_norm_eps=dsa_index_k_norm_eps,
            )
        return self._sparse_attention(
            q,
            layer,
            forward_batch,
            dsa_index_q_fp8,
            dsa_index_weights,
            self._decode_rows(forward_batch),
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
        dsa_index_q_fp8: Optional[torch.Tensor] = None,
        dsa_index_weights: Optional[torch.Tensor] = None,
        dsa_index_k_fp8: Optional[torch.Tensor] = None,
        dsa_index_k_scale: Optional[torch.Tensor] = None,
        dsa_index_k_raw: Optional[torch.Tensor] = None,
        dsa_index_k_norm_weight: Optional[torch.Tensor] = None,
        dsa_index_k_norm_bias: Optional[torch.Tensor] = None,
        dsa_index_k_norm_eps: float = 1e-6,
        **kwargs,
    ) -> torch.Tensor:
        if dsa_index_q_fp8 is None:
            if self.is_fp8_kv:
                raise NotImplementedError(
                    "Mistral 5 block-128 FP8 KV cache requires DSA indexer inputs."
                )
            return self._dense_backend.forward_extend(
                q, k, v, layer, forward_batch, save_kv_cache
            )
        (
            dsa_index_q_fp8,
            dsa_index_weights,
            dsa_index_k_fp8,
            dsa_index_k_scale,
            dsa_index_k_raw,
        ) = self._slice_dsa_inputs(
            q.shape[0],
            dsa_index_q_fp8,
            dsa_index_weights,
            dsa_index_k_fp8,
            dsa_index_k_scale,
            dsa_index_k_raw,
        )
        if forward_batch.forward_mode.is_target_verify():
            if save_kv_cache:
                self._store_kv_and_index(
                    layer,
                    forward_batch,
                    k,
                    v,
                    dsa_index_k_fp8,
                    dsa_index_k_scale,
                    index_k_raw=dsa_index_k_raw,
                    index_k_norm_weight=dsa_index_k_norm_weight,
                    index_k_norm_bias=dsa_index_k_norm_bias,
                    index_k_norm_eps=dsa_index_k_norm_eps,
                )
            return self._sparse_attention(
                q,
                layer,
                forward_batch,
                dsa_index_q_fp8,
                dsa_index_weights,
                self._verify_rows(forward_batch, q.shape[0]),
            )
        if not self.extend_is_sparse:
            if self.is_fp8_kv:
                if save_kv_cache:
                    self._store_kv_and_index(
                        layer,
                        forward_batch,
                        k,
                        v,
                        dsa_index_k_fp8,
                        dsa_index_k_scale,
                        index_k_raw=dsa_index_k_raw,
                        index_k_norm_weight=dsa_index_k_norm_weight,
                        index_k_norm_bias=dsa_index_k_norm_bias,
                        index_k_norm_eps=dsa_index_k_norm_eps,
                    )
                return self._dense_extend_fp8_triton(q, layer, forward_batch)
            if save_kv_cache:
                self._store_index_k(
                    layer.layer_id,
                    forward_batch.out_cache_loc,
                    dsa_index_k_fp8,
                    dsa_index_k_scale,
                    index_k_raw=dsa_index_k_raw,
                    index_k_norm_weight=dsa_index_k_norm_weight,
                    index_k_norm_bias=dsa_index_k_norm_bias,
                    index_k_norm_eps=dsa_index_k_norm_eps,
                )
            return self._dense_backend.forward_extend(
                q, k, v, layer, forward_batch, save_kv_cache
            )
        if save_kv_cache:
            self._store_kv_and_index(
                layer,
                forward_batch,
                k,
                v,
                dsa_index_k_fp8,
                dsa_index_k_scale,
                index_k_raw=dsa_index_k_raw,
                index_k_norm_weight=dsa_index_k_norm_weight,
                index_k_norm_bias=dsa_index_k_norm_bias,
                index_k_norm_eps=dsa_index_k_norm_eps,
            )
        return self._sparse_attention(
            q,
            layer,
            forward_batch,
            dsa_index_q_fp8,
            dsa_index_weights,
            self.extend_rows,
            score_width=self.extend_score_width,
            use_fp8_ws=True,
        )
