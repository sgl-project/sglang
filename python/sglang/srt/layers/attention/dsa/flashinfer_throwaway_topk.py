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
"""SM100+ FlashInfer MQA Throwaway TopK wrappers for ML5 (PrimsTS) and DSv4.1 (CuTeDSL)."""

from __future__ import annotations

import functools
import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.srt.environ import envs
from sglang.srt.utils.common import ceil_align

logger = logging.getLogger(__name__)

# FlashInfer Throwaway TopK hard limits (from flashinfer/attn_scores/mqa_topk.py).
_PRIMSTS_MAX_QUERY_ROWS = 8192
_PRIMSTS_MAX_KEYS = 1 << 20
_PRIMSTS_MAX_DECODE_BS = 256
_PRIMSTS_MAX_NEXT_N = 8
_MXFP4_K_ROW_ALIGN = 256
_CANDIDATE_CAPACITY = 2048


@functools.cache
def is_sm100_plus() -> bool:
    """SM100+ (Blackwell) only. Never run throwaway MQA TopK on <SM100."""
    return current_arch().is_sm_at_least(10)


@functools.cache
def has_flashinfer_mqa_topk() -> bool:
    if not is_sm100_plus():
        return False
    try:
        from flashinfer.attn_scores import FP8MQATopKWrapper  # noqa: F401
    except (ImportError, OSError):
        return False
    return True


@functools.cache
def has_flashinfer_paged_mqa_topk() -> bool:
    if not is_sm100_plus():
        return False
    try:
        from flashinfer.attn_scores import FP8PagedMQATopKWrapper  # noqa: F401
    except (ImportError, OSError):
        return False
    return True


def throwaway_topk_enabled() -> bool:
    return is_sm100_plus() and envs.SGLANG_OPT_FLASHINFER_THROWAWAY_TOPK.get()


def can_use_ml5_throwaway_primsts() -> bool:
    return (
        throwaway_topk_enabled()
        and has_flashinfer_mqa_topk()
        and has_flashinfer_paged_mqa_topk()
    )


def can_use_dsv41_throwaway_prefill() -> bool:
    return throwaway_topk_enabled() and has_flashinfer_mqa_topk()


def _q_row_align(num_heads: int) -> int:
    return max(256 // num_heads, 8 if num_heads == 32 else 1)


def _pad_heads_for_deepgemm(
    q_fp8: torch.Tensor, weights: torch.Tensor, target_heads: int = 32
) -> Tuple[torch.Tensor, torch.Tensor]:
    heads = q_fp8.shape[1]
    if heads >= target_heads:
        return q_fp8, weights
    pad_h = target_heads - heads
    q_pad = F.pad(q_fp8, (0, 0, 0, pad_h))
    w_pad = F.pad(weights, (0, pad_h))
    return q_pad.contiguous(), w_pad.contiguous()


def _pack_page_slots(
    positions: torch.Tensor,
    requests: torch.Tensor,
    page_table: torch.Tensor,
    page_size: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Convert request-local key indices [Q, K] (-1 padded) to physical pool slots."""
    valid = positions >= 0
    pos = positions.clamp_min(0)
    page_idx = pos // page_size
    page_off = pos % page_size
    phys_page = page_table[requests[:, None], page_idx]
    slots = phys_page * page_size + page_off
    out.copy_(torch.where(valid, slots, -1).to(torch.int32))
    return out


class ML5ThrowawayTopK:
    """Cached SM100+ PrimsTS throwaway TopK wrappers for ML5 FP8 indexer."""

    def __init__(self, num_heads: int = 8, top_k: int = 2048, page_size: int = 64):
        if not is_sm100_plus():
            raise RuntimeError("ML5ThrowawayTopK requires SM100+ (Blackwell).")
        self.num_heads = num_heads
        self.top_k = top_k
        self.page_size = page_size
        self._prefill_wrappers: Dict[tuple, object] = {}
        self._paged_wrappers: Dict[tuple, object] = {}
        self._active_paged_wrapper: Optional[object] = None
        self._active_paged_shape: Optional[Tuple[int, int]] = None

    def _get_prefill_wrapper(
        self,
        *,
        device: torch.device,
        max_context_length: int,
        max_chunk_size: int,
        max_batch_size: int,
        deterministic: bool,
        sort: bool,
    ):
        from flashinfer.attn_scores import FP8MQATopKWrapper

        # Round capacities up to powers of two / alignments to reuse compiled wrappers.
        q_align = _q_row_align(self.num_heads)
        cap_q = min(
            _PRIMSTS_MAX_QUERY_ROWS,
            max(q_align, ceil_align(max_chunk_size, q_align)),
        )
        cap_ctx = min(_PRIMSTS_MAX_KEYS, max(self.page_size, 1 << (max_context_length - 1).bit_length()))
        cap_bs = max(1, 1 << (max_batch_size - 1).bit_length())
        key = (
            device.index,
            cap_ctx,
            cap_q,
            cap_bs,
            deterministic,
            sort,
        )
        wrapper = self._prefill_wrappers.get(key)
        if wrapper is None:
            wrapper = FP8MQATopKWrapper(
                max_context_length=cap_ctx,
                max_chunk_size=cap_q,
                max_batch_size=cap_bs,
                device=device,
                num_heads=self.num_heads,
                strategy="selective",
                backend="primsts",
                head_dim=128,
                top_k=self.top_k,
                compression_ratio=1,
                qkv_dtype="fp8",
                logits_dtype=torch.float32,
                weights_dtype=torch.float32,
                deterministic=deterministic,
                sort=sort,
            )
            self._prefill_wrappers[key] = wrapper
        return wrapper, cap_q

    def _get_paged_wrapper(
        self,
        *,
        device: torch.device,
        max_keys: int,
        max_batch_size: int,
        max_chunk_size: int,
        deterministic: bool,
        sort: bool,
    ):
        from flashinfer.attn_scores import FP8PagedMQATopKWrapper

        cap_keys = min(_PRIMSTS_MAX_KEYS, max(self.page_size, max_keys))
        cap_bs = min(_PRIMSTS_MAX_DECODE_BS, max(1, max_batch_size))
        cap_q = max(cap_bs, max_chunk_size)
        key = (
            device.index,
            cap_keys,
            cap_bs,
            cap_q,
            deterministic,
            sort,
        )
        wrapper = self._paged_wrappers.get(key)
        if wrapper is None:
            wrapper = FP8PagedMQATopKWrapper(
                max_context_length=cap_keys,
                max_chunk_size=cap_q,
                max_batch_size=cap_bs,
                device=device,
                num_heads=self.num_heads,
                strategy="selective",
                backend="primsts",
                head_dim=128,
                top_k=self.top_k,
                compression_ratio=1,
                qkv_dtype="fp8",
                logits_dtype=torch.float32,
                weights_dtype=torch.float32,
                page_size=self.page_size,
                deterministic=deterministic,
                sort=sort,
            )
            self._paged_wrappers[key] = wrapper
        return wrapper

    def can_prefill(self, total_keys: int, batch_size: int, num_rows: int) -> bool:
        return (
            is_sm100_plus()
            and has_flashinfer_mqa_topk()
            and 0 < total_keys <= _PRIMSTS_MAX_KEYS
            and 0 < batch_size
            and 0 < num_rows
            and (num_rows <= _PRIMSTS_MAX_QUERY_ROWS or batch_size == 1)
        )

    def can_paged_decode(self, batch_size: int, next_n: int, max_keys: int) -> bool:
        return (
            is_sm100_plus()
            and has_flashinfer_paged_mqa_topk()
            and 1 <= batch_size <= _PRIMSTS_MAX_DECODE_BS
            and 1 <= next_n <= _PRIMSTS_MAX_NEXT_N
            and 1 <= max_keys <= _PRIMSTS_MAX_KEYS
        )

    def prefill_topk(
        self,
        *,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        k_fp8: torch.Tensor,
        k_scale: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        qo_indptr: Optional[torch.Tensor],
        kv_indptr: Optional[torch.Tensor],
        max_context_length: int,
        batch_size: int,
        deterministic: bool,
        sort: bool,
    ) -> torch.Tensor:
        """Run PrimsTS throwaway TopK on packed contiguous FP8 keys.

        Returns request-local int32 [num_rows, top_k] indices, -1 padded.
        """
        num_rows = q_fp8.shape[0]
        if num_rows == 0:
            return starts.new_empty((0, self.top_k), dtype=torch.int32)
        q_fp8 = q_fp8.contiguous()
        weights = weights.contiguous()
        k_fp8 = k_fp8.contiguous()
        k_scale = k_scale.contiguous()
        out = torch.empty(
            (num_rows, self.top_k), device=q_fp8.device, dtype=torch.int32
        )
        # Process in chunks <= _PRIMSTS_MAX_QUERY_ROWS if needed.
        for start in range(0, num_rows, _PRIMSTS_MAX_QUERY_ROWS):
            end = min(start + _PRIMSTS_MAX_QUERY_ROWS, num_rows)
            chunk_rows = end - start
            q_align = _q_row_align(self.num_heads)
            padded_rows = ceil_align(chunk_rows, q_align)
            wrapper, cap_q = self._get_prefill_wrapper(
                device=q_fp8.device,
                max_context_length=max_context_length,
                max_chunk_size=padded_rows,
                max_batch_size=batch_size,
                deterministic=deterministic,
                sort=sort,
            )
            q_chunk = q_fp8[start:end]
            w_chunk = weights[start:end]
            s_chunk = starts[start:end].to(torch.int32).contiguous()
            e_chunk = ends[start:end].to(torch.int32).contiguous()
            if padded_rows != chunk_rows:
                pad = padded_rows - chunk_rows
                q_chunk = F.pad(q_chunk, (0, 0, 0, 0, 0, pad)).contiguous()
                w_chunk = F.pad(w_chunk, (0, 0, 0, pad)).contiguous()
                s_chunk = F.pad(s_chunk, (0, pad)).contiguous()
                e_chunk = F.pad(e_chunk, (0, pad)).contiguous()
            # If this is a sub-chunk of a multi-chunk call, slice qo_indptr appropriately
            # by passing a single-request or shifted range plan.
            if num_rows <= _PRIMSTS_MAX_QUERY_ROWS and qo_indptr is not None and kv_indptr is not None:
                chunk_qo = qo_indptr.to(torch.int32).contiguous()
                chunk_kv = kv_indptr.to(torch.int32).contiguous()
            elif batch_size == 1:
                chunk_qo = None
                chunk_kv = None
            else:
                chunk_qo = None
                chunk_kv = None
            wrapper.plan_ranges(
                s_chunk,
                e_chunk,
                qo_indptr=chunk_qo,
                physical_kv_indptr=chunk_kv,
            )
            chunk_out = out[start:end] if padded_rows == chunk_rows else None
            res = wrapper.run_scaled(
                q_chunk,
                (k_fp8, k_scale),
                w_chunk,
                out=chunk_out,
            )
            if chunk_out is None:
                out[start:end].copy_(res[:chunk_rows])
        return out

    def plan_paged(
        self,
        *,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        next_n: int,
        max_keys: int,
        deterministic: bool,
        sort: bool,
    ) -> None:
        batch_size = seq_lens.shape[0]
        wrapper = self._get_paged_wrapper(
            device=seq_lens.device,
            max_keys=max_keys,
            max_batch_size=batch_size,
            max_chunk_size=batch_size * next_n,
            deterministic=deterministic,
            sort=sort,
        )
        wrapper.plan(seq_lens, block_table, next_n=next_n)
        self._active_paged_wrapper = wrapper
        self._active_paged_shape = (batch_size, next_n)

    def run_paged(
        self,
        *,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        kv_fused: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert self._active_paged_wrapper is not None
        assert self._active_paged_shape is not None
        batch_size, next_n = self._active_paged_shape
        q_view = q_fp8.contiguous().view(batch_size, next_n, self.num_heads, 128)
        w_view = weights.contiguous().view(batch_size, next_n, self.num_heads)
        return self._active_paged_wrapper.run(q_view, w_view, kv_fused, out=out)


class DSv41ThrowawayTopK:
    """Cached SM100+ CuTeDSL throwaway TopK wrappers for DSv4.1 MXFP4 prefill."""

    def __init__(self, num_heads: int = 32, top_k: int = 512):
        if not is_sm100_plus():
            raise RuntimeError("DSv41ThrowawayTopK requires SM100+ (Blackwell).")
        self.num_heads = num_heads
        self.top_k = top_k
        self._wrappers: Dict[tuple, object] = {}

    def _get_wrapper(
        self,
        *,
        device: torch.device,
        compression_ratio: int,
        max_context_length: int,
        max_chunk_size: int,
        max_batch_size: int,
        weights_dtype: torch.dtype,
        publish_candidate_blocks: bool = False,
        candidate_capacity: int = 0,
    ):
        from flashinfer.attn_scores import FP8MQATopKWrapper

        q_align = _q_row_align(self.num_heads)
        cap_q = max(q_align, ceil_align(max_chunk_size, q_align))
        cap_ctx = max(
            _MXFP4_K_ROW_ALIGN * compression_ratio,
            ceil_align(max_context_length, _MXFP4_K_ROW_ALIGN * compression_ratio),
        )
        cap_bs = max(1, 1 << (max_batch_size - 1).bit_length())
        key = (
            device.index,
            compression_ratio,
            cap_ctx,
            cap_q,
            cap_bs,
            weights_dtype,
            publish_candidate_blocks,
            candidate_capacity,
        )
        wrapper = self._wrappers.get(key)
        if wrapper is None:
            wrapper = FP8MQATopKWrapper(
                max_context_length=cap_ctx,
                max_chunk_size=cap_q,
                max_batch_size=cap_bs,
                device=device,
                num_heads=self.num_heads,
                strategy="selective",
                backend="cutedsl",
                head_dim=128,
                top_k=self.top_k,
                compression_ratio=compression_ratio,
                qkv_dtype="mxfp4",
                logits_dtype=torch.float32,
                weights_dtype=weights_dtype,
                math_mode="relu_strict"
                if (publish_candidate_blocks or candidate_capacity > 0)
                else None,
                model_config="DS-V4.1-Flash",
                publish_candidate_blocks=publish_candidate_blocks,
                candidate_capacity=candidate_capacity,
            )
            self._wrappers[key] = wrapper
        return wrapper

    def _prepare_inputs(
        self,
        *,
        q_fp4: torch.Tensor,
        q_sf: torch.Tensor,
        weights: torch.Tensor,
        k_fp4: torch.Tensor,
        k_sf: torch.Tensor,
        request_starts: torch.Tensor,
        compress_lens: torch.Tensor,
        lens_per_request: List[int],
        rows_per_request: List[int],
    ):
        num_rows = q_fp4.shape[0]
        q_align = _q_row_align(self.num_heads)
        padded_rows = ceil_align(num_rows, q_align)
        starts = request_starts.to(torch.int32).contiguous()
        ends = (request_starts + compress_lens).to(torch.int32).contiguous()
        q_fp4 = q_fp4.contiguous()
        q_sf = q_sf.contiguous()
        weights = weights.contiguous()
        if padded_rows != num_rows:
            pad_q = padded_rows - num_rows
            q_fp4 = F.pad(q_fp4, (0, 0, 0, 0, 0, pad_q)).contiguous()
            q_sf = F.pad(q_sf, (0, 0, 0, pad_q)).contiguous()
            weights = F.pad(weights, (0, 0, 0, pad_q)).contiguous()
            starts = F.pad(starts, (0, pad_q)).contiguous()
            ends = F.pad(ends, (0, pad_q)).contiguous()

        # MXFP4 K storage must be a multiple of 256 rows.
        num_k = k_fp4.shape[0]
        padded_k = ceil_align(num_k, _MXFP4_K_ROW_ALIGN)
        k_fp4 = k_fp4.contiguous()
        k_sf = k_sf.contiguous()
        if padded_k != num_k:
            pad_k = padded_k - num_k
            k_fp4 = F.pad(k_fp4, (0, 0, 0, pad_k)).contiguous()
            k_sf = F.pad(k_sf, (0, pad_k)).contiguous()

        bs = len(lens_per_request)
        if bs > 1:
            qo_list = [0]
            kv_list = [0]
            for r in rows_per_request:
                qo_list.append(qo_list[-1] + r)
            for l in lens_per_request:
                kv_list.append(kv_list[-1] + l)
            qo_indptr = torch.tensor(qo_list, dtype=torch.int32, device=q_fp4.device)
            kv_indptr = torch.tensor(kv_list, dtype=torch.int32, device=q_fp4.device)
        else:
            qo_indptr = None
            kv_indptr = None

        return (
            q_fp4,
            q_sf,
            weights,
            k_fp4,
            k_sf,
            starts,
            ends,
            qo_indptr,
            kv_indptr,
            num_rows,
            padded_rows,
        )

    def prefill_full_topk(
        self,
        *,
        q_fp4: torch.Tensor,
        q_sf: torch.Tensor,
        weights: torch.Tensor,
        k_fp4: torch.Tensor,
        k_sf: torch.Tensor,
        request_starts: torch.Tensor,
        compress_lens: torch.Tensor,
        lens_per_request: List[int],
        rows_per_request: List[int],
        compression_ratio: int,
        out: torch.Tensor,
    ) -> None:
        """Select request-local top-k indices for full-domain DSv4.1 prefill."""
        (
            q_fp4_p,
            q_sf_p,
            w_p,
            k_fp4_p,
            k_sf_p,
            starts,
            ends,
            qo_indptr,
            kv_indptr,
            num_rows,
            padded_rows,
        ) = self._prepare_inputs(
            q_fp4=q_fp4,
            q_sf=q_sf,
            weights=weights,
            k_fp4=k_fp4,
            k_sf=k_sf,
            request_starts=request_starts,
            compress_lens=compress_lens,
            lens_per_request=lens_per_request,
            rows_per_request=rows_per_request,
        )
        max_ctx = max(lens_per_request) * compression_ratio
        wrapper = self._get_wrapper(
            device=q_fp4.device,
            compression_ratio=compression_ratio,
            max_context_length=max_ctx,
            max_chunk_size=padded_rows,
            max_batch_size=len(lens_per_request),
            weights_dtype=weights.dtype,
        )
        wrapper.plan_ranges(
            starts,
            ends,
            qo_indptr=qo_indptr,
            physical_kv_indptr=kv_indptr,
        )
        res = wrapper.run_scaled((q_fp4_p, q_sf_p), (k_fp4_p, k_sf_p), w_p)
        out[:num_rows].copy_(res[:num_rows])

    def publish_prefill_candidates(
        self,
        *,
        q_fp4: torch.Tensor,
        q_sf: torch.Tensor,
        weights: torch.Tensor,
        k_fp4: torch.Tensor,
        k_sf: torch.Tensor,
        request_starts: torch.Tensor,
        compress_lens: torch.Tensor,
        lens_per_request: List[int],
        rows_per_request: List[int],
        out: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Publish DSv4.1 ratio-1 candidate blocks [Q, 2048] and valid token lens [Q]."""
        (
            q_fp4_p,
            q_sf_p,
            w_p,
            k_fp4_p,
            k_sf_p,
            starts,
            ends,
            qo_indptr,
            kv_indptr,
            num_rows,
            padded_rows,
        ) = self._prepare_inputs(
            q_fp4=q_fp4,
            q_sf=q_sf,
            weights=weights,
            k_fp4=k_fp4,
            k_sf=k_sf,
            request_starts=request_starts,
            compress_lens=compress_lens,
            lens_per_request=lens_per_request,
            rows_per_request=rows_per_request,
        )
        max_ctx = max(lens_per_request)
        wrapper = self._get_wrapper(
            device=q_fp4.device,
            compression_ratio=1,
            max_context_length=max_ctx,
            max_chunk_size=padded_rows,
            max_batch_size=len(lens_per_request),
            weights_dtype=weights.dtype,
            publish_candidate_blocks=True,
        )
        wrapper.plan_ranges(
            starts,
            ends,
            qo_indptr=qo_indptr,
            physical_kv_indptr=kv_indptr,
        )
        res = wrapper.run_scaled((q_fp4_p, q_sf_p), (k_fp4_p, k_sf_p), w_p)
        out[:num_rows].copy_(res[:num_rows])
        blocks = wrapper.candidate_blocks[:num_rows].clone()
        valid_lens = wrapper.candidate_valid_lens[:num_rows].clone()
        return blocks, valid_lens

    def consume_prefill_candidates(
        self,
        *,
        q_fp4: torch.Tensor,
        q_sf: torch.Tensor,
        weights: torch.Tensor,
        k_fp4: torch.Tensor,
        k_sf: torch.Tensor,
        request_starts: torch.Tensor,
        compress_lens: torch.Tensor,
        lens_per_request: List[int],
        rows_per_request: List[int],
        candidate_blocks: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        """Consume DSv4.1 ratio-1 candidate blocks [Q, 2048] into top-k indices."""
        (
            q_fp4_p,
            q_sf_p,
            w_p,
            k_fp4_p,
            k_sf_p,
            starts,
            ends,
            qo_indptr,
            kv_indptr,
            num_rows,
            padded_rows,
        ) = self._prepare_inputs(
            q_fp4=q_fp4,
            q_sf=q_sf,
            weights=weights,
            k_fp4=k_fp4,
            k_sf=k_sf,
            request_starts=request_starts,
            compress_lens=compress_lens,
            lens_per_request=lens_per_request,
            rows_per_request=rows_per_request,
        )
        blocks_p = candidate_blocks.contiguous()
        if padded_rows != num_rows:
            blocks_p = F.pad(
                blocks_p, (0, 0, 0, padded_rows - num_rows), value=(1 << 31) - 1
            ).contiguous()
        max_ctx = max(lens_per_request)
        wrapper = self._get_wrapper(
            device=q_fp4.device,
            compression_ratio=1,
            max_context_length=max_ctx,
            max_chunk_size=padded_rows,
            max_batch_size=len(lens_per_request),
            weights_dtype=weights.dtype,
            candidate_capacity=_CANDIDATE_CAPACITY,
        )
        wrapper.plan_ranges(
            starts,
            ends,
            qo_indptr=qo_indptr,
            physical_kv_indptr=kv_indptr,
        )
        res = wrapper.run_scaled(
            (q_fp4_p, q_sf_p),
            (k_fp4_p, k_sf_p),
            w_p,
            candidate_blocks=blocks_p,
        )
        out[:num_rows].copy_(res[:num_rows])
