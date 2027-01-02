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
"""Sparse MQA attention backend for Mistral 5 NoPE attention layers.

Each query attends to the ``index_topk`` cached tokens scored highest by its
FP8 DSA indexer (or all causal keys when ``<= index_topk``), over ``[K | V]``
BF16 or 528-byte ``fp8_ds_mla`` rows.
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Callable

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.dsa.flashinfer_throwaway_topk import (
    ML5ThrowawayTopK,
    _pack_page_slots,
    _pad_heads_for_deepgemm,
    can_use_ml5_throwaway_primsts,
)
from sglang.srt.layers.attention.graph_variants import (
    DSA_DENSE,
    DSA_SPARSE,
    SeqLenBucketGraphVariants,
)
from sglang.srt.mem_cache.sparse_mqa_kv_pool import (
    INDEX_PAGE,
    SPARSE_MQA_HEAD_DIM,
    SparseMqaTokenToKVPool,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.capture_mode import (
    get_capture_attention_variant,
)
from sglang.srt.runtime_context import get_exec, get_memory

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


_MAX_SPARSE_FMHA_ROWS = 32768


def _dense_prefix_rows(kv_len: int, q_len: int, topk: int) -> int:
    # Query i sees the cached prefix plus i + 1 keys.
    return min(q_len, max(0, topk - (kv_len - q_len)))


class SparseMqaRows(msgspec.Struct, frozen=True):
    """Per-token request row index and causal key count."""

    requests: torch.Tensor  # int32 [rows]
    context_lens: torch.Tensor  # int32 [rows]


class SparseMqaDecodeMetadata(msgspec.Struct, frozen=True):
    rows: SparseMqaRows
    pages: torch.Tensor
    starts: torch.Tensor | None
    topk_lens: torch.Tensor
    schedules: tuple[torch.Tensor, ...]
    topk_plans: tuple[torch.Tensor, ...]
    use_throwaway_paged: bool = False


def _causal_slots(req_to_token, req, rows, topk):
    # Query positions already include any cached prefix and the draft offset.
    slots = req_to_token[req[rows.requests], :topk]
    cols = torch.arange(slots.shape[1], device=req.device)
    slots.masked_fill_(cols >= rows.context_lens[:, None], -1)
    if slots.shape[1] < topk:
        slots = torch.nn.functional.pad(slots, (0, topk - slots.shape[1]), value=-1)
    return slots


def _prepare_packed_mqa_scorer(
    keys: torch.Tensor,
    scales: torch.Tensor,
    lens: torch.Tensor,
    rows: SparseMqaRows,
):
    """Resolve the packed FP8 logits callable and prepare aligned KV views and ranges."""
    from sglang.srt.layers.attention.dsa.utils import resolve_fp8_mqa_logits_fn

    fp8_mqa_logits = resolve_fp8_mqa_logits_fn()
    total = keys.shape[0]
    # DeepGEMM needs a 16-byte-aligned row of FP32 scores.
    width = (total + 3) // 4 * 4
    if width != total:
        keys = torch.nn.functional.pad(keys, (0, 0, 0, width - total))
        scales = torch.nn.functional.pad(scales, (0, 0, 0, width - total))
    kv = keys.view(torch.float8_e4m3fn), scales.view(torch.float32).flatten()
    starts = (lens.cumsum(0, dtype=torch.int32) - lens)[rows.requests]
    ends = starts + rows.context_lens
    return fp8_mqa_logits, width, kv, starts, ends


def _paged_topk_exceeds_limit(score_width: int) -> bool:
    # Mode 2 packs positions into 20 bits. Decode headroom can push a 1M
    # request table over the paged kernel's width limit even for shorter rows.
    return score_width > 1 << 20 and envs.SGLANG_TOPK_V2_MODE.get() == 2


def _score_chunk_size(width: int) -> int:
    # Bound temporary FP32 logits to 512 MiB even at 1M context.
    return max(1, (512 << 20) // (4 * width))


def _mqa_schedule(lens: torch.Tensor, num_sms: int):
    from sglang.srt.layers.attention.dsa.utils import (
        resolve_paged_mqa_logits_metadata_fn,
    )

    return resolve_paged_mqa_logits_metadata_fn()(lens.view(-1, 1), INDEX_PAGE, num_sms)


def _select_kernels() -> str:
    if torch.cuda.get_device_capability()[0] == 10:
        try:
            from sglang.kernels.ops.attention.flash_mla_interface import has_sparse_mqa
        except (ImportError, OSError) as exc:
            logger.warning("Could not load FlashMLA: %s", exc)
        else:
            if has_sparse_mqa():
                return "flashmla"
    _warn_triton_fallback()
    return "triton"


@functools.cache
def _warn_triton_fallback() -> None:
    logger.warning(
        "The installed FlashMLA has no SM100 sparse-MQA kernels; Mistral 5 "
        "attention falls back to Triton."
    )


class SparseMqaAttnBackend(AttentionBackend):
    """Indexer-selected top-k sparse MQA over one ``[K | V]`` KV head."""

    needs_cpu_seq_lens = False

    def __init__(self, model_runner: ModelRunner):
        super().__init__()
        model_config = model_runner.model_config
        text_config = model_config.hf_text_config
        pool = model_runner.token_to_kv_pool
        if not isinstance(pool, SparseMqaTokenToKVPool):
            raise TypeError(
                f"Sparse MQA needs a SparseMqaTokenToKVPool, got {type(pool).__name__}"
            )
        if model_config.head_dim != SPARSE_MQA_HEAD_DIM:
            raise ValueError(
                f"Sparse MQA needs head_dim {SPARSE_MQA_HEAD_DIM}, "
                f"got {model_config.head_dim}."
            )
        self.token_to_kv_pool = pool
        self.data_type = model_runner.kv_cache_dtype
        self.kv_cache_dtype = model_runner.kv_cache_dtype
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.index_topk = text_config.index_topk
        # FlashMLA's sparse kernels tile top-k slots by 128.
        if self.index_topk % 128 != 0:
            raise ValueError(
                f"Sparse MQA index_topk must be a multiple of 128, got {self.index_topk}"
            )
        # Score columns covered by the 64-key page table of a req_to_token row.
        self.score_width = -(-self.req_to_token.shape[1] // INDEX_PAGE) * INDEX_PAGE
        from sglang.srt.layers.attention.dsa.utils import resolve_num_sms

        self.num_sms = resolve_num_sms()
        self.deterministic = get_exec().deterministic.enable_deterministic_inference
        # A restored prefix can occupy different physical pages.
        self.ordered = (
            self.deterministic
            or get_memory().enable_hierarchical_cache
            or _paged_topk_exceeds_limit(self.score_width)
        )
        self.kernels = "triton" if self.deterministic else _select_kernels()
        self._triton = _attention_kernel(kernels="triton", fp8=pool.is_fp8)
        if self.deterministic:
            # Keep the reduction tree independent of batch size and forward mode.
            self._attend = functools.partial(self._triton, num_splits=1)
        else:
            self._attend = _attention_kernel(kernels=self.kernels, fp8=pool.is_fp8)

        self._decode: SparseMqaDecodeMetadata | None = None
        self._dense: tuple[torch.Tensor, torch.Tensor] | None = None
        self.index_n_heads = text_config.index_n_heads
        self._throwaway = (
            ML5ThrowawayTopK(
                num_heads=self.index_n_heads,
                top_k=self.index_topk,
                page_size=INDEX_PAGE,
            )
            if can_use_ml5_throwaway_primsts()
            else None
        )

    def get_decode_graph_variants(self, capture_forward_mode, captured_req_width):
        # Verify lengths exclude the proposed tokens. Unknown host lengths
        # always take the sparse graph without a device synchronization.
        extra = captured_req_width if capture_forward_mode.is_target_verify() else 0
        return _graph_variants(self, extra)

    @property
    def draft_graph_variants(self):
        # Draft extend already includes the verify window in seq_lens_cpu.
        return _graph_variants(self, 0)

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        # Each replay refreshes the same causal window for all target layers.
        # Multi-step draft backends instead read positions as each step advances.
        self._decode = None
        self._dense = None
        mode = forward_batch.forward_mode
        if mode.is_decode() or mode.is_target_verify():
            req = forward_batch.req_pool_indices
            count = req.numel()
            if mode.is_target_verify():
                count *= forward_batch.spec_info.draft_token_num
            rows = query_rows(forward_batch, count)
            if get_capture_attention_variant() == DSA_DENSE:
                self._dense = (
                    _causal_slots(self.req_to_token, req, rows, self.index_topk),
                    rows.context_lens.clamp(max=self.index_topk),
                )
                return
            chunk = _score_chunk_size(self.score_width)
            from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2

            pages = self.req_to_token[:, ::INDEX_PAGE][req] // INDEX_PAGE
            next_n = (
                forward_batch.spec_info.draft_token_num
                if mode.is_target_verify()
                else 1
            )
            # FP8PagedMQATopKWrapper requires eager warmup per shape and one wrapper per graph.
            use_throwaway_paged = (
                self._throwaway is not None
                and not torch.cuda.is_current_stream_capturing()
                and self._throwaway.can_paged_decode(
                    req.numel(), next_n, self.score_width
                )
            )
            if use_throwaway_paged:
                # Clone verify slices: when B=1, a 1-element slice is contiguous
                # with a non-zero byte offset, violating FlashInfer's 16B alignment.
                seq_lens = (
                    rows.context_lens[next_n - 1 :: next_n].clone(
                        memory_format=torch.contiguous_format
                    )
                    if next_n > 1
                    else rows.context_lens.contiguous()
                )
                if seq_lens.data_ptr() % 16 != 0:
                    seq_lens = seq_lens.clone(memory_format=torch.contiguous_format)
                block_table = pages.to(torch.int32).contiguous()
                if block_table.data_ptr() % 16 != 0:
                    block_table = block_table.clone(
                        memory_format=torch.contiguous_format
                    )
                self._throwaway.plan_paged(
                    seq_lens=seq_lens,
                    block_table=block_table,
                    next_n=next_n,
                    max_keys=self.score_width,
                    deterministic=self.ordered,
                    sort=self.ordered,
                )
            planned = (
                self.index_topk == 2048 and not self.ordered and not use_throwaway_paged
            )
            if mode.is_target_verify() and planned:
                # Reuse the same per-query block table across all verify layers.
                pages = pages[rows.requests]
            self._decode = SparseMqaDecodeMetadata(
                rows=rows,
                pages=pages,
                starts=torch.zeros_like(rows.context_lens)
                if self.index_topk == 2048 and not planned and not use_throwaway_paged
                else None,
                topk_lens=rows.context_lens.clamp(max=self.index_topk),
                topk_plans=tuple(
                    plan_topk_v2(rows.context_lens[i : i + chunk])
                    for i in range(0, count, chunk)
                )
                if planned
                else (),
                schedules=tuple(
                    _mqa_schedule(rows.context_lens[i : i + chunk], self.num_sms)
                    for i in range(0, count, chunk)
                )
                if not use_throwaway_paged
                else (),
                use_throwaway_paged=use_throwaway_paged,
            )

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        pass

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def glue_draft_metadata(self) -> str:
        return ""

    def update_verify_buffers_to_fill_after_draft(self, spec_info, cuda_graph_bs):
        pass

    def draft_extend_metadata_captured_in_graph(self) -> bool:
        return True

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        *,
        mqa_index_q: torch.Tensor | None,
        mqa_index_k: torch.Tensor,
        mqa_index_norm: torch.nn.LayerNorm,
        mqa_index_weights: torch.Tensor | None,
        **kwargs,
    ) -> torch.Tensor:
        return self._forward(
            q,
            k,
            v,
            layer,
            forward_batch,
            save_kv_cache,
            index_q=mqa_index_q,
            index_k=mqa_index_k,
            index_norm=mqa_index_norm,
            index_weights=mqa_index_weights,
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
        mqa_index_q: torch.Tensor | None,
        mqa_index_k: torch.Tensor,
        mqa_index_norm: torch.nn.LayerNorm,
        mqa_index_weights: torch.Tensor | None,
        **kwargs,
    ) -> torch.Tensor:
        return self._forward(
            q,
            k,
            v,
            layer,
            forward_batch,
            save_kv_cache,
            index_q=mqa_index_q,
            index_k=mqa_index_k,
            index_norm=mqa_index_norm,
            index_weights=mqa_index_weights,
        )

    def _forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool,
        *,
        index_q: torch.Tensor | None,
        index_k: torch.Tensor,
        index_norm: torch.nn.LayerNorm,
        index_weights: torch.Tensor | None,
    ) -> torch.Tensor:
        num_rows = q.shape[0]
        if save_kv_cache:
            self._store(layer, forward_batch, k, v, index_k, index_norm)
        q = q.reshape(num_rows, layer.tp_q_head_num, SPARSE_MQA_HEAD_DIM)
        out = forward_batch._attn_output
        out = out.view_as(q) if out is not None else q.new_empty(q.shape)
        # Only ordinary prefill has host lengths. Draft and verify replays must
        # use device positions, which change on every graph invocation.
        lengths = (
            forward_batch.seq_lens_cpu
            if forward_batch.forward_mode == ForwardMode.EXTEND
            else None
        )
        max_len = (
            int(lengths.max()) if lengths is not None and lengths.numel() else None
        )
        # Keep long deterministic prefills on the same paged logits as decode.
        if self.deterministic and max_len is not None and max_len > self.index_topk:
            max_len = None
        # Bound dequantization to 256 MiB. A single long request has one
        # contiguous dense prefix and one sparse tail, with no row repacking.
        if (
            max_len
            and (
                max_len <= self.index_topk
                or (
                    self.index_topk == 2048
                    and forward_batch.batch_size == 1
                    and max_len <= num_rows * 256
                    and num_rows <= _MAX_SPARSE_FMHA_ROWS
                )
            )
            and self.kernels == "flashmla"
            and self.token_to_kv_pool.is_fp8
            and q.dtype == torch.bfloat16
            and forward_batch.batch_size * max_len <= 262144
            and forward_batch.extend_seq_lens_cpu is not None
            and sum(forward_batch.extend_seq_lens_cpu) == num_rows
        ):
            return self._fmha_prefill(
                q, layer, forward_batch, max_len, index_q, index_weights, out
            )
        mode = forward_batch.forward_mode
        if (
            index_q is None
            and self._dense is not None
            and self._dense[0].shape[0] == num_rows
        ):
            slots, topk_lens = self._dense
        else:
            decode = (
                self._decode if mode.is_decode() or mode.is_target_verify() else None
            )
            if decode is not None and decode.rows.requests.numel() != num_rows:
                decode = None
            rows = decode.rows if decode else query_rows(forward_batch, num_rows)
            topk_lens = (
                decode.topk_lens
                if decode
                else rows.context_lens.clamp(max=self.index_topk)
            )
            slots = self._topk_slots(
                layer,
                forward_batch,
                rows,
                max_len,
                index_q=index_q,
                index_weights=index_weights,
                decode=decode,
            )
        # Sparse CUDA tiles expose too few CTAs for a short draft chain.
        tiny = num_rows <= 8 and (
            mode.is_decode() or mode.is_target_verify() or mode.is_draft_extend_v2()
        )
        attend = self._triton if tiny and not self.deterministic else self._attend
        attend(
            q if tiny or self.kernels == "triton" else q.contiguous(),
            self.token_to_kv_pool.get_kv_rows(layer.layer_id),
            slots.unsqueeze(1),
            layer.scaling,
            None,
            topk_lens,
            out,
        )
        return out.view(num_rows, -1)

    def _fmha_prefill(self, q, layer, batch, max_len, index_q, index_weights, out):
        # Below top-k, causal FMHA can reuse K/V tiles across all query rows.
        # Read the same quantized values as sparse decode, including cache hits.
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
        from flashinfer.prefill import trtllm_batch_context_with_kv_cache

        from sglang.kernels.ops.attention.dsa.sparse_mqa_indexer import (
            dequantize_kv_pages,
        )
        from sglang.srt.layers.attention.trtllm_mha_backend import (
            DEFAULT_WORKSPACE_SIZE_MB,
        )
        from sglang.srt.layers.attention.trtllm_mla_backend import (
            make_persistent_multi_ctas_kv_counter_buffer,
        )
        from sglang.srt.runtime_context import get_buffer

        lens = batch.seq_lens.to(torch.int32)
        pages = (
            self.req_to_token[:, :max_len:INDEX_PAGE][batch.req_pool_indices]
            // INDEX_PAGE
        )
        ids = torch.arange(pages.numel(), device=q.device, dtype=torch.int32).view_as(
            pages
        )
        pages.masked_fill_(
            torch.arange(pages.shape[1], device=q.device) * INDEX_PAGE >= lens[:, None],
            0,
        )
        kv = dequantize_kv_pages(
            self.token_to_kv_pool.get_kv_rows(layer.layer_id), pages
        )
        workspace = get_buffer(
            "trtllm_mha_zero_workspace",
            lambda: torch.zeros(
                DEFAULT_WORKSPACE_SIZE_MB << 20, device=q.device, dtype=torch.uint8
            ),
        )
        counter = get_buffer(
            "sparse_mqa_context_counter",
            lambda: make_persistent_multi_ctas_kv_counter_buffer(
                q.device,
                q.shape[1],
                max(_MAX_SPARSE_FMHA_ROWS, self.req_to_token.shape[0]),
            ),
        )

        def offsets(lengths):
            return torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))

        num_rows = q.shape[0]
        dense = _dense_prefix_rows(max_len, num_rows, self.index_topk)
        if dense:
            tail = num_rows - dense
            q_lens = batch.extend_seq_lens
            if tail:
                # Only a single request can straddle the boundary. Trim both
                # lengths so bottom-right causality retains its original offset.
                q_lens = q_lens - tail
                lens = lens - tail
            trtllm_batch_context_with_kv_cache(
                query=q[:dense],
                kv_cache=kv,
                workspace_buffer=workspace,
                block_tables=ids,
                seq_lens=lens,
                max_q_len=max(batch.extend_seq_lens_cpu) - tail,
                max_kv_len=pages.shape[1] * INDEX_PAGE,
                bmm1_scale=layer.scaling,
                bmm2_scale=1.0,
                batch_size=batch.batch_size,
                cum_seq_lens_q=offsets(q_lens),
                cum_seq_lens_kv=offsets(lens),
                multi_ctas_kv_counter_buffer=counter,
                out_dtype=q.dtype,
                out=out[:dense],
                causal=True,
            )
        if dense < num_rows:
            # The indexer scores physical pages, but FMHA addresses individual
            # tokens in the contiguous dequantized workspace.
            rows = SparseMqaRows(
                requests=lens.new_zeros(num_rows - dense),
                context_lens=(batch.positions[dense:num_rows] + 1).int(),
            )
            slots = self._topk_slots(
                layer,
                batch,
                rows,
                max_len,
                index_q=index_q[dense:],
                index_weights=index_weights[dense:],
                fmha=True,
            )
            trtllm_batch_decode_with_kv_cache(
                query=q[dense:],
                kv_cache=tuple(x.view(-1, 1, 1, SPARSE_MQA_HEAD_DIM) for x in kv),
                workspace_buffer=workspace,
                block_tables=slots,
                seq_lens=rows.context_lens.clamp(max=self.index_topk),
                max_seq_len=self.index_topk,
                bmm1_scale=layer.scaling,
                bmm2_scale=1.0,
                out=out[dense:],
                out_dtype=q.dtype,
                kv_layout="HND",
                backend="trtllm-gen",
                uses_shared_paged_kv_idx=False,
                multi_ctas_kv_counter_buffer=counter,
                sparse_top_k=self.index_topk,
            )
        return out.view(q.shape[0], -1)

    def _store(self, layer, forward_batch, k, v, index_k, index_norm) -> None:
        loc = forward_batch.out_cache_loc
        self.token_to_kv_pool.set_kv_rows(layer.layer_id, loc, k, v)
        self.token_to_kv_pool.set_index_k_buffer(
            layer.layer_id, loc, index_k, index_norm
        )

    def _topk_slots(
        self,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        rows: SparseMqaRows,
        max_len: int | None,
        *,
        index_q: torch.Tensor | None,
        index_weights: torch.Tensor | None,
        fmha: bool = False,
        decode: SparseMqaDecodeMetadata | None = None,
    ) -> torch.Tensor:
        """Padded KV slots or paired K/V block tables for token-sparse FMHA."""
        from sglang.kernels.ops.attention.dsa.sparse_mqa_indexer import (
            ordered_sparse_mqa_slots,
        )
        from sglang.kernels.ops.attention.dsv4.topk import (
            topk_transform_packed_v2,
            topk_transform_paged_v2,
            topk_transform_ragged_v2,
        )

        req = forward_batch.req_pool_indices
        # Each step of a chain draft advances its own device positions.
        if index_q is None or (max_len is not None and max_len <= self.index_topk):
            return _causal_slots(self.req_to_token, req, rows, self.index_topk)

        page_table = (
            decode.pages
            if decode
            else self.req_to_token[:, :max_len:INDEX_PAGE][req] // INDEX_PAGE
        )
        # A shared prefix counts once per request. Bound packed K to 128 MiB
        # and stay below the gather kernel's signed 32-bit byte offsets.
        total = int(forward_batch.seq_lens_cpu.sum()) if max_len is not None else 0
        packed = 0 < total <= 1 << 20 and self.index_topk == 2048
        if packed:
            lens = forward_batch.seq_lens.to(torch.int32)
            keys, scales = self.token_to_kv_pool.get_index_k_scale_buffer(
                layer.layer_id, lens, page_table, total, max_len
            )
            fp8_mqa_logits, width, kv, starts, ends = _prepare_packed_mqa_scorer(
                keys, scales, lens, rows
            )
        else:
            width = page_table.shape[1] * INDEX_PAGE
            index_keys = self.token_to_kv_pool.get_index_k_with_scale_buffer(
                layer.layer_id
            )
            starts = decode.starts if decode else None
            if decode is None and self.index_topk == 2048:
                starts = torch.zeros_like(rows.context_lens)

        num_rows = rows.requests.numel()
        positions = None
        throwaway_pages = None
        if (
            self._throwaway is not None
            and decode is not None
            and decode.use_throwaway_paged
            and index_q.shape[1] == self.index_n_heads
        ):
            index_keys = self.token_to_kv_pool.get_index_k_with_scale_buffer(
                layer.layer_id
            ).view(-1, INDEX_PAGE, 1, 132)
            positions = self._throwaway.run_paged(
                q_fp8=index_q,
                weights=index_weights,
                kv_fused=index_keys,
            )
            throwaway_pages = decode.pages
        elif (
            self._throwaway is not None
            and packed
            and index_q.shape[1] == self.index_n_heads
            and self._throwaway.can_prefill(total, forward_batch.batch_size, num_rows)
        ):
            use_indptr = not fmha and forward_batch.batch_size > 1
            qo_indptr = (
                torch.nn.functional.pad(
                    forward_batch.extend_seq_lens.cumsum(0, dtype=torch.int32), (1, 0)
                )
                if use_indptr
                else None
            )
            kv_indptr = (
                torch.nn.functional.pad(lens.cumsum(0, dtype=torch.int32), (1, 0))
                if use_indptr
                else None
            )
            positions = self._throwaway.prefill_topk(
                q_fp8=index_q,
                weights=index_weights,
                k_fp8=kv[0],
                k_scale=kv[1],
                starts=starts,
                ends=ends,
                qo_indptr=qo_indptr,
                kv_indptr=kv_indptr,
                max_context_length=max_len,
                batch_size=forward_batch.batch_size,
                deterministic=self.ordered,
                sort=self.ordered,
            )
            throwaway_pages = page_table

        if positions is not None:
            if fmha:
                return (
                    positions
                    if self.ordered
                    else torch.stack((positions, positions), dim=1)
                )
            slots = rows.requests.new_empty((num_rows, self.index_topk))
            return _pack_page_slots(
                positions,
                rows.requests,
                throwaway_pages,
                INDEX_PAGE,
                slots,
            )

        if index_q.shape[1] < 32:
            index_q, index_weights = _pad_heads_for_deepgemm(index_q, index_weights)

        slots = rows.requests.new_empty((num_rows, self.index_topk))
        chunk = _score_chunk_size(width)
        for start in range(0, num_rows, chunk):
            part = slice(start, start + chunk)
            requests = rows.requests[part]
            context_lens = rows.context_lens[part]
            if packed:
                scores = fp8_mqa_logits(
                    index_q[part],
                    kv,
                    index_weights[part],
                    starts[part],
                    ends[part],
                    clean_logits=False,
                )
            else:
                scores = fp8_mqa_scores(
                    index_q[part],
                    index_weights[part],
                    index_keys,
                    block_table=page_table[part]
                    if forward_batch.forward_mode.is_decode()
                    or (decode and decode.topk_plans)
                    else page_table[requests],
                    context_lens=context_lens,
                    score_width=width,
                    schedule=decode.schedules[start // chunk]
                    if decode
                    else _mqa_schedule(context_lens, self.num_sms),
                )
            if decode and decode.topk_plans:
                topk_transform_paged_v2(
                    scores,
                    context_lens,
                    page_table[part],
                    slots[part],
                    INDEX_PAGE,
                    decode.topk_plans[start // chunk],
                )
            elif self.index_topk == 2048 and not self.ordered and not fmha:
                topk_transform_packed_v2(
                    scores,
                    context_lens,
                    page_table,
                    slots[part],
                    INDEX_PAGE,
                    row_starts=starts[part],
                    row_to_batch=requests,
                )
            elif self.index_topk == 2048:
                topk_transform_ragged_v2(
                    scores,
                    context_lens,
                    out_offsets=starts[part],
                    out_indices=slots[part],
                    row_starts=starts[part],
                    deterministic=self.ordered,
                )
            elif self.ordered:
                # FlashInfer's graph-safe deterministic selector caps k at 2048.
                from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
                    _deterministic_group_topk,
                )

                pos = _deterministic_group_topk(
                    scores, context_lens, self.index_topk, None
                )
                slots[part] = self.req_to_token[
                    req[requests, None], pos.clamp_min(0)
                ].masked_fill_(pos < 0, -1)
            else:
                from flashinfer import top_k_page_table_transform

                slots[part] = top_k_page_table_transform(
                    scores,
                    self.req_to_token,
                    context_lens,
                    self.index_topk,
                    row_to_batch=req[requests].to(torch.int32),
                    dsa_graph_safe=True,
                )
            del scores
        if fmha and not self.ordered:
            # Single-request FMHA uses identical logical offsets for K and V.
            return torch.stack((slots, slots), dim=1)
        if self.index_topk == 2048 and self.ordered:
            return ordered_sparse_mqa_slots(
                slots,
                rows.context_lens,
                starts,
                rows.requests,
                None if fmha else page_table,
                INDEX_PAGE,
            )
        return slots


def _graph_variants(backend: SparseMqaAttnBackend, extra: int):
    if backend.ordered:
        return None
    return SeqLenBucketGraphVariants(
        ((DSA_DENSE, backend.index_topk - extra),), DSA_SPARSE
    )


class SparseMqaMultiStepDraftBackend:
    """Per-step sparse MQA backends for a chain MTP draft."""

    def __init__(
        self, model_runner: ModelRunner, topk: int, speculative_num_steps: int
    ):
        if topk != 1:
            raise NotImplementedError(
                "Mistral 5 MTP supports chain drafts only (--speculative-eagle-topk 1)."
            )
        self.attn_backends = [
            SparseMqaAttnBackend(model_runner) for _ in range(speculative_num_steps - 1)
        ]
        # Chain decode advances positions inside the graph, without changing
        # the host mirror. Reserve the full draft before choosing a dense graph.
        self.draft_graph_variants = (
            _graph_variants(self.attn_backends[0], speculative_num_steps)
            if self.attn_backends
            else None
        )
        self.token_to_kv_pool = model_runner.token_to_kv_pool

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        pass

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        pass

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ):
        pass

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        pass

    def get_cuda_graph_seq_len_fill_value(self):
        return 1


def query_rows(forward_batch: ForwardBatch, num_rows: int) -> SparseMqaRows:
    """Build per-token request indices and causal key counts from device positions."""
    device = forward_batch.positions.device
    mode = forward_batch.forward_mode
    row_ids = torch.arange(num_rows, dtype=torch.int32, device=device)
    if mode.is_decode():
        requests = row_ids
    elif mode.is_target_verify():
        # Chain drafts: each request's draft_token_num rows are contiguous.
        requests = row_ids // forward_batch.spec_info.draft_token_num
    else:
        # searchsorted needs no host sync, and rows past the batch's tokens
        # (graph padding) clamp to its last request.
        ends = torch.cumsum(forward_batch.extend_seq_lens, dim=0, dtype=torch.int32)
        requests = torch.searchsorted(ends, row_ids, right=True, out_int32=True).clamp_(
            max=forward_batch.batch_size - 1
        )
    context_lens = (forward_batch.positions[:num_rows] + 1).to(torch.int32)
    return SparseMqaRows(requests=requests, context_lens=context_lens)


def _attention_kernel(*, kernels: str, fp8: bool) -> Callable:
    if kernels == "flashmla":
        from sglang.kernels.ops.attention.flash_mla_interface import (
            flash_mla_sparse_mqa_fp8_fwd,
            flash_mla_sparse_mqa_fwd,
        )

        return flash_mla_sparse_mqa_fp8_fwd if fp8 else flash_mla_sparse_mqa_fwd
    from sglang.kernels.ops.attention.dsa.triton_sparse_mqa import (
        triton_sparse_mqa_fp8_fwd,
        triton_sparse_mqa_fwd,
    )

    return triton_sparse_mqa_fp8_fwd if fp8 else triton_sparse_mqa_fwd


def fp8_mqa_scores(
    index_q: torch.Tensor,
    index_weights: torch.Tensor,
    index_keys: torch.Tensor,
    *,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    score_width: int,
    schedule: torch.Tensor,
) -> torch.Tensor:
    """Score E4M3 queries against paged FP8 index keys via DeepGEMM MQA logits."""
    from sglang.srt.layers.attention.dsa.utils import (
        resolve_fp8_paged_mqa_logits_fn,
    )

    num_rows = index_q.shape[0]
    lens = context_lens.view(num_rows, 1)
    return resolve_fp8_paged_mqa_logits_fn()(
        index_q.unsqueeze(1),
        index_keys.view(-1, INDEX_PAGE, 1, 132),
        index_weights,
        lens,
        block_table,
        schedule,
        score_width,
        clean_logits=False,
    )
