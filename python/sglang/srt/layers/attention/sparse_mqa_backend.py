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
"""Sparse MQA attention of Mistral 5's NoPE attention layers.

Each query row attends to the ``index_topk`` cached tokens its DSA indexer
scores highest; with at most ``index_topk`` causal keys every key is kept, so
short contexts are exact. Per forward and layer:

1. Store the tokens' ``[K | V]`` rows (BF16, or 528-byte ``fp8_ds_mla``) and
   FP8 index keys; the current tokens are causal keys of their own rows.
2. Score each row's causal keys with DeepGEMM on CUDA or AITER on gfx950.
3. Map the top-k positions to KV slots (-1 padded).
4. Attend to those slots with FlashMLA or Triton on CUDA, or BF16 Triton on
   gfx950.

The Mistral 5 launch defaults pin ``--attention-backend sparse_mqa``.

The CUDA path supports graph, target-verify and draft forwards. The gfx950
path supports eager prefill and decode.
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Callable

import msgspec
import torch

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.mem_cache.sparse_mqa_kv_pool import (
    INDEX_PAGE,
    SPARSE_MQA_HEAD_DIM,
    SparseMqaTokenToKVPool,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_disagg, get_memory, get_parallel

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


class SparseMqaRows(msgspec.Struct, frozen=True):
    """One query row per token: its request (row of the batch's page tables)
    and its number of causal keys."""

    requests: torch.Tensor  # int32 [rows]
    context_lens: torch.Tensor  # int32 [rows]


def _select_kernels(device: torch.device) -> str:
    if torch.version.hip is not None:
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        if arch != "gfx950":
            raise NotImplementedError("Sparse MQA on ROCm requires gfx950.")
        return "gfx950"
    from sglang.kernels.ops.attention.flash_mla_interface import has_sparse_mqa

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


def create_sparse_mqa_backend(runner: ModelRunner):
    _check_supported_deployment()
    return SparseMqaAttnBackend(runner)


def _check_supported_deployment() -> None:
    # Neither PD transfer nor HiCache offload carries the index-key cache.
    if get_disagg().disaggregation_mode != "null":
        raise NotImplementedError(
            "Sparse MQA attention does not support PD disaggregation yet."
        )
    if get_memory().enable_hierarchical_cache:
        raise NotImplementedError(
            "Sparse MQA attention does not support --enable-hierarchical-cache."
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
        self.kernels = _select_kernels(self.req_to_token.device)
        if self.kernels == "gfx950":
            if get_parallel().dcp_enabled:
                raise NotImplementedError("Sparse MQA on gfx950 does not support DCP.")
            self.needs_cpu_seq_lens = True
        else:
            from sglang.srt.layers.attention.dsa.utils import resolve_num_sms

            # SM100 DeepGEMM paged MQA logits take at most one row per SM.
            self.num_sms = resolve_num_sms()
        self._attend = _attention_kernel(kernels=self.kernels, fp8=pool.is_fp8)

    # ------------------------------------------------------------------
    # Metadata: everything is derived from the forward batch per layer.
    # ------------------------------------------------------------------
    def init_forward_metadata(self, forward_batch: ForwardBatch):
        pass

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        if self.kernels == "gfx950":
            raise NotImplementedError("Sparse MQA on gfx950 requires eager mode.")

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def glue_draft_metadata(self) -> str:
        return ""

    def update_verify_buffers_to_fill_after_draft(self, spec_info, cuda_graph_bs):
        pass

    def draft_extend_metadata_captured_in_graph(self) -> bool:
        return True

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
        mqa_index_q: torch.Tensor,
        mqa_index_k: torch.Tensor,
        mqa_index_weights: torch.Tensor,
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
        mqa_index_q: torch.Tensor,
        mqa_index_k: torch.Tensor,
        mqa_index_weights: torch.Tensor,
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
        index_q: torch.Tensor,
        index_k: torch.Tensor,
        index_weights: torch.Tensor,
    ) -> torch.Tensor:
        num_rows = q.shape[0]
        if save_kv_cache:
            self._store(layer, forward_batch, k, v, index_k)
        rows = query_rows(forward_batch, num_rows)
        slots = self._topk_slots(
            layer, forward_batch, rows, index_q=index_q, index_weights=index_weights
        )
        q = q.reshape(num_rows, layer.tp_q_head_num, SPARSE_MQA_HEAD_DIM)
        out = q.new_empty(num_rows, layer.tp_q_head_num, SPARSE_MQA_HEAD_DIM)
        self._attend(
            q.contiguous(),
            self.token_to_kv_pool.get_kv_rows(layer.layer_id),
            slots.unsqueeze(1),
            layer.scaling,
            None,
            rows.context_lens.clamp(max=self.index_topk),
            out,
        )
        return out.flatten(1)

    def _store(self, layer, forward_batch, k, v, index_k) -> None:
        loc = forward_batch.out_cache_loc
        self.token_to_kv_pool.set_kv_rows(layer.layer_id, loc, k, v)
        self.token_to_kv_pool.set_index_k_buffer(layer.layer_id, loc, index_k)

    def _topk_slots(
        self,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        rows: SparseMqaRows,
        *,
        index_q: torch.Tensor,
        index_weights: torch.Tensor,
    ) -> torch.Tensor:
        """int32 [rows, index_topk] KV slots of each row's top-k keys, -1 padded."""
        if self.kernels == "gfx950":
            from sglang.kernels.ops.attention.dsa.sparse_mqa_hip import topk_slots

            seq_lens_cpu = forward_batch.seq_lens_cpu
            width = self.score_width
            if seq_lens_cpu is not None and seq_lens_cpu.numel():
                width = -(-int(seq_lens_cpu.max()) // INDEX_PAGE) * INDEX_PAGE
            page_table = (
                self.req_to_token[:, :width:INDEX_PAGE][forward_batch.req_pool_indices]
                // INDEX_PAGE
            )
            return topk_slots(
                index_q,
                index_weights,
                self.token_to_kv_pool.get_index_k_buffer(layer.layer_id),
                page_table,
                rows.requests,
                rows.context_lens,
                self.index_topk,
            )

        from flashinfer import top_k_page_table_transform

        num_rows = rows.requests.shape[0]
        index_keys = self.token_to_kv_pool.get_index_k_buffer(layer.layer_id)
        # Only the page column is gathered; top-k maps positions through the
        # pool's req_to_token rows in place.
        page_table = (
            self.req_to_token[:, ::INDEX_PAGE][forward_batch.req_pool_indices]
            // INDEX_PAGE
        )
        slots = torch.empty(
            (num_rows, self.index_topk), dtype=torch.int32, device=index_q.device
        )
        for start in range(0, num_rows, self.num_sms):
            end = min(num_rows, start + self.num_sms)
            requests = rows.requests[start:end]
            context_lens = rows.context_lens[start:end]
            scores = fp8_mqa_scores(
                index_q[start:end],
                index_weights[start:end],
                index_keys,
                block_table=page_table[requests],
                context_lens=context_lens,
                score_width=self.score_width,
                num_sms=self.num_sms,
            )
            slots[start:end] = top_k_page_table_transform(
                scores,
                self.req_to_token,
                context_lens,
                self.index_topk,
                row_to_batch=forward_batch.req_pool_indices[requests].to(torch.int32),
                dsa_graph_safe=True,
            )
        return slots


class SparseMqaMultiStepDraftBackend:
    """Per-step sparse MQA backends of a chain MTP draft. The steps need no
    metadata: each reads its rows off the forward batch the draft worker
    advances."""

    def __init__(
        self, model_runner: ModelRunner, topk: int, speculative_num_steps: int
    ):
        if topk != 1:
            raise NotImplementedError(
                "Mistral 5 MTP supports chain drafts only (--speculative-eagle-topk 1)."
            )
        _check_supported_deployment()
        self.attn_backends = [
            SparseMqaAttnBackend(model_runner) for _ in range(speculative_num_steps - 1)
        ]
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
    """Rows of a decode, target-verify or (draft) extend forward. Positions are
    token indices (NoPE), so a row has position + 1 causal keys; draft decode
    steps advance the positions, not seq_lens."""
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
        ends = torch.cumsum(forward_batch.extend_seq_lens, dim=0).to(torch.int32)
        requests = torch.searchsorted(ends, row_ids, right=True).clamp_(
            max=forward_batch.batch_size - 1
        )
        requests = requests.to(torch.int32)
    context_lens = (forward_batch.positions[:num_rows] + 1).to(torch.int32)
    return SparseMqaRows(requests=requests, context_lens=context_lens)


def _attention_kernel(*, kernels: str, fp8: bool) -> Callable:
    """``(q, kv, indices, sm_scale, attn_sink, topk_length, out)`` sparse MQA."""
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
    num_sms: int,
) -> torch.Tensor:
    """[rows, score_width] sum_h w_h relu(q_h . k) of E4M3 queries
    [rows, 32 or 64, 128] over the paged FP8 keys of each row's block_table;
    entries past a row's length are not meaningful. DeepGEMM schedules the
    rows over num_sms SMs and takes at most one row per SM."""
    from sglang.srt.layers.attention.dsa.utils import (
        resolve_fp8_paged_mqa_logits_fn,
        resolve_paged_mqa_logits_metadata_fn,
    )

    num_rows = index_q.shape[0]
    lens = context_lens.view(num_rows, 1)
    schedule = resolve_paged_mqa_logits_metadata_fn()(lens, INDEX_PAGE, num_sms)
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
