"""The full top-k of the ratio-1/2 index layers outside the candidate scheme:
DeepGEMM prefill on SM90 and SM100+, DeepGEMM decode on SM100+, torch elsewhere."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.attention.deep_select import (
    is_deep_select_supported,
    topk_page_transform,
)
from sglang.kernels.ops.attention.dsa.litetopk_prefill import fp4_indexer_topk
from sglang.kernels.ops.attention.dsa.litetopk_prefill.fp4_indexer import (
    FP4_INDEXER_MAX_KEYS,
)
from sglang.kernels.ops.attention.dsv4.index_logits import (
    deep_gemm_fp4_paged_mqa_logits,
)
from sglang.srt.layers.attention.dsa.flashinfer_throwaway_topk import (
    DSv41ThrowawayTopK,
    can_use_dsv41_throwaway_prefill,
)

from .scoring import (
    decode_scores,
    dense_prefill_topk,
    get_deep_gemm_decode_data,
    get_deep_gemm_prefill_data,
    prefill_requests,
    select_decode,
    sharded_dense_prefill_topk,
    write_prefill,
)
from .types import (
    DecodeInputs,
    PrefillInputs,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    from .scoring import DeepGEMMPrefillData
    from .selector import TopKSelector


def _lite_topk_wins(num_rows: int, max_len: int) -> bool:
    """Whether LiteTopK beats the dense path on a chunk of ``num_rows`` query rows scored by this rank."""
    # LiteTopK needs enough rows or rows x keys to fill the GPU: full/half chunks (>= 8192 rows) win at every
    # context length, and smaller chunks (>= 512 rows) win once rows x keys reaches 64M.
    return num_rows >= 8192 or (num_rows >= 512 and num_rows * max_len >= 1 << 26)


class FullTopKIndexer:
    def __init__(
        self,
        *,
        token_to_kv_pool: DeepSeekV4TokenToKVPool,
        req_to_token: torch.Tensor,
        use_deep_gemm_prefill: bool,
        use_deep_gemm_decode: bool,
        selector: TopKSelector,
        use_prefill_lite_topk: bool = False,
    ):
        self.token_to_kv_pool = token_to_kv_pool
        self.req_to_token = req_to_token
        self.use_deep_gemm_prefill = use_deep_gemm_prefill
        self.use_prefill_lite_topk = use_prefill_lite_topk
        self.use_deep_gemm_decode = use_deep_gemm_decode
        self.selector = selector
        # DeepSelect's paged decode fuses its own selection, so FlashInfer skips it.
        self.use_deep_select_decode = (
            selector.backend.is_sgl_kernel()
            and not use_deep_gemm_decode
            and is_deep_select_supported()
        )
        self._throwaway = (
            DSv41ThrowawayTopK() if can_use_dsv41_throwaway_prefill() else None
        )

    def topk_prefill(self, inputs: PrefillInputs) -> None:
        if self.use_deep_gemm_prefill:
            self._deep_gemm_prefill(inputs)
        else:
            self._torch_prefill(inputs)

    def topk_decode(self, inputs: DecodeInputs) -> None:
        if self.use_deep_gemm_decode:
            self._deep_gemm_decode(inputs)
        else:
            self._torch_decode(inputs)

    def _deep_gemm_prefill(self, inputs: PrefillInputs) -> None:
        inputs.reset_outputs()
        data = get_deep_gemm_prefill_data(inputs)
        if data is None:
            return
        out = inputs.out_raw_indices[: data.num_rows]
        shard = inputs.row_shard
        max_len = max(data.lens_per_request)
        if (
            self.use_prefill_lite_topk
            and data.k_slots.shape[0] <= FP4_INDEXER_MAX_KEYS
            and _lite_topk_wins(
                data.num_rows if shard is None else shard.rows_per_rank(data.num_rows),
                max_len,
            )
        ):
            if shard is None:
                self._prefill_lite_topk(inputs, data, out, max_len=max_len)
            else:
                local = out.new_full(
                    (shard.rows_per_rank(data.num_rows), out.shape[1]), -1
                )
                local_data = data.narrow(shard.local_rows(data.num_rows))
                local_max_len = max(
                    (
                        ln
                        for ln, nr in zip(
                            local_data.lens_per_request, local_data.rows_per_request
                        )
                        if nr > 0
                    ),
                    default=0,
                )
                self._prefill_lite_topk(
                    inputs,
                    local_data,
                    local[: local_data.num_rows],
                    max_len=local_max_len,
                )
                out.copy_(shard.gather(local, data.num_rows))
            data.write_page_indices(inputs)
            return
        if self._throwaway is not None and self._throwaway.can_prefill(
            num_heads=inputs.indexer.n_local_heads,
            top_k=inputs.indexer.index_topk,
            compression_ratio=inputs.compress_ratio,
            expected_ratio=2,
            has_row_shard=shard is not None,
        ):
            kv_fp4, kv_sf = self.token_to_kv_pool.get_low_ratio_index_k_fp4(
                inputs.layer_id, data.k_slots
            )
            self._throwaway.prefill_full_topk(
                q_fp4=data.q_fp4,
                q_sf=data.q_sf,
                weights=data.weights,
                k_fp4=kv_fp4,
                k_sf=kv_sf,
                request_starts=data.request_starts,
                compress_lens=data.compress_lens,
                lens_per_request=data.lens_per_request,
                rows_per_request=data.rows_per_request,
                compression_ratio=inputs.compress_ratio,
                out=out,
            )
            data.write_page_indices(inputs)
            return
        kv = self.token_to_kv_pool.get_low_ratio_index_k_fp4(
            inputs.layer_id, data.k_slots
        )
        if shard is None:
            dense_prefill_topk(data, kv, out=out, selector=self.selector)
        else:
            sharded_dense_prefill_topk(
                data, kv, out=out, shard=shard, selector=self.selector
            )
        data.write_page_indices(inputs)

    def _prefill_lite_topk(
        self,
        inputs: PrefillInputs,
        data: DeepGEMMPrefillData,
        out: torch.Tensor,
        *,
        max_len: int,
    ) -> None:
        """Request-local compressed positions into ``out`` from the fp4 indexer + bf16 top-k."""
        # The indexer's scale tensor map needs a multiple of 4 keys: pad with slot 0, past every row's range.
        slots = data.k_slots
        pad = -slots.shape[0] % 4
        if pad:
            slots = torch.cat([slots, slots[:1].expand(pad)])
        kv_fp4, kv_sf = self.token_to_kv_pool.get_low_ratio_index_k_fp4(
            inputs.layer_id, slots
        )
        fp4_indexer_topk(
            data.q_fp4,
            data.q_sf,
            data.weights.to(torch.bfloat16),
            kv_fp4,
            kv_sf,
            data.request_starts,
            data.request_starts + data.compress_lens,
            out.shape[1],
            max_len=max_len,
            out=out,
        )

    def _torch_prefill(self, inputs: PrefillInputs) -> None:
        requests = prefill_requests(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
        )
        for request, chunks in requests:
            for chunk in chunks:
                _, idx = self.selector.dense(chunk.scores, request.k)
                write_prefill(inputs, request, chunk, idx)

    def _deep_gemm_decode(self, inputs: DecodeInputs) -> None:
        data = get_deep_gemm_decode_data(inputs, self.token_to_kv_pool)
        metadata = inputs.paged_metadata
        if isinstance(metadata.deep_gemm_metadata, list):
            topk_plans = metadata.topk_metadata_chunks
            assert not metadata.use_topk_v2 or topk_plans is not None
            for chunk_idx, (rows, plan) in enumerate(metadata.row_chunks()):
                q, lens, table, indices = data.paged_logits_args(metadata, rows)
                logits = deep_gemm_fp4_paged_mqa_logits(
                    q,
                    data.k_cache,
                    data.weights[rows],
                    lens,
                    table,
                    plan,
                    metadata.max_compressed_seq_len,
                    indices=indices,
                )
                # TODO(dark): add bf16 topk
                self.selector.paged_from_metadata(
                    logits,
                    metadata,
                    inputs.out_page_indices,
                    rows=rows,
                    plan=topk_plans[chunk_idx] if topk_plans is not None else None,
                )
            return
        q, lens, table, indices = data.paged_logits_args(metadata)
        logits = deep_gemm_fp4_paged_mqa_logits(
            q,
            data.k_cache,
            data.weights,
            lens,
            table,
            metadata.deep_gemm_metadata,
            metadata.max_compressed_seq_len,
            indices=indices,
        )
        # TODO(dark): add bf16 topk
        self.selector.paged_from_metadata(logits, metadata, inputs.out_page_indices)

    def _torch_decode(self, inputs: DecodeInputs) -> None:
        d = decode_scores(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            compute_topk_plan=(
                self.selector.needs_topk_plan and not self.use_deep_select_decode
            ),
        )
        if d is None:
            return
        if self.use_deep_select_decode:
            metadata = inputs.paged_metadata
            topk_page_transform(
                d.scores,
                inputs.indexer.index_topk,
                page_table=metadata.page_table[: d.bs],
                page_size=metadata.compressed_page_size,
                end=d.lens.to(torch.int32),
                sorted_index=False,
                output_idx=inputs.out_page_indices[: d.bs],
            )
            return
        select_decode(inputs, d, inputs.indexer.index_topk, selector=self.selector)
