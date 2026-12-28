"""Score compressed keys for Ling CSA.

Prefill uses dense DeepGEMM with per-query causal bounds. Decode uses TileLang
paged logits or the graph-safe gathered DeepGEMM fallback.
"""

import torch

from sglang.srt.configs.ling_csa_workspace import csa_score_chunk_size
from sglang.srt.layers.attention.ling.csa_ops import gather_csa_index_keys
from sglang.srt.runtime_context import get_exec


def dense_mqa_logits(query, key, scale, weights, start, end):
    import deep_gemm

    # Hopper's dense MQA kernel accepts 32 or 64 heads. Zero padding
    # preserves the original head weights and their normalization.
    if query.shape[1] < 32 and torch.cuda.get_device_capability(query.device)[0] == 9:
        rows, heads, width = query.shape
        padded_query = query.new_zeros((rows, 32, width))
        padded_weights = weights.new_zeros((rows, 32))
        padded_query[:, :heads].copy_(query)
        padded_weights[:, :heads].copy_(weights)
        query, weights = padded_query, padded_weights
    if key.numel() and (not key.is_contiguous() or key.data_ptr() % 16 != 0):
        key = key.clone(memory_format=torch.contiguous_format)
    if scale.numel() and (not scale.is_contiguous() or scale.data_ptr() % 16 != 0):
        scale = scale.clone(memory_format=torch.contiguous_format)
    # Use FP32 head weights and preserve absolute key columns so gathered
    # decode can extract the diagonal.
    return deep_gemm.fp8_mqa_logits(
        query, (key, scale), weights, start, end, clean_logits=False
    )


class LingCSAScoring:
    def _select_blocks_into(self, logits, counts, visible, out):
        from sglang.kernels.ops.attention.dsv4.topk import (
            topk_transform_kpool_ragged_v2,
        )

        # TopK reads float4 vectors. Preserve padded DeepGEMM strides when aligned.
        if logits.data_ptr() % 16 or logits.stride(0) % 4:
            rows, blocks = logits.shape
            aligned = logits.new_empty((rows, (blocks + 3) & -4))
            aligned[:, :blocks].copy_(logits)
            logits = aligned

        # KPOOL infers the block budget from this view. _select pre-fills the
        # remaining FlashMLA alignment columns with -1, including inactive rows.
        active = out[:, : self.token_budget + self.compress_ratio - 1]
        sort = get_exec().deterministic.enable_deterministic_inference
        topk_transform_kpool_ragged_v2(
            logits,
            counts,
            active,
            self.compress_ratio,
            token_seq_lens=visible,
            deterministic=sort,
        )
        if sort:
            from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
                _sort_valid_indices,
            )

            # Deterministic TopK fixes membership only. Keep padding last.
            active.copy_(_sort_valid_indices(active))

    def _all_visible_indices(self, metadata, device, rows):
        tokens = torch.arange(self.index_width, device=device, dtype=torch.int32)
        out = torch.full((rows, self.index_width), -1, device=device, dtype=torch.int32)
        count = metadata.visible_lengths.numel()
        if not count:
            return out
        step = csa_score_chunk_size(
            count, 0, 1, self.index_width, "paged_decode", all_visible=True
        )
        for start in range(0, count, step):
            end = min(start + step, count)
            out[start:end] = torch.where(
                tokens[None, :] < metadata.visible_lengths[start:end, None], tokens, -1
            )
        return out

    def _select(self, query, weights, metadata, buffer):
        out = torch.full(
            (query.shape[0], self.index_width),
            -1,
            device=query.device,
            dtype=torch.int32,
        )
        if metadata.is_decode or metadata.is_target_verify:
            return self._select_decode(query, weights, metadata, buffer, out)
        self._select_prefill(query, weights, metadata, buffer, out)
        return out

    def _select_prefill(self, query, weights, metadata, buffer, out):
        visible_lengths = metadata.visible_lengths
        row = 0
        for request, (prefix, length, active) in enumerate(
            zip(
                metadata.prefix_lens_cpu,
                metadata.extend_lens_cpu,
                metadata.active_request_mask_cpu,
            )
        ):
            lo, row = row, row + length
            if not active or not length:
                continue
            blocks = (prefix + length) // self.compress_ratio
            # Check the complete-request gather before allocating it. Chunking
            # only queries preserves every row's global block TopK.
            step = csa_score_chunk_size(
                length, blocks, query.shape[1], self.index_width, "prefill"
            )
            if blocks == 0:
                tokens = torch.arange(
                    self.index_width, device=query.device, dtype=torch.int32
                )
                for start in range(lo, row, step):
                    end = min(start + step, row)
                    out[start:end] = torch.where(
                        tokens[None, :] < visible_lengths[start:end, None],
                        tokens,
                        -1,
                    )
                continue
            key, scale = gather_csa_index_keys(
                buffer, blocks, metadata.real_page_table[request]
            )
            for start in range(lo, row, step):
                end = min(start + step, row)
                visible = visible_lengths[start:end]
                counts = visible // self.compress_ratio
                logits = dense_mqa_logits(
                    query[start:end],
                    key,
                    scale,
                    weights[start:end],
                    torch.zeros_like(visible, dtype=torch.int32),
                    counts,
                )
                self._select_blocks_into(logits, counts, visible, out[start:end])
                del logits
            # Release before the next request's gather allocates another K.
            del key, scale

    def _select_decode(self, query, weights, metadata, buffer, out):
        from sglang.kernels.ops.attention.ling.csa_mqa import (
            HAS_TILELANG,
            ling_csa_paged_mqa_logits,
        )

        tables = metadata.real_page_table
        rows = min(tables.shape[0], query.shape[0])
        if not rows:
            return out
        page_size = buffer.shape[1] // (self.head_dim + 4)
        blocks = tables.shape[1] * page_size
        visible = metadata.visible_lengths[:rows]
        counts = (visible // self.compress_ratio).clamp_max(blocks).to(torch.int32)

        def select(logits, start, end):
            self._select_blocks_into(
                logits, counts[start:end], visible[start:end], out[start:end]
            )

        if blocks == 0:
            tail = torch.arange(
                self.compress_ratio - 1, device=query.device, dtype=torch.int32
            )
            out[:rows, : self.compress_ratio - 1] = torch.where(
                tail < visible[:, None], tail, -1
            )
            return out

        step = csa_score_chunk_size(
            rows,
            blocks,
            query.shape[1],
            self.index_width,
            "paged_decode" if HAS_TILELANG else "gathered_decode",
        )
        if HAS_TILELANG:
            for start in range(0, rows, step):
                end = min(start + step, rows)
                logits = ling_csa_paged_mqa_logits(
                    query[start:end],
                    weights[start:end],
                    buffer,
                    tables[start:end],
                    counts[start:end],
                    compressed_page_size=page_size,
                )
                select(logits, start, end)
                del logits
        else:
            # Static padded gathers and device-side windows remain valid on
            # graph replay when the request lengths and page IDs change.
            offsets = (
                torch.arange(step, device=query.device, dtype=torch.int32) * blocks
            )
            for start in range(0, rows, step):
                end = min(start + step, rows)
                size = end - start
                key, scale = gather_csa_index_keys(
                    buffer,
                    size * blocks,
                    tables[start:end].clamp_min(0).flatten(),
                )
                ks = offsets[:size]
                logits = dense_mqa_logits(
                    query[start:end],
                    key,
                    scale,
                    weights[start:end],
                    ks,
                    ks + counts[start:end],
                )
                diagonal = logits.as_strided(
                    (size, blocks), (logits.stride(0) + blocks, 1)
                )
                select(diagonal, start, end)
                del diagonal, logits, key, scale

        return out
