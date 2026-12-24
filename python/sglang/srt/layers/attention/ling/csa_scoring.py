"""Score compressed keys for Ling CSA.

Prefill uses dense DeepGEMM with per-query causal bounds. Decode uses TileLang
paged logits or the graph-safe gathered DeepGEMM fallback.
"""

import torch


def use_paged_decode_logits():
    from sglang.kernels.ops.attention.ling.csa_mqa import HAS_TILELANG
    from sglang.srt.environ import envs

    return HAS_TILELANG and envs.SGLANG_LING_CSA_PAGED_DECODE.get()


def decode_chunk_size(
    batch_size,
    max_blocks,
    *,
    heads,
    index_width,
    paged=False,
    fused_select=False,
    candidate_width=0,
    logits_copies=1,
    policy_bytes_per_logit=0,
    logits_scratch_bytes=None,
):
    from sglang.srt.configs.ling_csa_workspace import csa_score_chunk_size
    from sglang.srt.environ import envs

    logits_budget = None
    if not paged:
        mb = envs.SGLANG_LING_CSA_DECODE_LOGITS_BUDGET_MB.get()
        if mb <= 0:
            raise ValueError("SGLANG_LING_CSA_DECODE_LOGITS_BUDGET_MB must be positive")
        logits_budget = mb << 20
    return csa_score_chunk_size(
        batch_size,
        max_blocks,
        heads,
        index_width,
        "paged_decode" if paged else "gathered_decode",
        logits_budget_bytes=logits_budget,
        logits_scratch_bytes=logits_scratch_bytes,
        fused_select=fused_select,
        # Account for candidate buffers and per-logit scratch space.
        extra_bytes_per_row=64 * candidate_width + policy_bytes_per_logit * max_blocks,
        logits_copies=logits_copies,
    )


def prefill_chunk_size(
    rows,
    blocks,
    *,
    heads,
    index_width,
    fused_select=False,
    tile_shortlist=False,
    candidate_width=0,
    reserved_bytes=0,
    logits_copies=1,
    policy_bytes_per_logit=0,
    logits_scratch_bytes=None,
):
    from sglang.srt.configs.ling_csa_workspace import csa_score_chunk_size

    return csa_score_chunk_size(
        rows,
        blocks,
        heads,
        index_width,
        "prefill",
        logits_scratch_bytes=logits_scratch_bytes,
        fused_select=fused_select,
        tile_shortlist=tile_shortlist,
        extra_bytes_per_row=64 * candidate_width + policy_bytes_per_logit * blocks,
        reserved_bytes=reserved_bytes,
        logits_copies=logits_copies,
    )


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
    def _scoring_workspace_options(self):
        return {}

    def _use_paged_decode_logits(self):
        return use_paged_decode_logits()

    def _mqa_block_logits(self, *args):
        return dense_mqa_logits(*args)

    def _fused_select(self):
        """Whether the fused selector runs; the workspace plan budgets for it."""
        from sglang.kernels.ops.attention.ling.csa_select import (
            fused_select_available,
        )
        from sglang.srt.environ import envs

        return envs.SGLANG_LING_CSA_FUSE_SELECT.get() and fused_select_available(
            self.compress_ratio, self.token_budget
        )

    def _select_blocks_into(
        self,
        logits,
        positions,
        lengths,
        out,
        *,
        block_ids_only=False,
        tile_shortlist=False,
    ):
        from sglang.srt.environ import envs

        if logits.is_cuda and envs.SGLANG_OPT_USE_TOPK_V2.get():
            from sglang.kernels.ops.attention.ling.csa_select import (
                ling_csa_select_and_expand_topk_v2,
            )

            ling_csa_select_and_expand_topk_v2(
                logits,
                positions,
                self.compress_ratio,
                self.token_budget,
                out=out,
                block_ids_only=block_ids_only,
                sort_block_ids=envs.SGLANG_LING_CSA_SORT_TOPK.get(),
            )
            return

        from sglang.kernels.ops.attention.ling.csa_select import (
            can_fuse_select_and_expand,
            ling_csa_select_and_expand_fused,
        )
        from sglang.srt.layers.attention.ling.csa_ops import select_and_expand_eager

        if logits.is_cuda and self._fused_select():
            # The chunk was sized without the eager selector's temporaries.
            if not can_fuse_select_and_expand(
                logits, self.compress_ratio, self.token_budget
            ):
                raise RuntimeError(
                    "Ling CSA logits cannot take the fused selector: "
                    f"dtype={logits.dtype}, strides={tuple(logits.stride())}"
                )
            ling_csa_select_and_expand_fused(
                logits,
                positions,
                self.compress_ratio,
                self.token_budget,
                out=out,
                block_ids_only=block_ids_only,
                tile_shortlist=tile_shortlist,
            )
        else:
            assert not block_ids_only  # Do not substitute a different top-k ordering.
            selected = select_and_expand_eager(
                logits, positions, lengths, self.compress_ratio, self.token_budget
            )
            out.fill_(-1)
            out[:, : selected.shape[1]] = selected

    def _all_visible_indices(self, metadata, device, rows):
        from sglang.srt.configs.ling_csa_workspace import csa_score_chunk_size

        tokens = torch.arange(self.index_width, device=device, dtype=torch.int32)
        out = torch.full((rows, self.index_width), -1, device=device, dtype=torch.int32)
        count = metadata.visible_lengths.numel()
        if not count:
            return out
        step = csa_score_chunk_size(count, 0, 1, self.index_width, "paged_decode")
        for start in range(0, count, step):
            end = min(start + step, count)
            out[start:end] = torch.where(
                tokens[None, :] < metadata.visible_lengths[start:end, None], tokens, -1
            )
        return out

    @staticmethod
    def _gather_keys(cache, layer, count, pages):
        # The cache's geometry carries compressed_page_size (64 / r).
        key, scale = cache.gather_dense(layer, count, pages)
        return key.view(torch.float8_e4m3fn), scale.view(torch.float32).reshape(-1)

    def _select(
        self,
        query,
        weights,
        metadata,
        cache,
        layer,
        row_split=None,
        *,
        block_ids_only=False,
    ):
        # With a row split, query holds this rank's rows only and out is padded to
        # the all-gather's per-rank row count.
        rows = query.shape[0] if row_split is None else row_split.num_local_rows
        out = torch.full(
            (rows, self.block_budget if block_ids_only else self.index_width),
            -1,
            device=query.device,
            dtype=torch.int32,
        )
        if metadata.is_decode or getattr(metadata, "is_target_verify", False):
            return self._select_decode(
                query,
                weights,
                metadata,
                cache,
                layer,
                out,
            )
        else:
            self._select_prefill(
                query,
                weights,
                metadata,
                cache,
                layer,
                out,
                row_split=row_split,
                block_ids_only=block_ids_only,
            )
        return out

    def _select_prefill(
        self,
        query,
        weights,
        metadata,
        cache,
        layer,
        out,
        row_split=None,
        *,
        block_ids_only=False,
    ):
        from sglang.srt.environ import envs

        tile_shortlist = envs.SGLANG_ENABLE_LING_CSA_TILE_SHORTLIST.get()
        if row_split is None:
            visible_lengths = metadata.visible_lengths
            logical_offsets = metadata.logical_offsets
            bounds, row = [], 0
            for length in metadata.extend_lens_cpu:
                bounds.append((row, row + length))
                row += length
        else:
            visible_lengths = row_split.visible_lengths
            logical_offsets = row_split.logical_offsets
            bounds = row_split.request_bounds
        for request, ((lo, row), prefix, length, active) in enumerate(
            zip(
                bounds,
                metadata.prefix_lens_cpu,
                metadata.extend_lens_cpu,
                metadata.active_request_mask_cpu,
            )
        ):
            if not active or lo == row:
                continue
            # Keys cover the whole request; only the scored rows are split.
            blocks = (prefix + length) // self.compress_ratio
            # Check the complete-request gather before allocating it. Chunking
            # only queries preserves every row's global block TopK.
            step = prefill_chunk_size(
                row - lo,
                blocks,
                heads=query.shape[1],
                index_width=self.index_width,
                fused_select=self._fused_select(),
                tile_shortlist=tile_shortlist,
                **self._scoring_workspace_options(),
            )
            if blocks == 0:
                if block_ids_only:
                    # No complete group; the receiver reconstructs the tail.
                    continue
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
            key, scale = self._gather_keys(
                cache, layer, blocks, metadata.real_page_table[request]
            )
            for start in range(lo, row, step):
                end = min(start + step, row)
                visible = visible_lengths[start:end]
                logits = self._mqa_block_logits(
                    query[start:end],
                    key,
                    scale,
                    weights[start:end],
                    torch.zeros_like(visible, dtype=torch.int32),
                    (visible // self.compress_ratio).to(torch.int32),
                )
                self._select_blocks_into(
                    logits,
                    logical_offsets[start:end],
                    visible,
                    out[start:end],
                    block_ids_only=block_ids_only,
                    tile_shortlist=tile_shortlist,
                )
                del logits
            # Release before the next request's gather allocates another K.
            del key, scale

    def _select_decode(self, query, weights, metadata, cache, layer, out):
        tables = metadata.real_page_table
        rows = min(tables.shape[0], query.shape[0])
        if not rows:
            return out
        blocks = tables.shape[1] * cache.compressed_page_size
        visible = metadata.visible_lengths[:rows]
        positions = metadata.logical_offsets[:rows]
        counts = (visible // self.compress_ratio).clamp_max(blocks).to(torch.int32)

        def select(logits, start, end):
            self._select_blocks_into(
                logits, positions[start:end], visible[start:end], out[start:end]
            )

        if blocks == 0:
            step = decode_chunk_size(
                rows,
                blocks,
                heads=query.shape[1],
                index_width=self.index_width,
                paged=True,
                fused_select=self._fused_select(),
                **self._scoring_workspace_options(),
            )
            for start in range(0, rows, step):
                end = min(start + step, rows)
                logits = torch.empty(
                    (end - start, 0), dtype=torch.float32, device=query.device
                )
                select(logits, start, end)
                del logits
        elif self._use_paged_decode_logits():
            from sglang.kernels.ops.attention.ling.csa_mqa import (
                ling_csa_paged_mqa_logits,
            )

            step = decode_chunk_size(
                rows,
                blocks,
                heads=query.shape[1],
                index_width=self.index_width,
                paged=True,
                fused_select=self._fused_select(),
                **self._scoring_workspace_options(),
            )
            for start in range(0, rows, step):
                end = min(start + step, rows)
                logits = ling_csa_paged_mqa_logits(
                    query[start:end],
                    weights[start:end],
                    cache.get_buffer(layer),
                    tables[start:end],
                    counts[start:end],
                    compressed_page_size=cache.compressed_page_size,
                )
                select(logits, start, end)
                del logits
        else:
            # Static padded gathers and device-side windows remain valid on
            # graph replay when the request lengths and page IDs change.
            step = decode_chunk_size(
                rows,
                blocks,
                heads=query.shape[1],
                index_width=self.index_width,
                fused_select=self._fused_select(),
                **self._scoring_workspace_options(),
            )
            offsets = (
                torch.arange(step, device=query.device, dtype=torch.int32) * blocks
            )
            for start in range(0, rows, step):
                end = min(start + step, rows)
                size = end - start
                key, scale = self._gather_keys(
                    cache,
                    layer,
                    size * blocks,
                    tables[start:end].clamp_min(0).flatten(),
                )
                ks = offsets[:size]
                logits = self._mqa_block_logits(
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
