from __future__ import annotations

import torch

from sglang.kernels.ops.attention.dsa.sail.indexer import (
    fused_k_norm_rope_store_mxfp4,
    fused_q_rope_quant,
)
from sglang.kernels.ops.attention.dsa.sail.mqa_logits import (
    mqa_logits,
    paged_mqa_logits,
    paged_mqa_metadata,
)
from sglang.kernels.ops.kvcache.sail.dsa import (
    gather_index_rows,
    quantize_store_mxfp4,
    store_index_rows,
)
from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8
from sglang.kernels.ops.quantization.sail.dsa import quantize_mxfp4
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.attention import (
    indexer_bytes_per_token,
    indexer_format,
)
from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import dcp_gather_request_rows
from sglang.srt.layers.attention.dsa.dsa_indexer import (
    Indexer,
    _index_k_dcp,
    _index_k_write_targets,
)
from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool
from sglang.srt.layers.attention.dsa.paged_mqa_logits_backend import (
    DSAPagedMQALogitsBackend,
)
from sglang.srt.layers.attention.dsa.utils import (
    resolve_fp8_mqa_logits_fn,
    resolve_fp8_paged_mqa_logits_fn,
)
from sglang.srt.layers.dcp.layout import get_dcp_lens
from sglang.srt.mem_cache.dsa_cache_layer_split import LayerSplitIndexKeyCache
from sglang.srt.mem_cache.index_key_cache import IndexKeyCache
from sglang.srt.mem_cache.page_interleave_pool import _PageInterleaveIndexKeyCache
from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.runtime_context import get_exec, get_parallel, get_spec


def indexer_weight_rows(name, weight, pending, block_size, block_dequant):
    """Pair quantized wk/gate weights with scales and dequantize per output channel or block."""
    module, suffix = name.rsplit(".", 1)
    is_scale = suffix in ("weight_scale", "weight_scale_inv")
    if not is_scale and weight.dtype not in (torch.int8, torch.float8_e4m3fn):
        return weight.clone()
    entry = pending.setdefault(module, {})
    entry["scale" if is_scale else "weight"] = weight.clone()
    if "weight" not in entry or "scale" not in entry:
        return None
    pending.pop(module)
    quant, scale = entry["weight"], entry["scale"]
    if scale.numel() == quant.shape[0]:
        return (quant.float() * scale.float().reshape(-1, 1)).to(torch.bfloat16)
    return block_dequant(quant, scale, block_size, torch.bfloat16)


class SailIndexKeyCache(IndexKeyCache):
    """Keep a common uint8 page interface for host/PD; compute reads index-K in its actual format."""

    def __init__(self, pool, index_buf_size):
        self.format = indexer_format(
            pool.index_kpool, fp4_requested=pool.use_fp4_indexer
        )
        pool.use_fp4_indexer = self.format == "fp4"
        pool.use_bf16_indexer = self.format == "bf16"
        pool.index_k_dtype = {
            "bf16": torch.bfloat16,
            "int8": torch.int8,
            "fp4": torch.int8,
            "fp8": torch.float8_e4m3fn,
        }[self.format]
        pool.index_bytes_per_token = indexer_bytes_per_token(
            pool.index_head_dim, pool.index_kpool, fp4_requested=pool.use_fp4_indexer
        )
        super().__init__(pool, index_buf_size)

    def get_k_and_scale(
        self, layer_id, seq_len_tensor, page_indices, seq_len_sum, max_seq_len
    ):
        page_size = self.pool.index_page_size
        cumulative = torch.cumsum(seq_len_tensor.to(torch.int64), dim=0)
        tokens = torch.arange(
            seq_len_sum, device=page_indices.device, dtype=torch.int64
        )
        owners = torch.searchsorted(cumulative, tokens, right=True)
        starts = torch.cat((cumulative.new_zeros(1), cumulative[:-1]))
        offsets = tokens - starts[owners]
        slots = (
            page_indices[owners, offsets // page_size].long() * page_size
            + offsets % page_size
        )
        return gather_index_rows(
            self.get_buffer(layer_id),
            slots,
            page_size=page_size,
            key_bytes=self.pool.index_key_bytes_per_token,
            scale_bytes=0 if self.format == "bf16" else 4,
        )

    def move(self, tgt_loc, src_loc):
        if tgt_loc.numel() == 0:
            return
        assert self.pool.index_kpool == 1
        for buffer in self.buffer:
            if buffer.shape[0] == 0:
                continue
            buffer = self._kernel_view(buffer)
            keys, scales = gather_index_rows(
                buffer,
                src_loc.flatten(),
                page_size=self.pool.index_page_size,
                key_bytes=self.pool.index_key_bytes_per_token,
                scale_bytes=0 if self.format == "bf16" else 4,
            )
            store_index_rows(
                keys,
                None if self.format == "bf16" else scales,
                buffer,
                tgt_loc.flatten(),
                page_size=self.pool.index_page_size,
            )

    def store_quantized(self, layer_id, loc, index_k, index_k_scale):
        store_index_rows(
            index_k,
            index_k_scale,
            self.get_local_buffer(layer_id),
            loc,
            page_size=self.pool.index_page_size,
        )


class SailLayerSplitIndexKeyCache(LayerSplitIndexKeyCache, SailIndexKeyCache):
    def get_k_and_scale(
        self, layer_id, seq_len_tensor, page_indices, seq_len_sum, max_seq_len
    ):
        result = SailIndexKeyCache.get_k_and_scale(
            self,
            layer_id,
            seq_len_tensor,
            page_indices,
            seq_len_sum,
            max_seq_len,
        )
        self.pool.prefetch_kv_buffer(layer_id)
        return result


class SailPageInterleaveIndexKeyCache(_PageInterleaveIndexKeyCache, SailIndexKeyCache):
    def store_quantized(self, layer_id, loc, index_k, index_k_scale):
        for buffer, slots, rows in self.write_targets(layer_id, loc):
            store_index_rows(
                index_k if rows is None else index_k.index_select(0, rows),
                index_k_scale
                if rows is None or index_k_scale is None
                else index_k_scale.index_select(0, rows),
                buffer,
                slots,
                page_size=self.pool.index_page_size,
            )


class SailIndexer(Indexer):
    """Multi-dtype writers and the new weighted DeepGEMM interface for SAIL DSA."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mqa_logits_budget_bytes = {}
        self.format = indexer_format(fp4_requested=get_exec().kernel.enable_fp4_indexer)
        self.bf16_indexer = self.format == "bf16"
        self.use_int8 = self.format == "int8"
        self.use_fp4 = self.format == "fp4"
        if self.use_fp4 and self.head_dim != 128:
            raise ValueError(
                f"SAIL MXFP4 indexer requires index_head_dim=128, got {self.head_dim}."
            )
        self.use_torch_mqa_logits = (
            self.format == "fp8" and envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.get()
        )
        self.use_prefill_lite_topk = False
        self.paged_mqa_logits_backend = DSAPagedMQALogitsBackend.DEEPGEMM
        self._HEAD_DIM_WITH_SF = (
            self.head_dim
            if self.bf16_indexer
            else self.head_dim // 2 + 4
            if self.use_fp4
            else self.head_dim + 4
        )
        if self.use_torch_mqa_logits:
            # The FP8 debug fallback does not depend on the vendor weighted logits API.
            return
        import deep_gemm

        names = (
            ("bf16_mqa_logits", "bf16_paged_mqa_logits")
            if self.bf16_indexer
            else ("fp8_fp4_mqa_logits", "fp8_fp4_paged_mqa_logits")
            if self.use_fp4
            else ("int8_mqa_logits", "int8_paged_mqa_logits")
            if self.use_int8
            else ("fp8_mqa_logits", "fp8_paged_mqa_logits")
        )
        missing = [name for name in names if not hasattr(deep_gemm, name)]
        if missing:
            raise ValueError(f"Installed SAIL DeepGEMM lacks indexer APIs: {missing}")

    def gather_attention_kv_cache(self, key, forward_batch):
        parallel = get_parallel()
        primary = parallel.attn_cp_group
        overlap = getattr(primary, "attn_cp_overlap_group", None)
        if overlap is None:
            raise RuntimeError(
                "SAIL DSA CP attention-KV overlap communicator is not initialized"
            )
        # Switch handles only within the gather call; index-K launches remain bound to the primary.
        with parallel.override(attn_cp_group=overlap):
            return Indexer.gather_attention_kv_cache(self, key, forward_batch)

    def _can_use_dsa_indexer_fusion(self, config, is_neox_style):
        return (
            super()._can_use_dsa_indexer_fusion(config, is_neox_style)
            and not is_neox_style
            and self.head_dim == 128
            and self.rope_head_dim == 64
            and getattr(config, "index_k_norm_type", "layer") == "layer"
        )

    def _fused_k_weights(self, x):
        key, gate = super()._fused_k_weights(x)
        return key.contiguous(), gate.contiguous()

    def _quantize_query(self, query, act_quant):
        if self.use_fp4:
            return quantize_mxfp4(query), None
        if self.bf16_indexer:
            return query, torch.ones(
                (*query.shape[:-1], 1), dtype=torch.float32, device=query.device
            )
        if self.use_int8:
            q, scale = per_token_quant_int8(query.contiguous().view(-1, self.head_dim))
            return q.view(query.shape), scale.view(*query.shape[:-1], 1)
        return super()._quantize_query(query, act_quant)

    def _apply_q_scale_and_softmax_scale(self, weights, q_scale):
        weights = weights.unsqueeze(-1) * self.softmax_scale
        return weights.to(torch.bfloat16) if self.use_fp4 else weights * q_scale

    def _scale_head_gates(self, weights_raw, q_scale):
        weights = weights_raw * self.n_heads**-0.5
        result = self._apply_q_scale_and_softmax_scale(weights, q_scale)
        return result if self.use_fp4 else result.float()

    def _get_logits_head_gate(self, x, q_scale):
        return self._apply_q_scale_and_softmax_scale(
            self._project_and_scale_head_gates(x), q_scale
        )

    def _graph_head_gates(self, x, weights_raw, q_scale, weights_proj_lora):
        if weights_proj_lora:
            from sglang.srt.layers.attention.dsa.dsa_prefill_cuda_graph import (
                GRAPH_WEIGHTS_PROJ_LORA_ERROR,
            )

            raise RuntimeError(GRAPH_WEIGHTS_PROJ_LORA_ERROR)
        return (
            self._scale_head_gates(weights_raw, q_scale)
            if self.use_dsa_indexer_fusion
            else self._get_logits_head_gate(x, q_scale)
        )

    def _fused_q_quant(self, q, weights_raw, positions):
        if self.use_fp4 or self.use_int8:
            if not self.skip_rope:
                return fused_q_rope_quant(
                    q,
                    weights_raw,
                    self.softmax_scale * self.n_heads**-0.5,
                    self._indexer_cos_sin_cache,
                    positions,
                    fp4=self.use_fp4,
                )
            quant, scale = self._quantize_query(q, None)
            return quant, self._scale_head_gates(weights_raw, scale)
        if self.bf16_indexer:
            if not self.skip_rope:
                q_rope = q[..., : self.rope_head_dim]
                dummy = torch.empty_like(q_rope)
                q_rope, _ = self.rotary_emb(positions, q_rope, dummy)
                q = q.clone()
                q[..., : self.rope_head_dim].copy_(q_rope)
            return q, self._scale_head_gates(weights_raw, 1.0)
        return super()._fused_q_quant(q, weights_raw, positions)

    def _fused_k_prepare_and_store(
        self, key_raw, positions, forward_batch, layer_id, act_quant, out_cache_loc=None
    ):
        if not (self.use_fp4 or self.use_int8 or self.bf16_indexer):
            return super()._fused_k_prepare_and_store(
                key_raw, positions, forward_batch, layer_id, act_quant, out_cache_loc
            )
        if self.use_fp4 and not self.skip_rope:
            pool = get_token_to_kv_pool()
            if hasattr(pool, "invalidate_index_buffer_for_layer"):
                pool.invalidate_index_buffer_for_layer(layer_id)
            if hasattr(pool, "_is_layer_owned") and not pool._is_layer_owned(layer_id):
                return
            loc = (
                forward_batch.out_cache_loc if out_cache_loc is None else out_cache_loc
            )
            dcp_size, dcp_rank = _index_k_dcp()
            targets = (
                ((pool.get_index_k_with_scale_buffer(layer_id), loc, None),)
                if dcp_size > 1
                else _index_k_write_targets(pool, layer_id, loc)
            )
            for buffer, loc, rows in targets:
                fused_k_norm_rope_store_mxfp4(
                    key_raw.contiguous()
                    if rows is None
                    else key_raw.index_select(0, rows),
                    buffer,
                    loc,
                    self.k_norm.weight,
                    self.k_norm.bias,
                    self.k_norm.variance_epsilon,
                    self._indexer_cos_sin_cache,
                    positions if rows is None else positions.index_select(0, rows),
                    page_size=pool.index_page_size,
                    dcp_size=dcp_size,
                    dcp_rank=dcp_rank,
                )
            return
        if self.skip_rope:
            key = self.k_norm(key_raw.contiguous())
        else:
            from sglang.kernels.ops.attention.dsa.indexer_k import (
                fused_k_indexer_norm_rope,
            )

            key = fused_k_indexer_norm_rope(
                key_raw.contiguous(),
                self.k_norm.weight,
                self.k_norm.bias,
                self.k_norm.variance_epsilon,
                self._indexer_cos_sin_cache,
                positions,
                hadamard=False,
                neox_style=False,
            )
        self._store_index_k_cache(
            forward_batch,
            layer_id,
            key,
            act_quant=act_quant,
            out_cache_loc=out_cache_loc,
        )

    def _write_index_k_cache(
        self, forward_batch, pool, layer_id, key, act_quant, out_cache_loc
    ):
        if not (self.use_fp4 or self.use_int8 or self.bf16_indexer):
            return super()._write_index_k_cache(
                forward_batch, pool, layer_id, key, act_quant, out_cache_loc
            )
        key = key.contiguous().view(-1, self.head_dim)
        if self.use_int8:
            key, scale = per_token_quant_int8(key)
        else:
            scale = None
        dcp_size, dcp_rank = _index_k_dcp()
        targets = (
            ((pool.get_index_k_with_scale_buffer(layer_id), out_cache_loc, None),)
            if dcp_size > 1
            else _index_k_write_targets(pool, layer_id, out_cache_loc)
        )
        for buffer, loc, rows in targets:
            if self.use_fp4:
                quantize_store_mxfp4(
                    key if rows is None else key.index_select(0, rows),
                    buffer,
                    loc,
                    page_size=pool.index_page_size,
                    dcp_size=dcp_size,
                    dcp_rank=dcp_rank,
                )
                continue
            store_index_rows(
                key if rows is None else key.index_select(0, rows),
                scale if rows is None or scale is None else scale.index_select(0, rows),
                buffer,
                loc,
                page_size=pool.index_page_size,
                dcp_size=dcp_size,
                dcp_rank=dcp_rank,
            )

    def _should_skip_logits_computation(self, forward_batch):
        if self.bf16_indexer:
            return False
        if (
            _index_k_dcp()[0] == 1
            and forward_batch.forward_mode.is_decode_or_idle()
            and not get_is_capture_mode()
        ):
            lengths = forward_batch.seq_lens_cpu
            return (
                lengths is not None
                and lengths.numel() > 0
                and int(lengths.max()) <= self.index_topk
            )
        return super()._should_skip_logits_computation(forward_batch)

    def _k_only_topk(self, metadata, forward_batch, device):
        if _index_k_dcp()[0] > 1 and forward_batch.forward_mode.is_decode_or_idle():
            from sglang.kernels.ops.attention.dsa.sail.topk import dcp_all_visible
            from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import (
                dcp_localize_compact,
            )

            slots = dcp_all_visible(
                metadata.get_seqlens_expanded(),
                metadata.get_page_table_64(),
                self.index_topk,
                get_token_to_kv_pool().page_size,
                get_parallel().attn_dcp_size,
            )
            out_len = metadata.attn_metadata.dcp_topk_length
            assert out_len is not None
            return dcp_localize_compact(slots, out_len[: slots.shape[0]])[0]
        return super()._k_only_topk(metadata, forward_batch, device)

    @staticmethod
    def _dcp_gather_index_k(layer_id, metadata, block_tables, seq_lens_cpu):
        pool = get_token_to_kv_pool()
        size, rank = _index_k_dcp()
        local_cpu = get_dcp_lens(seq_lens_cpu, size, rank)
        keys, scales = pool.get_index_k_scale_buffer(
            layer_id,
            get_dcp_lens(metadata.get_indexer_seq_len(), size, rank),
            block_tables,
            int(local_cpu.sum()),
            max(int(local_cpu.max()), 1),
        )
        rows = keys.shape[0]
        key_bytes = pool.index_key_bytes_per_token
        scale_bytes = 0 if pool.use_bf16_indexer else 4
        gathered = dcp_gather_request_rows(
            torch.cat(
                (
                    keys.view(torch.uint8).reshape(rows, key_bytes),
                    scales.view(torch.uint8).reshape(rows, scale_bytes),
                ),
                dim=1,
            ),
            seq_lens_cpu,
        )
        keys, scales = gathered.split((key_bytes, scale_bytes), dim=1)
        return keys.contiguous(), scales.contiguous()

    def _logits_chunk_rows(self, width, rows, device):
        from sglang.srt.layers.attention.mqa_logits_utils import mqa_logits_row_bytes

        row_bytes = mqa_logits_row_bytes(width)
        budget = self._get_mqa_logits_budget_bytes(device.index)
        limit = envs.SGLANG_SPARSE_INDEXER_MAX_LOGITS_MB.get() * 1024 * 1024
        if limit > 0:
            budget = min(budget, limit)
        if rows and row_bytes > budget:
            raise ValueError(
                f"One SAIL indexer logits row needs {row_bytes} bytes, budget={budget}"
            )
        return max(1, min(rows, budget // max(row_bytes, 1)))

    @staticmethod
    def _slice_query(q, start, end):
        return (
            (q[0][start:end], q[1][start:end]) if isinstance(q, tuple) else q[start:end]
        )

    @staticmethod
    def _pad_heads_for_deep_gemm(q, weights):
        if not isinstance(q, tuple):
            return Indexer._pad_heads_for_deep_gemm(q, weights)
        packed, scales = q
        heads = packed.shape[1]
        if heads >= 32:
            return q, weights, heads
        return (
            (
                torch.nn.functional.pad(packed, (0, 0, 0, 32 - heads)),
                torch.nn.functional.pad(scales, (0, 32 - heads)),
            ),
            torch.nn.functional.pad(weights, (0, 32 - heads)),
            heads,
        )

    @staticmethod
    def _paged_query_owners(forward_batch, metadata, rows, device):
        owners = metadata.get_token_to_batch_idx()
        speculative = (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        )
        # Captured metadata has one entry per query; eager metadata has one per request.
        query_rows = speculative and (
            len(metadata.get_dsa_extend_len_cpu()) != forward_batch.batch_size
        )
        if owners is None and (
            forward_batch.forward_mode.is_decode_or_idle() or query_rows
        ):
            # Construct row indices on-device to avoid pageable H2D copies during capture.
            owners = torch.arange(rows, dtype=torch.int32, device=device)
        elif owners is None:
            extends = torch.tensor(
                metadata.get_dsa_extend_len_cpu(), dtype=torch.int32, device=device
            )
            owners = torch.repeat_interleave(
                torch.arange(extends.numel(), dtype=torch.int32, device=device),
                extends,
                output_size=rows,
            )
        else:
            owners = owners[:rows].to(torch.int32)
        # Only request-level owners need the fixed draft stride; query rows are already expanded.
        stride = (
            get_spec().speculative_num_draft_tokens
            if speculative and not query_rows
            else 1
        )
        return owners, owners * stride

    def _get_topk_paged(self, forward_batch, layer_id, q_fp8, weights, metadata):
        pool = get_token_to_kv_pool()
        q_probe = q_fp8[0] if isinstance(q_fp8, tuple) else q_fp8
        rows = sum(metadata.get_dsa_extend_len_cpu())
        result = torch.full(
            (q_probe.shape[0], self.index_topk),
            -1,
            dtype=torch.int32,
            device=q_probe.device,
        )
        if rows == 0:
            return result
        q, gate, _ = self._pad_heads_for_deep_gemm(
            self._slice_query(q_fp8, 0, rows), weights[:rows].squeeze(-1)
        )
        q = (
            (q[0].unsqueeze(1), q[1].unsqueeze(1))
            if isinstance(q, tuple)
            else q.unsqueeze(1)
        )
        lengths = (
            metadata.get_seqlens_expanded()
            if (
                forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            )
            else metadata.get_seqlens_int32()
        )
        owners, table_rows = self._paged_query_owners(
            forward_batch, metadata, rows, q_probe.device
        )
        tables = metadata.get_page_table_64().index_select(0, table_rows.long())
        lengths = lengths[:rows].reshape(-1).clamp_min(0)
        dcp_size, dcp_rank = _index_k_dcp()
        local_lens = get_dcp_lens(lengths, dcp_size, dcp_rank).to(torch.int32)
        contexts = local_lens.reshape(-1, 1)
        cache = self._get_index_k_read_buffer(pool, layer_id)
        cache = cache.view(torch.bfloat16) if self.bf16_indexer else cache
        cache = cache.view(-1, pool.index_page_size, 1, self._HEAD_DIM_WITH_SF)
        width = tables.shape[1] * pool.index_page_size
        chunk_rows = self._logits_chunk_rows(width, rows, q_probe.device)
        logits_fn = (
            resolve_fp8_paged_mqa_logits_fn()
            if self.use_torch_mqa_logits
            else paged_mqa_logits
        )
        schedule = None
        with self._with_real_sm_count():
            if chunk_rows == rows and not (
                self.bf16_indexer or self.use_torch_mqa_logits
            ):
                schedule = metadata.attn_metadata.paged_mqa_schedule_metadata
                if schedule is None:
                    schedule = paged_mqa_metadata(
                        torch.full_like(contexts, width),
                        pool.index_page_size,
                        gate.shape[1],
                        self.head_dim,
                        torch.int8 if self.use_fp4 else q.dtype,
                        owners if self.use_fp4 else None,
                    )
                    schedule.copy_(
                        paged_mqa_metadata(
                            contexts,
                            pool.index_page_size,
                            gate.shape[1],
                            self.head_dim,
                            torch.int8 if self.use_fp4 else q.dtype,
                            owners if self.use_fp4 else None,
                        )
                    )
                    object.__setattr__(
                        metadata.attn_metadata, "paged_mqa_schedule_metadata", schedule
                    )
                    if self.use_fp4:
                        object.__setattr__(
                            metadata.attn_metadata, "token_to_batch_idx", owners
                        )
            for start in range(0, rows, chunk_rows):
                end = min(start + chunk_rows, rows)
                logits = logits_fn(
                    self._slice_query(q, start, end),
                    cache,
                    gate[start:end],
                    contexts[start:end],
                    tables[start:end],
                    schedule,
                    width,
                    indices=owners[start:end] if self.use_fp4 else None,
                )
                if dcp_size > 1:
                    from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2
                    from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import (
                        dcp_local_topk,
                    )

                    result[start:end] = dcp_local_topk(
                        logits,
                        local_lens[start:end],
                        lengths[start:end],
                        tables[start:end],
                        self.index_topk,
                        pool.index_page_size,
                        plan_topk_v2(lengths[start:end]),
                        metadata.attn_metadata.dcp_topk_length[start:end],
                    )
                else:
                    self._mask_init_and_local_tokens(logits, lengths[start:end])
                    result[start:end] = metadata.topk_transform(
                        logits,
                        self.index_topk,
                        batch_idx_list=table_rows[start:end],
                        ke_offset=lengths[start:end],
                    )
                del logits
        return result

    def _get_topk_ragged(
        self,
        forward_batch,
        layer_id,
        q_fp8,
        weights,
        metadata,
        topk_result=None,
        x=None,
    ):
        probe = q_fp8[0] if isinstance(q_fp8, tuple) else q_fp8
        if topk_result is None:
            topk_result = torch.full(
                (probe.shape[0], self.index_topk),
                -1,
                dtype=torch.int32,
                device=probe.device,
            )
        starts, ends = metadata.get_indexer_kvcache_range()
        rows = starts.shape[0]
        if rows == 0:
            return topk_result
        if self.linear_gate is not None:
            if x is None:
                raise ValueError(
                    "FlashIndexer requires hidden states for ragged prefill"
                )
            if isinstance(q_fp8, tuple) or self.use_int8:
                raise ValueError("SAIL FlashIndexer requires an FP8 or BF16 query")
            # Select once before slicing the query rows into per-rank chunks.
            q_fp8, weights = self._select_flashindexer_heads(
                q_fp8, weights.squeeze(-1), x
            )
        seq_cpu = metadata.get_indexer_seq_len_cpu()
        max_k = int(seq_cpu.max())
        if _index_k_dcp()[0] > 1:
            k, scale = self._dcp_gather_index_k(
                layer_id,
                metadata,
                metadata.get_logical_page_table(),
                seq_cpu,
            )
        else:
            k, scale = get_token_to_kv_pool().get_index_k_scale_buffer(
                layer_id,
                metadata.get_indexer_seq_len(),
                metadata.get_logical_page_table(),
                int(seq_cpu.sum()),
                max_k,
            )
        if self.use_fp4:
            kv = (k.view(torch.int8), scale.contiguous().view(torch.int32).squeeze(-1))
        elif self.bf16_indexer:
            kv = (k.view(torch.bfloat16), None)
        else:
            kv = (
                k.view(torch.int8 if self.use_int8 else torch.float8_e4m3fn),
                scale.view(torch.float32).squeeze(-1),
            )
        width = max_k if self.use_fp4 else k.shape[0]
        chunk_rows = self._logits_chunk_rows(width, rows, probe.device)
        tp_split = self._indexer_tp_split(forward_batch=forward_batch, q_offset=rows)
        row_lo, row_hi = (
            (0, rows) if tp_split is None else (tp_split.row_lo, tp_split.row_hi)
        )
        dst = (
            topk_result
            if tp_split is None
            else topk_result.new_empty((row_hi - row_lo, self.index_topk))
        )
        dst_base = 0 if tp_split is None else row_lo
        token_owners = metadata.get_token_to_batch_idx()
        offset_all = metadata.attn_metadata.topk_indices_offset
        lengths = metadata.get_seqlens_expanded()
        logits_fn = (
            resolve_fp8_mqa_logits_fn() if self.use_torch_mqa_logits else mqa_logits
        )
        for start in range(row_lo, row_hi, chunk_rows):
            end = min(start + chunk_rows, row_hi)
            q, gate, _ = self._pad_heads_for_deep_gemm(
                self._slice_query(q_fp8, start, end), weights[start:end].squeeze(-1)
            )
            if self.use_int8:
                gate = gate.to(
                    torch.float32
                    if metadata.force_unfused_topk
                    or not envs.SGLANG_DSA_USE_DSV4_BF16_TOPK.get()
                    else torch.bfloat16
                )
            with self._with_real_sm_count():
                logits = logits_fn(
                    q,
                    kv,
                    gate,
                    starts[start:end],
                    ends[start:end],
                    max_seqlen_k=max_k if self.use_fp4 else 0,
                )
            score_starts = (
                torch.zeros_like(starts[start:end])
                if self.use_fp4
                else starts[start:end]
            )
            self._mask_init_and_local_tokens(logits, lengths[start:end], score_starts)
            if (
                envs.SGLANG_BF16_TOPK_DEBUG.get()
                and not torch.cuda.is_current_stream_capturing()
            ):
                columns = torch.arange(logits.shape[1], device=probe.device)
                valid = (columns[None, :] >= score_starts[:, None]) & (
                    columns[None, :]
                    < (ends[start:end] - starts[start:end] + score_starts)[:, None]
                )
                if (torch.isnan(logits) & valid).any().item():
                    raise RuntimeError(f"NaN in SAIL DSA logits rows [{start}, {end})")
            dst[start - dst_base : end - dst_base] = metadata.topk_transform(
                logits,
                self.index_topk,
                ks=score_starts,
                cu_seqlens_q=torch.ones(
                    end - start, dtype=torch.int32, device=probe.device
                )
                if offset_all is None
                else None,
                topk_indices_offset_override=None
                if offset_all is None
                else offset_all[start:end],
                batch_idx_list=None
                if offset_all is not None or token_owners is None
                else token_owners[start:end],
                ke_offset=lengths[start:end],
            )
            del logits
        if tp_split is not None:
            tp_split.group.all_gatherv(
                dst, sizes=tp_split.rows_per_rank, output=topk_result[:rows]
            )
        return topk_result


class SailIndexerKPool(IndexerKPool):
    """Keep KPool compression, tail and graph plans, replacing only dtype and weighted MQA."""

    _get_mqa_logits_budget_bytes = Indexer._get_mqa_logits_budget_bytes
    _with_real_sm_count = Indexer._with_real_sm_count
    _logits_chunk_rows = SailIndexer._logits_chunk_rows

    def gather_attention_kv_cache(self, key, forward_batch):
        return SailIndexer.gather_attention_kv_cache(self, key, forward_batch)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mqa_logits_budget_bytes = {}
        self.format = indexer_format(self.index_kpool)
        self.use_int8 = self.format == "int8"
        self.logits_with_pp_recv = (
            get_parallel().pp_size > 1 and not get_parallel().pp_group.is_last_rank
        )
        self.paged_mqa_logits_backend = DSAPagedMQALogitsBackend.DEEPGEMM
        import deep_gemm

        names = (
            ("int8_mqa_logits", "int8_paged_mqa_logits")
            if self.use_int8
            else ("fp8_mqa_logits", "fp8_paged_mqa_logits")
        )
        missing = [name for name in names if not hasattr(deep_gemm, name)]
        if missing:
            raise ValueError(
                f"Installed SAIL DeepGEMM lacks KPool indexer APIs: {missing}"
            )

    def _quantize_query(self, query, act_quant):
        if not self.use_int8:
            return super()._quantize_query(query, act_quant)
        quant, scale = per_token_quant_int8(query.contiguous().view(-1, self.head_dim))
        return quant.view(query.shape), scale.view(*query.shape[:-1], 1)

    def _mqa_logits_row_chunks(self, *, num_rows, num_cols, device):
        chunk_rows = self._logits_chunk_rows(num_cols, num_rows, device)
        return tuple(
            slice(start, min(start + chunk_rows, num_rows))
            for start in range(0, num_rows, chunk_rows)
        ) or (slice(0, 0),)

    def _fp8_mqa_logits(
        self, q_fp8, k_fp8, k_scale, weights, starts, ends, *, clean_logits
    ):
        q, gate, _ = Indexer._pad_heads_for_deep_gemm(q_fp8, weights)
        # Use the same PP-available SMs as the paged path; the wrapper fixes clean_logits=False.
        with self._with_real_sm_count():
            return mqa_logits(
                q,
                (k_fp8.view(q.dtype), k_scale),
                gate.float().contiguous(),
                starts,
                ends,
            )

    def _get_topk_paged(self, forward_batch, layer_id, q_fp8, weights, metadata):
        pool = get_token_to_kv_pool()
        lengths = (
            metadata.get_seqlens_expanded()
            if (
                forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            )
            else metadata.get_seqlens_int32()
        )
        rows = lengths.shape[0]
        if rows == 0:
            return torch.full(
                (q_fp8.shape[0], self.topk_output_width),
                -1,
                dtype=torch.int32,
                device=q_fp8.device,
            )
        tables = metadata.get_page_table_64()
        pool_lens, contexts, tables, schedule, topk_plan = (
            self._get_kpool_decode_metadata(
                metadata,
                tables,
                lengths,
                pool.index_page_size,
                build_schedule_metadata=False,
            )
        )
        _, table_rows = SailIndexer._paged_query_owners(
            forward_batch, metadata, rows, q_fp8.device
        )
        tables = tables.index_select(0, table_rows.long())
        cache = self._get_index_k_read_buffer(pool, layer_id).view(
            -1, pool.index_page_size, 1, 132
        )
        q, gate, _ = Indexer._pad_heads_for_deep_gemm(
            q_fp8[:rows], weights[:rows].squeeze(-1)
        )
        width = tables.shape[1] * pool.index_page_size
        chunk_rows = self._logits_chunk_rows(width, rows, q_fp8.device)
        page_table, offsets, row_index = self._kpool_fused_topk_mapping(
            metadata,
            paged_page_table_row_index=table_rows,
        )
        result = torch.full(
            (q_fp8.shape[0], self.topk_output_width),
            -1,
            dtype=torch.int32,
            device=q_fp8.device,
        )
        with self._with_real_sm_count():
            schedule = None
            if chunk_rows == rows:
                from dataclasses import replace

                from sglang.kernels.ops.attention.dsa.sail.mqa_logits import (
                    PagedMQAMetadata,
                )

                attn = metadata.attn_metadata
                plan = attn.kpool_write_plan
                cached = (
                    plan.pool_schedule_metadata
                    if plan is not None and plan.pool_seqlens_per_q is not None
                    else attn.pooled_paged_mqa_schedule_metadata
                )
                if isinstance(cached, PagedMQAMetadata):
                    schedule = cached
                elif (
                    plan is None
                    or plan.pool_seqlens_per_q is None
                    or plan.pool_seqlens_per_q.numel() == rows
                ):
                    schedule = paged_mqa_metadata(
                        torch.full_like(contexts, width),
                        pool.index_page_size,
                        gate.shape[1],
                        self.head_dim,
                        q.dtype,
                    )
                    schedule.copy_(
                        paged_mqa_metadata(
                            contexts,
                            pool.index_page_size,
                            gate.shape[1],
                            self.head_dim,
                            q.dtype,
                        )
                    )
                    if plan is None or plan.pool_seqlens_per_q is None:
                        object.__setattr__(
                            attn, "pooled_paged_mqa_schedule_metadata", schedule
                        )
                    else:
                        object.__setattr__(
                            attn,
                            "kpool_write_plan",
                            replace(plan, pool_schedule_metadata=schedule),
                        )
            for start in range(0, rows, chunk_rows):
                end = min(start + chunk_rows, rows)
                logits = paged_mqa_logits(
                    q[start:end].unsqueeze(1),
                    cache,
                    gate[start:end].float(),
                    contexts[start:end],
                    tables[start:end],
                    schedule,
                    width,
                )
                result[start:end] = self._topk_from_kpool_logits(
                    logits=logits,
                    pool_lens=pool_lens[start:end],
                    seq_lens=lengths[start:end],
                    page_table=page_table
                    if row_index is not None or page_table is None
                    else page_table[start:end],
                    page_table_row_index=None
                    if row_index is None
                    else row_index[start:end],
                    topk_offsets=None if offsets is None else offsets[start:end],
                    topk_v2_plan=topk_plan if chunk_rows == rows else None,
                )
                del logits
        return result
