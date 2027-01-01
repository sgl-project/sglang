"""Select physical MLA token slots from compressed FP8 keys."""

import torch
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.kernels.fused_op import BaseFusedOp
from sglang.kernels.ops.quantization.act_quant_triton import act_quant
from sglang.srt.layers.attention import mqa_logits_utils as mqa
from sglang.srt.layers.attention.dsa.dsa_indexer import rotate_activation
from sglang.srt.layers.attention.graph_utils import padded_extend_real_tokens
from sglang.srt.layers.attention.ling import csa_ops
from sglang.srt.layers.attention.ling.csa_metadata import metadata_for_batch
from sglang.srt.layers.layernorm import LayerNorm, RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.runtime_context import get_exec


def _mqa_row_step(rows, blocks, device_index, *, prefill):
    if prefill:
        budget = mqa.mqa_logits_budget_bytes(device_index=device_index, allow_sync=True)
        if current_arch().is_sm(9, 0):
            budget = min(budget, 512 << 20)
        budget = max(1, budget - 132 * blocks)
        row_bytes = mqa.mqa_logits_row_bytes(blocks + 256)
    else:
        budget = mqa.mqa_logits_static_budget_bytes(device_index=device_index)
        row_bytes = 4 * blocks
    step = mqa.mqa_logits_rows_per_chunk(
        num_rows=rows, row_bytes=row_bytes, budget_bytes=budget
    )
    # Keep the SM103 long-context grouped schedule during decode and verify.
    return (step or rows) if prefill else min(step or rows, 512)


def dense_mqa_logits(query, key, scale, weights, start, end):
    import deep_gemm

    if query.shape[1] < 32 and current_arch().is_sm(9, 0):
        pad = 32 - query.shape[1]
        query = F.pad(query.view(torch.uint8), (0, 0, 0, pad)).view(query.dtype)
        weights = F.pad(weights, (0, pad))
    if not key.is_contiguous() or key.data_ptr() % 16:
        key = key.clone(memory_format=torch.contiguous_format)
    if not scale.is_contiguous() or scale.data_ptr() % 16:
        scale = scale.clone(memory_format=torch.contiguous_format)
    return deep_gemm.fp8_mqa_logits(
        query, (key, scale), weights, start, end, clean_logits=False
    )


def _map_logical_to_physical(tokens, table, rows):
    if not table.numel():
        return torch.full_like(tokens, -1)
    pages = table[rows[:, None], tokens.clamp_min(0) // 64]
    return torch.where(tokens >= 0, pages * 64 + tokens % 64, -1)


def _all_visible_indices(meta, width, chunk=slice(None)):
    visible = meta.visible_lengths[chunk]
    table, rows = meta.real_page_table, meta.query_request_indices[chunk]
    tokens = torch.arange(width, dtype=torch.int32, device=visible.device)
    logical = torch.where(tokens < visible[:, None], tokens, -1)
    return _map_logical_to_physical(logical, table, rows)


def _select_blocks_into(logits, counts, visible, out, ratio, table, rows=None):
    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_kpool_ragged_v2

    if logits.data_ptr() % 16 or logits.stride(1) != 1 or logits.stride(0) % 4:
        aligned = logits.new_empty((len(logits), max(4, (logits.size(1) + 3) & -4)))
        aligned[:, : logits.size(1)] = logits
        logits = aligned
    deterministic = get_exec().deterministic.enable_deterministic_inference
    topk_transform_kpool_ragged_v2(
        logits,
        counts,
        out,
        ratio,
        token_seq_lens=visible,
        page_table=table,
        page_table_row_index=rows,
        page_size=64,
        deterministic=deterministic,
        # Keep the normal KPool path unless row order is part of the contract.
        sort_pools=deterministic,
    )


def build_ling_rotary(*, rope_scaling=None, **kwargs):
    from sglang.srt.configs.ling import prepare_ling_rope_scaling
    from sglang.srt.layers.rotary_embedding import get_rope

    return get_rope(rope_scaling=prepare_ling_rope_scaling(rope_scaling), **kwargs)


class LingCSARotary(torch.nn.Module):
    """Deinterleave checkpoint pairs before NeoX rotation and FP8 projection."""

    def __init__(self, rotary_emb, rotary_dim: int, input_layout: str):
        super().__init__()
        self.rotary_emb = rotary_emb
        self.rotary_dim = rotary_dim
        self.input_layout = input_layout

    def forward(self, x, positions, *, query):
        rotary = x[..., : self.rotary_dim]
        if self.input_layout == "interleaved":
            rotary = rotary.unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2)
        else:
            # Existing kernels can update inputs in place.
            rotary = rotary.clone(memory_format=torch.contiguous_format)
        shape = rotary.shape
        rotary = rotary.reshape(x.shape[0], -1)
        dummy = torch.empty_like(rotary)
        if query:
            rotated, _ = self.rotary_emb(positions, rotary, dummy)
        else:
            _, rotated = self.rotary_emb(positions, dummy, rotary)
        return torch.cat((rotated.reshape(shape), x[..., self.rotary_dim :]), dim=-1)


class LingCSAIndexer(BaseFusedOp):
    def __init__(
        self,
        hidden_size,
        index_n_heads,
        index_head_dim,
        rope_head_dim,
        index_topk,
        q_lora_rank,
        max_position_embeddings,
        rope_theta,
        scale_fmt,
        ling_sparse_config,
        rope_scaling=None,
        prefix="",
        quant_config=None,
    ):
        super().__init__()
        self.config = c = ling_sparse_config
        dims = index_head_dim, index_n_heads, rope_head_dim, index_topk
        if dims != (c.index_head_dim, c.index_n_heads, c.rotary_dim, c.token_budget):
            raise ValueError("Ling CSA indexer dimensions disagree with config")
        self.scale_fmt = scale_fmt

        def linear(name, size, input_size=hidden_size, quant=None):
            path = add_prefix(name, prefix)
            opts = dict(bias=False, params_dtype=torch.bfloat16, quant_config=quant)
            return ReplicatedLinear(input_size, size, prefix=path, **opts)

        q_dim = index_n_heads * index_head_dim
        self.wq_b = linear("wq_b", q_dim, q_lora_rank or hidden_size, quant_config)
        self.wk = linear("wk", index_head_dim, quant=quant_config)
        self.weights_proj = linear("weights_proj", index_n_heads)
        self.k_norm = (
            RMSNorm(index_head_dim, eps=c.k_norm_eps, weight_dtype=torch.float32)
            if c.k_norm_type == "rmsnorm"
            else LayerNorm(index_head_dim, eps=c.k_norm_eps)
        )
        self.wk_gate = self.wk_gate_ape = None
        if c.weighted_pooling:
            self.wk_gate = linear("wk_gate", index_head_dim)
            self.wk_gate_ape = torch.nn.Parameter(
                torch.empty(c.compress_ratio, index_head_dim, dtype=torch.float32)
            )
        rotary = build_ling_rotary(
            head_size=rope_head_dim,
            rotary_dim=rope_head_dim,
            max_position=max_position_embeddings,
            base=rope_theta,
            rope_scaling=rope_scaling,
        )
        self.rotary_emb = LingCSARotary(rotary, rope_head_dim, c.rope_input_layout)

    def forward_native(self, *args, **kwargs):
        raise NotImplementedError("Ling CSA execution requires CUDA")

    def store_completed_blocks(self, completed, buffer):
        if not len(completed.raw_key):
            return
        # Native RMSNorm preserves FP32 weights with BF16 inputs.
        norm = self.k_norm
        if isinstance(norm, RMSNorm):
            norm = norm.forward_native
        key = norm(completed.raw_key)
        key = self.rotary_emb(key, completed.rope_positions, query=False)
        keys, scales = act_quant(rotate_activation(key), 128, self.scale_fmt)
        slots = completed.token_slots // self.config.compress_ratio
        csa_ops.store_csa_index_keys(buffer, slots, keys, scales, completed.active_mask)

    def forward_cuda(
        self, x, q_lora, positions, forward_batch, layer_id, return_indices=True
    ):
        from sglang.srt.layers.attention.dsa.head_gate import logits_head_gate_graph

        if x.dtype != torch.bfloat16 or q_lora.dtype != torch.bfloat16:
            raise TypeError("Ling CSA requires BF16 inputs")
        c = self.config
        if c.position_axes == 3 and positions.dtype != torch.int64:
            raise ValueError("Ling CSA mRoPE positions require int64")
        positions = positions.contiguous()
        if not len(x):
            shape = (0, c.index_width)
            return x.new_empty(shape, dtype=torch.int32) if return_indices else None
        backend = get_attn_backend().resolve(forward_batch.forward_mode)
        meta = metadata_for_batch(forward_batch, backend, layer_id, len(x))
        buffer = backend.token_to_kv_pool.get_index_k_with_scale_buffer(layer_id)
        keys = self.wk(x)[0]
        gates = self.wk_gate(x)[0] if c.weighted_pooling else None
        tail = backend.pending_cache.pending[layer_id]
        table = backend.req_to_token_pool.req_to_token
        bias = self.wk_gate_ape
        args = keys, gates, bias, positions, meta, tail, table, c.compress_ratio
        if meta.verify_window:
            workspace = backend.verify_workspaces[layer_id]
            blocks = csa_ops.prepare_verify_blocks(*args, workspace)
        elif meta.is_decode:
            blocks = csa_ops.update_decode_pending(*args)
        else:
            blocks = csa_ops.update_extend_pending(*args)
        self.store_completed_blocks(blocks, buffer)
        if not return_indices:
            return None
        paged = meta.is_decode or meta.verify_window
        if not paged and meta.max_seq_len <= c.token_budget:
            return _all_visible_indices(meta, c.index_width)
        q = self.wq_b(q_lora)[0].view(-1, c.index_n_heads, 128)
        q = self.rotary_emb(q, positions, query=True)
        query, scale = act_quant(rotate_activation(q), 128, self.scale_fmt)
        weights = logits_head_gate_graph(
            x, self.weights_proj.weight, c.index_n_heads**-0.5, 128**-0.5, scale
        ).squeeze(-1)
        cp = backend.query_head_cp
        if cp is not None and (
            not cp.enabled(forward_batch.forward_mode, len(x))
            # RadixAttention crops the complete slot matrix to the real rows.
            or padded_extend_real_tokens(len(x), forward_batch) is not None
        ):
            cp = None
        # Only the query owner consumes these slots. KV writes above stay replicated.
        if cp is not None:
            query = query[cp.rank :: cp.size].contiguous()
            weights = weights[cp.rank :: cp.size].contiguous()
        out = x.new_full((len(query), c.index_width), -1, dtype=torch.int32)
        # Exclude FlashMLA padding when inferring the complete-block budget.
        active = out[:, : c.token_budget + c.compress_ratio - 1]
        if paged:
            self._select_decode(query, weights, meta, buffer, active, cp)
        else:
            self._select_prefill(query, weights, meta, buffer, active, cp)
        return out

    def _select_prefill(self, query, weights, meta, buffer, out, cp=None):
        ratio, table = self.config.compress_ratio, meta.real_page_table
        rank, size = (cp.rank, cp.size) if cp is not None else (0, 1)
        visible_lengths = meta.visible_lengths[rank::size].contiguous()
        request_indices = meta.query_request_indices[rank::size].contiguous()
        end = row = 0
        for request, (prefix, length, active) in enumerate(meta.chunks):
            end += length
            # Count owned rows in the cumulative prefix, even across request boundaries.
            lo, row = row, (end + size - 1 - rank) // size
            if not active or row == lo:
                continue
            blocks = (prefix + length) // ratio
            if blocks == 0:
                chunk = slice(lo * size + rank, end, size)
                out[lo:row] = _all_visible_indices(meta, out.size(1), chunk)
                continue
            step = _mqa_row_step(row - lo, blocks, query.device.index, prefill=True)
            key, scale = csa_ops.gather_csa_index_keys(buffer, blocks, table[request])
            for start in range(lo, row, step):
                chunk = slice(start, min(row, start + step))
                visible = visible_lengths[chunk]
                counts = visible // ratio
                q, w = query[chunk], weights[chunk]
                starts = torch.zeros_like(counts)
                logits = dense_mqa_logits(q, key, scale, w, starts, counts)
                rows = request_indices[chunk]
                target = out[chunk]
                _select_blocks_into(logits, counts, visible, target, ratio, table, rows)
                del logits
            del key, scale

    def _select_decode(self, query, weights, meta, buffer, out, cp=None):
        from sglang.kernels.ops.attention.ling.csa_mqa import ling_csa_paged_mqa_logits

        ratio, table = self.config.compress_ratio, meta.real_page_table
        visible_lengths = meta.visible_lengths
        if cp is not None:
            # Verify metadata already has one page-table row per draft position.
            table = table[cp.rank :: cp.size]
            visible_lengths = visible_lengths[cp.rank :: cp.size].contiguous()
        rows, page_size = len(table), 64 // ratio
        blocks = table.size(1) * page_size
        if not blocks or not rows:
            out.fill_(-1)
            return
        step = _mqa_row_step(rows, blocks, query.device.index, prefill=False)
        for start in range(0, rows, step):
            chunk = slice(start, min(rows, start + step))
            visible = visible_lengths[chunk]
            counts = (visible // ratio).clamp_max(blocks)
            pages = table[chunk]
            q, w = query[chunk], weights[chunk]
            logits = ling_csa_paged_mqa_logits(
                q, w, buffer, pages, counts, compressed_page_size=page_size
            )
            _select_blocks_into(logits, counts, visible, out[chunk], ratio, pages)
            del logits
