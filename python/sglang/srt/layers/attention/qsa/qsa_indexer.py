"""QSA indexer for Qwen4-Exp checkpoints."""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.attention.dsa.dsa_topk_backend import topk_unfused_v2
from sglang.srt.layers.attention.qsa.cache_sharding import (
    QSACacheShardingRuntime,
    assert_qsa_cache_sharding_runtime_match,
    get_qsa_cache_sharding_runtime,
)
from sglang.srt.layers.attention.qsa.distributed_topk import (
    gather_and_merge_qsa_topk_candidates,
)
from sglang.srt.layers.attention.qsa.kernel import (
    average_pool_qsa_keys,
    expand_qsa_block_indices,
    qsa_fast_topk,
)
from sglang.srt.layers.attention.qsa.metadata import (
    build_group_ring_slots,
    build_pending_ring_slots,
    build_rope_position_matrix,
)
from sglang.srt.layers.attention.qsa.mqa import (
    HAS_TILELANG,
    _qsa_decode_padded_heads,
    qsa_logits_width,
    qsa_mqa_decode,
    qsa_mqa_prefill,
    qsa_mqa_prefill_relative,
)
from sglang.srt.layers.attention.qsa.tp_shard import qsa_all_to_all
from sglang.srt.layers.cp.utils import (
    ContextParallelStrategyKind,
    cp_materialize_global_token_order,
    cp_shard_hidden_states,
    cp_shard_position_ids,
    get_cp_strategy,
)
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb
from sglang.srt.layers.utils.multi_platform import MultiPlatformOp
from sglang.srt.mem_cache.qsa_kv_pool import assert_qsa_indices_in_bounds
from sglang.srt.utils import is_cuda, is_npu

_is_npu = is_npu()
_is_cuda = is_cuda()

# Cap on the fp32 [query_rows, compressed_keys] prefill logits workspace;
# top-k is per row, so tiling rows does not change the selection.
_QSA_PREFILL_LOGITS_BUDGET_BYTES = 128 * 1024 * 1024


def _qsa_prefill_row_chunk_size(
    rows: int,
    keys: int,
    heads: int,
    *,
    collective_keys: int | None = None,
    collective_world_size: int = 1,
) -> int:
    if collective_keys is not None:
        if collective_world_size <= 0:
            raise ValueError("collective_world_size must be positive")
        keys = -(collective_keys // -collective_world_size)
    if rows <= 0 or keys <= 0:
        return max(rows, 1)
    block_q = max(1, 128 // heads)
    bytes_per_row = qsa_logits_width(keys) * torch.float32.itemsize
    max_padded_rows = max(block_q, _QSA_PREFILL_LOGITS_BUDGET_BYTES // bytes_per_row)
    max_padded_rows = max(block_q, max_padded_rows // block_q * block_q)
    return min(rows, max_padded_rows)


class QSAIndexer(MultiPlatformOp):
    """Config-driven fused-QK, weight-free sparse-attention indexer."""

    def __init__(
        self,
        config,
        layer_id: int,
        quant_config=None,
        prefix: str = "",
        rotary_emb=None,
        cache_sharding_runtime: QSACacheShardingRuntime | None = None,
    ) -> None:
        self._validate_config(config)
        super().__init__()
        resolved_runtime = get_qsa_cache_sharding_runtime()
        if cache_sharding_runtime is None:
            cache_sharding_runtime = resolved_runtime
        assert_qsa_cache_sharding_runtime_match(
            resolved_runtime,
            cache_sharding_runtime,
            component="QSA indexer",
        )
        expected_group = (
            cache_sharding_runtime.group if cache_sharding_runtime.enabled else None
        )
        self.cache_sharding_runtime = cache_sharding_runtime
        self.layer_id = int(layer_id)
        self.index_n_heads = int(config.indexer_n_heads)
        self.index_kv_heads = int(config.indexer_kv_heads)
        self.index_head_dim = int(config.indexer_head_dim)
        self.token_topk = int(config.indexer_budget)
        self.compress_ratio = int(config.indexer_compress_ratio)
        self.block_topk = self.token_topk // self.compress_ratio
        if rotary_emb is None:
            raise ValueError("QSAIndexer must reuse its Qwen4-Exp attention RoPE")
        self.rotary_emb = rotary_emb
        if not 0 < self.rotary_emb.rotary_dim <= self.index_head_dim:
            raise ValueError(
                "Qwen4-Exp attention RoPE rotary_dim must fit the QSA index head: "
                f"{self.rotary_emb.rotary_dim=} {self.index_head_dim=}"
            )
        self.index_qk_proj = ReplicatedLinear(
            config.hidden_size,
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.index_qk_proj" if prefix else "index_qk_proj",
        )
        self.q_layernorm = GemmaRMSNorm(
            self.index_head_dim, eps=getattr(config, "rms_norm_eps", 1e-6)
        )
        self.k_layernorm = GemmaRMSNorm(
            self.index_head_dim, eps=getattr(config, "rms_norm_eps", 1e-6)
        )
        self._rope_axis_map_cache = None
        self.distributed_topk_group = expected_group

    @staticmethod
    def _validate_config(config) -> None:
        names = (
            "indexer_n_heads",
            "indexer_kv_heads",
            "indexer_head_dim",
            "indexer_budget",
            "indexer_compress_ratio",
        )
        missing = [name for name in names if getattr(config, name, None) is None]
        if missing:
            raise ValueError(f"QSA config is missing required fields: {missing}")
        values = {name: int(getattr(config, name)) for name in names}
        if any(value <= 0 for value in values.values()):
            raise ValueError(f"QSA config values must be positive: {values}")
        if values["indexer_compress_ratio"] < 2:
            # DP token-padding rows carry logical length 1, which must never
            # reach a compression boundary; ratio >= 2 guarantees that.
            raise ValueError(
                "QSA requires indexer_compress_ratio >= 2, got "
                f"{values['indexer_compress_ratio']}"
            )
        if values["indexer_kv_heads"] != 1:
            raise ValueError("the QSA MQA operators require indexer_kv_heads=1")
        if values["indexer_budget"] % values["indexer_compress_ratio"] != 0:
            raise ValueError(
                "indexer_budget must be divisible by indexer_compress_ratio"
            )
        block_topk = values["indexer_budget"] // values["indexer_compress_ratio"]
        if block_topk not in (512, 2048):
            raise ValueError(
                "fast_topk_v2 requires indexer_budget / indexer_compress_ratio "
                f"to be 512 or 2048, got {block_topk}"
            )

    def _use_fused_prep(self, tensor: torch.Tensor) -> bool:
        """Whether the fused indexer-prep kernels support this configuration."""
        return (
            not _is_npu
            and tensor.is_cuda
            and tensor.dtype in (torch.bfloat16, torch.float16)
            and self.index_head_dim in (64, 128, 256)
            and self.rotary_emb.rotary_dim % 2 == 0
            and not getattr(self.rotary_emb, "mrope_interleaved_glm", False)
            and len(getattr(self.rotary_emb, "mrope_section", None) or ()) in (0, 3)
            and getattr(self.rotary_emb, "cos_sin_cache", None) is not None
            and self.rotary_emb.cos_sin_cache.is_cuda
            and self.rotary_emb.cos_sin_cache.dtype == torch.float32
        )

    def _rope_axis_map(self, device) -> torch.Tensor:
        """axis_map[i] is the MRoPE position axis whose cos/sin rotary pair i reads."""
        cache = self._rope_axis_map_cache
        if cache is not None and cache.device == device:
            return cache
        half = self.rotary_emb.rotary_dim // 2
        section = getattr(self.rotary_emb, "mrope_section", None) or None
        axis_map = torch.zeros(half, dtype=torch.int32)
        if section is not None:
            s0, s1, s2 = (int(v) for v in section)
            if getattr(self.rotary_emb, "mrope_interleaved", False):
                pair = torch.arange(half, dtype=torch.int32)
                axis_map[((pair % 3) == 1) & (pair < s1 * 3)] = 1
                axis_map[((pair % 3) == 2) & (pair < s2 * 3)] = 2
            else:
                axis_map[s0 : s0 + s1] = 1
                axis_map[s0 + s1 :] = 2
        self._rope_axis_map_cache = axis_map.to(device)
        return self._rope_axis_map_cache

    def project_qk(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        pool=None,
        cache_loc: torch.Tensor | None = None,
        q_heads_padded: int | None = None,
        query_slice: slice | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        q_width = self.index_n_heads * self.index_head_dim
        if query_slice is not None and isinstance(
            self.index_qk_proj.quant_method, UnquantizedLinearMethod
        ):
            k_width = self.index_kv_heads * self.index_head_dim
            q_weight, k_weight = self.index_qk_proj.weight.split(
                (q_width, k_width), dim=0
            )
            q_raw = F.linear(hidden_states[query_slice], q_weight)
            token_k = F.linear(hidden_states, k_weight).reshape(
                -1, self.index_kv_heads, self.index_head_dim
            )
            positions = positions[..., query_slice]
            query_slice = None  # Q is already local.
        else:
            qk, _ = self.index_qk_proj(hidden_states)
            token_k = qk[:, q_width:].reshape(
                -1, self.index_kv_heads, self.index_head_dim
            )
            if (
                pool is not None
                and cache_loc is not None
                and qk.shape[0] > 0
                and self._use_fused_prep(qk)
            ):
                from sglang.kernels.ops.attention.qsa_indexer import (
                    qsa_index_q_norm_rope_store,
                )

                key_state_buffer = pool.get_qsa_key_state_buffer(self.layer_id)
                fused_state_slots = cache_loc[: qk.shape[0]].long()
                if os.environ.get("SGLANG_QSA_DEBUG_BOUNDS") == "1":
                    assert_qsa_indices_in_bounds(
                        fused_state_slots,
                        key_state_buffer.shape[0],
                        valid_mask=torch.ones_like(fused_state_slots, dtype=torch.bool),
                        label="QSA pending-state write locations",
                    )
                q = qsa_index_q_norm_rope_store(
                    qk,
                    positions.long(),
                    self.rotary_emb.cos_sin_cache,
                    self._rope_axis_map(qk.device),
                    self.q_layernorm.weight.data,
                    fused_state_slots,
                    key_state_buffer.view(key_state_buffer.shape[0], -1),
                    pool.qsa_rope_position_buffer,
                    self.index_n_heads,
                    self.rotary_emb.rotary_dim,
                    self.q_layernorm.variance_epsilon,
                    self.rotary_emb.is_neox_style,
                    q_heads_padded=q_heads_padded,
                    out_dtype=pool.qsa_compressed_dtype,
                )
                return q, token_k, True
            q_raw = qk[:, :q_width]

        if _is_npu:
            from sglang.srt.hardware_backend.npu.attention.qsa import (
                try_fused_norm_rope,
            )

            # [NPU QSA block path] Fuse Q normalization and RoPE for each token.
            q = try_fused_norm_rope(
                q_raw.reshape(-1, self.index_n_heads, self.index_head_dim),
                positions,
                self.q_layernorm,
                self.rotary_emb,
            )
            if q is not None:
                if pool is not None:
                    q = q.to(pool.qsa_compressed_dtype)
                return q if query_slice is None else q[query_slice], token_k, False
        q = self.q_layernorm(q_raw.reshape(-1, self.index_head_dim)).reshape(
            -1, self.index_n_heads, self.index_head_dim
        )
        q = self.apply_rope(positions, q)
        if pool is not None:
            q = q.to(pool.qsa_compressed_dtype)
        return q if query_slice is None else q[query_slice], token_k, False

    def normalize_compressed_keys(
        self, compressed_keys: torch.Tensor, block_positions: torch.Tensor
    ) -> torch.Tensor:
        if _is_npu:
            from sglang.srt.hardware_backend.npu.attention.qsa import (
                try_fused_norm_rope,
            )

            # [NPU QSA block path] Apply RoPE to each pooled key at the block's start.
            k = try_fused_norm_rope(
                compressed_keys.reshape(-1, self.index_kv_heads, self.index_head_dim),
                block_positions,
                self.k_layernorm,
                self.rotary_emb,
            )
            if k is not None:
                return k
        normalized = self.k_layernorm(
            compressed_keys.reshape(-1, self.index_head_dim)
        ).reshape(-1, self.index_kv_heads, self.index_head_dim)
        return self.apply_rope(block_positions, normalized)

    def _use_fused_compress(self, pool) -> bool:
        return getattr(
            pool, "qsa_rope_position_buffer", None
        ) is not None and self._use_fused_prep(
            pool.get_qsa_key_state_buffer(self.layer_id)
        )

    def _fused_compress_store(
        self,
        pool,
        group_locs: torch.Tensor,
        owner_mask: torch.Tensor,
        local_write_locs: torch.Tensor | None = None,
        source_keys: torch.Tensor | None = None,
        source_rope: torch.Tensor | None = None,
    ) -> None:
        """Fused mean -> gemma norm -> MRoPE -> compressed-cache store;
        a None source_keys/source_rope reads the members from the pending ring."""
        from sglang.kernels.ops.attention.qsa_indexer import qsa_index_k_compress_store

        if source_keys is None:
            source_keys = pool.get_qsa_key_state_buffer(self.layer_id)
        if source_rope is None:
            source_rope = pool.qsa_rope_position_buffer
        if local_write_locs is None:
            local_write_locs = owner_mask
            owner_mask = torch.ones_like(local_write_locs, dtype=torch.bool)
        compressed_buffer = pool.get_qsa_compressed_k_buffer(self.layer_id)
        owner_rows = owner_mask.to(torch.bool)
        assert_qsa_indices_in_bounds(
            group_locs,
            source_keys.shape[0],
            valid_mask=owner_rows.unsqueeze(1).expand_as(group_locs),
            label="QSA compressed source read locations",
        )
        assert_qsa_indices_in_bounds(
            local_write_locs,
            compressed_buffer.shape[0],
            valid_mask=owner_rows,
            label="QSA compressed destination write locations",
        )
        if _is_npu:
            from sgl_kernel_npu.operators.indexer import qsa_compress_group_slots
            from sgl_kernel_npu.operators.mem_cache import qsa_store_cache_rows

            # [NPU QSA block path] Pool each group and cache one key per block.
            pooled, first = qsa_compress_group_slots(
                source_keys, source_rope, group_locs
            )
            k = self.normalize_compressed_keys(pooled, self._rope_from_matrix(first))
            qsa_store_cache_rows(
                compressed_buffer.unsqueeze(1),
                local_write_locs,
                k.to(compressed_buffer.dtype),
            )
            return
        qsa_index_k_compress_store(
            source_keys.reshape(source_keys.shape[0], -1)
            .contiguous()
            .to(pool.index_state_dtype),
            group_locs.to(torch.int32),
            source_rope,
            self.rotary_emb.cos_sin_cache,
            self._rope_axis_map(source_keys.device),
            self.k_layernorm.weight.data,
            owner_mask.to(torch.int32),
            local_write_locs.to(torch.int32),
            compressed_buffer.view(compressed_buffer.shape[0], -1),
            self.compress_ratio,
            self.rotary_emb.rotary_dim,
            self.k_layernorm.variance_epsilon,
            self.rotary_emb.is_neox_style,
        )

    def _pending_ring_slots(
        self, metadata, logical_positions: torch.Tensor, is_extend: bool
    ) -> torch.Tensor:
        return build_pending_ring_slots(
            token_to_batch_idx=metadata.token_to_batch_idx,
            req_pool_indices=metadata.req_pool_indices,
            sequence_lengths=metadata.sequence_lengths,
            logical_positions=logical_positions,
            compress_ratio=self.compress_ratio,
            ring_size=metadata.token_to_kv_pool.qsa_ring_size,
            is_extend=is_extend,
        )

    def _group_ring_slots(
        self, metadata, group_end_positions: torch.Tensor, sequence_ids: torch.Tensor
    ) -> torch.Tensor:
        return build_group_ring_slots(
            req_pool_indices=metadata.req_pool_indices,
            group_end_positions=group_end_positions,
            sequence_ids=sequence_ids,
            compress_ratio=self.compress_ratio,
            ring_size=metadata.token_to_kv_pool.qsa_ring_size,
        )

    def update_key_state_and_compress(
        self,
        token_k: torch.Tensor,
        logical_positions: torch.Tensor,
        rope_positions: torch.Tensor,
        metadata,
        state_slots: torch.Tensor | None = None,
        state_stored: bool = False,
    ) -> None:
        """Store the pending-group ring and compress each completed group."""

        pool = metadata.token_to_kv_pool
        is_extend = metadata.compress_member_rows is not None
        if not state_stored:
            if state_slots is None:
                state_slots = self._pending_ring_slots(
                    metadata, logical_positions, is_extend
                )
            if (
                _is_npu
                and metadata.npu_qsa is not None
                and metadata.npu_qsa.direct_ring_store
                # qsa_store_cache_rows requires keys to match the cache dtype.
                and token_k.dtype == pool.index_state_dtype
            ):
                from sglang.srt.hardware_backend.npu.attention.qsa import (
                    store_pending_ring,
                )

                # [NPU QSA block path] Save pending keys and positions once.
                store_pending_ring(
                    pool,
                    self.layer_id,
                    state_slots[: token_k.size(0)],
                    token_k,
                    rope_positions,
                )
            else:
                pool.set_qsa_key_state_buffer(
                    self.layer_id, state_slots[: token_k.shape[0]], token_k
                )
                pool.set_qsa_rope_position_buffer(
                    state_slots[: token_k.shape[0]], rope_positions
                )

        if metadata.is_cuda_graph:
            self._compress_decode_cuda_graph(metadata)
            return

        if metadata.write_locs is None:
            raise RuntimeError(
                "QSA metadata is missing the precomputed write plan; the "
                "sparse-attention backend derives it from the batch lengths"
            )
        if metadata.write_locs.numel() == 0:
            return
        group_end_positions = metadata.compress_group_positions.long()
        owner_mask = metadata.write_owner_mask
        compressed_locs = metadata.local_write_locs
        if owner_mask is None or compressed_locs is None:
            raise RuntimeError("QSA requires owner mask and local write locations")
        owner_mask = owner_mask.bool()
        if is_extend:
            # Extend chunks are group-aligned; each planned group lies in this forward,
            # so read its members from the packed chunk tensors.
            member_rows = metadata.compress_member_rows.long()
            group_locs = member_rows[:, None] + torch.arange(
                self.compress_ratio, device=member_rows.device, dtype=torch.long
            )
            source_keys = token_k
            group_locs = group_locs.clamp_max(source_keys.shape[0] - 1)
            source_rope = metadata.extend_rope_matrix
            if source_rope is None:
                source_rope = build_rope_position_matrix(
                    rope_positions, token_k.shape[0]
                )
        else:
            # Paged eager rows (speculative fallback) complete at most one
            # group each; the pending ring still holds all of its members.
            group_locs = metadata.compress_group_ring_locs
            if group_locs is None:
                group_locs = self._group_ring_slots(
                    metadata,
                    group_end_positions,
                    metadata.compress_sequence_ids.long(),
                )
            source_keys = pool.get_qsa_key_state_buffer(self.layer_id)
            source_rope = pool.qsa_rope_position_buffer
        if (
            _is_npu
            and metadata.npu_qsa is not None
            # qsa_compress_group_slots averages four BF16 keys per block.
            and source_keys.dtype == torch.bfloat16
        ) or self._use_fused_compress(pool):
            self._fused_compress_store(
                pool,
                group_locs,
                owner_mask,
                compressed_locs,
                source_keys=source_keys,
                source_rope=source_rope,
            )
            return
        owned_rows = torch.nonzero(owner_mask, as_tuple=False).flatten()
        if owned_rows.numel() == 0:
            return
        owned_group_locs = group_locs.index_select(0, owned_rows)
        key_groups = source_keys[owned_group_locs]
        pooled = average_pool_qsa_keys(key_groups)
        compressed_rope_positions = self._rope_from_matrix(
            source_rope[owned_group_locs[:, 0]]
        )
        normalized = self.normalize_compressed_keys(pooled, compressed_rope_positions)
        buffer = pool.get_qsa_compressed_k_buffer(self.layer_id)
        buffer[compressed_locs.index_select(0, owned_rows).long()] = normalized.to(
            buffer.dtype
        )

    def _compress_decode_cuda_graph(self, metadata) -> None:
        """Fixed-shape compression with owner-masked writes to local slots."""

        if metadata.graph_write_locs is None or metadata.graph_ring_group_locs is None:
            raise RuntimeError("QSA CUDA graph compression metadata is incomplete")
        pool = metadata.token_to_kv_pool
        group_locs = metadata.graph_ring_group_locs
        owner_mask = metadata.write_owner_mask
        if owner_mask is None:
            owner_mask = metadata.graph_write_locs != 0
        if (
            _is_npu
            and metadata.npu_qsa is not None
            # Replay reads the BF16 keys for qsa_compress_group_slots from the cache.
            and pool.index_state_dtype == torch.bfloat16
        ) or self._use_fused_compress(pool):
            self._fused_compress_store(
                pool,
                group_locs,
                owner_mask,
                metadata.graph_write_locs,
            )
            return
        key_groups = pool.get_qsa_key_state_buffer(self.layer_id)[group_locs]
        compressed = average_pool_qsa_keys(key_groups)
        compressed_rope_positions = self._rope_from_matrix(
            pool.qsa_rope_position_buffer[group_locs[:, 0]]
        )
        compressed = self.normalize_compressed_keys(
            compressed, compressed_rope_positions
        )
        buffer = pool.get_qsa_compressed_k_buffer(self.layer_id)
        if compressed.is_cuda:
            from sglang.kernels.ops.attention.qsa_indexer import (
                qsa_store_compressed_keys,
            )

            qsa_store_compressed_keys(
                compressed, buffer, metadata.graph_write_locs, owner_mask
            )
        elif _is_npu:
            import torch_npu

            keys, cache = compressed.to(buffer.dtype).contiguous(), buffer
            if buffer.dtype == torch.float8_e4m3fn:
                keys, cache = keys.view(torch.int8), cache.view(torch.int8)
            torch_npu._npu_reshape_and_cache_siso(
                keys, cache.unsqueeze(1), metadata.graph_write_locs
            )
        else:
            local_locs = metadata.graph_write_locs.long()
            for row in range(compressed.shape[0]):
                loc = local_locs[row : row + 1]
                values = torch.where(
                    owner_mask[row],
                    compressed[row : row + 1].to(buffer.dtype),
                    buffer.index_select(0, loc),
                )
                buffer.index_copy_(0, loc, values)

    def _rope_from_matrix(self, positions: torch.Tensor) -> torch.Tensor:
        """[n, 3] slot coordinates -> the layout apply_rope expects."""
        positions = positions.transpose(0, 1)
        if not getattr(self.rotary_emb, "mrope_section", None):
            return positions[0]
        return positions

    def apply_rope(
        self,
        positions: torch.Tensor,
        tensor: torch.Tensor,
    ) -> torch.Tensor:
        if tensor.numel() == 0:
            return tensor
        positions = positions.long()
        num_positions = (
            positions.shape[-1] if positions.ndim == 2 else positions.numel()
        )
        if num_positions != tensor.shape[0]:
            raise ValueError("QSA RoPE positions must match the token dimension")
        # position_cos/position_sin repeat cos/sin to the full rotary width;
        # apply_rotary_emb consumes one half.
        self.rotary_emb.get_cos_sin_with_position(positions)
        rotary_dim = self.rotary_emb.rotary_dim
        half_rotary_dim = rotary_dim // 2
        cos = self.rotary_emb.position_cos.reshape(num_positions, -1)[
            :, :half_rotary_dim
        ]
        sin = self.rotary_emb.position_sin.reshape(num_positions, -1)[
            :, :half_rotary_dim
        ]
        rotated = apply_rotary_emb(
            tensor[..., :rotary_dim],
            cos,
            sin,
            self.rotary_emb.is_neox_style,
        )
        return torch.cat([rotated, tensor[..., rotary_dim:]], dim=-1)

    def _maybe_merge_distributed_topk(
        self,
        logits: torch.Tensor | None,
        local_indices: torch.Tensor,
        row_starts: torch.Tensor,
        logical_block_positions: torch.Tensor | None = None,
        static_buffers=None,
    ) -> torch.Tensor:
        group = getattr(self, "distributed_topk_group", None)
        if group is None:
            return local_indices
        if logical_block_positions is None:
            raise ValueError("distributed QSA top-k requires logical block positions")
        logical = logical_block_positions
        if (
            static_buffers is not None
            and getattr(static_buffers, "candidate_symm_state", None) is not None
            and logits is not None
            and logits.shape[1] > 0
            and os.environ.get("SGLANG_QSA_FUSED_CANDIDATE_PUBLISH", "1") != "0"
        ):
            from sglang.srt.layers.attention.qsa import distributed_topk

            _, merged_indices = (
                distributed_topk.fused_publish_and_merge_qsa_topk_candidates(
                    logits,
                    local_indices,
                    row_starts,
                    logical_block_positions,
                    group=group,
                    topk=self.block_topk,
                    static_buffers=static_buffers,
                )
            )
            return merged_indices
        valid = local_indices >= 0
        if logical.shape[1] == 0:
            valid = torch.zeros_like(valid)
            mapped_logical_positions = torch.full_like(
                local_indices, -1, dtype=torch.int64
            )
        else:
            within_local_row = local_indices < logical.shape[1]
            safe_local_indices = local_indices.clamp(0, logical.shape[1] - 1).long()
            mapped_logical_positions = logical.gather(1, safe_local_indices)
            valid &= within_local_row & (mapped_logical_positions >= 0)
        if logits is None or logits.shape[1] == 0:
            local_scores = torch.full_like(
                local_indices, -torch.inf, dtype=torch.float32
            )
        else:
            absolute_indices = (
                local_indices.clamp_min(0).long() + row_starts[:, None].long()
            )
            valid &= absolute_indices < logits.shape[1]
            safe_absolute_indices = torch.where(valid, absolute_indices, 0)
            local_scores = logits.gather(1, safe_absolute_indices).masked_fill(
                ~valid, float("-inf")
            )
        global_indices = torch.where(valid, mapped_logical_positions.int(), -1)
        _, merged_indices = gather_and_merge_qsa_topk_candidates(
            local_scores,
            global_indices,
            group=group,
            topk=self.block_topk,
            static_buffers=static_buffers,
        )
        return merged_indices

    def select_prefill_tokens(
        self,
        q: torch.Tensor,
        compressed_keys: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        query_positions: torch.Tensor,
        sequence_lengths_for_rows: torch.Tensor,
        logical_block_positions: torch.Tensor | None = None,
        logical_block_sequence_ids: torch.Tensor | None = None,
        static_buffers=None,
        collective_keys: int | None = None,
        collective_world_size: int = 1,
        max_row_keys: Optional[int] = None,
        *,
        defer_expansion: bool = False,
    ) -> torch.Tensor:
        """Top-k token selection for packed prefill rows.

        ``max_row_keys`` (host int, the longest request's compressed-block count)
        switches scoring to request-relative logits: [rows, max_row_keys] instead
        of [rows, all compressed keys of the batch]. The latter caps a chunk at
        a few dozen rows once a batch holds many long prefixes, so the scoring
        kernel ran as thousands of one-CTA launches. Selection is unchanged: the
        top-k reads only each row's own section and returns indices relative to
        the row's start either way."""
        rows = q.shape[0]
        output = torch.empty(
            (
                rows,
                self.block_topk
                if defer_expansion
                else self.token_topk + self.compress_ratio - 1,
            ),
            dtype=torch.int32,
            device=q.device,
        )
        if rows == 0:
            return output

        relative = (
            not _is_npu
            and logical_block_positions is None
            and max_row_keys is not None
            and max_row_keys > 0
            and q.is_cuda
            and HAS_TILELANG
        )
        row_chunk_size = _qsa_prefill_row_chunk_size(
            rows,
            max_row_keys if relative else compressed_keys.shape[0],
            q.shape[1],
            collective_keys=collective_keys,
            collective_world_size=collective_world_size,
        )
        for row_start in range(0, rows, row_chunk_size):
            row_end = min(row_start + row_chunk_size, rows)
            chunk_slice = slice(row_start, row_end)
            if compressed_keys.shape[0] == 0:
                block_indices = torch.full(
                    (row_end - row_start, self.block_topk),
                    -1,
                    dtype=torch.int32,
                    device=q.device,
                )
                logits = None
            elif relative:
                chunk_starts = row_starts[chunk_slice]
                chunk_lengths = row_ends[chunk_slice] - chunk_starts
                logits = qsa_mqa_prefill_relative(
                    q[chunk_slice],
                    compressed_keys,
                    chunk_starts,
                    row_ends[chunk_slice],
                    max_row_keys,
                )
                block_indices = qsa_fast_topk(
                    logits,
                    torch.zeros_like(chunk_starts),
                    chunk_lengths,
                    topk=self.block_topk,
                )
            else:
                logits = qsa_mqa_prefill(
                    q[chunk_slice],
                    compressed_keys,
                    row_starts[chunk_slice],
                    row_ends[chunk_slice],
                )
                block_indices = qsa_fast_topk(
                    logits,
                    row_starts[chunk_slice],
                    row_ends[chunk_slice],
                    topk=self.block_topk,
                    deterministic=getattr(self, "distributed_topk_group", None)
                    is not None,
                )
            chunk_logical_block_positions = None
            if logical_block_positions is not None:
                chunk_logical_block_positions = (
                    logical_block_positions[chunk_slice]
                    if logical_block_sequence_ids is None
                    else logical_block_positions.index_select(
                        0, logical_block_sequence_ids[chunk_slice].long()
                    )
                )
            block_indices = QSAIndexer._maybe_merge_distributed_topk(
                self,
                logits,
                block_indices,
                row_starts[chunk_slice],
                chunk_logical_block_positions,
                static_buffers,
            )
            selected = block_indices
            if not defer_expansion:
                selected = expand_qsa_block_indices(
                    block_indices,
                    query_positions[chunk_slice],
                    sequence_lengths_for_rows[chunk_slice],
                    compress_ratio=self.compress_ratio,
                    token_topk=self.token_topk,
                )
            output[chunk_slice].copy_(selected)
            del logits, block_indices, selected
        return output

    def _exchange_prefill_blocks(
        self, local_blocks, logical_positions, request_ids, lengths, layout
    ):
        """Exchange compact block IDs, then expand the rows consumed by SFA."""
        shard_rows = layout.rows_per_rank
        peer_blocks = None
        if layout.num_kv_groups > 1:
            if local_blocks.shape[0] != shard_rows:
                padded = local_blocks.new_full((shard_rows, self.block_topk), -1)
                padded[: local_blocks.shape[0]].copy_(local_blocks)
                local_blocks = padded
            send_blocks = (
                local_blocks.expand(layout.num_kv_groups - 1, -1, -1)
                .flatten(0, 1)
                .contiguous()
            )
            peer_blocks = qsa_all_to_all(send_blocks, layout.peer_splits)
        attn_rows = layout.attention_slice
        request_ids = request_ids[attn_rows]
        logical_positions = logical_positions[attn_rows]
        if not request_ids.numel():
            return local_blocks.new_empty(
                (0, self.token_topk + self.compress_ratio - 1)
            )
        if peer_blocks is not None:
            # A2A returns peer shards in KV-group order with the local group omitted.
            peers = peer_blocks.split(shard_rows)
            group = layout.kv_group
            local_blocks = torch.cat(peers[:group] + (local_blocks,) + peers[group:])
        return expand_qsa_block_indices(
            local_blocks[: request_ids.numel()],
            logical_positions,
            lengths.index_select(0, request_ids.long()),
            compress_ratio=self.compress_ratio,
            token_topk=self.token_topk,
        )

    def select_decode_tokens(
        self,
        q: torch.Tensor,
        compressed_cache: torch.Tensor,
        compressed_page_table: torch.Tensor,
        compressed_lengths: torch.Tensor,
        max_model_len: int,
        query_positions: torch.Tensor,
        sequence_lengths: torch.Tensor,
        defer_expansion: bool = False,
        rows_per_request: int = 1,
        logical_block_positions: torch.Tensor | None = None,
        static_buffers=None,
    ) -> torch.Tensor:
        row_starts = torch.zeros_like(compressed_lengths, dtype=torch.int32)
        # Ragged v2 selects every key on short rows without reading their scores.
        use_topk_v2 = (
            not _is_npu
            and q.is_cuda
            and (_is_cuda or self.block_topk == 512)
            and not is_batch_invariant_mode_enabled()
            and getattr(self, "distributed_topk_group", None) is None
        )
        with torch.profiler.record_function("qsa.local_scan"):
            logits = qsa_mqa_decode(
                q,
                compressed_cache,
                compressed_page_table,
                compressed_lengths,
                max_model_len,
                min_scored_len=self.block_topk if use_topk_v2 else 0,
                rows_per_request=rows_per_request,
                num_query_heads=self.index_n_heads,
            )
        if use_topk_v2:
            # Decode rows start at zero, so compressed lengths double as row lengths.
            block_indices = topk_unfused_v2(logits, compressed_lengths, self.block_topk)
        else:
            block_indices = qsa_fast_topk(
                logits,
                row_starts,
                compressed_lengths,
                topk=self.block_topk,
                deterministic=getattr(self, "distributed_topk_group", None) is not None,
            )
        block_indices = QSAIndexer._maybe_merge_distributed_topk(
            self,
            logits,
            block_indices,
            row_starts,
            logical_block_positions,
            static_buffers,
        )
        if defer_expansion:
            return block_indices
        return expand_qsa_block_indices(
            block_indices,
            query_positions,
            sequence_lengths,
            compress_ratio=self.compress_ratio,
            token_topk=self.token_topk,
        )

    def forward_cuda_cp(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        indexer_metadata,
        global_rope_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Prefill CP: score only this rank's zigzag query rows.

        ``hidden_states``/``positions`` are the local (padded) rows and their
        RoPE positions. Index q/k are projected for the local rows only; the raw
        keys are all-gathered into global token order so the pending-group ring
        store and the block compression run on the batch's global write plan
        exactly as without CP (every rank ends up with the complete compressed-K
        cache). Selection then scores the local rows against all compressed
        blocks of their request, position-driven, so the output rows line up
        with the local query rows the sparse attention consumes.
        """
        strategy = get_cp_strategy()
        if strategy is None or strategy.kind != ContextParallelStrategyKind.ZIGZAG:
            strategy_name = strategy.name if strategy is not None else "none"
            raise NotImplementedError(
                "QSA prefill CP only supports the zigzag strategy; "
                f"got {strategy_name}."
            )
        meta = forward_batch.attn_cp_metadata
        num_local = int(meta.total_q_prev_tokens + meta.total_q_next_tokens)
        global_logical = getattr(forward_batch, "positions", None)
        global_logical = (
            global_logical[0] if global_logical.ndim == 2 else global_logical
        ).flatten()
        num_global = indexer_metadata.get_token_to_batch_idx().numel()
        global_logical = global_logical[:num_global]
        local_logical = cp_shard_position_ids(global_logical, forward_batch)[:num_local]
        local_sequence_ids = cp_shard_hidden_states(
            indexer_metadata.get_token_to_batch_idx(), forward_batch
        )[:num_local]
        hidden_states = hidden_states[:num_local]
        positions = (
            positions[:, :num_local] if positions.ndim == 2 else positions[:num_local]
        )
        # Use the compressed-cache dtype for Q. Leaving cache_loc unset defers
        # the ring store until raw local K has been gathered into global order.
        q, token_k, _ = self.project_qk(
            hidden_states,
            positions,
            pool=indexer_metadata.token_to_kv_pool,
        )
        # Raw keys of all new tokens in global packed order: the ring store
        # and compression use the global write plan unchanged. Cached prefix
        # groups already reside in the compressed-K pool on every rank.
        token_k_local = token_k.reshape(num_local, -1).contiguous()
        token_k_full = cp_materialize_global_token_order(
            token_k_local, forward_batch
        ).reshape(-1, self.index_kv_heads, self.index_head_dim)
        global_rope = (
            global_rope_positions[:, :num_global]
            if global_rope_positions.ndim == 2
            else global_rope_positions[:num_global]
        )
        self.update_key_state_and_compress(
            token_k_full,
            global_logical,
            global_rope,
            indexer_metadata,
            state_slots=indexer_metadata.pending_ring_slots,
            state_stored=False,
        )
        compressed_keys, row_starts, row_ends, sequence_lengths = (
            indexer_metadata.get_prefill_mqa_inputs(
                self.layer_id, local_logical, query_sequence_ids=local_sequence_ids
            )
        )
        row_sequence_lengths = sequence_lengths.index_select(
            0, local_sequence_ids.long()
        )
        return self.select_prefill_tokens(
            q,
            compressed_keys,
            row_starts,
            row_ends,
            local_logical,
            row_sequence_lengths,
            max_row_keys=indexer_metadata.prefill_max_row_keys(
                getattr(forward_batch, "seq_lens_cpu", None)
            ),
        )

    def _forward_impl(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        indexer_metadata,
        cp_global_rope_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Portable orchestration shared by different platforms.
        Fast paths are gated per platforms inside kernel calls.
        """
        forward_mode = forward_batch.forward_mode
        is_target_verify = getattr(forward_mode, "is_target_verify", lambda: False)()
        is_draft_extend = getattr(forward_mode, "is_draft_extend_v2", lambda: False)()
        if cp_global_rope_positions is not None and not (
            forward_mode.is_decode() or is_target_verify or is_draft_extend
        ):
            return self.forward_cuda_cp(
                hidden_states,
                positions,
                forward_batch,
                indexer_metadata,
                cp_global_rope_positions,
            )
        if forward_mode.is_decode() or is_target_verify or is_draft_extend:
            # EAGLE/MTP may advance the model's RoPE coordinate independently
            # from the physical paged-KV position.  Compression and sparse
            # selection must use the latter; otherwise a draft step can index
            # token_slot_table[:, seq_len] one past the valid range.
            logical_positions = indexer_metadata.decode_logical_positions
            if logical_positions is None:
                logical_positions = indexer_metadata.get_seqlens_expanded() - 1
        else:
            logical_positions = getattr(forward_batch, "positions", None)
            if logical_positions is None:
                logical_positions = positions[0] if positions.ndim == 2 else positions
            logical_positions = logical_positions.flatten()
        # DP MAX_LEN padding adds token rows without assigning them to a
        # request. token_to_batch_idx is the source of truth for semantic rows.
        num_valid_tokens = indexer_metadata.get_token_to_batch_idx().numel()
        if logical_positions.numel() < num_valid_tokens:
            raise ValueError(
                "QSA logical positions are shorter than the request mapping: "
                f"positions={logical_positions.numel()}, mapping={num_valid_tokens}"
            )
        if hidden_states.shape[0] < num_valid_tokens:
            raise ValueError(
                "QSA hidden states are shorter than the request mapping: "
                f"hidden={hidden_states.shape[0]}, mapping={num_valid_tokens}"
            )
        position_tokens = (
            positions.shape[-1] if positions.ndim == 2 else positions.numel()
        )
        if position_tokens < num_valid_tokens:
            raise ValueError(
                "QSA RoPE positions are shorter than the request mapping: "
                f"positions={position_tokens}, mapping={num_valid_tokens}"
            )

        logical_positions = logical_positions[:num_valid_tokens]
        hidden_states = hidden_states[:num_valid_tokens]
        positions = (
            positions[:, :num_valid_tokens]
            if positions.ndim == 2
            else positions[:num_valid_tokens]
        )
        state_slots = indexer_metadata.pending_ring_slots
        if state_slots is None:
            state_slots = self._pending_ring_slots(
                indexer_metadata,
                logical_positions,
                indexer_metadata.compress_member_rows is not None,
            )
        q_heads_padded = _qsa_decode_padded_heads(self.index_n_heads)
        layout = indexer_metadata.prefill_tp_layout
        q, token_k, state_stored = self.project_qk(
            hidden_states,
            positions,
            pool=indexer_metadata.token_to_kv_pool,
            cache_loc=state_slots if layout is None else None,
            q_heads_padded=(
                q_heads_padded
                if (forward_mode.is_decode() or is_target_verify or is_draft_extend)
                else None
            ),
            query_slice=layout.indexer_slice if layout is not None else None,
        )
        self.update_key_state_and_compress(
            token_k,
            logical_positions,
            positions,
            indexer_metadata,
            state_slots=state_slots,
            state_stored=state_stored,
        )
        if _is_npu and indexer_metadata.npu_qsa is not None:
            from sglang.srt.hardware_backend.npu.attention.qsa import select_blocks

            # [NPU QSA block path] Return block IDs. LightningIndexerV2 ranks them
            # when needed; short prefill rows keep all visible complete blocks.
            return select_blocks(
                q,
                indexer_metadata.token_to_kv_pool,
                self.layer_id,
                indexer_metadata.npu_qsa,
            )
        static_buffers = None
        if indexer_metadata.is_cuda_graph:
            static_buffers = getattr(
                indexer_metadata.token_to_kv_pool, "qsa_cache_sharding_buffers", None
            )
        if forward_mode.is_decode() or is_target_verify or is_draft_extend:
            compressed_cache, page_table, compressed_lengths, max_model_len = (
                indexer_metadata.get_decode_mqa_inputs(self.layer_id)
            )
            return self.select_decode_tokens(
                q,
                compressed_cache,
                page_table,
                compressed_lengths,
                max_model_len,
                logical_positions,
                indexer_metadata.get_seqlens_int32(),
                defer_expansion=q.is_cuda and indexer_metadata.defer_block_expansion,
                rows_per_request=(
                    int(forward_batch.spec_info.draft_token_num)
                    if is_target_verify and indexer_metadata.is_cuda_graph
                    else 1
                ),
                logical_block_positions=getattr(
                    indexer_metadata, "decode_block_positions", None
                ),
                static_buffers=static_buffers,
            )

        request_ids = indexer_metadata.get_token_to_batch_idx()
        query_positions = logical_positions
        query_sequence_ids = request_ids
        if layout is not None:
            query_positions = logical_positions[layout.indexer_slice]
            query_sequence_ids = request_ids[layout.indexer_slice]
        compressed_keys, row_starts, row_ends, sequence_lengths = (
            indexer_metadata.get_prefill_mqa_inputs(
                self.layer_id, query_positions, query_sequence_ids=query_sequence_ids
            )
        )
        prefill_kwargs = {}
        block_positions = getattr(indexer_metadata, "prefill_block_positions", None)
        if block_positions is not None:
            prefill_kwargs["logical_block_positions"] = block_positions
            prefill_kwargs["logical_block_sequence_ids"] = query_sequence_ids
        group = getattr(self, "distributed_topk_group", None)
        if group is not None:
            host_lengths = indexer_metadata.prefill_sequence_lengths_cpu
            if host_lengths is None:
                collective_keys = (
                    indexer_metadata.sequence_lengths.numel()
                    * indexer_metadata.token_slot_table.shape[1]
                    // self.compress_ratio
                )
            else:
                collective_keys = sum(
                    length // self.compress_ratio for length in host_lengths
                )
            prefill_kwargs["collective_keys"] = collective_keys
            prefill_kwargs["collective_world_size"] = int(group.world_size)
        row_sequence_lengths = sequence_lengths.index_select(
            0, query_sequence_ids.long()
        )
        selected = self.select_prefill_tokens(
            q,
            compressed_keys,
            row_starts,
            row_ends,
            query_positions,
            row_sequence_lengths,
            **prefill_kwargs,
            static_buffers=static_buffers,
            max_row_keys=(
                indexer_metadata.prefill_max_row_keys(
                    getattr(forward_batch, "seq_lens_cpu", None)
                )
                if layout is None
                else None
            ),
            defer_expansion=layout is not None,
        )
        if layout is not None:
            selected = self._exchange_prefill_blocks(
                selected, logical_positions, request_ids, sequence_lengths, layout
            )
        return selected

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        indexer_metadata,
        cp_global_rope_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._forward_impl(
            hidden_states,
            positions,
            forward_batch,
            indexer_metadata,
            cp_global_rope_positions,
        )

    def forward_xpu(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        indexer_metadata,
    ) -> torch.Tensor:
        return self._forward_impl(
            hidden_states, positions, forward_batch, indexer_metadata
        )

    def forward_npu(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        indexer_metadata,
    ) -> torch.Tensor:
        return self._forward_impl(
            hidden_states, positions, forward_batch, indexer_metadata
        )


__all__ = [
    "QSAIndexer",
]
