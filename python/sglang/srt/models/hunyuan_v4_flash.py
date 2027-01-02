"""Hunyuan-4-Flash.

Hy4-Flash keeps Hy4's iHC residual streams, gated MLA and learnable sinks, and
adds:

* hybrid attention: sliding-window layers (64 heads, window 512) between DSA
  layers; both run sparse MLA, the window layers over their causal window;
* the coarse-only IndexPool indexer on the DSA layers: one pooled FP8 key per
  group of ``compress_ratio`` tokens, top groups plus the query's own group;
* Engram n-gram embeddings added to the residual streams of a few layers;
* latent routed experts and sandwich norms after every attention and FFN block.
"""

from copy import copy
from types import SimpleNamespace
from typing import Iterable, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import triton
from torch import nn

from sglang.kernels.ops.attention.dsa import hy4_flash_indexpool as indexpool_kernels
from sglang.kernels.ops.embeddings.hy4_flash_engram import (
    hy4_flash_engram_combine,
    hy4_flash_engram_lookup,
)
from sglang.kernels.ops.layernorm.hy4_ihc import (
    fused_hy4_ihc_post,
    hy4_ihc_exact_3072_supported,
    hy4_ihc_post_pre_norm,
    ihc_fuses_out_norm,
    prepare_hy4_ihc_exact_3072,
)
from sglang.kernels.ops.layernorm.hy4_ihc_cluster import (
    hy4_ihc_cluster_supported,
    prepare_hy4_ihc_cluster,
)
from sglang.kernels.ops.layernorm.hy4_ihc_single_pass import (
    hy4_ihc_single_pass_supported,
    prepare_hy4_ihc_single_pass,
)
from sglang.srt.configs.hy_v4_flash import (
    INDEXPOOL_RING_SIZE,
    SLIDING_ATTENTION,
    HYV4FlashConfig,
    HYV4FlashTextConfig,
    parse_dfly_config,
)
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.engram import EngramHasher
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.layers.layer_boundary.adapters.attention import AttentionInputs
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.topk import TopK
from sglang.srt.layers.moe.utils import RoutingMethodType
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import (
    deepgemm_w8a8_block_fp8_linear_with_fallback,
)
from sglang.srt.layers.quantization.vision import resolve_vision_quant_config
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_embedding_tp_kwargs,
)
from sglang.srt.managers.mm_utils import prepare_mm_inputs
from sglang.srt.managers.req_types import (
    MM_PAD_SHIFT_VALUE,
    MultimodalInputs,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
    DeepseekV2WeightLoaderMixin,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2MLP, MoEGate
from sglang.srt.models.hunyuan_v4 import (
    HYV4_PACKED_MODULES_MAPPING,
    HYV4Attention,
    HYV4HCHeadLayer,
    HYV4HCLayer,
    HYV4RotaryAdapter,
)
from sglang.srt.models.hunyuan_v4 import (
    hyv4_mrope_rows_are_equal as _mrope_rows_are_equal,
)
from sglang.srt.models.hunyuan_v4 import (
    hyv4_quant_config,
)
from sglang.srt.models.hunyuan_v4_vl import HYV4VisionMixin, HYV4VisionTransformer
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import (
    get_exec,
    get_forward,
    get_parallel,
    get_spec,
    should_skip_vision_tower,
)
from sglang.srt.utils import BumpAllocator

INDEX_DIM = 128
_DIRECT_WEIGHT_UPDATE_ERROR = (
    "load_format='direct' does not refresh the Hy4-Flash fused IndexPool and "
    "Engram weights; update weights with the default load format."
)


def _maybe_all_reduce(x: torch.Tensor) -> torch.Tensor:
    if get_parallel().tp_size > 1:
        return tensor_model_parallel_all_reduce(x)
    return x


class _FlashMRotaryEmbedding(HYV4RotaryAdapter):
    """Flash manages position deltas in the model's position store."""


def _build_mrope(rope_dim, max_position, theta, section, interleaved, neox_style):
    return get_rope(
        rope_dim,
        rotary_dim=rope_dim,
        max_position=max_position,
        base=theta,
        is_neox_style=neox_style,
        rope_scaling={
            "rope_type": "default",
            "mrope_section": list(section),
            "mrope_interleaved": interleaved,
        },
    )


def _fallback_ring_rows() -> int:
    req_pool = get_req_to_token_pool()
    if req_pool is not None:
        return req_pool.req_to_token.shape[0] + 2
    return 128


class _MRopePositionStore:
    def __init__(self, section):
        self.section = tuple(section)
        self._fallback_buffer: Optional[torch.Tensor] = None

    def ring_buffer(self, device) -> torch.Tensor:
        pool = get_token_to_kv_pool()
        buf = pool.get_indexpool_mrope_buffer() if pool is not None else None
        if buf is not None:
            return buf
        if self._fallback_buffer is None:
            self._fallback_buffer = torch.zeros(
                (_fallback_ring_rows(), INDEXPOOL_RING_SIZE, 3),
                dtype=torch.int32,
                device=device,
            )
        return self._fallback_buffer

    def write(self, positions: torch.Tensor, forward_batch: ForwardBatch):
        ring = self.ring_buffer(positions.device)
        if positions.ndim == 2:
            xyz = positions.t().to(torch.int32)
        else:
            xyz = positions[:, None].expand(-1, 3).to(torch.int32)
        if xyz.shape[0] == 0:
            return
        max_req_slot = ring.shape[0] - 2
        sink = (ring.shape[0] - 1) * INDEXPOOL_RING_SIZE
        flat = ring.view(-1, 3)
        mode = forward_batch.forward_mode
        if mode.is_decode():
            rows = min(
                forward_batch.req_pool_indices.shape[0],
                forward_batch.out_cache_loc.shape[0],
                xyz.shape[0],
            )
            if rows == 0:
                return
            req_slots = (
                forward_batch.req_pool_indices[:rows]
                .to(torch.int64)
                .clamp(0, max_req_slot)
            )
            tok = forward_batch.seq_lens[:rows].to(torch.int64) - 1
            valid = (forward_batch.out_cache_loc[:rows] > 0) & (tok >= 0)
            dst = torch.where(
                valid,
                req_slots * INDEXPOOL_RING_SIZE + (tok % INDEXPOOL_RING_SIZE),
                sink,
            )
            flat[dst] = xyz[:rows]
            return
        if mode.is_target_verify():
            bs = forward_batch.batch_size
            if bs == 0:
                return
            width = xyz.shape[0] // bs
            req_slots = (
                forward_batch.req_pool_indices[:bs]
                .to(torch.int64)
                .clamp(0, max_req_slot)
            )
            starts = forward_batch.seq_lens[:bs].to(torch.int64)
            offs = torch.arange(width, device=xyz.device, dtype=torch.int64)
            tok = starts[:, None] + offs[None, :]
            out_loc = forward_batch.out_cache_loc[: bs * width].view(bs, width)
            valid = (out_loc[:, :1] > 0) & (out_loc > 0) & (tok >= 0)
            dst = torch.where(
                valid,
                req_slots[:, None] * INDEXPOOL_RING_SIZE + (tok % INDEXPOOL_RING_SIZE),
                sink,
            )
            flat[dst.reshape(-1)] = xyz[: bs * width]
            return
        bs = forward_batch.batch_size
        if bs == 0:
            return
        ends = forward_batch.seq_lens[:bs].to(torch.int64)
        exts = forward_batch.extend_seq_lens[:bs].to(torch.int64)
        starts = ends - exts
        batch_offsets = torch.cumsum(exts, 0) - exts
        tail_start = torch.maximum(starts, (ends // 4) * 4)
        tail_len = (ends - tail_start).clamp(0, 3)
        offs = torch.arange(3, device=xyz.device, dtype=torch.int64)
        tok = tail_start[:, None] + offs[None, :]
        batch_idx = (
            (batch_offsets + (tail_start - starts))[:, None] + offs[None, :]
        ).clamp(0, xyz.shape[0] - 1)
        req_slots = (
            forward_batch.req_pool_indices[:bs].to(torch.int64).clamp(0, max_req_slot)
        )
        valid = (offs[None, :] < tail_len[:, None]) & (
            forward_batch.out_cache_loc[batch_idx] > 0
        )
        dst = torch.where(
            valid,
            req_slots[:, None] * INDEXPOOL_RING_SIZE + (tok % INDEXPOOL_RING_SIZE),
            sink,
        )
        flat[dst.reshape(-1)] = xyz[batch_idx.reshape(-1)]


# ---------------------------------------------------------------------------
# Sparse index selection shared by the window and IndexPool indexers.
# ---------------------------------------------------------------------------


class _RowLayout:
    """Per query row: owning batch entry and logical position."""

    def __init__(self, forward_batch: ForwardBatch, metadata, num_rows: int):
        mode = forward_batch.forward_mode
        device = forward_batch.seq_lens.device
        if mode.is_decode_or_idle():
            lengths = metadata.get_seqlens_int32()[:num_rows].to(torch.int64)
            row_to_batch = torch.arange(num_rows, device=device)
        else:
            lengths = metadata.get_seqlens_expanded()[:num_rows].to(torch.int64)
            if (
                mode.is_target_verify()
                and num_rows > 0
                and forward_batch.batch_size > 0
                and num_rows % forward_batch.batch_size == 0
            ):
                # Target verify duplicates each request's page-table row across
                # its verify width; point all verify rows of a request at its
                # first row so _logits_rows_kernel shares pooled-key tiles.
                width = num_rows // forward_batch.batch_size
                row_to_batch = (torch.arange(num_rows, device=device) // width) * width
            elif mode.is_target_verify():
                row_to_batch = torch.arange(num_rows, device=device)
            else:
                row_to_batch = torch.repeat_interleave(
                    torch.arange(forward_batch.batch_size, device=device),
                    forward_batch.extend_seq_lens.to(torch.int64),
                    output_size=num_rows,
                )
        self.lengths = lengths
        self.positions = (lengths - 1).contiguous()
        self.seq_lens_cpu = forward_batch.seq_lens_cpu
        self.row_to_batch = row_to_batch
        self.metadata = metadata
        self.num_rows = num_rows
        self._window_cache: dict[tuple[int, int], torch.Tensor] = {}

    @property
    def max_tokens(self) -> int:
        """Token columns the page tables can address for every row."""
        table = self.metadata.get_page_table_1()
        if table is not None:
            return table.shape[1]
        return self.metadata.get_page_table_64().shape[1] * 64

    def slots(self, logical: torch.Tensor, rows: Optional[torch.Tensor] = None):
        """Physical KV slots of logical token positions (int64, clamped in range).

        Decode CUDA graphs drop the page_size=1 table, so fall back to the
        64-token page table."""
        if rows is None:
            rows = self.row_to_batch
        rows = rows.reshape(rows.shape + (1,) * (logical.ndim - rows.ndim))
        safe = logical.clamp_min(0)
        table = self.metadata.get_page_table_1()
        if table is not None:
            return table[rows, safe.clamp_max(table.shape[1] - 1)].to(torch.int64)
        pages = self.metadata.get_page_table_64()
        page = (safe // 64).clamp_max(pages.shape[1] - 1)
        return pages[rows, page].to(torch.int64) * 64 + safe % 64


class _FlashNpuMetadata:
    # Physical 64-token pages for IndexPool loads. Ascend sparse attention
    # accepts request-local indices, so ragged offsets must all be zero.

    topk_transform_method = TopkTransformMethod.RAGGED

    def __init__(self, backend, batch, rows):
        if batch.forward_mode.is_target_verify() or batch.spec_info is not None:
            raise NotImplementedError(
                "Hy4.1-flash on Ascend does not support speculative decoding"
            )
        self.seq_lens = batch.seq_lens.to(torch.int32)
        self.attn_metadata = SimpleNamespace(
            topk_indices_offset=self.seq_lens.new_zeros(rows, dtype=torch.int64)
        )
        self.pages = (
            (backend.req_to_token[batch.req_pool_indices.long(), ::64] // 64)
            .int()
            .contiguous()
        )
        self.counts = batch.extend_seq_lens
        self.rows = rows

    def get_seqlens_int32(self):
        return self.seq_lens

    def get_seqlens_expanded(self):
        counts = self.counts.long()
        base = self.seq_lens.long() - counts.cumsum(0)
        return base.repeat_interleave(counts, output_size=self.rows) + torch.arange(
            1, self.rows + 1, device=counts.device
        )

    def get_page_table_64(self):
        return self.pages

    def get_page_table_1(self):
        return None


def _flash_indexer_metadata(layer_id, batch, rows):
    if batch.seq_lens.device.type != "npu":
        return get_attn_backend().get_indexer_metadata(layer_id, batch)
    key = ("ascend", rows)
    if key not in batch.hy4f_layouts:
        backend = get_attn_backend().resolve(batch.forward_mode)
        batch.hy4f_layouts[key] = _FlashNpuMetadata(backend, batch, rows)
    return batch.hy4f_layouts[key]


def _row_layout(forward_batch: ForwardBatch, metadata, num_rows: int) -> _RowLayout:
    """The row layout is the same for every layer of a forward pass; the model
    resets `forward_batch.hy4f_layouts` at the start of each pass."""
    cache = forward_batch.hy4f_layouts
    key = (id(metadata.attn_metadata), num_rows)
    layout = cache.get(key)
    if layout is None:
        layout = cache[key] = _RowLayout(forward_batch, metadata, num_rows)
    return layout


def _ragged_offsets(layout: "_RowLayout") -> Optional[torch.Tensor]:
    if layout.metadata.topk_transform_method != TopkTransformMethod.RAGGED:
        return None
    offsets = layout.metadata.attn_metadata.topk_indices_offset[: layout.num_rows]
    return offsets.to(torch.int64).contiguous()


class FlashWindowIndexer(nn.Module):
    """Selects the causal window of a sliding-window layer."""

    def __init__(self, window: int, index_topk: int):
        super().__init__()
        self.window = window
        self.index_topk = index_topk

    def forward(
        self, x, q_lora, positions, forward_batch, layer_id, return_indices=True
    ):
        num_rows = q_lora.shape[0]
        if forward_batch.forward_mode.is_idle() or num_rows == 0:
            return q_lora.new_full((num_rows, self.index_topk), -1, dtype=torch.int32)
        metadata = _flash_indexer_metadata(layer_id, forward_batch, num_rows)
        layout = _row_layout(forward_batch, metadata, num_rows)
        key = (self.window, self.index_topk)
        cached = layout._window_cache.get(key)
        if cached is not None:
            return cached
        indices = indexpool_kernels.window_indices(
            layout.positions.contiguous(),
            metadata.get_page_table_64(),
            layout.row_to_batch.contiguous(),
            _ragged_offsets(layout),
            self.window,
            self.index_topk,
        )
        layout._window_cache[key] = indices
        return indices


def _hy4_npu_index_bytes(pool, buf, page_size):
    # This view is private to HY4. Never reinterpret compressed or sharded storage.
    if (
        pool.index_kpool != 1
        or pool.shard_index_k
        or pool.dcp_size != 1
        or pool.page_size != page_size
    ):
        raise ValueError("HY4 needs an unsharded, unpooled index buffer")
    if (
        page_size < 64
        or page_size % 64
        or buf.ndim != 4
        or tuple(buf.shape[1:]) != (page_size, 1, 128)
        or not buf.is_contiguous()
        or buf.data_ptr() % 4
    ):
        raise ValueError("Incompatible HY4 NPU index cache layout")
    raw = buf.view(torch.uint8).view(buf.shape[0], -1)
    if (
        buf.element_size() not in (1, 2)
        or raw.shape[1] != page_size * 128 * buf.element_size()
    ):
        raise ValueError("Insufficient space for grouped HY4 keys and scales")
    return raw


class FlashIndexPool(nn.Module):
    """Coarse-only gated IndexPool.

    Per DSA layer it keeps a raw per-token key (bf16) and stores each completed
    group's pooled FP8 key in the DSA index-key cache at the slot of the group's
    first token.
    """

    # Bytes of fp32 logits one scoring chunk may hold.
    _LOGITS_BUDGET = 512 << 20

    def __init__(
        self,
        config: HYV4FlashTextConfig,
        layer_id: int,
        prefix: str,
        rope_store: Optional[_MRopePositionStore] = None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.rope_store = rope_store
        self.mrope_section = rope_store.section if rope_store is not None else None
        self.ratio = config.compressed_indexer_compress_ratio
        if self.ratio != 4:
            raise ValueError("The Hy4-Flash IndexPool kernels assume 4-token groups")
        self.group_budget = config.compressed_indexer_group_topk - 1
        self.index_topk = config.index_topk
        self.num_heads = config.compressed_indexer_num_attention_heads
        self.eps = config.rms_norm_eps
        theta = config.rope_for_layer_type("deepseek_sparse_attention")["rope_theta"]
        rope_dim = config.qk_rope_head_dim
        self.register_buffer(
            "inv_freq",
            theta ** (-torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim),
            persistent=False,
        )
        self.query_projection = ReplicatedLinear(
            config.q_lora_rank,
            self.num_heads * INDEX_DIM,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.query_projection",
        )
        self.head_weight_projection = ReplicatedLinear(
            config.hidden_size,
            self.num_heads,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.head_weight_projection",
        )
        self.token_key_projection = ReplicatedLinear(
            config.hidden_size,
            INDEX_DIM,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.token_key_projection",
        )
        # A plain bf16 nn.RMSNorm, as in the reference, so the raw keys round the
        # same way.
        self.token_key_norm = nn.RMSNorm(INDEX_DIM, eps=self.eps, dtype=torch.bfloat16)
        self.key_value_projection = nn.Linear(
            INDEX_DIM, INDEX_DIM, bias=False, dtype=torch.float32
        )
        self.key_gating = nn.Linear(
            INDEX_DIM, INDEX_DIM, bias=False, dtype=torch.float32
        )
        self.key_norm = nn.Parameter(torch.ones(INDEX_DIM, dtype=torch.float32))
        self.key_norm.weight_loader = self._copy_loader
        self.intra_group_ape = nn.Parameter(
            torch.empty(self.ratio, INDEX_DIM, dtype=torch.float32)
        )
        self.intra_group_ape.weight_loader = self._copy_loader
        for linear in (self.key_value_projection, self.key_gating):
            linear.weight.weight_loader = self._copy_loader
        self._raw_keys: Optional[torch.Tensor] = None
        self._weights_t = None
        self._key_head_weight = None
        self._direct_weight_update_error = _DIRECT_WEIGHT_UPDATE_ERROR
        self.dfly_topk_capture: Optional[torch.Tensor] = None
        self.register_buffer(
            "_zero_offsets", torch.zeros(4096, dtype=torch.int32), persistent=False
        )
        self._radix_topk_supported: Optional[bool] = None
        self._radix_row_states: Optional[torch.Tensor] = None

    @staticmethod
    def _copy_loader(param, loaded_weight):
        param.data.copy_(loaded_weight.to(param.dtype))

    def _raw_key_buffer(self, device) -> torch.Tensor:
        pool = get_token_to_kv_pool()
        buf = (
            pool.get_indexpool_raw_key_buffer(self.layer_id)
            if pool is not None
            else None
        )
        if buf is not None:
            return buf
        if self._raw_keys is None:
            self._raw_keys = torch.zeros(
                (_fallback_ring_rows(), INDEXPOOL_RING_SIZE, INDEX_DIM),
                dtype=torch.bfloat16,
                device=device,
            )
        return self._raw_keys

    def refresh_derived_weights(self):
        if self._weights_t is not None:
            self._weights_t[0].copy_(self.key_value_projection.weight.t())
            self._weights_t[1].copy_(self.key_gating.weight.t())
        if self._key_head_weight is not None:
            torch.cat(
                [self.token_key_projection.weight, self.head_weight_projection.weight],
                out=self._key_head_weight,
            )
        if self.key_norm.device.type == "cuda" and self._radix_topk_supported is None:
            # lazy: flashinfer.topk initializes CUDA device state on import/probe
            import flashinfer.topk as ft

            with torch.cuda.device(self.key_norm.device):
                self._radix_topk_supported = bool(ft.can_implement_filtered_topk())
            if self._radix_topk_supported:
                self._radix_row_states = torch.zeros(
                    ft._ROW_STATES_NBYTES,
                    dtype=torch.uint8,
                    device=self.key_norm.device,
                )

    def _transposed_weights(self):
        if self._weights_t is None:
            self._weights_t = (
                self.key_value_projection.weight.t().contiguous(),
                self.key_gating.weight.t().contiguous(),
            )
        return self._weights_t

    def _project_key_and_head_weights(self, x):
        """Raw key projection [R, 128] and head weights [R, H] from one GEMM."""
        if self._key_head_weight is None:
            self._key_head_weight = torch.cat(
                [
                    self.token_key_projection.weight,
                    self.head_weight_projection.weight,
                ]
            ).contiguous()
        out = F.linear(x, self._key_head_weight)
        return out[:, :INDEX_DIM], out[:, INDEX_DIM:]

    def _index_buffer(self):
        pool = get_token_to_kv_pool()
        buf = pool.get_index_k_with_scale_buffer(layer_id=self.layer_id)
        if buf.device.type == "npu":
            buf = _hy4_npu_index_bytes(pool, buf, pool.index_page_size)
        return buf, pool.index_page_size

    def _pool_groups_from(self, raw_buf, members, first_positions, write_slots):
        buf, page_size = self._index_buffer()
        indexpool_kernels.indexpool_pool_write(
            raw_buf,
            layout_clamp(members, raw_buf.shape[0]),
            first_positions,
            write_slots,
            *self._transposed_weights(),
            self.intra_group_ape,
            self.key_norm,
            self.eps,
            self.inv_freq,
            buf,
            page_size,
            mrope_section=self.mrope_section,
        )

    def _decode_update_cache(self, raw_key_proj, forward_batch, layout: "_RowLayout"):
        """Decode: one kernel normalizes and stores the raw keys and pools the
        groups this step completes."""
        raw_buf = self._raw_key_buffer(raw_key_proj.device)
        buf, page_size = self._index_buffer()
        rows = raw_key_proj.shape[0]
        indexpool_kernels.indexpool_decode_update(
            raw_key_proj,
            self.token_key_norm.weight,
            self.token_key_norm.eps,
            forward_batch.out_cache_loc[:rows],
            layout.metadata.get_seqlens_int32()[:rows],
            layout.metadata.get_page_table_64(),
            raw_buf,
            *self._transposed_weights(),
            self.intra_group_ape,
            self.key_norm,
            self.eps,
            self.inv_freq,
            buf,
            page_size,
            rope_xyz=(
                self.rope_store.ring_buffer(raw_key_proj.device)
                if self.rope_store is not None
                else None
            ),
            mrope_section=self.mrope_section,
            req_pool_indices=forward_batch.req_pool_indices[:rows],
            ring_size=INDEXPOOL_RING_SIZE,
        )

    def _update_cache(self, keys, positions, forward_batch, layout: "_RowLayout"):
        bs = forward_batch.batch_size
        if bs == 0 or keys.shape[0] == 0:
            return
        ring_buf = self._raw_key_buffer(keys.device)
        flat_ring = ring_buf.view(-1, INDEX_DIM)
        max_req_slot = ring_buf.shape[0] - 2
        sink = (ring_buf.shape[0] - 1) * INDEXPOOL_RING_SIZE
        ratio = self.ratio
        device = keys.device
        ends = forward_batch.seq_lens[:bs].to(torch.int64)
        exts = forward_batch.extend_seq_lens[:bs].to(torch.int64)
        starts = ends - exts
        batch_offsets = torch.cumsum(exts, 0) - exts
        req_slots = (
            forward_batch.req_pool_indices[:bs].to(torch.int64).clamp(0, max_req_slot)
        )
        offs3 = torch.arange(3, device=device, dtype=torch.int64)
        seq_cpu, ext_cpu = forward_batch.seq_lens_cpu, forward_batch.extend_seq_lens_cpu

        # 1. Complete any split boundary group (starts % 4 != 0) from the request ring.
        if seq_cpu is not None and ext_cpu is not None:
            boundary_count = sum(
                1
                for e, n in zip(seq_cpu.tolist()[:bs], list(ext_cpu)[:bs])
                if (s := e - n) % ratio != 0 and e >= (s // ratio + 1) * ratio
            )
        else:
            boundary_count = int(
                ((starts % ratio != 0) & (ends >= (starts // ratio + 1) * ratio))
                .sum()
                .item()
            )
        if boundary_count > 0:
            boundary_end = (starts // ratio + 1) * ratio
            has_boundary = (starts % ratio != 0) & (ends >= boundary_end)
            front_len = torch.where(has_boundary, boundary_end - starts, 0).clamp(0, 3)
            front_tok = starts[:, None] + offs3[None, :]
            front_batch_idx = (batch_offsets[:, None] + offs3[None, :]).clamp(
                0, keys.shape[0] - 1
            )
            front_valid = (offs3[None, :] < front_len[:, None]) & (
                forward_batch.out_cache_loc[front_batch_idx] > 0
            )
            front_dst = torch.where(
                front_valid,
                req_slots[:, None] * INDEXPOOL_RING_SIZE
                + (front_tok % INDEXPOOL_RING_SIZE),
                sink,
            )
            flat_ring[front_dst.reshape(-1)] = keys[front_batch_idx.reshape(-1)]

            b_indices = torch.repeat_interleave(
                torch.arange(bs, device=device),
                has_boundary.to(torch.int64),
                output_size=boundary_count,
            )
            b_group = starts[b_indices] // ratio
            b_members = b_group[:, None] * ratio + torch.arange(ratio, device=device)
            b_ring_slots = req_slots[b_indices, None] * INDEXPOOL_RING_SIZE + (
                b_members % INDEXPOOL_RING_SIZE
            )
            b_write_slots = layout.slots(b_members[:, 0], b_indices)
            b_write_slots = torch.where(
                forward_batch.out_cache_loc[batch_offsets[b_indices]] > 0,
                b_write_slots,
                -1,
            )
            b_first_pos = b_members[:, 0]
            if self.rope_store is not None:
                mrope_flat = self.rope_store.ring_buffer(device).view(-1, 3)
                b_first_pos = mrope_flat[b_ring_slots[:, 0]]
            self._pool_groups_from(flat_ring, b_ring_slots, b_first_pos, b_write_slots)

        # 2. Pool interior groups wholly contained within this extend batch.
        interior_first = (starts + ratio - 1) // ratio
        counts = (ends // ratio - interior_first).clamp_min(0)
        if seq_cpu is not None and ext_cpu is not None:
            # Size the work from host copies: a device sync here would stall the
            # launch queue once per DSA layer.
            total = sum(
                max(e // ratio - (e - n + ratio - 1) // ratio, 0)
                for e, n in zip(seq_cpu.tolist()[:bs], list(ext_cpu)[:bs])
            )
        else:
            total = int(counts.sum().item())
        if total > 0:
            batch = torch.repeat_interleave(
                torch.arange(bs, device=device), counts, output_size=total
            )
            prefix = torch.cumsum(counts, 0) - counts
            group = (
                interior_first[batch]
                + torch.arange(total, device=device)
                - prefix[batch]
            )
            members = group[:, None] * ratio + torch.arange(ratio, device=device)
            member_batch_rows = batch_offsets[batch, None] + (
                members - starts[batch, None]
            )
            write_slots = layout.slots(members[:, 0], batch)
            write_slots = torch.where(
                forward_batch.out_cache_loc[member_batch_rows[:, 0]] > 0,
                write_slots,
                -1,
            )
            first_positions = members[:, 0]
            if self.rope_store is not None:
                first_rows = member_batch_rows[:, 0]
                if positions.ndim == 2:
                    first_positions = positions[:, first_rows].t()
                else:
                    first_positions = positions[first_rows, None].expand(-1, 3)
            self._pool_groups_from(
                keys, member_batch_rows, first_positions, write_slots
            )

        # 3. Scatter the 0..3 open tail tokens into the per-request ring for PD/decode.
        tail_start = torch.maximum(starts, (ends // ratio) * ratio)
        tail_len = (ends - tail_start).clamp(0, 3)
        tail_tok = tail_start[:, None] + offs3[None, :]
        tail_batch_idx = (
            (batch_offsets + (tail_start - starts))[:, None] + offs3[None, :]
        ).clamp(0, keys.shape[0] - 1)
        tail_valid = (offs3[None, :] < tail_len[:, None]) & (
            forward_batch.out_cache_loc[tail_batch_idx] > 0
        )
        tail_dst = torch.where(
            tail_valid,
            req_slots[:, None] * INDEXPOOL_RING_SIZE + (tail_tok % INDEXPOOL_RING_SIZE),
            sink,
        )
        flat_ring[tail_dst.reshape(-1)] = keys[tail_batch_idx.reshape(-1)]

    def _verify_update_cache(self, raw_key_proj, forward_batch, layout: "_RowLayout"):
        """Target verify: one kernel normalizes and stores the block's raw keys
        and pools the groups the block completes."""
        raw_buf = self._raw_key_buffer(raw_key_proj.device)
        buf, page_size = self._index_buffer()
        rows = raw_key_proj.shape[0]
        bs = forward_batch.batch_size
        indexpool_kernels.indexpool_verify_update(
            raw_key_proj,
            self.token_key_norm.weight,
            self.token_key_norm.eps,
            forward_batch.out_cache_loc[:rows],
            forward_batch.seq_lens[:bs],
            layout.metadata.get_page_table_64(),
            raw_buf,
            *self._transposed_weights(),
            self.intra_group_ape,
            self.key_norm,
            self.eps,
            self.inv_freq,
            buf,
            page_size,
            rope_xyz=(
                self.rope_store.ring_buffer(raw_key_proj.device)
                if self.rope_store is not None
                else None
            ),
            mrope_section=self.mrope_section,
            req_pool_indices=forward_batch.req_pool_indices[:bs],
            ring_size=INDEXPOOL_RING_SIZE,
        )

    def _capture_dfly_topk(self, indices, forward_batch):
        mode = forward_batch.forward_mode
        capture = self.dfly_topk_capture
        if mode.is_target_verify():
            capture[: indices.shape[0]].copy_(indices)
        elif mode.is_extend():
            lens = forward_batch.extend_seq_lens.to(torch.int64)
            last = torch.cumsum(lens, 0) - 1
            seeds = (
                get_attn_backend()
                .resolve(mode)
                .prepare_mtp_seed_indices(indices[last], mode)
            )
            capture[: last.shape[0]].copy_(seeds)

    def _select(self, layout: "_RowLayout", q_fp8, weights, decode: bool):
        """Top groups strictly before each query's group, expanded to tokens, plus
        the query's own group up to the query, packed at the front."""
        positions = layout.positions
        if decode:
            num_groups = layout.max_tokens // self.ratio
        else:
            seq_cpu = layout.seq_lens_cpu
            if seq_cpu is not None and len(seq_cpu):
                num_groups = max((int(seq_cpu.max()) - 1) // self.ratio, 1)
            else:
                num_groups = max(int(positions.max().item()) // self.ratio, 1)
        # flashinfer's top-k needs aligned rows; padded columns score -inf.
        num_groups = triton.cdiv(num_groups, 128) * 128
        pages = layout.metadata.get_page_table_64()
        row_to_batch = layout.row_to_batch.contiguous()
        buf, page_size = self._index_buffer()
        count = min(self.group_budget, num_groups)
        rows = positions.shape[0]
        chunk = max(1, self._LOGITS_BUDGET // (4 * num_groups)) if not decode else rows

        # Ascend uses the same masked logits and expansion as extend.
        if decode and count > 0 and positions.device.type == "cuda":
            # lazy: flashinfer.topk initializes CUDA device state on import
            import flashinfer.topk as ft

            # Decode CUDA graphs size the logits for the longest context; select
            # each row's top groups within its own length instead of over that width.
            lengths = torch.empty((rows,), dtype=torch.int32, device=positions.device)
            logits = indexpool_kernels.indexpool_logits(
                q_fp8,
                weights,
                pages,
                row_to_batch,
                positions,
                buf,
                page_size,
                num_groups,
                lengths=lengths,
            )
            offsets = (
                self._zero_offsets[:rows]
                if rows <= self._zero_offsets.shape[0]
                and self._zero_offsets.device == lengths.device
                else torch.zeros_like(lengths)
            )
            if self._radix_topk_supported is None and logits.is_cuda:
                with torch.cuda.device(logits.device):
                    self._radix_topk_supported = bool(ft.can_implement_filtered_topk())
            if (
                self._radix_topk_supported
                and count <= 2048
                and not get_exec().overlap.enable_two_batch_overlap
            ):
                row_states = self._radix_row_states
                if row_states is None or row_states.device != logits.device:
                    if torch.cuda.is_current_stream_capturing():
                        row_states = torch.zeros(
                            ft._ROW_STATES_NBYTES,
                            dtype=torch.uint8,
                            device=logits.device,
                        )
                    else:
                        row_states = torch.zeros(
                            ft._ROW_STATES_NBYTES,
                            dtype=torch.uint8,
                            device=logits.device,
                        )
                        self._radix_row_states = row_states
                picked = torch.empty(
                    (rows, count), dtype=torch.int32, device=logits.device
                )
                ft.get_topk_module().radix_topk_ragged_transform(
                    logits,
                    picked,
                    offsets,
                    lengths,
                    row_states,
                    count,
                    False,
                    ft.TopKTieBreak.NONE,
                    True,
                    row_starts=None,
                )
            else:
                picked = ft.top_k_ragged_transform(
                    logits,
                    offsets,
                    lengths,
                    count,
                    dsa_graph_safe=True,
                )
            return indexpool_kernels.indexpool_expand(
                picked,
                None,
                positions,
                pages,
                row_to_batch,
                _ragged_offsets(layout),
                self.index_topk,
            )

        def score(begin, end):
            logits = indexpool_kernels.indexpool_logits(
                q_fp8[begin:end],
                weights[begin:end],
                pages,
                row_to_batch[begin:end],
                positions[begin:end],
                buf,
                page_size,
                num_groups,
            )
            return _topk(logits, count)

        if chunk >= rows:
            values, picked = score(0, rows)
        else:
            picked = torch.empty(
                (rows, count), dtype=torch.int64, device=positions.device
            )
            values = torch.empty(
                (rows, count), dtype=torch.float32, device=positions.device
            )
            for begin in range(0, rows, chunk):
                end = min(rows, begin + chunk)
                values[begin:end], picked[begin:end] = score(begin, end)
        return indexpool_kernels.indexpool_expand(
            picked,
            values,
            positions,
            pages,
            row_to_batch,
            _ragged_offsets(layout),
            self.index_topk,
        )

    def _query_rope_positions(self, positions, layout: "_RowLayout"):
        if self.rope_store is None:
            return layout.positions
        rows = layout.num_rows
        if positions.ndim == 2:
            return positions[:, :rows].t()
        return positions[:rows]

    def forward(
        self, x, q_lora, positions, forward_batch, layer_id, return_indices=True
    ):
        num_rows = q_lora.shape[0]
        if forward_batch.forward_mode.is_idle() or num_rows == 0:
            return q_lora.new_full((num_rows, self.index_topk), -1, dtype=torch.int32)
        metadata = _flash_indexer_metadata(layer_id, forward_batch, num_rows)
        layout = _row_layout(forward_batch, metadata, num_rows)
        raw_key_proj, head_weights = self._project_key_and_head_weights(x)
        if forward_batch.forward_mode.is_decode():
            self._decode_update_cache(raw_key_proj, forward_batch, layout)
        elif forward_batch.forward_mode.is_target_verify():
            self._verify_update_cache(raw_key_proj, forward_batch, layout)
        else:
            keys = self.token_key_norm(raw_key_proj)
            self._update_cache(keys, positions, forward_batch, layout)
        q_fp8, weights = indexpool_kernels.indexpool_query(
            self.query_projection(q_lora)[0],
            self._query_rope_positions(positions, layout),
            head_weights,
            self.inv_freq,
            self.num_heads,
            mrope_section=self.mrope_section,
        )
        mode = forward_batch.forward_mode
        indices = self._select(
            layout,
            q_fp8,
            weights,
            decode=mode.is_decode() or mode.is_target_verify(),
        )
        if self.dfly_topk_capture is not None:
            self._capture_dfly_topk(indices, forward_batch)
        return indices


def _topk(logits: torch.Tensor, k: int):
    """Unordered top-k (values, indices); -inf values mark non-candidates."""
    if logits.shape[1] <= k:
        idx = torch.arange(logits.shape[1], device=logits.device)
        return logits, idx.expand(logits.shape[0], -1).contiguous()
    if logits.device.type != "cuda":
        return torch.topk(logits, k, dim=-1, sorted=False)
    import flashinfer

    return flashinfer.top_k(logits, k)


def layout_clamp(slots: torch.Tensor, size: int) -> torch.Tensor:
    """Page-table entries past a row's length can be stale or unset."""
    return slots.clamp(0, size - 1)


# ---------------------------------------------------------------------------
# Engram
# ---------------------------------------------------------------------------


def _engram_head_range(sizes, tp, rank):
    """Contiguous hash heads per TP rank, balanced by table rows."""
    if not 1 <= tp <= len(sizes):
        raise ValueError("Engram needs at least one hash head per TP rank")
    prefix = np.cumsum([0, *sizes]).tolist()
    boundaries = [0]
    for r in range(1, tp):
        target = prefix[-1] * r / tp
        candidates = range(boundaries[-1] + 1, len(sizes) - (tp - r) + 1)
        boundaries.append(min(candidates, key=lambda i: abs(prefix[i] - target)))
    boundaries.append(len(sizes))
    return boundaries[rank], boundaries[rank + 1]


class FlashEngramHasher(EngramHasher):
    """N-gram hash ids [T, n_engram_layers, n_hash_cols] for a forward batch.

    Subclasses EngramHasher so the runner sizes its per-request history and the
    scheduler stages the predecessors of each extend (prefix hits, slot reuse).
    The token map comes from the checkpoint's ``lookup_table`` instead of the
    tokenizer, and the primes from ``engram_layer_head_vocab_sizes``.
    """

    def __init__(self, config: HYV4FlashTextConfig):
        nn.Module.__init__(self)
        self.layer_ids = tuple(config.engram_layer_ids)
        self.max_ngram_size = config.engram_max_ngram_size
        self.vocab_size = config.vocab_size
        self.seed = config.engram_seed
        self.pad_token_id = config.engram_pad_id
        groups = config.engram_layer_head_vocab_sizes
        primes = [groups.get(str(layer), groups.get(layer)) for layer in self.layer_ids]
        flat = [[p for order in group for p in order] for group in primes]
        offsets = np.array(
            [np.cumsum([0, *sizes[:-1]]) for sizes in flat], dtype=np.int64
        )
        self.register_buffer(
            "primes", torch.tensor(primes, dtype=torch.int64), persistent=False
        )
        self.register_buffer("offsets", torch.tensor(offsets), persistent=False)
        self.register_buffer(
            "token_map",
            torch.arange(self.vocab_size, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "multipliers",
            torch.ones(len(self.layer_ids), self.max_ngram_size, dtype=torch.int64),
            persistent=False,
        )
        self.pad_id = 0
        self.history: Optional[torch.Tensor] = None
        self.pad_row = 0
        self.visual_token_ids: tuple[int, ...] = ()
        self._cpu_hash_params = None
        self._loaded = False
        self.verify_recent: Optional[torch.Tensor] = None

    def load_lookup(self, value: torch.Tensor) -> None:
        if self._loaded:
            return
        lookup = value.detach().cpu().to(torch.int64).numpy()
        compressed_vocab = int(lookup.max()) + 1
        token_map = lookup.tolist()
        token_map.extend(range(len(token_map), self.vocab_size))
        bound = max(1, (np.iinfo(np.int64).max // compressed_vocab) // 2)
        multipliers = np.stack(
            [
                np.random.default_rng(self.seed + 10007 * layer).integers(
                    0, bound, size=self.max_ngram_size, dtype=np.int64
                )
                * 2
                + 1
                for layer in self.layer_ids
            ]
        )
        self.token_map.copy_(torch.tensor(token_map, dtype=torch.int64))
        self.multipliers.copy_(torch.tensor(multipliers))
        self.pad_id = token_map[self.pad_token_id]
        self._loaded = True

    def _ensure_history(self, device):
        if self.history is None:
            self.init_history(get_req_to_token_pool().size + 1, device)
        return self.history

    def history_row(self, ids: list[int], req=None) -> list[int]:
        n1 = self.max_ngram_size - 1
        if not self.visual_token_ids or not any(t >= MM_PAD_SHIFT_VALUE for t in ids):
            return [0] * (n1 - len(ids)) + [min(t, MM_PAD_SHIFT_VALUE) for t in ids]
        image_id, video_id = self.visual_token_ids
        token_of_pad = {}
        mm_inputs = getattr(req, "multimodal_inputs", None) if req is not None else None
        if mm_inputs is not None and mm_inputs.mm_items:
            for item in mm_inputs.mm_items:
                token_id = video_id if item.modality == Modality.VIDEO else image_id
                for pad in item.padding_values():
                    token_of_pad.setdefault(pad, token_id)
        resolved = [
            token_of_pad.get(t, image_id) if t >= MM_PAD_SHIFT_VALUE else t for t in ids
        ]
        return [0] * (n1 - len(resolved)) + resolved

    def _restore_visual_ids(self, tokens, mm_pad_ids):
        pads = tokens >= MM_PAD_SHIFT_VALUE
        restored = torch.full_like(tokens, self.visual_token_ids[0])
        if mm_pad_ids is not None:
            pad_values, token_ids = mm_pad_ids
            match = tokens[..., None] == pad_values
            first = match.int().argmax(-1)
            restored = torch.where(match.any(-1), token_ids[first], restored)
        return torch.where(pads, restored, tokens)

    def commit_verify(self, req_pool_indices: torch.Tensor, rows: torch.Tensor):
        recent = self.verify_recent[rows]
        self.history[req_pool_indices] = recent.flip(-1).to(self.history.dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        mm_pad_ids: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        n = self.max_ngram_size
        device = input_ids.device
        history = self._ensure_history(device)
        num_tokens = input_ids.shape[0]
        mode = forward_batch.forward_mode
        req = forward_batch.req_pool_indices.to(torch.int64)
        ids = input_ids.to(torch.int64)
        if mode.is_decode_or_idle():
            # history row holds the n - 1 previous tokens, oldest first.
            past = history[req[:num_tokens]].to(torch.int64)
            tokens = torch.cat([ids[:, None], past.flip(-1)], -1)
            positions = forward_batch.positions[:num_tokens].to(torch.int64)
            row = torch.arange(num_tokens, device=device)
            commit_rows, commit_last = req[:num_tokens], row
        else:
            token_index = torch.arange(num_tokens, device=device)
            if mode.is_target_verify():
                width = num_tokens // req.shape[0]
                row = token_index // width
                offset = token_index % width
                past = history[req]
            else:
                lens = forward_batch.extend_seq_lens.to(torch.int64)
                starts = torch.cumsum(lens, 0) - lens
                row = torch.repeat_interleave(
                    torch.arange(lens.shape[0], device=device),
                    lens,
                    output_size=num_tokens,
                )
                offset = token_index - starts[row]
                staged = forward_batch.engram_history
                past = staged if staged is not None else history[req]
            shifts = torch.arange(n, device=device)
            in_batch = shifts[None] <= offset[:, None]
            from_batch = ids[(token_index[:, None] - shifts).clamp_min(0)]
            hist_col = (n - 1 - (shifts[None] - offset[:, None])).clamp(0, n - 2)
            from_hist = past.to(torch.int64)[row].gather(1, hist_col)
            tokens = torch.where(in_batch, from_batch, from_hist)
            positions = forward_batch.positions[:num_tokens].to(torch.int64)
            if mode.is_target_verify():
                commit_rows = None
                if self.verify_recent is not None:
                    self.verify_recent[:num_tokens].copy_(tokens[:, : n - 1])
            else:
                commit_rows = req
                commit_last = (starts + lens - 1).clamp_min(0)
        if self.visual_token_ids:
            tokens = self._restore_visual_ids(tokens, mm_pad_ids)
        shifts = torch.arange(n, device=device)
        blocked = positions[:, None] < shifts
        compressed = torch.where(blocked, self.pad_id, self.token_map[tokens])
        products = compressed[:, None, :] * self.multipliers[None]
        rolling, hashes = products[..., 0], []
        for i in range(1, n):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling[..., None] % self.primes[None, :, i - 1])
        hash_ids = torch.cat(hashes, -1) + self.offsets[None]
        no_hash = input_ids == self.pad_token_id
        if self.visual_token_ids:
            for token_id in self.visual_token_ids:
                no_hash |= input_ids == token_id
        hash_ids = hash_ids.masked_fill(no_hash[:, None, None], -1)
        if commit_rows is not None and num_tokens:
            last = tokens[commit_last]
            # out_cache_loc 0 marks padded rows that must not commit.
            out_loc = forward_batch.out_cache_loc
            if out_loc is not None:
                commit_rows = torch.where(
                    out_loc[commit_last] == 0, self.pad_row, commit_rows
                )
            history[commit_rows] = last[:, : n - 1].flip(-1).to(history.dtype)
        return hash_ids


class FlashEngramEmbedding(nn.Module):
    def __init__(self, sizes, dim: int, fp8: bool):
        super().__init__()
        tp, rank = get_parallel().tp_size, get_parallel().tp_rank
        self.head_start, self.head_end = _engram_head_range(sizes, tp, rank)
        self.vocab_start = sum(sizes[: self.head_start])
        self.vocab_end = sum(sizes[: self.head_end])
        self.num_embeddings = sum(sizes)
        self.dim = dim
        self.rows = self.vocab_end - self.vocab_start
        # The checkpoint supplies BF16, per-row FP8, or grouped INT8 weights.
        self.weight = nn.Parameter(
            torch.empty(0, dim, dtype=torch.bfloat16), requires_grad=False
        )
        self.weight_scale_inv = nn.Parameter(
            torch.empty(0, dtype=torch.bfloat16), requires_grad=False
        )

        self.register_buffer(
            "scale", torch.empty(0, dtype=torch.float32), persistent=False
        )

    def load(self, leaf: str, value: torch.Tensor) -> None:
        if leaf == "scale":
            if (
                value.dtype != torch.float32
                or self.dim % 16
                or tuple(value.shape) != (self.num_embeddings, self.dim // 16)
            ):
                raise ValueError("Expected Engram FP32 scales with group size 16")
            self.scale = value[self.vocab_start : self.vocab_end].to(
                device=self.weight.device, copy=True
            )
            return
        if leaf == "weight" and value.dtype == torch.int8:
            if tuple(value.shape) != (self.num_embeddings, self.dim):
                raise ValueError("Invalid Engram INT8 weight shape")
        if value.shape[0] != self.num_embeddings:
            raise ValueError(f"Invalid Engram table rows: {tuple(value.shape)}")
        param = getattr(self, leaf)
        param.data = torch.empty(
            (self.rows, *value.shape[1:]), dtype=value.dtype, device=param.device
        )
        param.data.copy_(value[self.vocab_start : self.vocab_end])

    def forward(self, hashes: torch.Tensor) -> torch.Tensor:
        local = hashes[:, self.head_start : self.head_end].to(torch.int64)
        if self.weight.numel() == 0:
            # Dummy weights never materialize the table.
            return hashes.new_zeros((*local.shape, self.dim), dtype=torch.float32)
        rows = (local - self.vocab_start).clamp(0, self.rows - 1)
        out = self.weight[rows].float()
        if self.weight.dtype == torch.int8:
            if not self.scale.numel() or self.weight_scale_inv.numel():
                raise ValueError("Missing or ambiguous Engram INT8 scales")
            # Gather before dequantizing. Never expand the full embedding table.
            return (
                out.unflatten(-1, (-1, 16)) * self.scale[rows].float().unsqueeze(-1)
            ).flatten(-2)
        if self.scale.numel():
            raise ValueError("Grouped Engram scales require INT8 weights")
        if self.weight_scale_inv.numel():
            out = out * self.weight_scale_inv[rows].float()[..., None]
        return out


class FlashEngram(nn.Module):
    def __init__(self, config: HYV4FlashTextConfig, layer_number: int, prefix: str):
        super().__init__()
        groups = config.engram_layer_head_vocab_sizes
        group = groups.get(str(layer_number), groups.get(layer_number))
        sizes = [p for order in group for p in order]
        heads = config.engram_n_head_per_ngram
        self.head_dim = config.engram_n_embed_per_ngram // heads
        self.hidden_size, self.hc_mult = config.hidden_size, config.hc_mult
        self.multi_head_embedding = FlashEngramEmbedding(
            sizes, self.head_dim, config.engram_fp8_embedding
        )
        local = (
            self.multi_head_embedding.head_end - self.multi_head_embedding.head_start
        )
        self.local_heads = local
        self.total_width = len(sizes) * self.head_dim
        self.start = self.multi_head_embedding.head_start * self.head_dim
        self.stop = self.multi_head_embedding.head_end * self.head_dim
        self.rank = get_parallel().tp_rank
        self.lookup_gamma = nn.Parameter(
            torch.ones(local, self.head_dim, dtype=torch.bfloat16)
        )
        self.value_proj = nn.Linear(
            local * self.head_dim, self.hidden_size, dtype=torch.bfloat16
        )
        self.key_projs = nn.ModuleList(
            nn.Linear(local * self.head_dim, self.hidden_size, dtype=torch.bfloat16)
            for _ in range(self.hc_mult)
        )
        self.norm_key = nn.Parameter(
            torch.ones(self.hc_mult, self.hidden_size, dtype=torch.bfloat16)
        )
        self.norm_query = nn.Parameter(
            torch.ones(self.hc_mult, self.hidden_size, dtype=torch.bfloat16)
        )
        self.unified_pre_gamma = nn.Parameter(
            torch.ones(self.hidden_size, dtype=torch.bfloat16)
        )
        self.unified_per_hc_scales = nn.Parameter(
            torch.zeros(self.hc_mult, self.hidden_size, dtype=torch.bfloat16)
        )
        for projection in [self.value_proj, *self.key_projs]:
            projection.weight.weight_loader = self._load_projection
            projection.bias.weight_loader = self._load_bias
        self._fused_kv = None
        self._direct_weight_update_error = _DIRECT_WEIGHT_UPDATE_ERROR

    def refresh_derived_weights(self):
        if self._fused_kv is not None:
            weight, bias = self._fused_kv
            torch.cat(
                [p.weight for p in self.key_projs] + [self.value_proj.weight],
                out=weight,
            )
            torch.cat(
                [p.bias for p in self.key_projs] + [self.value_proj.bias], out=bias
            )

    def _load_projection(self, param, value):
        if value.shape != (self.hidden_size, self.total_width):
            raise ValueError("Engram projection weight shape mismatch")
        param.data.copy_(value[:, self.start : self.stop])

    def _load_bias(self, param, value):
        param.data.copy_(value if self.rank == 0 else torch.zeros_like(value))

    def load_leaf(self, leaf: str, value: torch.Tensor) -> bool:
        """Checkpoint leaves stored per head or per hc channel."""
        parts = leaf.split(".")
        if parts[0] == "lookup_per_head_norms":
            head = int(parts[1]) - self.multi_head_embedding.head_start
            if 0 <= head < self.local_heads:
                self.lookup_gamma.data[head].copy_(value)
            return True
        if parts[0] in ("norm_key", "norm_query"):
            getattr(self, parts[0]).data[int(parts[1])].copy_(value)
            return True
        if parts[0] == "unified_per_hc_scales":
            self.unified_per_hc_scales.data[int(parts[1])].copy_(value)
            return True
        if parts[0] == "unified_pre_gamma":
            self.unified_pre_gamma.data.copy_(value)
            return True
        return False

    def forward(self, hidden: torch.Tensor, hashes: torch.Tensor) -> torch.Tensor:
        """hidden [T, hc_mult, dim]; hashes [T, n_hash_cols] of this layer."""
        if hidden.shape[0] == 0:
            return hidden
        table = self.multi_head_embedding
        if (
            table.weight.numel()
            and hidden.device.type == "cuda"
            and table.weight.dtype != torch.int8
        ):
            x = hy4_flash_engram_lookup(
                hashes,
                table.head_start,
                self.local_heads,
                table.vocab_start,
                table.weight,
                table.weight_scale_inv,
                self.lookup_gamma,
            )
        else:
            x = self._lookup_eager(hashes, hidden.dtype)
        # The 4 key projections and the value projection share their input: one
        # GEMM and one all-reduce for all of them.
        if self._fused_kv is None:
            self._fused_kv = (
                torch.cat(
                    [p.weight for p in self.key_projs] + [self.value_proj.weight]
                ),
                torch.cat([p.bias for p in self.key_projs] + [self.value_proj.bias]),
            )
        kv = self._reduce_kv(F.linear(x, *self._fused_kv))
        if hidden.device.type == "cuda":
            return hy4_flash_engram_combine(
                kv,
                hidden,
                hashes,
                self.norm_key,
                self.norm_query,
                self.unified_pre_gamma,
                self.unified_per_hc_scales,
            )
        return self._combine_eager(kv, hidden, hashes)

    @staticmethod
    def _reduce_kv(kv):
        tp = get_parallel().tp_size
        if kv.device.type == "npu" and tp in (2, 4) and kv.shape[0] > 64 * tp:
            from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

            # A 1024-row BF16 Engram projection (30 MiB) can stall HCCL
            # on A5. Limit each TP2/TP4 reduction to 3.75/7.5 MiB.
            if is_npu_arch35():
                return torch.cat([_maybe_all_reduce(t) for t in kv.split(64 * tp)])
        return _maybe_all_reduce(kv)

    def _lookup_eager(self, hashes, dtype):
        rows = self.multi_head_embedding(hashes)
        eps = torch.finfo(torch.float32).eps
        table = self.multi_head_embedding
        local = hashes[:, table.head_start : table.head_end]
        x = rows.masked_fill(local.unsqueeze(-1) < 0, 0)
        x = (
            x
            * (x.square().mean(-1, keepdim=True) + eps).rsqrt()
            * self.lookup_gamma.float()
        ).to(dtype)
        return x.flatten(1)

    def _combine_eager(self, kv, hidden, hashes):
        eps = torch.finfo(torch.float32).eps
        bf16_eps = torch.finfo(torch.bfloat16).eps
        keys = kv.view(-1, self.hc_mult + 1, self.hidden_size)
        gates = []
        for channel in range(self.hc_mult):
            key = keys[:, channel]
            gate = (
                F.rms_norm(key, (self.hidden_size,), self.norm_key[channel], bf16_eps)
                * F.rms_norm(
                    hidden[:, channel],
                    (self.hidden_size,),
                    self.norm_query[channel],
                    bf16_eps,
                )
            ).sum(-1)
            gate = gate * self.hidden_size**-0.5
            gates.append((gate.abs().clamp_min(1e-6).sqrt() * gate.sign()).sigmoid())
        gate = torch.stack(gates, dim=1)
        value = keys[:, self.hc_mult].float()
        signal = (
            self.unified_pre_gamma.float()
            * value
            * (value.square().mean(-1, keepdim=True) + eps).rsqrt()
        )
        result = (
            (gate.float().unsqueeze(-1) + self.unified_per_hc_scales.float())
            * signal.unsqueeze(1)
        ).to(hidden.dtype)
        return hidden + result.masked_fill((hashes < 0).all(-1)[:, None, None], 0)


# ---------------------------------------------------------------------------
# Attention, FFN and the decoder layer
# ---------------------------------------------------------------------------


def _takes_fp8_group_pair(linear) -> bool:
    """Whether `linear` runs DeepGEMM on fp8 activations with fp32 1x128 scales,
    so an (fp8, column-major TMA-aligned scale) pair replaces its activation quant."""
    method = linear.quant_method
    return (
        isinstance(method, Fp8LinearMethod)
        and method.block_quant
        and not method.use_marlin
        and not method.use_mxfp8
        and not method.block_fp8_as_mxfp8
        and method.weight_block_size == [128, 128]
        and method.w8a8_block_fp8_linear is deepgemm_w8a8_block_fp8_linear_with_fallback
        and not deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
        # The opt-in M <= 16 GEMV reads row-major scales.
        and not envs.SGLANG_ENABLE_FP8_BLOCK_GEMV.get()
    )


class HYV4FlashAttention(HYV4Attention):
    _hy4_flash_sparse_mla = True

    def __init__(
        self,
        config: HYV4FlashTextConfig,
        layer_id,
        quant_config,
        prefix,
        alt_stream,
        rope_store: Optional[_MRopePositionStore] = None,
        external_indexer: Optional[nn.Module] = None,
    ):
        self.is_window_layer = config.layer_types[layer_id] == SLIDING_ATTENTION
        layer_config = copy(config)
        layer_config.rope_parameters = dict(
            config.rope_for_layer_type(config.layer_types[layer_id])
        )
        if self.is_window_layer:
            layer_config.num_attention_heads = config.swa_num_attention_heads
            layer_config.qk_nope_head_dim = config.swa_qk_nope_head_dim
            layer_config.qk_rope_head_dim = config.swa_qk_rope_head_dim
            layer_config.v_head_dim = config.swa_v_head_dim
        super().__init__(layer_config, layer_id, quant_config, prefix, alt_stream)
        if self.learnable_sink_param.device.type == "npu":
            # Expose the existing parameter to RadixAttention without registering
            # a second checkpoint key for it.
            object.__setattr__(self.attn_mqa, "hy_sink", self.learnable_sink_param)

        if rope_store is not None:
            self.rotary_emb = _FlashMRotaryEmbedding(
                self.rotary_emb,
                _build_mrope(
                    rope_dim=layer_config.qk_rope_head_dim,
                    max_position=config.max_position_embeddings,
                    theta=layer_config.rope_parameters["rope_theta"],
                    section=rope_store.section,
                    interleaved=config.mrope_interleaved,
                    neox_style=self.rotary_emb.is_neox_style,
                ),
            )
        # The sandwich norm needs the full sum before the post-projection norm.
        self.o_proj.reduce_results = True
        if external_indexer is not None:
            self.indexer = external_indexer
        elif self.is_window_layer:
            # The window holds at most `sliding_window` keys; a selection that
            # narrow lets the sparse kernel stop scanning there.
            width = min(config.index_topk, triton.cdiv(config.sliding_window, 64) * 64)
            self.indexer = FlashWindowIndexer(config.sliding_window, width)
        else:
            self.indexer = FlashIndexPool(
                config, layer_id, f"{prefix}.indexer", rope_store=rope_store
            )
        self.post_proj_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.sandwich_norm
            and (self.is_window_layer or not config.dsa_skip_attn_post_norm)
            else None
        )
        self._gate_input = None

    def should_run_indexer(self, prev_topk_indices=None) -> bool:
        return True

    @property
    def out_norm(self):
        return self.post_proj_norm

    def prepare_attention_output_gate(self, hidden_states):
        # The iHC kernel already quantized this activation for linear_gate.
        pending = self._gate_input
        if (
            pending is not None
            and pending[0] is hidden_states
            and not get_forward().sp_active
        ):
            return self.linear_gate(pending[1])[0]
        return super().prepare_attention_output_gate(hidden_states)

    def forward(
        self,
        positions,
        hidden_states,
        forward_batch,
        zero_allocator,
        apply_out_norm=True,
        gate_input_fp8=None,
        **kwargs,
    ):
        """`gate_input_fp8`: `hidden_states` as the (fp8, scale) pair linear_gate
        consumes, or None."""
        self._gate_input = (
            None if gate_input_fp8 is None else (hidden_states, gate_input_fp8)
        )
        try:
            out = super().forward(
                positions, hidden_states, forward_batch, zero_allocator
            )
        finally:
            self._gate_input = None
        if isinstance(out, tuple):
            out = out[0]
        if apply_out_norm and self.post_proj_norm is not None and out.shape[0] > 0:
            out = self.post_proj_norm(out)
        return out


def _dense_mlp_quant_config(quant_config):
    # ModelSlim resolves dense and shared projections from per-layer metadata.
    if quant_config is not None and quant_config.get_name() == "modelslim":
        return quant_config
    return None


class HYV4FlashDenseMLP(DeepseekV2MLP):
    def __init__(self, config, quant_config, prefix):
        super().__init__(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_act,
            quant_config=quant_config,
            prefix=prefix,
            reduce_results=True,
        )
        self.post_fc2_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.sandwich_norm
            else None
        )

    @property
    def out_norm(self):
        return self.post_fc2_norm

    def forward(self, x, forward_batch=None, apply_out_norm=True):
        out = super().forward(x)
        if apply_out_norm and self.post_fc2_norm is not None and out.shape[0] > 0:
            out = self.post_fc2_norm(out)
        return out


class HYV4FlashMoE(nn.Module):
    """Router and shared expert on the full hidden; routed experts on a latent."""

    def __init__(self, config, layer_id, quant_config, prefix):
        super().__init__()
        self.layer_id = layer_id
        self._hy4_modelslim = _dense_mlp_quant_config(quant_config) is not None
        self.routed_scaling_factor = config.routed_scaling_factor
        latent = config.routed_expert_hidden_size or config.hidden_size
        self.latent = latent
        # The checkpoint router is bf16: a bf16 x bf16 -> fp32 GEMM gives the
        # reference's fp32 logits up to summation order, without upcasting x.
        gate_config = copy(config)
        gate_config.router_fp32 = False
        self.gate = MoEGate(
            config=gate_config, quant_config=None, prefix=f"{prefix}.gate"
        )
        self.experts = get_moe_impl_class(quant_config)(
            num_experts=config.n_routed_experts,
            num_fused_shared_experts=0,
            top_k=config.num_experts_per_tok,
            hidden_size=latent,
            intermediate_size=config.moe_intermediate_size,
            layer_id=layer_id,
            quant_config=quant_config,
            routed_scaling_factor=self.routed_scaling_factor,
            routing_method_type=RoutingMethodType.DeepSeekV3,
            swiglu_limit=config.swiglu_limit,
            prefix=f"{prefix}.experts",
        )
        self.topk = TopK(
            top_k=config.num_experts_per_tok,
            layer_id=layer_id,
            renormalize=config.norm_topk_prob,
            use_grouped_topk=True,
            num_expert_group=config.n_group,
            topk_group=config.topk_group,
            scoring_func="sigmoid",
            correction_bias=self.gate.e_score_correction_bias,
            quant_config=quant_config,
            routed_scaling_factor=self.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=self.experts.should_fuse_routed_scaling_factor_in_topk,
        )
        self.topk.bind_runner_backend(
            self.experts.runner_backend,
            routing_method_type=self.experts.routing_method_type,
        )
        self.routed_latent_down = None
        self.routed_latent_up = None
        if latent != config.hidden_size:
            self.routed_latent_down = ReplicatedLinear(
                config.hidden_size,
                latent,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.routed_latent_down",
            )
            self.routed_latent_up = ReplicatedLinear(
                latent,
                config.hidden_size,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.routed_latent_up",
            )
        self.shared_experts = DeepseekV2MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
            hidden_act=config.hidden_act,
            quant_config=_dense_mlp_quant_config(quant_config),
            reduce_results=False,
            prefix=f"{prefix}.shared_experts",
        )
        self.combine_output_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.sandwich_norm
            else None
        )

    @property
    def out_norm(self):
        return self.combine_output_norm

    def forward(self, hidden_states, forward_batch=None, apply_out_norm=True):
        if hidden_states.shape[0] == 0:
            return hidden_states
        router_logits = self.gate(hidden_states)
        topk_output = self.topk(hidden_states, router_logits)
        routed_input = hidden_states
        if self.routed_latent_down is not None:
            routed_input = self.routed_latent_down(hidden_states)[0]
        routed = self.experts(routed_input, topk_output)
        if (
            routed.device.type == "npu"
            and self._hy4_modelslim
            and not self.experts.should_fuse_routed_scaling_factor_in_topk
        ):
            routed = routed * self.routed_scaling_factor
        # The replicated up projection is linear, so project each rank's partial
        # latent sum and reduce it together with the shared expert's partial
        # output: one all-reduce instead of two.
        if self.routed_latent_up is not None:
            routed = self.routed_latent_up(routed)[0]
        out = _maybe_all_reduce(routed + self.shared_experts(hidden_states))
        if apply_out_norm and self.combine_output_norm is not None:
            out = self.combine_output_norm(out)
        return out


class HYV4FlashDecoderLayer(nn.Module):
    def __init__(
        self,
        config,
        layer_id,
        quant_config,
        prefix,
        alt_stream,
        rope_store=None,
        ihc_single_pass=False,
        ihc_cluster=False,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.ihc_single_pass = ihc_single_pass
        self.ihc_cluster = ihc_cluster
        self.self_attn = HYV4FlashAttention(
            config,
            layer_id,
            quant_config,
            f"{prefix}.self_attn",
            alt_stream,
            rope_store=rope_store,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        if config.mlp_layer_types[layer_id] == "dense":
            self.mlp = HYV4FlashDenseMLP(
                config, _dense_mlp_quant_config(quant_config), f"{prefix}.mlp"
            )
        else:
            self.mlp = HYV4FlashMoE(config, layer_id, quant_config, f"{prefix}.mlp")
        self.hc_attn_layer = HYV4HCLayer(config, f"{prefix}.hc_attn_layer")
        self.hc_mlp_layer = HYV4HCLayer(config, f"{prefix}.hc_mlp_layer")
        self.engram_layer: Optional[FlashEngram] = None
        # The attention iHC kernel also emits the fp8 input of linear_gate,
        # which saves linear_gate's own activation-quant launch.
        self.gate_input_fp8 = ihc_cluster and _takes_fp8_group_pair(
            self.self_attn.linear_gate
        )

    @staticmethod
    def _ihc_pre(
        hc_layer,
        norm,
        residual,
        output=None,
        post=None,
        out_norm=None,
        single_pass=False,
        cluster=False,
        quant=False,
    ):
        """iHC pre and the block's input RMSNorm, with the previous block's
        output RMSNorm (`out_norm`) and iHC post folded in when given."""
        p = hc_layer.hc_pre
        return hy4_ihc_post_pre_norm(
            output,
            residual,
            post,
            p.hc_fn.weight,
            p.hc_scale,
            p.hc_base,
            p.magnitude,
            p.rms_norm_eps,
            p.hc_eps,
            norm.weight,
            norm.variance_epsilon,
            out_norm.weight if out_norm is not None else None,
            out_norm.variance_epsilon if out_norm is not None else 0.0,
            single_pass=single_pass,
            cluster=cluster,
            quant=quant,
        )

    @staticmethod
    def _finish_post(residual, pending):
        output, post, out_norm = pending
        if out_norm is not None:
            output = out_norm(output)
        return fused_hy4_ihc_post(output, residual, post)

    def forward(
        self,
        positions,
        hidden_states,
        forward_batch,
        zero_allocator,
        engram_hashes=None,
        pending=None,
    ):
        """`pending` is the previous layer's (mlp output, post gates, deferred out
        norm); its iHC post is fused into this layer's iHC pre when possible."""
        defer_norm = ihc_fuses_out_norm(
            hidden_states.shape[0], single_pass=self.ihc_single_pass
        )
        if pending is not None and self.engram_layer is not None:
            hidden_states = self._finish_post(hidden_states, pending)
            pending = None
        if pending is None:
            residual = self.hc_attn_layer.prepare_input(hidden_states)
            if self.engram_layer is not None:
                residual = self.engram_layer(residual, engram_hashes)
            residual, x, post, *x_fp8 = self._ihc_pre(
                self.hc_attn_layer,
                self.input_layernorm,
                residual,
                single_pass=self.ihc_single_pass,
                cluster=self.ihc_cluster,
                quant=self.gate_input_fp8,
            )
        else:
            residual, x, post, *x_fp8 = self._ihc_pre(
                self.hc_attn_layer,
                self.input_layernorm,
                hidden_states,
                *pending,
                single_pass=self.ihc_single_pass,
                cluster=self.ihc_cluster,
                quant=self.gate_input_fp8,
            )
        context = get_attn_tp_context()
        context.set_attn_inputs(
            AttentionInputs(x, forward_batch, self.self_attn.prepare_qkv_latent)
        )
        try:
            x = self.self_attn(
                positions,
                x,
                forward_batch,
                zero_allocator,
                apply_out_norm=not defer_norm,
                gate_input_fp8=x_fp8[0] if x_fp8 else None,
            )
        finally:
            context.clear_attn_inputs()
        residual, x, post = self._ihc_pre(
            self.hc_mlp_layer,
            self.post_attention_layernorm,
            residual,
            x,
            post,
            self.self_attn.out_norm if defer_norm else None,
            single_pass=self.ihc_single_pass,
            cluster=self.ihc_cluster,
        )
        x = self.mlp(x, forward_batch, apply_out_norm=not defer_norm)
        return residual, (x, post, self.mlp.out_norm if defer_norm else None)


class HYV4FlashModel(nn.Module):
    def __init__(
        self,
        config: HYV4FlashTextConfig,
        quant_config=None,
        prefix="",
        visual_token_ids: Optional[tuple[int, int]] = None,
    ):
        super().__init__()
        if get_parallel().pp_group.world_size != 1:
            raise ValueError("Hy4-Flash pipeline parallelism is not supported")
        self.config = config
        self.start_layer = 0
        self.end_layer = config.num_hidden_layers
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.embed_tokens",
            **get_embedding_tp_kwargs(),
        )
        self.alt_stream = None
        ihc_single_pass = hy4_ihc_single_pass_supported(
            hc_mult=config.hc_mult,
            hidden_size=config.hidden_size,
            dtype=self.embed_tokens.weight.dtype,
        )
        # The cluster kernel serves the small token counts in front of the
        # single-pass Triton kernels, so it is enabled only together with them.
        ihc_cluster = ihc_single_pass and hy4_ihc_cluster_supported(
            hc_mult=config.hc_mult,
            hidden_size=config.hidden_size,
            dtype=self.embed_tokens.weight.dtype,
        )
        self.rope_store = (
            _MRopePositionStore(config.mrope_section)
            if visual_token_ids is not None
            else None
        )
        self.layers = nn.ModuleList(
            HYV4FlashDecoderLayer(
                config,
                i,
                quant_config,
                f"{prefix}.layers.{i}",
                self.alt_stream,
                rope_store=self.rope_store,
                ihc_single_pass=ihc_single_pass,
                ihc_cluster=ihc_cluster,
            )
            for i in range(config.num_hidden_layers)
        )
        if ihc_single_pass:
            out_norms = [layer.self_attn.out_norm for layer in self.layers]
            out_norms += [layer.mlp.out_norm for layer in self.layers]
            prepare_hy4_ihc_single_pass(
                device=torch.device("cuda", torch.cuda.current_device()),
                out_norm_variants=tuple({n is not None for n in out_norms}),
            )
        elif self.embed_tokens.weight.is_cuda and hy4_ihc_exact_3072_supported(
            hc_mult=config.hc_mult,
            hidden_size=config.hidden_size,
            dtype=self.embed_tokens.weight.dtype,
        ):
            prepare_hy4_ihc_exact_3072(
                device=torch.device("cuda", torch.cuda.current_device())
            )
        self.engram_hasher = None
        self.engram_index = {}
        if config.engram_layer_ids:
            self.engram_hasher = FlashEngramHasher(config)
            if visual_token_ids is not None:
                self.engram_hasher.visual_token_ids = visual_token_ids
            for index, layer_number in enumerate(config.engram_layer_ids):
                layer = self.layers[layer_number - 1]
                layer.engram_layer = FlashEngram(
                    config,
                    layer_number,
                    f"{prefix}.layers.{layer_number - 1}.engram_layer",
                )
                self.engram_index[layer_number - 1] = index
        self.hc_head = HYV4HCHeadLayer(config, f"{prefix}.hc_head")
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        if ihc_cluster:
            prepare_hy4_ihc_cluster(
                hc_mult=config.hc_mult,
                hidden_size=config.hidden_size,
                device=torch.device("cuda", torch.cuda.current_device()),
                variants=self._ihc_cluster_variants(),
            )

    def _ihc_cluster_variants(self) -> tuple[tuple[bool, bool, bool], ...]:
        """(has_output, out_norm, quant) of every iHC call the layers make: the
        attention call folds the previous layer's post unless it is the first
        layer or an Engram layer; the MLP call always folds the attention's."""
        variants = set()
        for i, layer in enumerate(self.layers):
            folds = i > 0 and layer.engram_layer is None
            prev_norm = folds and self.layers[i - 1].mlp.out_norm is not None
            variants.add((folds, prev_norm, layer.gate_input_fp8))
            variants.add((True, layer.self_attn.out_norm is not None, False))
        return tuple(sorted(variants))

    def forward(
        self, input_ids, positions, forward_batch, input_embeds=None, mm_pad_ids=None
    ):
        hidden_states = (
            self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        mode = forward_batch.forward_mode
        is_decode_or_verify = mode.is_decode() or mode.is_target_verify()
        if self.rope_store is not None and not mode.is_idle() and is_decode_or_verify:
            self.rope_store.write(positions, forward_batch)
        hashes = None
        if self.engram_hasher is not None:
            hashes = self.engram_hasher(input_ids, forward_batch, mm_pad_ids)
        forward_batch.hy4f_layouts = {}
        if forward_batch.seq_lens.device.type == "npu":
            # Generic MLA projects all tokens on every TP rank.
            forward_batch.npu_dsa_token_shard_plan = None
        zero_allocator = BumpAllocator(
            buffer_size=2 * len(self.layers),
            dtype=torch.float32,
            device=hidden_states.device,
        )
        pending = None
        for i, layer in enumerate(self.layers):
            layer_hashes = None
            if i in self.engram_index:
                layer_hashes = hashes[:, self.engram_index[i]]
            hidden_states, pending = layer(
                positions,
                hidden_states,
                forward_batch,
                zero_allocator,
                layer_hashes,
                pending,
            )
        if (
            self.rope_store is not None
            and not mode.is_idle()
            and not is_decode_or_verify
        ):
            self.rope_store.write(positions, forward_batch)
        hidden_states = HYV4FlashDecoderLayer._finish_post(hidden_states, pending)
        return self.hc_head(hidden_states, self.norm)


_RENAMED_WEIGHTS = (
    (".mlp.routed_expert_down_proj.", ".mlp.routed_latent_down."),
    (".mlp.routed_expert_up_proj.", ".mlp.routed_latent_up."),
    (".indexer.key_gate_projection.", ".indexer.key_gating."),
)


def _resolve_hyv4_flash_weight_scale(
    name: str, param_names: Set[str], *, prefer_inv: bool = False
) -> str:
    """Redirect `.weight_scale` to `.weight_scale_inv` only when the target
    parameter is registered as `*_weight_scale_inv` (block-FP8), preserving real
    `weight_scale` parameters (ModelOpt NVFP4/FP8, compressed-tensors)."""
    if not name.endswith(".weight_scale"):
        return name
    probe = name
    if ".mlp.experts." in probe:
        prefix = probe.split(".mlp.experts.", 1)[0]
        shard = "w2" if ".down_proj." in probe else "w13"
        probe = f"{prefix}.mlp.experts.{shard}_weight_scale"
    else:
        for src, dst in (
            (".gate_proj.", ".gate_up_proj."),
            (".up_proj.", ".gate_up_proj."),
            (".q_a_proj.", ".fused_qkv_a_proj_with_mqa."),
            (".kv_a_proj_with_mqa.", ".fused_qkv_a_proj_with_mqa."),
        ):
            if src in probe:
                probe = probe.replace(src, dst)
                break
    if (prefer_inv or probe not in param_names) and f"{probe}_inv" in param_names:
        return f"{name}_inv"
    return name


class HYV4FlashForConditionalGeneration(
    HYV4VisionMixin, nn.Module, DeepseekV2WeightLoaderMixin
):
    vision_weight_prefixes = ("visual.", "vit.")
    packed_modules_mapping = HYV4_PACKED_MODULES_MAPPING
    hf_to_sglang_mapper = WeightsMapper(
        orig_to_new_prefix={
            "vit.vit.": "visual.",
            "vit.": "visual.",
            "vit*": "visual*",
        },
        orig_to_new_substr={
            ".compressed_indexer.": ".indexer.",
            ".mlp.routed_expert_down_proj": ".mlp.routed_latent_down",
            ".mlp.routed_expert_up_proj": ".mlp.routed_latent_up",
            ".indexer.key_gate_projection": ".indexer.key_gating",
        },
    )

    @classmethod
    def shared_experts_fusion_disable_reason(cls, hf_config, quant_config):
        return "Hy4-Flash shared experts run on the full hidden, routed on a latent."

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        text_config = getattr(config, "text_config", config)
        quant_config = hyv4_quant_config(quant_config)
        self.config = text_config
        self.quant_config = quant_config
        self.pp_group = get_parallel().pp_group
        self.num_fused_shared_experts = 0
        self.visual = None
        self.visual_token_ids = None
        has_vision_config = (
            isinstance(config, HYV4FlashConfig)
            and config.vision_config is not None
            and not config.language_model_only
        )
        if has_vision_config:
            if text_config.mrope_section is None:
                raise ValueError("Hy4-Flash vision serving requires mrope_section")
            self.visual_token_ids = (config.image_token_id, config.video_token_id)
            if not should_skip_vision_tower(config):
                self.visual = HYV4VisionTransformer(
                    config.vision_config,
                    quant_config=resolve_vision_quant_config(quant_config),
                    prefix="visual",
                )
        self.is_mrope_enabled = has_vision_config
        self.model = HYV4FlashModel(
            text_config,
            quant_config,
            "model",
            visual_token_ids=self.visual_token_ids,
        )
        self.lm_head = ParallelLMHead(
            text_config.vocab_size,
            text_config.hidden_size,
            quant_config=None,
            prefix="lm_head",
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
        self.logits_processor = LogitsProcessor(text_config)
        self.dfly = None
        if get_spec().speculative_algorithm == "DFLY":
            from sglang.srt.models.hunyuan_v4_flash_dfly import HYV4FlashDFly

            self.dfly = HYV4FlashDFly(
                text_config,
                parse_dfly_config(text_config, get_spec().speculative_num_draft_tokens),
                quant_config,
            )
            self.dfly.bind_target(self.model.embed_tokens, self.lm_head)

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        mm_pad_ids = None
        if self.is_mrope_enabled:
            positions = forward_batch.mrope_positions
            if _mrope_rows_are_equal(forward_batch.forward_mode):
                positions = positions[0]
        if self.dfly is not None and forward_batch.forward_mode.is_target_verify():
            self.dfly.draft_into_verify(input_ids, positions, forward_batch)
        if self.is_mrope_enabled and input_embeds is None:
            mm_pad_ids = self._mm_pad_ids(forward_batch, input_ids.device)
            input_embeds = prepare_mm_inputs(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self,
                kwargs={},
                multimodal_model=self,
            )
        hidden_states = self.model(
            input_ids, positions, forward_batch, input_embeds, mm_pad_ids=mm_pad_ids
        )
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def _mm_pad_ids(self, forward_batch, device):
        if forward_batch.forward_mode.is_decode() or not (
            forward_batch.contains_mm_inputs()
        ):
            return None
        image_id, video_id = self.visual_token_ids
        token_of_pad = {}
        for mm_input in forward_batch.mm_inputs:
            if mm_input is None:
                continue
            for item in mm_input.mm_items:
                token_id = video_id if item.modality == Modality.VIDEO else image_id
                for pad in item.padding_values():
                    token_of_pad.setdefault(pad, token_id)
        return (
            torch.tensor(list(token_of_pad), dtype=torch.int64, device=device),
            torch.tensor(list(token_of_pad.values()), dtype=torch.int64, device=device),
        )

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def pad_input_ids(self, input_ids, mm_inputs: MultimodalInputs):
        if mm_inputs and mm_inputs.mm_items and self.visual_token_ids is None:
            raise RuntimeError(
                "Hy4-Flash was loaded language_model_only; multimodal inputs are "
                "not supported."
            )
        return super().pad_input_ids(input_ids, mm_inputs)

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        model = self.model
        dfly_weights = []
        vision_weights = []
        param_names = {name for name, _ in self.named_parameters()}
        prefer_inv = bool(getattr(self.quant_config, "is_nvfp4_online", False))

        def mapped_weights():
            for name, loaded_weight in weights:
                if name.startswith("vit."):
                    if self.visual is not None:
                        vision_weights.append(
                            (name.removeprefix("vit."), loaded_weight)
                        )
                    continue
                if name.startswith("model.dfly_layers."):
                    if self.dfly is not None:
                        dfly_weights.append(
                            (name.removeprefix("model.dfly_layers."), loaded_weight)
                        )
                    continue
                if name.startswith("model.mtp_layers."):
                    continue
                if ".engram_layer." in name:
                    self._load_engram(name, loaded_weight)
                    continue
                name = name.replace(".compressed_indexer.", ".indexer.")
                # The DeepSeek loader rewrites any "gate_proj"/"up_proj" substring
                # as a stacked gate_up_proj shard; keep these names clear of it.
                for old, new in _RENAMED_WEIGHTS:
                    name = name.replace(old, new)
                if name.endswith(".indexer.key_norm.weight"):
                    name = name.removesuffix(".weight")
                if name.endswith((".hc_fn", ".hc_head_fn")):
                    name += ".weight"
                if name.endswith(
                    (".experts.gate_up_proj_scale_inv", ".experts.down_proj_scale_inv")
                ):
                    name = name.removesuffix("_inv")
                elif name.endswith(".weight_scale"):
                    name = _resolve_hyv4_flash_weight_scale(
                        name, param_names, prefer_inv=prefer_inv
                    )
                yield name, loaded_weight

        self.do_load_weights(mapped_weights())
        for module in model.modules():
            if isinstance(module, (FlashIndexPool, FlashEngram)):
                module.refresh_derived_weights()
        if self.visual is not None:
            self.visual.load_weights(vision_weights)
        if self.dfly is not None:
            self.dfly.load_weights(dfly_weights)
        if model.engram_hasher is not None and not model.engram_hasher._loaded:
            raise ValueError("Hy4-Flash checkpoint is missing the Engram lookup_table")

    def _load_engram(self, name: str, value: torch.Tensor):
        prefix, leaf = name.split(".engram_layer.", 1)
        layer_id = int(prefix.rsplit(".", 1)[1])
        engram = self.model.layers[layer_id].engram_layer
        if engram is None:
            raise ValueError(f"Undeclared Engram checkpoint weight: {name}")
        if leaf == "lookup_table":
            self.model.engram_hasher.load_lookup(value)
            return
        if leaf.startswith("multi_head_embedding.embedding."):
            engram.multi_head_embedding.load(leaf.rsplit(".", 1)[1], value)
            return
        if engram.load_leaf(leaf, value):
            return
        param = dict(engram.named_parameters())[leaf]
        loader = getattr(param, "weight_loader", None)
        if loader is None:
            param.data.copy_(value)
        else:
            loader(param, value)


EntryClass = [HYV4FlashForConditionalGeneration]
