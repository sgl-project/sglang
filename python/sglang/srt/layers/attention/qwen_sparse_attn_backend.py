"""Sparse-attention backend for Qwen4-Exp models with an indexer.

The backend is installed as the full-attention side of Qwen4-Exp's hybrid backend;
linear-attention layers continue to use GDN.
"""

from __future__ import annotations

import logging
import math
import weakref
from copy import copy
from functools import lru_cache
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import msgspec
import torch
import torch.nn.functional as F

from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.kv_shard_hooks import (
    get_kv_shard_pool,
    prepare_kv_shard_forward,
)
from sglang.srt.layers.attention.qsa.config import is_qwen_qsa, parse_qsa_profile
from sglang.srt.layers.attention.qsa.flashinfer_prefill import (
    QSAFlashInferPrefillCache,
    is_flashinfer_qsa_prefill_supported,
    qsa_sparse_paged_prefill_flashinfer,
)
from sglang.srt.layers.attention.qsa.fp8_decode import (
    QSAFP8DecodeWorkspace,
    is_qsa_fp8_decode_supported,
    qsa_sparse_fp8_decode_sm100,
)
from sglang.srt.layers.attention.qsa.fused_kv import fused_kv_prepare
from sglang.srt.layers.attention.qsa.kernel import (
    expand_qsa_block_indices,
    qsa_sparse_attention,
)
from sglang.srt.layers.attention.qsa.metadata import (
    QSAIndexerMetadata,
    build_group_ring_slots,
    build_pending_ring_slots,
    build_qsa_row_ranges,
    build_rope_position_matrix,
    compressed_decode_view,
)
from sglang.srt.layers.attention.qsa.sparse_attn import (
    pack_qsa_prefill_kv,
    qwen_sparse_fa2_cu_seqlens_triton,
    qwen_sparse_fa3_page_table_triton,
    qwen_sparse_fp4_kv_gather_paged_triton,
    qwen_sparse_kv_extraction_compact_triton,
    qwen_sparse_valid_counts_triton,
    sparse_gqa_decode_splitk_triton,
    sparse_gqa_fwd_interface_triton,
    sparse_gqa_fwd_interface_triton_ck,
    sparse_gqa_packed_decode_triton,
    sparse_gqa_paged_prefill_triton,
)
from sglang.srt.layers.attention.qsa.tp_shard import QSAPrefillTPLayout, qsa_all_to_all
from sglang.srt.layers.attention.verify_mask import VerifyMask, maybe_create_verify_mask
from sglang.srt.layers.cp.utils import (
    ContextParallelStrategyKind,
    cp_materialize_global_token_order,
    get_cp_strategy,
    is_cp_active,
)
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    FP4E4M3Block16KVCacheMethod,
)
from sglang.srt.layers.quantization.unquant import sm120_qwen_request_rows
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MHATokenToKVPool
from sglang.srt.mem_cache.page_interleave_pool import PageInterleaveKVPoolMixin
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel, get_spec, get_stream
from sglang.srt.utils import (
    is_gfx95_supported,
    is_hip,
    is_npu,
    is_sm90_supported,
    is_sm100_supported,
    is_sm120,
)
from sglang.srt.utils.aiter import use_aiter

if TYPE_CHECKING:
    from sglang.srt.hardware_backend.npu.attention.qsa import NPUQSAAttentionMetadata

logger = logging.getLogger(__name__)

_is_npu = is_npu()

_TRTLLM_SPARSE_PAGE_SIZE = 64
# FA3 page-table rows are padded to a multiple of this many slots. Any value
# works: FA3 only needs a contiguous last dim.
_FA3_PAGE_TABLE_ALIGN = 64


def _flatten_qsa_kv_cache(cache: torch.Tensor, name: str) -> torch.Tensor:
    """Adapt NPU KV cache layouts to rank-3 physical-token pools.

    Sparse attention receives rank-3 [slots, heads, dim] caches.
    This NPU-only adapter requires the rank-4 paged or FIA layouts exposed by
    the pool; already flattened rank-3 inputs are not part of its contract.
    The conversion must share the original storage; incompatible strides raise
    instead of silently copying the KV pool.
    """
    if cache.ndim != 4:
        raise ValueError(f"{name} must be rank 4, got shape {tuple(cache.shape)}")
    # [pages, page_size, heads, dim], including FIA's [slots, 1, heads, dim].
    # Unlike flatten/reshape, view cannot silently allocate a copy.
    return cache.view(cache.shape[0] * cache.shape[1], cache.shape[2], cache.shape[3])


def _npu_sparse_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    token_slots: torch.Tensor,
    softmax_scale: Optional[float] = None,
) -> torch.Tensor:
    """Adapt the KV pools and run SFA for a query or its TP head fragments."""
    from sgl_kernel_npu.operators.attention import (
        qsa_sparse_attention as sparse_attention,
    )

    k_cache = _flatten_qsa_kv_cache(k_cache, "k_cache")
    v_cache = _flatten_qsa_kv_cache(v_cache, "v_cache")
    if q.ndim == 4:
        return torch.cat(
            [
                sparse_attention(fragment, k_cache, v_cache, token_slots, softmax_scale)
                for fragment in q.unbind(0)
            ]
        )
    return sparse_attention(q, k_cache, v_cache, token_slots, softmax_scale)


def _extend_token_to_batch_idx(
    extend_seq_lens: torch.Tensor,
    extend_seq_lens_cpu: Optional[List[int]],
    batch_size: int,
    device,
) -> torch.Tensor:
    """repeat_interleave(arange(batch_size), extend_seq_lens), sized from the host lens
    when they line up; without them it reads the size back (a stream sync)."""
    output_size = None
    if (
        extend_seq_lens_cpu is not None
        and len(extend_seq_lens_cpu) == batch_size
        and extend_seq_lens.dim() == 1
        and extend_seq_lens.shape[0] == batch_size
    ):
        output_size = sum(int(x) for x in extend_seq_lens_cpu)
    return torch.repeat_interleave(
        torch.arange(batch_size, device=device, dtype=torch.int32),
        extend_seq_lens.to(torch.long),
        output_size=output_size,
    )


@lru_cache(maxsize=1)
def _resolve_trtllm_sparse_decode():
    """FlashInfer paged decode for the post-gather sparse attention;
    the FA4 varlen fallback runs a prefill-shaped kernel at decode row counts."""
    # This path is numerically validated on SM100 and SM120. Do not widen it
    # to every SM12x device: it silently corrupts long-context decode on
    # SM121/GB10.
    if not (is_sm100_supported() or is_sm120()):
        return None
    try:
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
    except ImportError:
        return None
    return trtllm_batch_decode_with_kv_cache


@lru_cache(maxsize=1)
def _sm120_fp4_sparse_decode():
    """SM120 reads the selected KV (FP4 or BF16 pool) in place instead of gathering a copy."""
    return is_sm120()


@lru_cache(maxsize=1)
def _resolve_fa3_sparse_decode():
    """FA3 paged decode (page size 1) reading the selected rows in place, for SM90;
    the varlen fallback packs every selected K/V row into a scratch first."""
    if not is_sm90_supported():
        return None
    try:
        # sgl-fa3 ships x86_64 wheels only; an SM90 aarch64 host keeps the fallback.
        import sgl_fa3  # noqa: F401

        from sglang.kernels.ops.attention.flash_attention_v3 import (
            flash_attn_with_kvcache,
        )
    except ImportError:
        return None
    return flash_attn_with_kvcache


@lru_cache(maxsize=1)
def _resolve_flydsl_sparse_decode():
    """The fused gfx950 FlyDSL decode module, or None when off or unavailable."""
    if not (use_aiter() and is_gfx95_supported()):
        return None
    try:
        from aiter.ops.flydsl import qsa_sparse_decode as qsa_flydsl
    except ImportError:
        logger.warning(
            "QSA FlyDSL decode requested but aiter.ops.flydsl.qsa_sparse_decode "
            "is unavailable"
        )
        return None
    return qsa_flydsl


def _import_external_flash_attn_varlen_func():
    try:
        from flash_attn import flash_attn_varlen_func

        return flash_attn_varlen_func
    except ImportError:
        return None


def _resolve_default_flash_attn_varlen_func():
    from sglang.srt.utils import is_hip

    if is_hip():
        # ROCm ships neither flash_attn (FA2) nor the FA4 CuTe kernels; aiter provides an
        # FA2-compatible varlen kernel (CK) with the same call signature. Fall
        # through to the flash_attn probes below if aiter is unavailable.
        try:
            from aiter import flash_attn_varlen_func as aiter_varlen_func
        except ImportError:
            aiter_varlen_func = None
        if aiter_varlen_func is not None:

            def flash_attn_varlen_func(*args, **kwargs):
                output = aiter_varlen_func(*args, **kwargs)
                # aiter returns a tuple when return_lse/return_attn_probs is set.
                return output[0] if isinstance(output, tuple) else output

            return flash_attn_varlen_func
    external_varlen_func = _import_external_flash_attn_varlen_func()
    if external_varlen_func is not None:
        return external_varlen_func
    try:
        from sglang.kernels.ops.attention.flash_attention_v4 import (
            interface_flash_attn_varlen_func,
            is_flash_attention_v4_available,
        )

        if not is_flash_attention_v4_available():
            raise ImportError("the vendored FA4 CuTe kernels failed to import")

        def flash_attn_varlen_func(*, q, **kwargs):
            output = interface_flash_attn_varlen_func(q.device)(q=q, **kwargs)
            # The cute interface returns (out, lse); lse is None here.
            return output[0] if isinstance(output, tuple) else output

        return flash_attn_varlen_func
    except ImportError as exc:
        raise ImportError(
            "QSA decode requires flash_attn (FA2), the vendored FA4 CuTe kernels, "
            "or aiter (ROCm) for its packed varlen fallback."
        ) from exc


@lru_cache(maxsize=1)
def _resolve_flash_attn_varlen_func():
    from sglang.srt.utils import is_sm121

    if is_sm121():
        from sglang.kernels.ops.attention import (
            can_use_kda_qwen38_qsa_sm121,
            qwen38_qsa_sm121_varlen,
        )

        fallback = None

        def sm121_varlen_func(
            q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, **kwargs
        ):
            nonlocal fallback
            if max_seqlen_q == 1 and can_use_kda_qwen38_qsa_sm121(
                q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_k
            ):
                varlen_func = qwen38_qsa_sm121_varlen
            else:
                if fallback is None:
                    fallback = _resolve_default_flash_attn_varlen_func()
                varlen_func = fallback
            return varlen_func(
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                **kwargs,
            )

        return sm121_varlen_func
    return _resolve_default_flash_attn_varlen_func()


# FA4 CuTe's FlashAttentionForwardSm80 tiles for head_dim=256 require 128 KiB
# of shared memory, which exceeds the ~99 KiB opt-in limit on SM86/SM89 GPUs
# (e.g. L20, L40S, RTX 4090, A10/A40). Route them to QSA's Triton kernel when
# no external FA2 wheel is installed and decode would fall back to FA4 CuTe.
_FA4_SM80_MIN_SMEM_BYTES = 128 * 1024


@lru_cache(maxsize=1)
def _has_external_flash_attn() -> bool:
    """Whether an external flash_attn (FA2) varlen kernel is available."""
    return _import_external_flash_attn_varlen_func() is not None


@lru_cache(maxsize=8)
def _has_insufficient_smem_for_fa4_sm80(device_index: Optional[int]) -> bool:
    """Whether a CUDA device's opt-in shared memory is below FA4 SM80's budget."""
    if torch.cuda.get_device_capability(device_index) >= (9, 0):
        return False
    shared_mem = getattr(
        torch.cuda.get_device_properties(device_index),
        "shared_memory_per_block_optin",
        0,
    )
    return 0 < shared_mem < _FA4_SM80_MIN_SMEM_BYTES


def _use_triton_packed_decode(device: torch.device) -> bool:
    """Use Triton packed decode on HIP and SM < 9.0 CuTe fallbacks under 128 KiB."""
    if is_hip():
        return True
    if device.type != "cuda":
        return False
    if not _has_insufficient_smem_for_fa4_sm80(device.index):
        return False
    return not _has_external_flash_attn()


def _gather_cp_kv(
    layer, k: torch.Tensor, v: torch.Tensor, forward_batch
) -> Tuple[torch.Tensor, torch.Tensor]:
    """All-gather this rank's new K/V rows into global token order."""
    k = k.reshape(-1, layer.tp_k_head_num, layer.qk_head_dim)
    v = v.reshape(-1, layer.tp_v_head_num, layer.v_head_dim)
    k_width = k.shape[1] * k.shape[2]
    v_width = v.shape[1] * v.shape[2]
    kv_local = torch.cat([k.flatten(1), v.flatten(1)], dim=-1)
    kv_full = cp_materialize_global_token_order(kv_local, forward_batch)
    k_full, v_full = kv_full.split([k_width, v_width], dim=-1)
    k_full = k_full.reshape(-1, k.shape[1], k.shape[2]).contiguous()
    v_full = v_full.reshape(-1, v.shape[1], v.shape[2]).contiguous()
    return k_full, v_full


class QwenSparseAttnMetadata(msgspec.Struct, frozen=True):
    """Per-forward metadata consumed by core sparse attention."""

    sequence_lengths: torch.Tensor
    token_to_batch_idx: torch.Tensor
    # This field holds the per-batch mapping in eager mode,
    # but only a placeholder in graph mode.
    token_slot_table: torch.Tensor
    indexer_metadata: QSAIndexerMetadata
    row_req_pool_indices: Optional[torch.Tensor] = None
    is_cuda_graph: bool = False
    topk_valid_counts: Optional[torch.Tensor] = None
    fa2_cu_seqlens_k: Optional[torch.Tensor] = None
    fa2_cu_seqlens_q: Optional[torch.Tensor] = None
    # This field references the live request-pool table used by graph fallback
    # instead of the placeholder. Updates must preserve its storage for replay.
    req_to_token: Optional[torch.Tensor] = None
    # token_slot_table translated to rows of the KV-shard scratch, during a
    # KV-sharded extend.
    kv_shard_slot_table: Optional[torch.Tensor] = None
    npu_attention: Optional[NPUQSAAttentionMetadata] = None


class QSAMTPSharedSparseIndices:
    """Draft-extend top-k reused by one MTP iteration's decode steps,
    causally valid because a draft moves at most speculative_num_steps positions.
    Row ``num_requests`` is the trash row for padded/degenerate requests."""

    def __init__(
        self, *, layer_ids, num_requests, token_topk, tail_width, device
    ) -> None:
        self.layer_slots = {int(l): i for i, l in enumerate(sorted(layer_ids))}
        self.tail_width = tail_width
        self.trash_row = num_requests
        # Logical index 0 keeps never-captured rows (graph warmup dummies)
        # attending exactly the first token instead of an empty/invalid set.
        self.indices = torch.zeros(
            (len(self.layer_slots), num_requests + 1, token_topk + tail_width),
            dtype=torch.int32,
            device=device,
        )
        self.captured_len = torch.ones(
            (len(self.layer_slots), num_requests + 1),
            dtype=torch.int32,
            device=device,
        )
        self._tail_offsets = torch.arange(tail_width, device=device)

    def capture(
        self,
        topk_indices: torch.Tensor,
        req_pool_indices: torch.Tensor,
        captured_lens: torch.Tensor,
        layer_id: int,
    ) -> None:
        slot = self.layer_slots[int(layer_id)]
        rows = req_pool_indices.to(torch.long)
        self.indices[slot, :, : topk_indices.shape[1]].index_copy_(
            0, rows, topk_indices.to(self.indices.dtype)
        )
        self.captured_len[slot].index_copy_(0, rows, captured_lens.to(torch.int32))

    def lookup(
        self,
        req_pool_indices: torch.Tensor,
        current_positions: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        """Frozen selection plus the positions drafted since the capture, up to
        current_position; the rest of the row holds -1, which downstream drops."""
        slot = self.layer_slots[int(layer_id)]
        rows = req_pool_indices.to(torch.long)
        out = self.indices[slot, rows]
        frozen_width = out.shape[1] - self.tail_width
        base = self.captured_len[slot, rows].to(torch.int64)
        tail = base.unsqueeze(1) + self._tail_offsets.unsqueeze(0)
        valid = tail <= current_positions.to(torch.int64).unsqueeze(1)
        # The packed K/V gather needs each row's valid entries contiguous at the
        # front, so the tail goes right after the frozen selection's valid entries
        # (also contiguous at the front) instead of after its -1 padding.
        frozen_count = (out[:, :frozen_width] >= 0).sum(dim=1, keepdim=True)
        out[:, frozen_width:] = -1
        out.scatter_(
            1,
            frozen_count + self._tail_offsets.unsqueeze(0),
            torch.where(valid, tail, -1).to(out.dtype),
        )
        return out


class QSAStepView(msgspec.Struct, frozen=True):
    """A step's QSA data for a megakernel (graph-static under capture)."""

    metadata: QwenSparseAttnMetadata
    # a draft decode step's reused draft-extend selection, per QSA layer and slot
    mtp_indices: Optional[torch.Tensor]
    mtp_captured_len: Optional[torch.Tensor]


class QSAPoolView(msgspec.Struct, frozen=True):
    """The QSA pool's buffers per QSA layer (ascending), for a megakernel."""

    layer_ids: Tuple[int, ...]
    k: Tuple[torch.Tensor, ...]
    v: Tuple[torch.Tensor, ...]
    compressed_k: Tuple[torch.Tensor, ...]  # slot = token slot // compress_ratio
    key_state: Tuple[torch.Tensor, ...]  # pending raw-key ring
    rope_positions: torch.Tensor  # [request slots * ring, 3] of the pending keys
    compress_ratio: int
    compressed_page_size: int
    token_topk: int


# Non-NPU QSA paths expect token-indexed 3D [slots, heads, dim] K/V views
# ("nhd" or unified-memory "page_major"). On NPU, _npu_sparse_attention adapts
# rank-4 paged/FIA buffers via a zero-copy view, so "paged_nhd" is permitted
# only as an NPU platform exception.
_SUPPORTED_QSA_KV_LAYOUTS = (
    frozenset({"nhd", "page_major", "paged_nhd"})
    if _is_npu
    else frozenset({"nhd", "page_major"})
)


def _require_supported_kv_pool_layout(pool) -> None:
    if pool is None:
        return
    full_pool = getattr(pool, "full_kv_pool", pool)
    layout = getattr(full_pool, "kv_cache_layout", None)
    layout_name = getattr(layout, "value", layout)
    if isinstance(layout_name, str):
        layout_name = layout_name.lower()
    if getattr(full_pool, "use_hnd", False) or layout_name == "hnd":
        raise ValueError(
            "QwenSparseAttnBackend requires token-indexed NHD KV cache layout; "
            "SGLANG_USE_HND_KVCACHE=1 (HND layout) is not supported."
        )
    if layout_name is not None and layout_name not in _SUPPORTED_QSA_KV_LAYOUTS:
        raise ValueError(
            "QwenSparseAttnBackend requires a supported KV cache layout "
            f"({sorted(_SUPPORTED_QSA_KV_LAYOUTS)}); got {layout_name!r}."
        )


def _resolve_prewarm_kv_dtype(pool) -> torch.dtype:
    full_pool = getattr(pool, "full_kv_pool", pool)
    quant_method = getattr(full_pool, "quant_method", None)
    if (
        getattr(full_pool, "is_quantized_kv_cache", False)
        and quant_method is not None
        and quant_method.needs_plain_kv_dequant_read()
    ):
        return quant_method.plain_attention_kv_dtype() or torch.bfloat16
    return getattr(full_pool, "dtype", None) or getattr(pool, "dtype", torch.bfloat16)


class QwenSparseAttnBackend(AttentionBackend):
    """QSA backend using trtllm-gen decode (SM100/SM120), FA3 paged decode over the
    pool (SM90, bf16 KV), and a packed FA2/FA4 fallback."""

    # Every seq_lens_cpu read here has a device fallback (one readback);
    # the graphed decode path never reads it, so opting out is safe.
    needs_cpu_seq_lens: bool = False
    use_npu_qsa_block_path = False
    _kv_shard_pool: Optional[PageInterleaveKVPoolMixin] = None
    _token_to_kv_pool: Optional[object] = None

    @property
    def token_to_kv_pool(self):
        return self._token_to_kv_pool

    @token_to_kv_pool.setter
    def token_to_kv_pool(self, pool) -> None:
        _require_supported_kv_pool_layout(pool)
        self._token_to_kv_pool = pool

    def __init__(self, runner=None) -> None:
        self.runner = runner
        self.token_to_kv_pool = getattr(runner, "token_to_kv_pool", None)
        self._fused_kv_pool_eligible = self._supports_fused_kv_pool(
            self.token_to_kv_pool
        )
        # Logical-page KV sharding: the pool keeps only this rank's pages, so
        # an extend reads the prefix from the shard scratch, which is planned
        # from host lengths.
        self._kv_shard_pool = get_kv_shard_pool(self.token_to_kv_pool)
        if self._kv_shard_pool is not None:
            self.needs_cpu_seq_lens = True
        self.device = getattr(runner, "device", None)
        model_config = getattr(runner, "model_config", None)
        config = getattr(model_config, "hf_text_config", None)
        if config is None:
            config = getattr(model_config, "hf_config", None)
        text_cfg = getattr(config, "text_config", None) or config
        self.qsa_profile = parse_qsa_profile(config)
        if _is_npu:
            from sglang.srt.hardware_backend.npu.attention.qsa_config import (
                supports_npu_qsa_block_path,
            )

            self.use_npu_qsa_block_path = (
                self.qsa_profile is not None
                and supports_npu_qsa_block_path(self.qsa_profile)
            )
        req_pool = getattr(runner, "req_to_token_pool", None)
        self.compress_ratio = (
            self.qsa_profile.compress_ratio
            if self.qsa_profile is not None
            else int(getattr(text_cfg, "indexer_compress_ratio", 4))
        )
        self.req_to_token = getattr(req_pool, "req_to_token", None)
        self.req_to_token_pool = req_pool
        self.forward_metadata: Optional[QwenSparseAttnMetadata] = None
        self._cuda_graph_metadata: Dict[
            Tuple[ForwardMode, int], QwenSparseAttnMetadata
        ] = {}
        self._cuda_graph_max_tokens = 0
        self._fa2_scratch: Dict[
            Tuple[int, int, torch.dtype, torch.device],
            Tuple[torch.Tensor, torch.Tensor],
        ] = {}
        # Scratch handed to CUDA graph capture, by address: the graphs keep raw
        # pointers to it after a larger eager batch replaces it in _fa2_scratch.
        self._fa2_graph_scratch: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._graph_seq_lens = None
        self._graph_token_to_batch = None
        self._graph_cu_seqlens_q = None
        self._graph_topk_valid_counts = None
        self._graph_fa2_cu_seqlens_k = None
        self._graph_write_locs = None
        self._graph_compressed_page_table = None
        self._graph_compressed_lengths = None
        self._graph_prefix_lengths = None
        self._graph_dummy_token_slot_table = None
        self._graph_dummy_out_cache_loc = None
        self._graph_row_req_pool_indices = None
        self._trtllm_sparse_tables = {}
        self._mtp_shared_sparse_indices = None
        self._trtllm_workspace = None
        self._trtllm_counters = {}
        self._flydsl_decode_workspace = None
        self._flashinfer_prefill_cache = QSAFlashInferPrefillCache()
        self._flashinfer_prefill_step_cache = None
        self._flashinfer_prefill_tp_q_heads = self._resolve_flashinfer_tp_q_heads(
            runner, model_config, text_cfg
        )
        self._fp8_decode_workspaces: Dict[
            Tuple[int, int, int, torch.device], QSAFP8DecodeWorkspace
        ] = {}
        # Workspaces handed to CUDA graph capture, by id: graphs keep raw
        # pointers to them after a larger eager batch grows the entry above.
        self._fp8_graph_workspaces: Dict[int, QSAFP8DecodeWorkspace] = {}
        # FA3 page tables by row width; graphs keep raw pointers to them.
        self._fa3_page_tables: Dict[int, torch.Tensor] = {}
        self._graph_extend_lens = None
        self._graph_extend_lens_pin = None
        self._verify_mask = None
        # (layer_id, k_full, v_full) of the prefill-CP K/V gather prefetch_cp_kv
        # started; that layer's _forward_extend_cp joins it.
        self._cp_kv_pending: Optional[Tuple[int, torch.Tensor, torch.Tensor]] = None

    @staticmethod
    def _is_speculative_paged_mode(forward_mode) -> bool:
        if forward_mode is None:
            return False
        return forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2()

    def _require_chain_speculation(self, forward_mode, spec_info) -> None:
        if forward_mode is None:
            return
        if forward_mode.is_target_verify():
            if int(getattr(spec_info, "topk", 1) or 1) != 1:
                raise NotImplementedError(
                    "Qwen QSA target verification supports only speculative_eagle_topk=1"
                )
            rows = int(getattr(spec_info, "draft_token_num", 0) or 0)
        elif forward_mode.is_draft_extend_v2():
            rows = int(getattr(spec_info, "num_tokens_per_req", 0) or 0)
        else:
            return
        ring_size = self.token_to_kv_pool.qsa_ring_size
        # Ring must fit max uncompressed tokens (compress_ratio - 1) + draft rows.
        if self.compress_ratio + rows - 1 > ring_size:
            raise NotImplementedError(
                f"Qwen QSA {forward_mode.name} of {rows} rows per request needs "
                "a pending index-key ring of at least "
                f"{self.compress_ratio + rows - 1} slots, but it has {ring_size} "
                "(sized at startup from --speculative-num-draft-tokens)"
            )

    @staticmethod
    def _speculative_max_row_length(forward_batch, sequence_lengths) -> int:
        """Sync-free host-side over-bound for the token-slot gather width:
        request length plus the draft window covers every speculative row."""
        seq_lens_cpu = forward_batch.seq_lens_cpu
        if seq_lens_cpu is None or seq_lens_cpu.numel() == 0:
            logger.warning_once(
                "QSA speculative metadata without CPU request lengths: the "
                "token-slot bound reads them back once per forward"
            )
            return max(1, int(sequence_lengths.max()))
        spec_info = forward_batch.spec_info
        # EagleDraftExtendInput carries no draft_token_num; its seq_lens_cpu is
        # already the post-write length (prepare_for_draft_extend adds
        # num_draft_tokens).
        draft_window = getattr(spec_info, "draft_token_num", None)
        draft_window = 0 if draft_window is None else int(draft_window)
        return max(1, int(seq_lens_cpu.max()) + draft_window)

    @staticmethod
    def _speculative_row_to_request(forward_batch, num_rows: int) -> torch.Tensor:
        batch_size = int(forward_batch.req_pool_indices.numel())
        if batch_size == 0:
            if num_rows == 0:
                return torch.zeros(
                    0,
                    dtype=torch.long,
                    device=forward_batch.req_pool_indices.device,
                )
            raise ValueError(
                "QSA speculative query rows cannot be mapped to an empty batch: "
                f"rows={num_rows}"
            )
        extend_seq_lens = getattr(forward_batch, "extend_seq_lens", None)
        if extend_seq_lens is not None:
            # DP token padding rows belong to no request; alias them to request row 0,
            # as the CUDA-graph layout does, so gathers stay in bounds.
            repeats = extend_seq_lens[:batch_size].to(dtype=torch.long)
            real_rows = int(repeats.sum().item())
            if real_rows > num_rows:
                raise ValueError(
                    "QSA speculative query rows are fewer than the extend "
                    f"mapping: rows={num_rows}, mapped={real_rows}"
                )
            row_to_request = torch.repeat_interleave(
                torch.arange(
                    batch_size,
                    dtype=torch.long,
                    device=forward_batch.req_pool_indices.device,
                ),
                repeats,
            )
            padding = num_rows - real_rows
            if padding:
                row_to_request = torch.cat(
                    [
                        row_to_request,
                        row_to_request.new_zeros(padding),
                    ]
                )
            return row_to_request
        if num_rows % batch_size != 0:
            raise ValueError(
                "QSA speculative query rows cannot be mapped to requests: "
                f"rows={num_rows}, batch={batch_size}"
            )
        return torch.arange(
            batch_size,
            dtype=torch.long,
            device=forward_batch.req_pool_indices.device,
        ).repeat_interleave(num_rows // batch_size)

    @staticmethod
    def _as_cpu_int_tensor(values, size: int) -> torch.Tensor:
        if isinstance(values, torch.Tensor):
            return values[:size].detach().cpu().to(torch.int32)
        return torch.tensor(values[:size], dtype=torch.int32)

    @classmethod
    def _graph_speculative_layout(
        cls,
        bs: int,
        num_tokens: int,
        req_pool_indices: torch.Tensor,
        seq_lens_cpu,
        forward_mode,
        spec_info,
        num_padding: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_lengths = cls._as_cpu_int_tensor(seq_lens_cpu, bs)
        if forward_mode.is_target_verify():
            extend_len = int(spec_info.draft_token_num)
            extend_lengths = torch.full((bs,), extend_len, dtype=torch.int32)
        else:
            extend_lengths_cpu = getattr(spec_info, "extend_seq_lens_cpu", None)
            if extend_lengths_cpu is not None:
                extend_lengths = cls._as_cpu_int_tensor(extend_lengths_cpu, bs)
                if extend_lengths.numel() < bs:
                    extend_lengths = torch.cat(
                        [
                            extend_lengths,
                            torch.zeros(bs - extend_lengths.numel(), dtype=torch.int32),
                        ]
                    )
            else:
                extend_lengths = torch.full(
                    (bs,), num_tokens // max(bs, 1), dtype=torch.int32
                )
        num_padding = max(0, min(int(num_padding), bs))
        if num_padding:
            extend_lengths = extend_lengths.clone()
            extend_lengths[bs - num_padding :] = 0
        effective_lengths = (
            base_lengths + extend_lengths
            if forward_mode.is_target_verify()
            else base_lengths
        )

        row_lengths = []
        row_prefix_lengths = []
        for seq_len, extend_len in zip(
            effective_lengths.tolist(), extend_lengths.tolist()
        ):
            prefix_len = max(int(seq_len) - int(extend_len), 0)
            row_lengths.append(
                torch.arange(
                    prefix_len + 1,
                    prefix_len + int(extend_len) + 1,
                    dtype=torch.int32,
                ).clamp_max(int(seq_len))
            )
            row_prefix_lengths.append(
                torch.full((int(extend_len),), prefix_len, dtype=torch.int32)
            )
        row_lengths = (
            torch.cat(row_lengths) if row_lengths else torch.empty(0, dtype=torch.int32)
        )
        row_prefix_lengths = (
            torch.cat(row_prefix_lengths)
            if row_prefix_lengths
            else torch.empty(0, dtype=torch.int32)
        )
        actual_rows = row_lengths.numel()
        if actual_rows > num_tokens:
            raise ValueError(
                "QSA CUDA graph speculative layout has inconsistent token count: "
                f"capacity={num_tokens}, actual={actual_rows}"
            )
        repeats = extend_lengths.to(device=req_pool_indices.device, dtype=torch.long)
        row_req_pool_indices = torch.repeat_interleave(req_pool_indices[:bs], repeats)
        # A draft-extend replay may hold fewer accepted rows than the captured shape;
        # the runner packs real rows first, so give the tail inert metadata.
        padding = num_tokens - actual_rows
        if padding:
            row_lengths = torch.cat(
                [row_lengths, torch.ones(padding, dtype=torch.int32)]
            )
            row_prefix_lengths = torch.cat(
                [row_prefix_lengths, torch.zeros(padding, dtype=torch.int32)]
            )
            dummy_req = (
                req_pool_indices[0]
                if req_pool_indices.numel()
                else torch.zeros((), dtype=torch.int32, device=req_pool_indices.device)
            )
            row_req_pool_indices = torch.cat(
                [
                    row_req_pool_indices,
                    dummy_req.to(row_req_pool_indices.dtype).expand(padding),
                ]
            )
        return row_lengths, row_req_pool_indices, row_prefix_lengths

    def _empty_metadata(self, forward_batch) -> QwenSparseAttnMetadata:
        """Well-formed zero-row metadata for IDLE/zero-request forwards."""

        device = forward_batch.seq_lens.device
        sequence_lengths = torch.zeros(0, dtype=torch.int32, device=device)
        token_to_batch_idx = torch.zeros(0, dtype=torch.int32, device=device)
        token_slot_table = torch.zeros((0, 1), dtype=torch.int32, device=device)
        out_cache_loc = getattr(forward_batch, "out_cache_loc", None)
        if out_cache_loc is None:
            out_cache_loc = torch.zeros(0, dtype=torch.int64, device=device)
        indexer_metadata = QSAIndexerMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            out_cache_loc=out_cache_loc,
            token_to_kv_pool=self.token_to_kv_pool,
            compress_ratio=self.token_to_kv_pool.qsa_compress_ratio,
            block_topk=self.token_to_kv_pool.qsa_block_topk,
        )
        return QwenSparseAttnMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            indexer_metadata=indexer_metadata,
            row_req_pool_indices=torch.zeros(0, dtype=torch.int32, device=device),
        )

    @staticmethod
    def _qsa_write_plan(
        *,
        token_slot_table,
        start_blocks,
        end_blocks,
        capacity,
        compress_ratio,
        row_token_starts=None,
        prefix_lens=None,
    ):
        """Compact per-row block ranges into ``capacity`` write entries,
        a shape-derived bound (no sync); padding writes the inert reserved slot 0."""
        device = token_slot_table.device
        # The table width is a host-side bound. On NPU, _assert_async falls
        # back to a CPU check and synchronizes; keep this diagnostic guard
        # on other platforms without adding a host sync to the NPU path.
        if not _is_npu:
            torch._assert_async(
                (end_blocks * compress_ratio <= token_slot_table.shape[1]).all()
            )
        counts = (end_blocks - start_blocks).clamp_min(0)
        ends = torch.cumsum(counts, 0)
        starts = ends - counts
        entries = torch.arange(capacity, dtype=torch.long, device=device)
        # Which row owns each compacted entry, and its ordinal within the row.
        rows = torch.searchsorted(ends, entries, right=True)
        valid = entries < ends[-1] if counts.numel() else entries < 0
        rows = torch.where(valid, rows.clamp_max(max(counts.numel() - 1, 0)), 0)
        blocks = torch.where(valid, start_blocks[rows] + entries - starts[rows], 0)
        write_locs = torch.where(
            valid,
            token_slot_table[rows, blocks * compress_ratio].long() // compress_ratio,
            torch.zeros_like(blocks),
        ).to(torch.int32)
        group_end_positions = blocks * compress_ratio + (compress_ratio - 1)
        member_rows = None
        if row_token_starts is not None:
            # member_rows index this forward's packed token rows;
            # the chunk is group-aligned, so a group starts at block * ratio - prefix.
            member_rows = torch.where(
                valid,
                row_token_starts[rows] + blocks * compress_ratio - prefix_lens[rows],
                torch.zeros_like(blocks),
            )
        return write_locs, group_end_positions, rows, member_rows

    def _qsa_build_write_plan(
        self,
        *,
        forward_batch,
        speculative_paged: bool,
        token_slot_table,
        sequence_lengths,
    ):
        ratio = self.token_to_kv_pool.qsa_compress_ratio
        lengths = sequence_lengths.long()
        end_blocks = lengths // ratio
        if forward_batch.forward_mode.is_decode() or speculative_paged:
            # A paged row compresses exactly the block its length completes;
            # its members come from the per-request pending ring.
            start_blocks = end_blocks - (lengths % ratio == 0).long()
            return self._qsa_write_plan(
                token_slot_table=token_slot_table,
                start_blocks=start_blocks,
                end_blocks=end_blocks,
                capacity=int(lengths.numel()),
                compress_ratio=ratio,
            )
        extend_lens = forward_batch.extend_seq_lens
        if extend_lens is None:
            raise ValueError("QSA extend write plan requires extend_seq_lens")
        extend_lens = extend_lens.long()[: lengths.numel()]
        prefix_lens = (lengths - extend_lens).clamp_min(0)
        has_unaligned_prefix = forward_batch.forward_mode.is_mixed()
        extend_prefix_lens_cpu = getattr(forward_batch, "extend_prefix_lens_cpu", None)
        if not has_unaligned_prefix and extend_prefix_lens_cpu is not None:
            has_unaligned_prefix = any(
                int(p) % ratio != 0 for p in extend_prefix_lens_cpu[: lengths.numel()]
            )
        if not _is_npu:
            if has_unaligned_prefix:
                # Decode rows inside a mixed-chunk batch carry arbitrary prefix
                # lengths with extend_len == 1; disallow multi-block extensions
                # on unaligned prefixes so the pending ring cannot collide.
                torch._assert_async(
                    (
                        (prefix_lens % ratio == 0)
                        | (extend_lens <= ratio - (prefix_lens % ratio))
                    ).all()
                )
            else:
                # Prefix sharing is page-granular and the page is a ratio
                # multiple, so a matched prefix always covers whole groups. A
                # misaligned prefix would leave a shared group half-written.
                # As in _qsa_write_plan, skip the CPU-fallback assertion on NPU.
                torch._assert_async((prefix_lens % ratio == 0).all())
        # Each row spans at most ceil(extend_len / ratio) blocks, so the
        # token count and row count bound the plan without a sync.
        capacity = int(forward_batch.input_ids.numel()) // ratio + int(lengths.numel())
        row_token_starts = torch.cumsum(extend_lens, 0) - extend_lens
        start_blocks = (
            (prefix_lens + ratio - 1) // ratio
            if has_unaligned_prefix
            else prefix_lens // ratio
        )
        return self._qsa_write_plan(
            token_slot_table=token_slot_table,
            start_blocks=start_blocks,
            end_blocks=end_blocks,
            capacity=capacity,
            compress_ratio=ratio,
            row_token_starts=row_token_starts,
            prefix_lens=prefix_lens,
        )

    def _metadata_from_forward_batch(self, forward_batch) -> QwenSparseAttnMetadata:
        self._require_chain_speculation(
            forward_batch.forward_mode,
            getattr(forward_batch, "spec_info", None),
        )
        if self.device is None:
            self.device = forward_batch.seq_lens.device
        if forward_batch.forward_mode.is_idle() or forward_batch.seq_lens.numel() == 0:
            # DP idle forwards reach metadata init even though layers skip attention;
            # so do the zero-row DECODE steps the MTP wrapper makes of them.
            return self._empty_metadata(forward_batch)
        original_mode = getattr(forward_batch, "_original_forward_mode", None)
        if original_mode is not None and self._is_speculative_paged_mode(original_mode):
            # DP MAX_LEN pseudo-extend sets extend_seq_lens == 1 per request,
            # losing the draft fan-out this mapping needs.
            raise ValueError(
                "QSA cannot build metadata for DP MAX_LEN pseudo-extend of "
                f"speculative mode {original_mode}: token rows would be "
                "mis-mapped to requests"
            )
        speculative_paged = self._is_speculative_paged_mode(forward_batch.forward_mode)
        prefill_sequence_lengths_cpu = None
        if speculative_paged:
            logical_positions = forward_batch.positions
            if logical_positions.ndim == 2:
                logical_positions = logical_positions[0]
            logical_positions = logical_positions.flatten()
            sequence_lengths = (logical_positions + 1).to(torch.int32)
            row_to_request = self._speculative_row_to_request(
                forward_batch, logical_positions.numel()
            )
            row_req_pool_indices = forward_batch.req_pool_indices.index_select(
                0, row_to_request
            )
            max_length = self._speculative_max_row_length(
                forward_batch, sequence_lengths
            )
            token_slot_table = self.req_to_token[
                row_req_pool_indices.long(), :max_length
            ].to(torch.int32)
            token_to_batch_idx = torch.arange(
                sequence_lengths.numel(),
                device=sequence_lengths.device,
                dtype=torch.int32,
            )
        else:
            sequence_lengths = forward_batch.seq_lens.to(torch.int32)
            batch_size = sequence_lengths.numel()
            if forward_batch.seq_lens_cpu is not None:
                max_length = int(forward_batch.seq_lens_cpu[:batch_size].max())
            else:
                max_length = int(sequence_lengths.max())
            row_req_pool_indices = forward_batch.req_pool_indices[:batch_size]
            token_slot_table = self.req_to_token[
                row_req_pool_indices.long(), :max_length
            ].to(torch.int32)
            positions = forward_batch.positions
            num_position_tokens = (
                positions.shape[-1] if positions.ndim == 2 else positions.numel()
            )
            if forward_batch.forward_mode.is_decode():
                if num_position_tokens != batch_size:
                    raise ValueError(
                        "QSA decode requires exactly one query row per request: "
                        f"rows={num_position_tokens}, batch={batch_size}"
                    )
                token_to_batch_idx = torch.arange(
                    batch_size,
                    device=sequence_lengths.device,
                    dtype=torch.int32,
                )
            else:
                extend_seq_lens = forward_batch.extend_seq_lens
                if extend_seq_lens is None:
                    raise ValueError("QSA extend metadata requires extend_seq_lens")
                token_to_batch_idx = _extend_token_to_batch_idx(
                    extend_seq_lens=extend_seq_lens,
                    extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
                    batch_size=batch_size,
                    device=sequence_lengths.device,
                )
                # More mapped rows than physical would index past them;
                # fewer is fine (DP MAX_LEN padding is trimmed downstream).
                if token_to_batch_idx.numel() > num_position_tokens:
                    raise ValueError(
                        "QSA extend request mapping exceeds token rows: "
                        f"mapping={token_to_batch_idx.numel()}, "
                        f"positions={num_position_tokens}"
                    )
                if forward_batch.seq_lens_cpu is not None:
                    prefill_sequence_lengths_cpu = tuple(
                        forward_batch.seq_lens_cpu[:batch_size].tolist()
                    )
        decode_page_table = None
        decode_lengths = None
        decode_logical_positions = None
        pending_ring_slots = None
        compress_group_ring_locs = None
        extend_rope_matrix = None
        prefill_row_starts = None
        prefill_row_ends = None
        prefill_compressed_cu_seqlens = None
        prefill_row_sequence_lengths = None
        prefill_row_lengths = None
        prefill_compress_group_locs = None
        write_locs_int32 = None
        mixed_ring_write_locs = None
        mixed_ring_group_locs = None
        write_locs, group_positions, group_sequence_ids, group_member_rows = (
            self._qsa_build_write_plan(
                forward_batch=forward_batch,
                speculative_paged=speculative_paged,
                token_slot_table=token_slot_table,
                sequence_lengths=sequence_lengths,
            )
        )
        decode_like = speculative_paged or forward_batch.forward_mode.is_decode()
        extend_prefix_lens_for_ring = None
        if decode_like:
            decode_logical_positions = (
                logical_positions.to(torch.int32)
                if speculative_paged
                else sequence_lengths - 1
            )
            ring_logical_positions = decode_logical_positions
        else:
            extend_positions = forward_batch.positions
            if extend_positions.ndim == 2:
                extend_positions = extend_positions[0]
            ring_logical_positions = extend_positions.flatten()[
                : token_to_batch_idx.numel()
            ]
            has_unaligned_prefix = forward_batch.forward_mode.is_mixed()
            extend_prefix_lens_cpu = getattr(
                forward_batch, "extend_prefix_lens_cpu", None
            )
            if not has_unaligned_prefix and extend_prefix_lens_cpu is not None:
                has_unaligned_prefix = any(
                    int(p) % self.compress_ratio != 0
                    for p in extend_prefix_lens_cpu[: sequence_lengths.numel()]
                )
            if has_unaligned_prefix and forward_batch.extend_seq_lens is not None:
                ext_l = forward_batch.extend_seq_lens.long()[: sequence_lengths.numel()]
                pref_l = (sequence_lengths.long() - ext_l).clamp_min(0)
                extend_prefix_lens_for_ring = pref_l
                end_b = sequence_lengths.long() // self.compress_ratio
                ring_start_b = pref_l // self.compress_ratio
                ring_end_b = torch.where(
                    (pref_l % self.compress_ratio != 0) & (end_b > ring_start_b),
                    ring_start_b + 1,
                    ring_start_b,
                )
                r_write, r_group_pos, r_seq_ids, _ = self._qsa_write_plan(
                    token_slot_table=token_slot_table,
                    start_blocks=ring_start_b,
                    end_blocks=ring_end_b,
                    capacity=int(sequence_lengths.numel()),
                    compress_ratio=self.compress_ratio,
                )
                if r_write.numel() > 0:
                    mixed_ring_write_locs = r_write.to(torch.int32)
                    mixed_ring_group_locs = build_group_ring_slots(
                        req_pool_indices=row_req_pool_indices,
                        group_end_positions=r_group_pos.long(),
                        sequence_ids=r_seq_ids.long(),
                        compress_ratio=self.compress_ratio,
                        ring_size=self.token_to_kv_pool.qsa_ring_size,
                    ).to(torch.int32)
        if not self.should_reuse_mtp_sparse_indices(forward_batch):
            if decode_like:
                pool = self.token_to_kv_pool
                decode_page_table, decode_lengths = compressed_decode_view(
                    compressed_page_size=pool.qsa_compressed_page_size,
                    compress_ratio=pool.qsa_compress_ratio,
                    sequence_lengths=sequence_lengths,
                    token_slot_table=token_slot_table,
                )
            pending_ring_slots = build_pending_ring_slots(
                token_to_batch_idx=token_to_batch_idx,
                req_pool_indices=row_req_pool_indices,
                sequence_lengths=sequence_lengths,
                logical_positions=ring_logical_positions,
                compress_ratio=self.compress_ratio,
                ring_size=self.token_to_kv_pool.qsa_ring_size,
                is_extend=group_member_rows is not None,
                prefix_lengths=extend_prefix_lens_for_ring,
            )
            if write_locs.numel():
                write_locs_int32 = write_locs.to(torch.int32)
                if group_member_rows is not None:
                    rope_source = (
                        forward_batch.mrope_positions
                        if forward_batch.mrope_positions is not None
                        else forward_batch.positions
                    )
                    extend_rope_matrix = build_rope_position_matrix(
                        rope_source, token_to_batch_idx.numel()
                    )
                    num_valid_tokens = token_to_batch_idx.numel()
                    if num_valid_tokens > 0:
                        member_rows = group_member_rows.long()
                        prefill_compress_group_locs = (
                            (
                                member_rows[:, None]
                                + torch.arange(
                                    self.compress_ratio,
                                    device=member_rows.device,
                                    dtype=torch.long,
                                )
                            )
                            .clamp_max(num_valid_tokens - 1)
                            .to(torch.int32)
                        )
                else:
                    compress_group_ring_locs = build_group_ring_slots(
                        req_pool_indices=row_req_pool_indices,
                        group_end_positions=group_positions.long(),
                        sequence_ids=group_sequence_ids.long(),
                        compress_ratio=self.compress_ratio,
                        ring_size=self.token_to_kv_pool.qsa_ring_size,
                    )
            if not decode_like and token_to_batch_idx.numel() > 0:
                (
                    prefill_row_starts,
                    prefill_row_ends,
                    prefill_compressed_cu_seqlens,
                ) = build_qsa_row_ranges(
                    sequence_lengths,
                    ring_logical_positions.to(sequence_lengths.device),
                    token_to_batch_idx.to(sequence_lengths.device),
                    self.compress_ratio,
                )
                prefill_row_sequence_lengths = sequence_lengths.index_select(
                    0, token_to_batch_idx.long()
                )
                prefill_row_lengths = (prefill_row_ends - prefill_row_starts).to(
                    dtype=torch.int32
                )
        prefill_tp_layout = None
        if (
            _is_npu
            and self.qsa_profile is not None
            # The FIA/GBSA block plan uses full-request query rows and page tables.
            and not self.use_npu_qsa_block_path
            and forward_batch.forward_mode.is_context_parallel_extend()
            and forward_batch.attn_cp_metadata is None
            and not self.runner.is_draft_worker
        ):
            parallel = get_parallel()
            tp_size = parallel.attn_tp_size
            num_rows = token_to_batch_idx.numel()
            kv_groups = self.runner.model_config.get_total_num_kv_heads()
            if (
                not parallel.dcp_enabled
                and 1 < tp_size <= num_rows
                and tp_size % kv_groups == 0
            ):
                prefill_tp_layout = QSAPrefillTPLayout.build(
                    num_rows, tp_size, parallel.attn_tp_rank, kv_groups
                )
        indexer_metadata = QSAIndexerMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            out_cache_loc=forward_batch.out_cache_loc,
            token_to_kv_pool=self.token_to_kv_pool,
            compress_ratio=self.token_to_kv_pool.qsa_compress_ratio,
            block_topk=self.token_to_kv_pool.qsa_block_topk,
            req_pool_indices=row_req_pool_indices,
            write_locs=write_locs,
            compress_group_positions=group_positions,
            compress_sequence_ids=group_sequence_ids,
            compress_member_rows=group_member_rows,
            decode_page_table=decode_page_table,
            decode_lengths=decode_lengths,
            decode_logical_positions=decode_logical_positions,
            pending_ring_slots=pending_ring_slots,
            compress_group_ring_locs=compress_group_ring_locs,
            extend_rope_matrix=extend_rope_matrix,
            defer_block_expansion=(
                (
                    self._can_defer_block_expansion(forward_batch.forward_mode)
                    and decode_logical_positions is not None
                )
                or self._can_defer_extend_block_expansion(forward_batch)
            ),
            prefill_sequence_lengths_cpu=prefill_sequence_lengths_cpu,
            prefill_row_starts=prefill_row_starts,
            prefill_row_ends=prefill_row_ends,
            prefill_compressed_cu_seqlens=prefill_compressed_cu_seqlens,
            prefill_row_sequence_lengths=prefill_row_sequence_lengths,
            prefill_row_lengths=prefill_row_lengths,
            prefill_compress_group_locs=prefill_compress_group_locs,
            write_locs_int32=write_locs_int32,
            mixed_ring_write_locs=mixed_ring_write_locs,
            mixed_ring_group_locs=mixed_ring_group_locs,
            prefill_tp_layout=prefill_tp_layout,
        )
        npu_attention = None
        if _is_npu:
            indexer_metadata, npu_attention = self._prepare_npu_qsa(
                indexer_metadata,
                forward_batch.forward_mode,
                getattr(forward_batch, "spec_info", None),
                forward_batch,
            )
        return QwenSparseAttnMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            indexer_metadata=indexer_metadata,
            row_req_pool_indices=row_req_pool_indices,
            npu_attention=npu_attention,
        )

    def _prepare_npu_qsa(self, indexer_metadata, mode, spec_info, batch=None):
        """Attach the batch data shared by NPU block selection and attention."""
        if (
            not self.use_npu_qsa_block_path
            or not indexer_metadata.token_to_batch_idx.numel()
        ):
            return indexer_metadata, None
        from sglang.srt.hardware_backend.npu.attention.qsa import (
            build_indexer_and_attention_metadata,
        )

        npu_qsa, npu_attention = build_indexer_and_attention_metadata(
            self, indexer_metadata, batch, mode, spec_info
        )
        return msgspec.structs.replace(indexer_metadata, npu_qsa=npu_qsa), npu_attention

    def init_forward_metadata(self, forward_batch):
        self._flashinfer_prefill_step_cache = None
        if self._cp_kv_pending is not None:
            # Left by a forward that failed before its attention: join it
            # before this stream issues further collectives on the CP group.
            torch.cuda.current_stream().wait_stream(get_stream("qsa_cp_kv"))
            self._cp_kv_pending = None
        sharded_extend = self._kv_shard_pool is not None and prepare_kv_shard_forward(
            pool=self._kv_shard_pool,
            req_to_token=self.req_to_token,
            forward_batch=forward_batch,
        )
        if forward_batch.forward_mode.is_idle():
            self.forward_metadata = None
            return
        metadata = self._metadata_from_forward_batch(forward_batch)
        if sharded_extend:
            metadata = msgspec.structs.replace(
                metadata,
                kv_shard_slot_table=self._kv_shard_pool.translate_loc_to_scratch(
                    metadata.token_slot_table
                ).to(torch.int32),
            )
        self.forward_metadata = metadata
        if (
            metadata.indexer_metadata.defer_block_expansion
            and forward_batch.forward_mode.is_extend()
            and not self._is_speculative_paged_mode(forward_batch.forward_mode)
            and self.token_to_kv_pool is not None
            and self.req_to_token_pool is not None
            and getattr(forward_batch, "extend_seq_lens_cpu", None) is not None
            and getattr(forward_batch, "seq_lens_cpu", None) is not None
        ):
            extend_cpu = forward_batch.extend_seq_lens_cpu
            num_extend_reqs = (
                extend_cpu.numel()
                if isinstance(extend_cpu, torch.Tensor)
                else len(extend_cpu)
            )
            num_valid_rows = int(sum(int(x) for x in extend_cpu))
            if (
                num_extend_reqs == metadata.sequence_lengths.numel()
                and 0 < num_valid_rows <= metadata.token_to_batch_idx.numel()
            ):
                page_size = self._get_kv_page_size()
                self._get_or_build_flashinfer_prefill_step(
                    forward_batch,
                    metadata,
                    forward_batch.seq_lens.device,
                    num_valid_rows,
                    page_size,
                )

    def init_forward_metadata_out_graph(
        self,
        forward_batch,
        in_capture: bool = False,
    ):
        self._flashinfer_prefill_step_cache = None
        if in_capture:
            num_tokens = (
                forward_batch.input_ids.shape[0]
                if self._is_speculative_paged_mode(forward_batch.forward_mode)
                else forward_batch.batch_size
            )
            self._capture_cuda_graph_metadata(
                bs=forward_batch.batch_size,
                num_tokens=num_tokens,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens=forward_batch.seq_lens,
                forward_mode=forward_batch.forward_mode,
                spec_info=forward_batch.spec_info,
            )
        else:
            num_padding = getattr(forward_batch, "num_padding", None)
            self._replay_cuda_graph_metadata(
                bs=forward_batch.batch_size,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens=forward_batch.seq_lens,
                forward_mode=forward_batch.forward_mode,
                spec_info=forward_batch.spec_info,
                seq_lens_cpu=forward_batch.seq_lens_cpu,
                num_padding=num_padding if num_padding is not None else 0,
            )

    @property
    def verify_mask(self) -> Optional[VerifyMask]:
        return self._verify_mask

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        if self.device is None:
            raise RuntimeError(
                "QSA backend requires a ModelRunner to initialize CUDA graph state"
            )
        self._verify_mask = maybe_create_verify_mask(
            is_draft_runner=self.runner is not None and self.runner.is_draft_worker,
            skip_prefill=False,
            max_bs=max_bs,
            max_kv_len=self.req_to_token_pool.row_width,
            num_draft_tokens=get_spec().speculative_num_draft_tokens,
            device=self.device,
            is_read=False,
        )
        self._cuda_graph_max_tokens = max_num_tokens
        max_blocks = math.ceil(self.req_to_token_pool.row_width / self.compress_ratio)
        max_pages = max(
            1,
            math.ceil(max_blocks / self.token_to_kv_pool.qsa_compressed_page_size),
        )
        self._graph_seq_lens = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_token_to_batch = torch.arange(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_cu_seqlens_q = torch.arange(
            max_num_tokens + 1, dtype=torch.int32, device=self.device
        )
        self._graph_topk_valid_counts = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_fa2_cu_seqlens_k = torch.zeros(
            max_num_tokens + 1, dtype=torch.int32, device=self.device
        )
        self._graph_write_locs = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_compressed_page_table = torch.zeros(
            (max_num_tokens, max_pages), dtype=torch.int32, device=self.device
        )
        self._graph_compressed_lengths = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_prefix_lengths = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_dummy_token_slot_table = torch.zeros(
            (max_num_tokens, 1), dtype=torch.int32, device=self.device
        )
        self._graph_dummy_out_cache_loc = torch.zeros(
            max_num_tokens, dtype=torch.int64, device=self.device
        )
        self._graph_row_req_pool_indices = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_logical_positions = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_state_slots = torch.zeros(
            max_num_tokens, dtype=torch.int64, device=self.device
        )
        self._graph_ring_group_locs = torch.zeros(
            (max_num_tokens, self.compress_ratio),
            dtype=torch.int32,
            device=self.device,
        )
        # Two pinned halves: when a replay refills the pinned buffer,
        # the previous async HtoD copy from it may still be queued.
        self._graph_extend_lens = torch.zeros(
            max_bs, dtype=torch.int32, device=self.device
        )
        self._graph_extend_lens_pin = [
            torch.zeros(max_bs, dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self._extend_lens_pin_idx = 0

    def _capture_cuda_graph_metadata(
        self,
        *,
        bs,
        num_tokens,
        req_pool_indices,
        seq_lens,
        forward_mode,
        spec_info,
    ) -> None:
        if self.token_to_kv_pool is None:
            self.token_to_kv_pool = getattr(self.runner, "token_to_kv_pool", None)
            self._fused_kv_pool_eligible = self._supports_fused_kv_pool(
                self.token_to_kv_pool
            )
        if self.req_to_token is None:
            req_pool = getattr(self.runner, "req_to_token_pool", None)
            self.req_to_token = getattr(req_pool, "req_to_token", None)
            self.req_to_token_pool = req_pool
        if self._graph_seq_lens is None or self.token_to_kv_pool is None:
            raise RuntimeError("QSA CUDA graph state is not initialized")
        self._require_chain_speculation(forward_mode, spec_info)
        pool = self.token_to_kv_pool
        speculative_paged = self._is_speculative_paged_mode(forward_mode)
        metadata_rows = num_tokens if speculative_paged else bs
        if speculative_paged:
            row_lengths, row_req_pool_indices, row_prefix_lengths = (
                self._graph_speculative_layout(
                    bs,
                    num_tokens,
                    req_pool_indices,
                    seq_lens[:bs].detach().cpu(),
                    forward_mode,
                    spec_info,
                    num_padding=bs,
                )
            )
            self._graph_prefix_lengths[:metadata_rows].copy_(
                row_prefix_lengths.to(device=self.device)
            )
            self._graph_seq_lens[:metadata_rows].copy_(
                row_lengths.to(device=self.device)
            )
            self._graph_row_req_pool_indices[:metadata_rows].copy_(
                row_req_pool_indices.to(torch.int32)
            )
        else:
            self._graph_seq_lens[:bs].copy_(seq_lens[:bs].to(torch.int32))
            self._graph_row_req_pool_indices[:bs].copy_(
                req_pool_indices[:bs].to(torch.int32)
            )
            self._graph_prefix_lengths[:bs].copy_(
                (seq_lens[:bs] - 1).clamp_min(0).to(torch.int32)
            )
        indexer_metadata = QSAIndexerMetadata(
            sequence_lengths=self._graph_seq_lens[:metadata_rows],
            token_to_batch_idx=self._graph_token_to_batch[:metadata_rows],
            token_slot_table=self._graph_dummy_token_slot_table[:metadata_rows],
            out_cache_loc=self._graph_dummy_out_cache_loc[:metadata_rows],
            token_to_kv_pool=pool,
            compress_ratio=pool.qsa_compress_ratio,
            block_topk=pool.qsa_block_topk,
            req_pool_indices=self._graph_row_req_pool_indices[:metadata_rows],
            is_cuda_graph=True,
            graph_write_locs=self._graph_write_locs[:metadata_rows],
            graph_compressed_page_table=self._graph_compressed_page_table[
                :metadata_rows
            ],
            graph_compressed_lengths=self._graph_compressed_lengths[:metadata_rows],
            graph_prefix_lengths=self._graph_prefix_lengths[:metadata_rows],
            decode_logical_positions=self._graph_logical_positions[:metadata_rows],
            pending_ring_slots=self._graph_state_slots[:metadata_rows],
            graph_ring_group_locs=self._graph_ring_group_locs[:metadata_rows],
            defer_block_expansion=self._can_defer_block_expansion(forward_mode),
        )
        npu_attention = None
        if _is_npu:
            indexer_metadata, npu_attention = self._prepare_npu_qsa(
                indexer_metadata, forward_mode, spec_info
            )
        metadata = QwenSparseAttnMetadata(
            sequence_lengths=self._graph_seq_lens[:metadata_rows],
            token_to_batch_idx=self._graph_token_to_batch[:metadata_rows],
            token_slot_table=self._graph_dummy_token_slot_table[:metadata_rows],
            indexer_metadata=indexer_metadata,
            row_req_pool_indices=self._graph_row_req_pool_indices[:metadata_rows],
            is_cuda_graph=True,
            topk_valid_counts=self._graph_topk_valid_counts[:metadata_rows],
            fa2_cu_seqlens_k=self._graph_fa2_cu_seqlens_k[: metadata_rows + 1],
            fa2_cu_seqlens_q=self._graph_cu_seqlens_q[: metadata_rows + 1],
            req_to_token=self.req_to_token,
            npu_attention=npu_attention,
        )
        if _is_npu and self._can_replay_with_gpu_kernels(metadata, seq_lens):
            # [NPU QSA block path] Reuse the replay fast path to fill the buffers.
            # As in speculative capture, num_padding=bs marks every request as padding.
            self._replay_cuda_graph_metadata_gpu(
                metadata,
                bs=bs,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                forward_mode=forward_mode,
                spec_info=spec_info,
                num_padding=bs,
            )
        self._cuda_graph_metadata[(forward_mode, bs)] = metadata
        self.forward_metadata = metadata

    def _replay_cuda_graph_metadata(
        self,
        *,
        bs,
        req_pool_indices,
        seq_lens,
        forward_mode,
        spec_info,
        seq_lens_cpu,
        num_padding: int = 0,
    ) -> None:
        self._require_chain_speculation(forward_mode, spec_info)
        metadata = self._cuda_graph_metadata[(forward_mode, bs)]
        # Compressed addressing is arithmetic over req_to_token; pure reads below.
        if self._can_replay_with_gpu_kernels(metadata, seq_lens):
            self._replay_cuda_graph_metadata_gpu(
                metadata,
                bs=bs,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                forward_mode=forward_mode,
                spec_info=spec_info,
                num_padding=num_padding,
            )
            self.forward_metadata = metadata
            return
        if seq_lens_cpu is None:
            # Host-fallback staging only (non-CUDA pools): an explicit
            # slow-path readback, never the serving path.
            seq_lens_cpu = seq_lens[:bs].cpu()
        if self._is_speculative_paged_mode(forward_mode):
            row_lengths, row_req_pool_indices, row_prefix_lengths = (
                self._graph_speculative_layout(
                    bs,
                    metadata.sequence_lengths.numel(),
                    req_pool_indices,
                    seq_lens_cpu,
                    forward_mode,
                    spec_info,
                    num_padding=num_padding or 0,
                )
            )
            metadata.sequence_lengths.copy_(row_lengths.to(device=self.device))
            metadata.row_req_pool_indices.copy_(row_req_pool_indices.to(torch.int32))
            metadata.indexer_metadata.graph_prefix_lengths.copy_(
                row_prefix_lengths.to(device=self.device)
            )
        else:
            metadata.sequence_lengths.copy_(seq_lens[:bs].to(torch.int32))
            metadata.row_req_pool_indices.copy_(req_pool_indices[:bs].to(torch.int32))
            metadata.indexer_metadata.graph_prefix_lengths.copy_(
                (seq_lens[:bs] - 1).clamp_min(0).to(torch.int32)
            )
        self._update_qsa_cuda_graph_metadata(
            metadata.indexer_metadata, metadata.row_req_pool_indices
        )
        if _is_npu and metadata.indexer_metadata.npu_qsa is not None:
            # [NPU QSA block path] Replay fallback updated the page table and lengths.
            # Use them to refresh GBSA and indexer inputs.
            indexer = metadata.indexer_metadata
            metadata.npu_attention.per_query_gbsa_metadata.refresh_graph(
                indexer.sequence_lengths
            )
            indexer.npu_qsa.refresh_graph(indexer)
        self.forward_metadata = metadata

    def _can_replay_with_gpu_kernels(self, metadata, seq_lens) -> bool:
        if self.req_to_token is None:
            return False
        from sglang.srt.layers.attention.qsa.graph_metadata import (
            supports_graph_metadata_kernels,
        )

        if _is_npu:
            # [NPU QSA block path] Only this path refreshes the indexer and GBSA
            # inputs from the updated page table and lengths before replay.
            return (
                metadata.indexer_metadata.npu_qsa is not None
                and supports_graph_metadata_kernels(
                    metadata.indexer_metadata.token_to_kv_pool, seq_lens.device
                )
            )
        return seq_lens.is_cuda and supports_graph_metadata_kernels(
            metadata.indexer_metadata.token_to_kv_pool, seq_lens.device
        )

    def _stage_extend_lens(self, spec_info, bs: int, num_tokens: int):

        extend_lens = getattr(spec_info, "extend_seq_lens_tensor", None)
        if extend_lens is not None and extend_lens.numel() >= bs:
            return extend_lens[:bs]
        pin = self._graph_extend_lens_pin[self._extend_lens_pin_idx]
        self._extend_lens_pin_idx = 1 - self._extend_lens_pin_idx
        values = getattr(spec_info, "extend_seq_lens_cpu", None)
        if values is None:
            # Mirrors the legacy fallback: an even per-request share of the
            # captured token capacity.
            pin[:bs].fill_(num_tokens // max(bs, 1))
        elif isinstance(values, torch.Tensor):
            pin[:bs].copy_(values[:bs].to(torch.int32))
        else:
            pin[:bs].copy_(torch.tensor(values[:bs], dtype=torch.int32))
        staged = self._graph_extend_lens
        staged[:bs].copy_(pin[:bs], non_blocking=True)
        return staged[:bs]

    def _replay_cuda_graph_metadata_gpu(
        self,
        metadata,
        *,
        bs,
        req_pool_indices,
        seq_lens,
        forward_mode,
        spec_info,
        num_padding: int = 0,
        seq_offset: int = 0,
    ) -> None:
        """Sync-free replay refresh: nothing here may read back to the host,
        since launch_graph_metadata rebuilds every per-row graph buffer on device."""

        from sglang.srt.layers.attention.qsa.graph_metadata import launch_graph_metadata

        indexer = metadata.indexer_metadata
        pool = indexer.token_to_kv_pool
        speculative = self._is_speculative_paged_mode(forward_mode)
        num_rows = metadata.sequence_lengths.numel() if speculative else bs
        num_padding = max(0, min(int(num_padding or 0), bs))
        if bs <= 0 or num_rows <= 0:
            return

        if speculative:
            if forward_mode.is_target_verify():
                mode = 1
                extend_lens = None
                extend_len = int(spec_info.draft_token_num)
            else:
                mode = 2
                extend_len = 0
                extend_lens = self._stage_extend_lens(spec_info, bs, num_rows)
        else:
            mode = 0
            extend_lens = None
            extend_len = 0
        launch_graph_metadata(
            mode=mode,
            bs=bs,
            num_rows=num_rows,
            seq_lens=seq_lens,
            req_pool_indices=req_pool_indices,
            extend_lens=extend_lens,
            extend_len=extend_len,
            num_padding=num_padding,
            metadata=metadata,
            req_to_token=self.req_to_token,
            pool=pool,
            seq_offset=seq_offset,
        )
        if _is_npu and indexer.npu_qsa is not None:
            # [NPU QSA block path] Device fast path updated the page table and lengths.
            # Use them to refresh GBSA and indexer inputs.
            metadata.npu_attention.per_query_gbsa_metadata.refresh_graph(
                indexer.sequence_lengths
            )
            indexer.npu_qsa.refresh_graph(indexer)

    def _update_qsa_cuda_graph_metadata(
        self, metadata: QSAIndexerMetadata, req_pool_indices: torch.Tensor
    ) -> None:
        """Replay refresh for pools/devices without the graph_metadata kernels."""
        if self.req_to_token is None:
            raise RuntimeError("QSA req_to_token table is not initialized")
        pool = metadata.token_to_kv_pool
        lengths = metadata.sequence_lengths.long()
        req_indices = req_pool_indices.long()
        ratio = metadata.compress_ratio
        full_page = pool.qsa_compressed_page_size * ratio

        current_positions = (lengths - 1).clamp_min(0)
        compressed_lengths = torch.div(lengths, ratio, rounding_mode="floor")
        metadata.graph_compressed_lengths.copy_(compressed_lengths.to(torch.int32))

        # Boundary rows write their group's slot (last raw slot // ratio);
        # every other row keeps the inert reserved slot 0.
        boundary = (lengths % ratio == 0) & (lengths > 0)
        last_locs = self.req_to_token[req_indices, current_positions].long()
        write_locs = torch.where(
            boundary,
            last_locs // ratio,
            torch.zeros_like(lengths),
        )
        metadata.graph_write_locs.copy_(write_locs.to(torch.int32))

        metadata.decode_logical_positions.copy_(current_positions.to(torch.int32))
        metadata.pending_ring_slots.copy_(
            build_pending_ring_slots(
                token_to_batch_idx=metadata.token_to_batch_idx,
                req_pool_indices=req_pool_indices,
                sequence_lengths=metadata.sequence_lengths,
                logical_positions=current_positions,
                compress_ratio=ratio,
                ring_size=pool.qsa_ring_size,
                is_extend=False,
            )
        )
        metadata.graph_ring_group_locs.copy_(
            build_group_ring_slots(
                req_pool_indices=req_pool_indices,
                group_end_positions=current_positions,
                sequence_ids=metadata.token_to_batch_idx.long(),
                compress_ratio=ratio,
                ring_size=pool.qsa_ring_size,
            ).to(torch.int32)
        )

        # Page-table entries are full-KV page ids from the token-slot rows.
        page_table = metadata.graph_compressed_page_table
        max_pages = page_table.shape[1]
        row_width_pages = self.req_to_token.shape[1] // full_page
        num_pages = min(max_pages, row_width_pages)
        table = (
            self.req_to_token[req_indices, : num_pages * full_page : full_page].long()
            // full_page
        ).clamp_min(0)
        page_table[:, :num_pages].copy_(table.to(torch.int32))

    def get_indexer_metadata(self, layer_id: int, forward_batch):
        if self.forward_metadata is None:
            self.init_forward_metadata(forward_batch)
        assert self.forward_metadata is not None
        return self.forward_metadata.indexer_metadata

    def set_mtp_shared_sparse_indices(self, state) -> None:
        self._mtp_shared_sparse_indices = state

    def megakernel_step_view(self, forward_batch) -> QSAStepView:
        state = self._mtp_shared_sparse_indices
        return QSAStepView(
            metadata=self._resolve_metadata(forward_batch),
            mtp_indices=None if state is None else state.indices,
            mtp_captured_len=None if state is None else state.captured_len,
        )

    def megakernel_pool_view(self) -> QSAPoolView:
        pool = self.token_to_kv_pool
        router = pool.layer_router
        layer_ids = router.layer_ids()
        layers = tuple(router.read(i) for i in layer_ids)
        return QSAPoolView(
            layer_ids=layer_ids,
            k=tuple(layer.key() for layer in layers),
            v=tuple(layer.value() for layer in layers),
            compressed_k=tuple(map(pool.get_qsa_compressed_k_buffer, layer_ids)),
            key_state=tuple(map(pool.get_qsa_key_state_buffer, layer_ids)),
            rope_positions=pool.qsa_rope_position_buffer,
            compress_ratio=pool.qsa_compress_ratio,
            compressed_page_size=pool.qsa_compressed_page_size,
            token_topk=pool.qsa_token_topk,
        )

    def should_reuse_mtp_sparse_indices(self, forward_batch) -> bool:
        """Draft decode steps reuse the draft-extend selection."""
        return (
            self._mtp_shared_sparse_indices is not None
            and forward_batch.forward_mode.is_decode()
        )

    def should_capture_mtp_sparse_indices(self, forward_batch) -> bool:
        """Capture on both draft-extend flavors (a DP MAX_LEN rewrite is neither):
        DRAFT_EXTEND_V2, and the draft runner's plain post-prefill EXTEND."""
        if self._mtp_shared_sparse_indices is None:
            return False
        if forward_batch._original_forward_mode is not None:
            return False
        mode = forward_batch.forward_mode
        return mode.is_draft_extend_v2() or mode.is_extend_without_speculative()

    def capture_mtp_sparse_indices(
        self, topk_indices: torch.Tensor, forward_batch, layer_id: int, metadata=None
    ) -> None:
        """Store each request's final accepted row as the iteration seed."""
        if topk_indices.shape[0] == 0:
            return
        if metadata is None:
            metadata = self.get_indexer_metadata(layer_id, forward_batch)
        if metadata.is_cuda_graph or forward_batch.forward_mode.is_draft_extend_v2():
            self._capture_mtp_sparse_indices_from_extend_lens(
                topk_indices, forward_batch, metadata, layer_id
            )
            return
        if metadata.req_pool_indices is None or metadata.req_pool_indices.numel() == 0:
            return
        state = self._mtp_shared_sparse_indices
        num_rows = topk_indices.shape[0]
        row_to_req = metadata.get_token_to_batch_idx()[:num_rows].long()
        # Each request's last row by scatter-max: nonzero() would read its size back
        # (a stream sync); requests with no rows write the trash row.
        last_row = torch.full_like(metadata.req_pool_indices, -1, dtype=torch.long)
        rows = torch.arange(row_to_req.numel(), device=row_to_req.device)
        last_row.scatter_reduce_(0, row_to_req, rows, "amax")
        anchor_rows = last_row.clamp(min=0)
        req_rows = torch.where(
            last_row >= 0, metadata.req_pool_indices.long(), state.trash_row
        )
        captured_lens = metadata.get_seqlens_expanded()[anchor_rows]
        state.capture(
            topk_indices.index_select(0, anchor_rows), req_rows, captured_lens, layer_id
        )

    @staticmethod
    def _capture_extend_seq_lens(forward_batch) -> torch.Tensor:
        """Same resolution order as _stage_extend_lens,
        so the capture and in-graph layout read the same replay-refreshed buffer."""
        spec_info = getattr(forward_batch, "spec_info", None)
        extend_seq_lens = getattr(spec_info, "extend_seq_lens_tensor", None)
        if extend_seq_lens is None:
            extend_seq_lens = getattr(forward_batch, "extend_seq_lens", None)
        if extend_seq_lens is None:
            raise RuntimeError(
                "QSA draft-extend capture requires GPU extend lengths "
                "(spec_info.extend_seq_lens_tensor or "
                "forward_batch.extend_seq_lens)"
            )
        return extend_seq_lens

    def _capture_mtp_sparse_indices_from_extend_lens(
        self, topk_indices, forward_batch, metadata, layer_id: int
    ) -> None:
        """DRAFT_EXTEND_V2 packs each request as [front rows][draft-window rows],
        so its last accepted row is block_end - (window - front - num_accept);
        rows with no real request (zero extend, padding slot 0) go to the trash row."""

        state = self._mtp_shared_sparse_indices
        bs = int(forward_batch.batch_size)
        if bs == 0 or forward_batch.req_pool_indices.numel() < bs:
            return
        request_extend_lens = self._capture_extend_seq_lens(forward_batch)[:bs].long()
        block_ends = request_extend_lens.cumsum(0) - 1
        spec_info = forward_batch.spec_info
        num_accept_tokens = getattr(spec_info, "num_accept_tokens", None)
        if num_accept_tokens is not None and num_accept_tokens.numel() >= bs:
            # Only EagleDraftExtendInput carries accept counts;
            # prefill-side EXTEND has no draft window, so its rows end at the seed.
            front_tokens = int(spec_info.num_front_tokens)
            anchor_rows = block_ends - (
                request_extend_lens - front_tokens - num_accept_tokens[:bs].long()
            )
        else:
            anchor_rows = block_ends
        anchor_rows = anchor_rows.clamp(min=0, max=topk_indices.shape[0] - 1)
        req_pool_rows = forward_batch.req_pool_indices[:bs].long()
        req_rows = torch.where(
            (request_extend_lens > 0) & (req_pool_rows > 0),
            req_pool_rows,
            state.trash_row,
        )
        captured_lens = metadata.get_seqlens_expanded()[anchor_rows]
        state.capture(
            topk_indices.index_select(0, anchor_rows),
            req_rows,
            captured_lens,
            layer_id,
        )

    def lookup_mtp_sparse_indices(self, forward_batch, layer_id: int) -> torch.Tensor:
        metadata = self.get_indexer_metadata(layer_id, forward_batch)
        logical_positions = metadata.decode_logical_positions
        if logical_positions is None:
            logical_positions = metadata.get_seqlens_expanded() - 1
        return self._mtp_shared_sparse_indices.lookup(
            forward_batch.req_pool_indices,
            logical_positions,
            layer_id,
        )

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def _resolve_metadata(self, forward_batch) -> QwenSparseAttnMetadata:
        if self.forward_metadata is None:
            self.init_forward_metadata(forward_batch)
        assert self.forward_metadata is not None
        return self.forward_metadata

    @staticmethod
    def _logical_to_physical(
        logical_indices: torch.Tensor,
        metadata: QwenSparseAttnMetadata,
        row_slice: Optional[slice] = None,
    ) -> torch.Tensor:
        sequence_ids = metadata.token_to_batch_idx
        if row_slice is not None:
            sequence_ids = sequence_ids[row_slice]
        sequence_ids = sequence_ids.long()
        if sequence_ids.numel() != logical_indices.shape[0]:
            raise ValueError("QSA top-k rows do not match query rows")
        row_lengths = metadata.sequence_lengths.to(torch.int32).index_select(
            0, sequence_ids
        )
        valid = (logical_indices >= 0) & (logical_indices < row_lengths.unsqueeze(1))
        if metadata.is_cuda_graph:
            # Graph metadata holds a dummy token_slot_table, not the live KV
            # mapping. Read the persistent request table so replay observes
            # updated request IDs and physical slots, including MTP rows.
            if metadata.req_to_token is None or metadata.row_req_pool_indices is None:
                raise RuntimeError(
                    "QSA graph fallback requires the live request-to-token mapping"
                )
            request_ids = metadata.row_req_pool_indices.long().index_select(
                0, sequence_ids
            )
            safe = logical_indices.clamp(
                min=0, max=metadata.req_to_token.shape[1] - 1
            ).long()
            slots = metadata.req_to_token[request_ids[:, None], safe]
        else:
            safe = logical_indices.clamp(
                min=0, max=metadata.token_slot_table.shape[1] - 1
            ).long()
            slots = metadata.token_slot_table[sequence_ids[:, None], safe]
        return torch.where(valid, slots, torch.full_like(slots, -1)).to(torch.int32)

    @staticmethod
    def _supports_fused_kv_pool(pool):
        if type(pool) in (HybridLinearKVPool, QSATokenToKVPool):
            storage = pool.full_kv_pool
        elif type(pool) is MHATokenToKVPool:
            storage = pool
        else:
            return False
        return (
            type(storage) is MHATokenToKVPool
            and not storage.is_quantized_kv_cache
            and storage.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        )

    def _fp4_kv(self, layer_id, layer_kv=None):
        kv = (
            self.token_to_kv_pool.layer_router.read(layer_id)
            if layer_kv is None
            else layer_kv
        )
        kv_view = getattr(kv, "view", None)
        if not isinstance(
            getattr(kv_view, "quant_method", None), FP4E4M3Block16KVCacheMethod
        ):
            return None
        k, v, k_scales, v_scales = kv_view.get_raw_kv_buffer(kv.view_layer_id)
        return k, v, (k_scales.view(torch.uint8), v_scales.view(torch.uint8))

    def _can_defer_block_expansion(self, forward_mode):
        return (
            self._fused_kv_pool_eligible
            and self.qsa_profile is not None
            and self.compress_ratio == 4
            and self.qsa_profile.block_topk == 512
            and (forward_mode.is_decode() or forward_mode.is_target_verify())
        )

    @staticmethod
    def _resolve_flashinfer_tp_q_heads(runner, model_config, text_cfg) -> int:
        try:
            attn_tp_size = int(get_parallel().attn_tp_size)
        except (AttributeError, RuntimeError, ValueError):
            attn_tp_size = int(getattr(runner, "tp_size", 1) or 1)
        if attn_tp_size <= 0:
            attn_tp_size = 1
        if model_config is not None and callable(
            getattr(model_config, "get_num_attention_heads", None)
        ):
            if (
                not hasattr(model_config, "num_attention_heads")
                or (getattr(model_config, "num_attention_heads") or 0) > 0
            ):
                return int(model_config.get_num_attention_heads(attn_tp_size))
        total_q_heads = int(
            getattr(text_cfg, "num_attention_heads", 0)
            or getattr(model_config, "num_attention_heads", 0)
            or 0
        )
        if total_q_heads <= 0:
            return 0
        return max(1, total_q_heads // attn_tp_size)

    def _get_kv_storage(self):
        pool = self.token_to_kv_pool
        if pool is None:
            return None
        if type(pool) in (HybridLinearKVPool, QSATokenToKVPool):
            return pool.full_kv_pool
        return pool

    def _get_kv_page_size(self) -> int:
        pool = self.token_to_kv_pool
        if pool is None:
            return 1
        storage = self._get_kv_storage()
        return int(
            getattr(pool, "page_size", None) or getattr(storage, "page_size", None) or 1
        )

    def _get_flashinfer_prefill_pool_geometry(self):
        storage = self._get_kv_storage()
        if storage is None or getattr(storage, "use_hnd", False):
            return None
        return (
            storage.dtype,
            int(getattr(storage, "head_dim", 0)),
            int(getattr(storage, "head_num", 0)),
            self._get_kv_page_size(),
        )

    def _can_defer_extend_block_expansion(self, forward_batch) -> bool:
        """Whether extend keeps compact block indices for FlashInfer prefill."""
        if (
            not self._fused_kv_pool_eligible
            or self.qsa_profile is None
            or self._kv_shard_pool is not None
            or self._mtp_shared_sparse_indices is not None
            or self.req_to_token_pool is None
            or _is_npu
            or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
        ):
            return False
        mode = forward_batch.forward_mode
        if not mode.is_extend() or self._is_speculative_paged_mode(mode):
            return False
        if getattr(
            forward_batch, "attn_cp_metadata", None
        ) is not None and is_cp_active(forward_batch):
            return False
        geom = self._get_flashinfer_prefill_pool_geometry()
        if geom is None or self._flashinfer_prefill_tp_q_heads <= 0:
            return False
        kv_dtype, head_dim, kv_heads, page_size = geom
        runner_dtype = getattr(self.runner, "dtype", None)
        return is_flashinfer_qsa_prefill_supported(
            kv_dtype=kv_dtype,
            block_size=self.compress_ratio,
            block_topk=self.qsa_profile.block_topk,
            head_dim=head_dim,
            num_q_heads=self._flashinfer_prefill_tp_q_heads,
            num_kv_heads=kv_heads,
            page_size=page_size,
            q_dtype=runner_dtype if isinstance(runner_dtype, torch.dtype) else None,
        )

    def _uses_block_indices(self, indices):
        return (
            self.qsa_profile is not None
            and indices.shape[1] == self.qsa_profile.block_topk
        )

    def _expand_block_indices(self, indices, metadata):
        if not self._uses_block_indices(indices):
            return indices
        indexer = metadata.indexer_metadata
        return expand_qsa_block_indices(
            indices,
            indexer.decode_logical_positions,
            indexer.get_seqlens_int32(),
            self.compress_ratio,
            self.qsa_profile.budget,
        )

    def _resolve_fused_pool_decode_views(
        self, q_3d: torch.Tensor, layer
    ) -> Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[bool]]:
        if not self._fused_kv_pool_eligible or self.token_to_kv_pool is None:
            return None, None
        layer_kv = self.token_to_kv_pool.layer_router.read(layer.layer_id)
        kv_views = (layer_kv.key(), layer_kv.value())
        return kv_views, is_qsa_fp8_decode_supported(q_3d, kv_views[0], kv_views[1])

    def _try_fused_kv_attention(
        self,
        q,
        k,
        v,
        layer,
        forward_batch,
        indices,
        *,
        kv_views: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        fp8_decode_supported: Optional[bool] = None,
    ):
        if not self._fused_kv_pool_eligible or not q.is_cuda or k is None or v is None:
            return None
        mode = forward_batch.forward_mode
        if mode.is_decode():
            width = 1
        elif mode.is_target_verify():
            width = int(forward_batch.spec_info.draft_token_num)
        else:
            return None
        if kv_views is None:
            pool = self.token_to_kv_pool
            if pool is None:
                return None
            layer_kv = pool.layer_router.read(layer.layer_id)
            kc = layer_kv.key()
            vc = layer_kv.value()
        else:
            kc, vc = kv_views
        q_3d = q if q.ndim == 3 else q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        if fp8_decode_supported is None:
            fp8_decode_supported = is_qsa_fp8_decode_supported(q_3d, kc, vc)
        if fp8_decode_supported:
            # Blackwell FP8 int16-pair decode reads straight from the KV
            # pool without packing scratch; let caller store new KV only.
            return None
        trtllm_decode = _resolve_trtllm_sparse_decode()
        if trtllm_decode is None:
            return None
        loc = forward_batch.out_cache_loc
        rows = indices.shape[0]
        if (
            width <= 0
            or width > 4
            or rows == 0
            or rows % width
            or rows != forward_batch.req_pool_indices.numel() * width
            or not isinstance(loc, torch.Tensor)
            or loc.ndim != 1
            or loc.numel() != rows
            or not loc.is_contiguous()
            or k.shape[0] != rows
            or v.shape[0] != rows
            or q.shape[0] != rows
        ):
            return None
        if (
            kc.ndim != 3
            or vc.shape != kc.shape
            or not kc.is_contiguous()
            or not vc.is_contiguous()
            or kc.shape[-1] != 256
            or vc.dtype != kc.dtype
            or q.dtype != torch.bfloat16
        ):
            return None
        k = k.reshape(rows, kc.shape[1], 256).to(kc.dtype)
        v = v.reshape(rows, kc.shape[1], 256).to(vc.dtype)
        if (
            k.stride(1) != 256
            or v.stride(1) != 256
            or k.stride(2) != 1
            or v.stride(2) != 1
        ):
            return None
        metadata = self._resolve_metadata(forward_batch)
        if metadata.sequence_lengths.numel() != rows:
            return None
        return self._forward_trtllm_sparse(
            q_3d,
            kc,
            vc,
            layer,
            forward_batch,
            metadata,
            indices.to(torch.int32).contiguous(),
            trtllm_decode,
            new_kv=(k, v, loc, width),
        )

    @staticmethod
    def _resolve_extend_seq_lens_cpu(
        forward_batch, metadata: Optional[QwenSparseAttnMetadata] = None
    ) -> Tuple[List[int], List[int]]:
        def _as_ints(src, limit=None):
            if isinstance(src, torch.Tensor):
                src = (src[:limit] if limit is not None else src).cpu().tolist()
            elif limit is not None:
                src = src[:limit]
            return [int(x) for x in src]

        ext_src = getattr(forward_batch, "extend_seq_lens_cpu", None)
        if ext_src is None:
            ext_src = getattr(forward_batch, "extend_seq_lens", None)
        if ext_src is None:
            raise ValueError(
                "QSA extend requires extend_seq_lens or extend_seq_lens_cpu"
            )
        extend_lens = _as_ints(ext_src)
        num_reqs = len(extend_lens)
        if metadata is not None and num_reqs != metadata.sequence_lengths.numel():
            raise ValueError(
                f"QSA extend request count mismatch: extend_seq_lens={num_reqs}, metadata={metadata.sequence_lengths.numel()}"
            )
        seq_src = getattr(forward_batch, "seq_lens_cpu", None)
        if seq_src is None:
            seq_src = getattr(forward_batch, "seq_lens", None)
        if seq_src is None and metadata is not None:
            seq_src = metadata.sequence_lengths
        if seq_src is None:
            raise ValueError("QSA extend requires seq_lens or seq_lens_cpu")
        sequence_lens = _as_ints(seq_src, num_reqs)
        if len(sequence_lens) != num_reqs:
            raise ValueError(
                f"QSA extend sequence length count mismatch: seq_lens={len(sequence_lens)}, extend_seq_lens={num_reqs}"
            )
        return extend_lens, sequence_lens

    def _get_or_build_flashinfer_prefill_step(
        self,
        forward_batch,
        metadata: QwenSparseAttnMetadata,
        device: torch.device,
        num_valid_rows: int,
        page_size: int,
    ):
        """Hoist per-step FlashInfer QSA prefill metadata once across all QSA layers."""
        key = (device, num_valid_rows, page_size)
        cached = self._flashinfer_prefill_step_cache
        if cached is not None and cached[0]() is forward_batch and cached[1] == key:
            return cached[2]

        extend_lens, sequence_lens = self._resolve_extend_seq_lens_cpu(
            forward_batch, metadata
        )
        num_reqs = len(extend_lens)
        cu_seqlens_q_cpu = torch.tensor([0] + extend_lens, dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        ext_fb = getattr(forward_batch, "extend_seq_lens", None)
        extend_lens_gpu = (
            ext_fb[:num_reqs].to(device=device, dtype=torch.int32)
            if ext_fb is not None
            else torch.tensor(extend_lens, dtype=torch.int32, device=device)
        )
        seq_fb = getattr(forward_batch, "seq_lens", None)
        seq_lens_gpu = (
            seq_fb[:num_reqs].to(device=device, dtype=torch.int32).contiguous()
            if seq_fb is not None
            else torch.tensor(sequence_lens, dtype=torch.int32, device=device)
        )
        prefix_lens_gpu = (seq_lens_gpu - extend_lens_gpu).clamp_min(0)
        cu_seqlens_q = F.pad(
            extend_lens_gpu.cumsum(0, dtype=torch.int32), (1, 0)
        ).contiguous()

        req_indices = forward_batch.req_pool_indices[:num_reqs].long()
        raw_pages = max(1, (max(sequence_lens, default=1) + page_size - 1) // page_size)
        req_to_token = self.req_to_token_pool.req_to_token
        max_avail_pages = req_to_token.shape[1] // page_size
        # Bucket page-table width to 64-page (4096-token) steps for wrapper plan hits.
        bucket_pages = ((raw_pages + 63) // 64) * 64
        num_pages = (
            min(max_avail_pages, bucket_pages)
            if max_avail_pages >= raw_pages
            else raw_pages
        )
        block_table = (
            (
                req_to_token[
                    req_indices, : num_pages * page_size : page_size
                ].clamp_min(0)
                // page_size
            )
            .to(torch.int32)
            .contiguous()
        )
        token_to_req = (
            metadata.token_to_batch_idx[:num_valid_rows]
            .to(device=device, dtype=torch.int32)
            .contiguous()
        )
        t2r_long = token_to_req.long()
        logical_positions = (
            torch.arange(num_valid_rows, device=device, dtype=torch.int32)
            - cu_seqlens_q.index_select(0, t2r_long)
            + prefix_lens_gpu.index_select(0, t2r_long)
        ).contiguous()
        qo_indptr = self._flashinfer_prefill_cache.prepare_qo_indptr(
            cu_seqlens_q_cpu, num_valid_rows, device=device
        )
        skip_zero_partial_tail = all(
            s % self.compress_ratio == 0 for s in sequence_lens
        )
        state = (
            block_table,
            seq_lens_gpu,
            token_to_req,
            logical_positions,
            qo_indptr,
            skip_zero_partial_tail,
        )
        try:
            self._flashinfer_prefill_step_cache = (
                weakref.ref(forward_batch),
                key,
                state,
            )
        except TypeError:
            self._flashinfer_prefill_step_cache = None
        return state

    @staticmethod
    def _finish_output(output, dtype, output_gate):
        if output_gate is None:
            return output.to(dtype)
        return fused_sigmoid_mul(output, output_gate, inplace=output.dtype == dtype)

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch,
        save_kv_cache: bool = True,
        topk_indices: Optional[torch.Tensor] = None,
        output_gate: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        output = self._forward_extend(
            q, k, v, layer, forward_batch, save_kv_cache, topk_indices, **kwargs
        )
        return self._finish_output(output, q.dtype, output_gate)

    def _forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch,
        save_kv_cache: bool = True,
        topk_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if topk_indices is None:
            raise ValueError("QSA sparse attention requires topk_indices")
        if getattr(
            forward_batch, "attn_cp_metadata", None
        ) is not None and is_cp_active(forward_batch):
            return self._forward_extend_cp(
                q, k, v, layer, forward_batch, topk_indices, save_kv_cache
            )
        q_3d = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        num_output_rows = q_3d.shape[0]
        metadata = self.forward_metadata
        layout = None
        if self.qsa_profile is not None and metadata is not None:
            layout = metadata.indexer_metadata.prefill_tp_layout
            if layout is not None and layout.num_kv_groups >= len(
                layout.attention_splits
            ):
                layout = None
        num_valid_rows = (
            metadata.token_to_batch_idx.numel()
            if layout is not None
            else topk_indices.shape[0]
        )
        if num_valid_rows > num_output_rows:
            raise ValueError(
                "QSA top-k rows exceed query rows: "
                f"topk={num_valid_rows}, query={num_output_rows}"
            )
        # DP attention may pad q beyond the indexer's query rows.
        # The kernels see only valid rows; the output is zero-padded to q's row count.
        q_valid = q_3d if num_valid_rows == num_output_rows else q_3d[:num_valid_rows]
        spec_paged = layout is None and self._is_speculative_paged_mode(
            forward_batch.forward_mode
        )
        kv_views, use_fp8_decode = (
            self._resolve_fused_pool_decode_views(q_valid, layer)
            if spec_paged and num_valid_rows > 0
            else (None, None)
        )
        if save_kv_cache:
            if not use_fp8_decode:
                fused_output = self._try_fused_kv_attention(
                    q_3d,
                    k,
                    v,
                    layer,
                    forward_batch,
                    topk_indices,
                    kv_views=kv_views,
                    fp8_decode_supported=use_fp8_decode,
                )
                if fused_output is not None:
                    return fused_output
            self.kv_layers.layer(layer.layer_id).store(
                layer, forward_batch.out_cache_loc, k, v
            )
        q = q_valid
        if num_valid_rows == 0:
            return self._pad_extend_output(
                q.new_empty((0, layer.tp_q_head_num * layer.head_dim)),
                num_output_rows,
            )
        if spec_paged:
            output = self._forward_paged_attention(
                q,
                layer,
                forward_batch,
                topk_indices,
                kv_views=kv_views,
                fp8_decode_supported=use_fp8_decode,
            )
            return self._pad_extend_output(output, num_output_rows)
        if _is_npu or not q.is_cuda:
            metadata = self._resolve_metadata(forward_batch)
            if _is_npu and self._uses_block_indices(topk_indices):
                npu_attention = metadata.npu_attention
                if npu_attention is not None:
                    from sglang.srt.hardware_backend.npu.attention.qsa import (
                        forward_npu_qsa_block_path,
                    )

                    # [NPU QSA block path] Pass block IDs to the FIA/GBSA prefill plan.
                    cache = self.token_to_kv_pool.layer_router.read(layer.layer_id)
                    output = forward_npu_qsa_block_path(
                        q,
                        cache.key(),
                        cache.value(),
                        topk_indices,
                        layer.scaling,
                        npu_attention,
                    )
                    return self._pad_extend_output(output, num_output_rows)
                # Unlike decode, ordinary prefill has no defer_expansion option.
                # Expanding here lets prefill accept either block IDs
                # or token IDs from the indexer.
                topk_indices = expand_qsa_block_indices(
                    topk_indices,
                    forward_batch.positions.flatten()[:num_valid_rows],
                    metadata.indexer_metadata.get_seqlens_expanded(),
                    self.compress_ratio,
                    self.qsa_profile.budget,
                )
            if layout is not None:
                padded_rows = sum(layout.attention_splits)
                if num_valid_rows != padded_rows:
                    q = F.pad(q, (0, 0, 0, 0, 0, padded_rows - num_valid_rows))
                q = qsa_all_to_all(q.contiguous(), layout.attention_splits)

            slots = self._logical_to_physical(
                topk_indices,
                metadata,
                layout.attention_slice if layout is not None else None,
            )
            if layout is not None:
                local_rows = layout.num_kv_groups * layout.rows_per_rank
                if slots.shape[0] != local_rows:
                    padded = slots.new_full((local_rows, slots.shape[1]), -1)
                    padded[: slots.shape[0]].copy_(slots)
                    slots = padded
                # Preserve the per-rank head shape for each SFA invocation.
                q = q.view(-1, local_rows, *q.shape[1:])

            pool = self.token_to_kv_pool
            if _is_npu:
                attention = _npu_sparse_attention
            else:
                attention = qsa_sparse_attention
            kv = pool.layer_router.read(layer.layer_id)
            output = attention(q, kv.key(), kv.value(), slots, layer.scaling)
            if layout is not None:
                output = qsa_all_to_all(output, layout.attention_splits)[
                    :num_valid_rows
                ]
            return self._pad_extend_output(output, num_output_rows)

        topk_indices = topk_indices.to(torch.int32).contiguous()
        if (
            save_kv_cache
            and self._kv_shard_pool is None
            and self._fused_kv_pool_eligible
            and self.req_to_token_pool is not None
            and self._uses_block_indices(topk_indices)
        ):
            pool = self.token_to_kv_pool
            k_buffer = pool.layer_router.read(layer.layer_id).key()
            v_buffer = pool.layer_router.read(layer.layer_id).value()
            page_size = self._get_kv_page_size()
            if (
                q.ndim == 3
                and q.dtype in (torch.bfloat16, torch.float8_e4m3fn)
                and k_buffer.ndim == 3
                and v_buffer.shape == k_buffer.shape
                and v_buffer.dtype == k_buffer.dtype
                and k_buffer.is_contiguous()
                and v_buffer.is_contiguous()
                and k_buffer.shape[0] >= page_size
                and k_buffer.shape[2] == layer.head_dim
                and is_flashinfer_qsa_prefill_supported(
                    kv_dtype=k_buffer.dtype,
                    block_size=self.compress_ratio,
                    block_topk=topk_indices.shape[1],
                    head_dim=layer.head_dim,
                    num_q_heads=layer.tp_q_head_num,
                    num_kv_heads=k_buffer.shape[1],
                    page_size=page_size,
                    q_dtype=q.dtype,
                )
            ):
                (
                    block_table,
                    seq_lens_tensor,
                    token_to_req,
                    logical_positions,
                    qo_indptr,
                    skip_tail,
                ) = self._get_or_build_flashinfer_prefill_step(
                    forward_batch,
                    self._resolve_metadata(forward_batch),
                    q.device,
                    num_valid_rows,
                    page_size,
                )
                output = qsa_sparse_paged_prefill_flashinfer(
                    q,
                    k_buffer,
                    v_buffer,
                    block_table,
                    seq_lens_tensor,
                    topk_indices,
                    token_to_req,
                    logical_positions,
                    page_size=page_size,
                    block_size=self.compress_ratio,
                    scale=layer.scaling,
                    qo_indptr=qo_indptr,
                    prefill_cache=self._flashinfer_prefill_cache,
                    skip_zero_partial_tail=skip_tail,
                )
                return self._pad_extend_output(output, num_output_rows)

        extend_lens, sequence_lens = self._resolve_extend_seq_lens_cpu(forward_batch)
        prefix_lens = [
            sequence_lens[i] - extend_lens[i] for i in range(len(extend_lens))
        ]
        cu_seqlens_q = F.pad(
            forward_batch.extend_seq_lens.to(q.device, dtype=torch.int32).cumsum(
                0, dtype=torch.int32
            ),
            (1, 0),
        ).contiguous()
        fp4_kv = self._fp4_kv(layer.layer_id)
        if fp4_kv is not None and not save_kv_cache:
            raise NotImplementedError("FP4 QSA KV is read back from the cache")
        if self._uses_block_indices(topk_indices):
            metadata = self._resolve_metadata(forward_batch)
            token_to_req = metadata.token_to_batch_idx[:num_valid_rows].long()
            seq_lens_tensor = torch.tensor(
                sequence_lens, dtype=torch.int32, device=q.device
            )
            prefix_lens_tensor = torch.tensor(
                prefix_lens, dtype=torch.int32, device=q.device
            )
            logical_positions = (
                torch.arange(num_valid_rows, device=q.device, dtype=torch.int32)
                - cu_seqlens_q.index_select(0, token_to_req)
                + prefix_lens_tensor.index_select(0, token_to_req)
            )
            row_seq_lens = seq_lens_tensor.index_select(0, token_to_req)
            topk_indices = expand_qsa_block_indices(
                topk_indices,
                logical_positions,
                row_seq_lens,
                self.compress_ratio,
                self.qsa_profile.budget,
            )
        max_seqlen = max(sequence_lens, default=1)
        has_prefix = any(prefix_lens)
        # Only a fresh, unpadded SM120 prefill of more than 512 rows takes the kernel.
        is_fresh_unpadded = (
            not has_prefix
            and _sm120_fp4_sparse_decode()
            and q.shape[0] > 512
            and sum(extend_lens) == q.shape[0]
        )
        if not has_prefix and fp4_kv is None:
            q_contig = q.contiguous()
            k_valid = k[:num_valid_rows].contiguous()
            v_valid = v[:num_valid_rows].contiguous()
            output = None
            if is_fresh_unpadded:
                from sglang.kernels.ops.attention.sparse_gqa_prefill_sm120 import (
                    can_use_sparse_gqa_prefill_sm120,
                    sparse_gqa_prefill_sm120,
                )
                from sglang.srt.batch_invariant_ops import (
                    is_batch_invariant_mode_enabled,
                )

                if (
                    not is_batch_invariant_mode_enabled()
                    and can_use_sparse_gqa_prefill_sm120(
                        q_contig,
                        k_valid,
                        v_valid,
                        max_seqlen,
                        topk_indices,
                        cu_seqlens_q,
                    )
                ):
                    output = sparse_gqa_prefill_sm120(
                        q_contig,
                        k_valid,
                        v_valid,
                        max_seqlen,
                        topk_indices,
                        cu_seqlens_q,
                        layer.scaling,
                    )
            if output is None:
                output = sparse_gqa_fwd_interface_triton(
                    q_contig,
                    k_valid,
                    v_valid,
                    max_seqlen,
                    topk_indices,
                    cu_seqlens_q,
                    layer.scaling,
                )
            return self._pad_extend_output(output, num_output_rows)

        # Current-chunk K/V has already been committed to the cache above.
        pool = self.token_to_kv_pool
        batch_size = len(sequence_lens)
        max_q = max(extend_lens, default=1)
        metadata = self.forward_metadata
        if (
            metadata is not None
            and getattr(metadata, "sequence_lengths", None) is not None
            and metadata.sequence_lengths.shape[0] >= batch_size
        ):
            sequence_lens_tensor = metadata.sequence_lengths[:batch_size].to(
                device=q.device, dtype=torch.int32
            )
        elif (
            getattr(forward_batch, "seq_lens", None) is not None
            and forward_batch.seq_lens.shape[0] >= batch_size
        ):
            sequence_lens_tensor = forward_batch.seq_lens[:batch_size].to(
                device=q.device, dtype=torch.int32
            )
        else:
            sequence_lens_tensor = torch.tensor(
                sequence_lens, dtype=torch.int32, device=q.device
            )
        if save_kv_cache and fp4_kv is None:
            # Every selected token, prefix or new, is in the pool now, so read
            # it in place instead of packing each request's whole context per
            # layer.
            kv_layer = pool.layer_router.read(layer.layer_id)
            if self._kv_shard_pool is not None:
                slot_table = self._resolve_metadata(forward_batch).kv_shard_slot_table[
                    :batch_size
                ]
            elif (
                metadata is not None
                and metadata.token_slot_table is not None
                and metadata.token_slot_table.device == q.device
                and metadata.token_slot_table.shape[0] >= batch_size
                and metadata.token_slot_table.shape[1] >= max_seqlen
            ):
                slot_table = metadata.token_slot_table[:batch_size]
            else:
                slot_table = self.req_to_token_pool.req_to_token[
                    forward_batch.req_pool_indices, :max_seqlen
                ]
            if slot_table.stride(-1) != 1:
                slot_table = slot_table.contiguous()
            output = sparse_gqa_paged_prefill_triton(
                q.contiguous(),
                kv_layer.key(),
                kv_layer.value(),
                slot_table,
                topk_indices,
                cu_seqlens_q,
                sequence_lens_tensor,
                layer.scaling,
                max_q=max_q,
            )
            return self._pad_extend_output(output, num_output_rows)

        cu_seqlens_k = F.pad(sequence_lens_tensor.cumsum(0), (1, 0)).contiguous()
        req_to_token = self.req_to_token_pool.req_to_token
        req_indices = forward_batch.req_pool_indices
        if self._kv_shard_pool is not None:
            # The getters return the KV-shard scratch; address it by batch row.
            req_to_token = self._resolve_metadata(forward_batch).kv_shard_slot_table
            req_indices = torch.arange(
                req_to_token.shape[0], dtype=req_indices.dtype, device=q.device
            )
        if fp4_kv is None:
            k_cache = pool.layer_router.read(layer.layer_id).key()
            v_cache = pool.layer_router.read(layer.layer_id).value()
            kv_scales = (None, None)
        else:
            k_cache, v_cache, kv_scales = fp4_kv
        packed_k, packed_v = pack_qsa_prefill_kv(
            k=k_cache,
            v=v_cache,
            req_to_token=req_to_token,
            req_indices=req_indices,
            cu_k=cu_seqlens_k,
            total_k=sum(sequence_lens),
            max_k=max_seqlen,
            output_dtype=q.dtype,
            k_scales=kv_scales[0],
            v_scales=kv_scales[1],
        )
        q_contig = q.contiguous()
        output = None
        if is_fresh_unpadded:
            from sglang.kernels.ops.attention.sparse_gqa_prefill_sm120 import (
                can_use_sparse_gqa_prefill_sm120,
                sparse_gqa_prefill_sm120,
            )
            from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

            if (
                not is_batch_invariant_mode_enabled()
                and can_use_sparse_gqa_prefill_sm120(
                    q_contig,
                    packed_k,
                    packed_v,
                    max_seqlen,
                    topk_indices,
                    cu_seqlens_q,
                )
            ):
                output = sparse_gqa_prefill_sm120(
                    q_contig,
                    packed_k,
                    packed_v,
                    max_seqlen,
                    topk_indices,
                    cu_seqlens_q,
                    layer.scaling,
                )
        if output is None:
            output = sparse_gqa_fwd_interface_triton_ck(
                q_contig,
                packed_k,
                packed_v,
                topk_indices,
                cu_seqlens_q,
                cu_seqlens_k,
                sequence_lens_tensor,
                layer.scaling,
                max_q=max_q,
            )
        return self._pad_extend_output(output, num_output_rows)

    def prefetch_cp_kv(self, layer, k: torch.Tensor, v: torch.Tensor, forward_batch):
        """Run ``layer``'s prefill-CP K/V gather on a side stream; the layer's
        forward_extend then joins it instead of gathering inline.

        Call it before the CP indexer on every rank, so the K/V gather precedes
        the index-key gather on the CP group. ``k``/``v``
        must be the tensors later passed to the layer's attention, unmodified:
        the side stream reads them until that join. Stream waits in both
        directions around the gathered K/V's reads replace record_stream."""
        assert self._cp_kv_pending is None, "unjoined QSA CP K/V prefetch"
        stream = get_stream("qsa_cp_kv")
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            k_full, v_full = _gather_cp_kv(layer, k, v, forward_batch)
        self._cp_kv_pending = (layer.layer_id, k_full, v_full)

    def _forward_extend_cp(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch,
        topk_indices: torch.Tensor,
        save_kv_cache: bool,
    ) -> torch.Tensor:
        """Prefill CP: this rank holds the query rows of its two zigzag blocks
        (all heads) and the K/V of the same rows. All-gather new K/V into global
        token order (also written to the KV pool so decode sees every token),
        prepend each request's cached prefix from the replicated local KV pool
        (or the KV-shard scratch), then run the chunk-prefill sparse kernel
        with one entry per zigzag block: q rows are contiguous per block,
        ``kv_lens`` is the block's absolute end position (bottom-right causal),
        ``cu_k`` is the request's base row in the packed full K/V, and
        ``topk_indices`` are per-request logical positions exactly as in the
        non-CP path."""
        strategy = get_cp_strategy()
        if strategy is None or strategy.kind != ContextParallelStrategyKind.ZIGZAG:
            strategy_name = strategy.name if strategy is not None else "none"
            raise NotImplementedError(
                "QSA prefill CP only supports the zigzag strategy; "
                f"got {strategy_name}."
            )
        meta = forward_batch.attn_cp_metadata
        q = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        num_output_rows = q.shape[0]
        pending, self._cp_kv_pending = self._cp_kv_pending, None
        if pending is not None:
            torch.cuda.current_stream().wait_stream(get_stream("qsa_cp_kv"))
            layer_id, k_full, v_full = pending
            assert layer_id == layer.layer_id, "unjoined QSA CP K/V prefetch"
        else:
            k_full, v_full = _gather_cp_kv(layer, k, v, forward_batch)
        metadata = self._resolve_metadata(forward_batch)
        if save_kv_cache:
            # out_cache_loc was trimmed to the full extend token count by
            # prepare_cp_forward; write all new tokens on every rank.
            self.kv_layers.layer(layer.layer_id).store(
                layer, forward_batch.out_cache_loc, k_full, v_full
            )
        num_local_rows = int(meta.total_q_prev_tokens + meta.total_q_next_tokens)
        q = q[:num_local_rows].contiguous()
        indices = topk_indices[:num_local_rows].to(torch.int32).contiguous()
        seq_lens = [int(x) for x in forward_batch.seq_lens_cpu[: meta.bs]]
        extend_lens = [int(x) for x in forward_batch.extend_seq_lens_cpu[: meta.bs]]
        prefix_lens = [seq - extend for seq, extend in zip(seq_lens, extend_lens)]
        # Both cached-prefix paths read the pool getters, which expose the
        # shard scratch during a sharded extend. Address it by scratch row.
        slot_table = (
            metadata.token_slot_table
            if self._kv_shard_pool is None
            else metadata.kv_shard_slot_table
        )
        if any(prefix_lens) and save_kv_cache and q.is_cuda:
            # Every selected token, prefix or new, is in the pool now (the
            # gathered new K/V was just written), so read it in place instead of
            # packing each request's whole context per layer.
            pool = self.token_to_kv_pool
            output = sparse_gqa_paged_prefill_triton(
                q,
                pool.layer_router.read(layer.layer_id).key(),
                pool.layer_router.read(layer.layer_id).value(),
                slot_table[: meta.bs],
                indices,
                meta.cu_seqlens_q_combined_tensor,
                meta.kv_len_combined_tensor,
                layer.scaling,
                max_q=meta.max_seqlen_q_combined,
            )
            if pending is not None:
                # Keep the prefetched K/V alive through the cache write above.
                get_stream("qsa_cp_kv").wait_stream(torch.cuda.current_stream())
            return self._pad_extend_output(output, num_output_rows)
        if any(prefix_lens):
            # The all-gather contains only new tokens. Prefix K/V is already
            # replicated on each CP rank (or assembled in the KV-shard
            # scratch); pack prefix + new tokens per request so absolute
            # logical top-k indices address the full context.
            pool = self.token_to_kv_pool
            k_buffer = pool.layer_router.read(layer.layer_id).key()
            v_buffer = pool.layer_router.read(layer.layer_id).value()
            # Row i holds request i's slots, translated to the shard scratch
            # when needed. Indexing by row avoids a device sync on
            # req_pool_indices in every layer.
            k_parts, v_parts = [], []
            extend_start = 0
            for row, (prefix_len, extend_len) in enumerate(
                zip(prefix_lens, extend_lens)
            ):
                if prefix_len:
                    slots = slot_table[row, :prefix_len].long()
                    # QSA stores K/V without scales; casting also supports an
                    # FP8 prefix alongside the unquantized new tokens.
                    k_parts.append(k_buffer.index_select(0, slots).to(k_full.dtype))
                    v_parts.append(v_buffer.index_select(0, slots).to(v_full.dtype))
                extend_end = extend_start + extend_len
                k_parts.append(k_full[extend_start:extend_end])
                v_parts.append(v_full[extend_start:extend_end])
                extend_start = extend_end
            # Use gathered new K/V even when save_kv_cache=False; those rows
            # need not have been written to the cache by the caller.
            k_full, v_full = torch.cat(k_parts), torch.cat(v_parts)
        # one entry per (request, prev block) then per (request, next block);
        # the kernel reads cu_k[e] as the request's K base row only.
        # Built on device: a host list -> device copy would sync every layer.
        device_seq_lens = metadata.sequence_lengths[: meta.bs]
        k_base = torch.cumsum(device_seq_lens, 0, dtype=torch.int32) - device_seq_lens
        cu_k = torch.cat([k_base, k_base])
        output = sparse_gqa_fwd_interface_triton_ck(
            q,
            k_full,
            v_full,
            indices,
            meta.cu_seqlens_q_combined_tensor,
            cu_k,
            meta.kv_len_combined_tensor,
            layer.scaling,
            max_q=meta.max_seqlen_q_combined,
        )
        if pending is not None:
            # The gathered K/V live in the side stream's pool; order their
            # release there (unmap, cudaFreeAsync) after this stream's reads.
            get_stream("qsa_cp_kv").wait_stream(torch.cuda.current_stream())
        return self._pad_extend_output(output, num_output_rows)

    @staticmethod
    def _pad_extend_output(output: torch.Tensor, num_rows: int) -> torch.Tensor:
        if output.ndim != 2:
            output = output.reshape(output.shape[0], math.prod(output.shape[1:]))
        if output.shape[0] == num_rows:
            return output
        if output.shape[0] > num_rows:
            raise ValueError(
                "QSA attention output rows exceed padded query rows: "
                f"output={output.shape[0]}, query={num_rows}"
            )
        padded = output.new_zeros((num_rows, output.shape[1]))
        padded[: output.shape[0]].copy_(output)
        return padded

    def _get_fa2_scratch(
        self,
        capacity: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        in_graph: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (num_kv_heads, head_dim, dtype, device)
        buffers = self._fa2_scratch.get(key)
        if buffers is None or buffers[0].shape[0] < capacity:
            shape = (capacity, num_kv_heads, head_dim)
            # Zeroed once: a row is packed only up to its last visible page, so
            # bytes past it are never written and must not be NaN garbage.
            buffers = (
                torch.zeros(shape, dtype=dtype, device=device),
                torch.zeros(shape, dtype=dtype, device=device),
            )
            self._fa2_scratch[key] = buffers
        if in_graph:
            self._fa2_graph_scratch[buffers[0].data_ptr()] = buffers
        return buffers[0][:capacity], buffers[1][:capacity]

    def _get_trtllm_sparse_tables(self, batch, pages_per_row, page, device):
        key = (batch, pages_per_row, device)
        cached = self._trtllm_sparse_tables.get(key)
        if cached is None:
            stride = pages_per_row * page
            cu = torch.arange(batch + 1, dtype=torch.int32, device=device) * stride
            block_tables = (
                torch.arange(batch, dtype=torch.int32, device=device)[:, None]
                * pages_per_row
                + torch.arange(pages_per_row, dtype=torch.int32, device=device)[None, :]
            ).contiguous()
            cached = (cu, block_tables)
            self._trtllm_sparse_tables[key] = cached
        return cached

    def _forward_trtllm_sparse(
        self,
        q: torch.Tensor,
        k_buffer: torch.Tensor,
        v_buffer: torch.Tensor,
        layer,
        forward_batch,
        metadata,
        topk_indices: torch.Tensor,
        trtllm_decode,
        new_kv=None,
        kv_scales=None,
    ) -> torch.Tensor:
        """Pack selected KV at page-aligned row strides for FlashInfer's paged decode,
        driven by a static arange block table and the per-row valid counts."""
        batch, topk = topk_indices.shape
        compress_ratio = (
            self.compress_ratio if self._uses_block_indices(topk_indices) else 1
        )
        topk = topk * compress_ratio + compress_ratio - 1
        page = _TRTLLM_SPARSE_PAGE_SIZE
        pages_per_row = (topk + page - 1) // page
        stride = pages_per_row * page
        device = q.device
        sequence_lens = metadata.sequence_lengths
        if metadata.is_cuda_graph:
            valid_counts = metadata.topk_valid_counts
            if valid_counts is None:
                raise RuntimeError("QSA CUDA graph metadata is incomplete")
        else:
            valid_counts = torch.empty(batch, dtype=torch.int32, device=device)
        cu_strided, block_tables = self._get_trtllm_sparse_tables(
            batch, pages_per_row, page, device
        )
        capacity_rows = self._cuda_graph_max_tokens if metadata.is_cuda_graph else batch
        # TRTLLM-gen takes BF16 q with FP8-E4M3 KV, so an FP8 pool stays FP8 here;
        # validated on SM10x only, SM120 keeps the BF16 scratch.
        packed_dtype = (
            k_buffer.dtype
            if k_buffer.dtype == torch.float8_e4m3fn and is_sm100_supported()
            else q.dtype
        )
        num_kv_heads = k_buffer.shape[1]
        head_dim = k_buffer.shape[2] * (1 if kv_scales is None else 2)
        native_fp4 = kv_scales is not None and is_sm100_supported()
        row_requests = metadata.row_req_pool_indices
        if row_requests is None:
            row_requests = forward_batch.req_pool_indices
        scratch_rows = max(capacity_rows, batch) * stride
        if native_fp4:
            packed_k, packed_v = self._get_fa2_scratch(
                scratch_rows,
                num_kv_heads,
                head_dim // 2,
                torch.uint8,
                device,
                in_graph=metadata.is_cuda_graph,
            )
            packed_k_scales, packed_v_scales = self._get_fa2_scratch(
                scratch_rows,
                num_kv_heads,
                head_dim // 16,
                torch.uint8,
                device,
                in_graph=metadata.is_cuda_graph,
            )
        else:
            packed_k, packed_v = self._get_fa2_scratch(
                scratch_rows,
                num_kv_heads,
                head_dim,
                packed_dtype,
                device,
                in_graph=metadata.is_cuda_graph,
            )
        if native_fp4:
            assert new_kv is None
            query = torch.empty(q.shape, dtype=torch.float8_e4m3fn, device=device)
            qwen_sparse_fp4_kv_gather_paged_triton(
                k_buffer,
                v_buffer,
                kv_scales[0],
                kv_scales[1],
                self.req_to_token_pool.req_to_token,
                row_requests,
                topk_indices,
                sequence_lens,
                packed_k,
                packed_v,
                packed_k_scales,
                packed_v_scales,
                q,
                query,
                valid_counts,
                batch,
                topk,
                stride,
                page,
            )
        elif new_kv is not None:
            k, v, loc, width = new_kv
            fused_kv_prepare(
                k_buffer,
                v_buffer,
                k,
                v,
                loc,
                self.req_to_token_pool.req_to_token,
                row_requests,
                topk_indices,
                sequence_lens,
                valid_counts,
                packed_k[: batch * stride],
                packed_v[: batch * stride],
                width,
                compress_ratio=compress_ratio,
                chain_positions=True,
                query_positions=(
                    metadata.indexer_metadata.decode_logical_positions
                    if compress_ratio > 1
                    else None
                ),
                # trtllm_decode reads each row only up to valid_counts.
                visible_page_size=page,
            )
        else:
            qwen_sparse_valid_counts_triton(
                sequence_lens, topk_indices, valid_counts, batch, topk
            )
            qwen_sparse_kv_extraction_compact_triton(
                k_buffer,
                v_buffer,
                self.req_to_token_pool.req_to_token,
                row_requests,
                topk_indices,
                sequence_lens,
                cu_strided,
                packed_k,
                packed_v,
                batch,
                topk,
                zero_fill_cols=stride,
                k_scales=None if kv_scales is None else kv_scales[0],
                v_scales=None if kv_scales is None else kv_scales[1],
            )
        if native_fp4:

            def paged(packed):
                return packed[: batch * stride].view(
                    -1, num_kv_heads, page, packed.shape[-1]
                )

            kc, vc = paged(packed_k), paged(packed_v)
            kv_cache_sf = (
                paged(packed_k_scales).view(torch.float8_e4m3fn),
                paged(packed_v_scales).view(torch.float8_e4m3fn),
            )
        else:
            kc = (
                packed_k[: batch * stride]
                .view(-1, page, num_kv_heads, head_dim)
                .permute(0, 2, 1, 3)
            )
            vc = (
                packed_v[: batch * stride]
                .view(-1, page, num_kv_heads, head_dim)
                .permute(0, 2, 1, 3)
            )
            kv_cache_sf = None
            query = q.contiguous()
        if self._trtllm_workspace is None:
            self._trtllm_workspace = torch.zeros(
                128 * 1024 * 1024, dtype=torch.uint8, device=device
            )
        from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

        key = (batch, q.shape[1], device)
        if key not in self._trtllm_counters:
            size = get_trtllm_gen_multi_ctas_kv_counter_bytes(
                batch,
                q.shape[1],
                torch.cuda.get_device_properties(device).multi_processor_count,
            )
            self._trtllm_counters[key] = torch.zeros(
                size, dtype=torch.uint8, device=device
            )
        output = trtllm_decode(
            query=query,
            kv_cache=(kc, vc),
            workspace_buffer=self._trtllm_workspace,
            block_tables=block_tables,
            seq_lens=valid_counts,
            max_seq_len=stride,
            bmm1_scale=layer.scaling,
            bmm2_scale=1.0,
            out_dtype=torch.float8_e4m3fn if native_fp4 else None,
            kv_cache_sf=kv_cache_sf,
            multi_ctas_kv_counter_buffer=self._trtllm_counters[key],
        )
        return output.reshape(q.shape[0], -1)

    def _forward_flydsl_fused_sparse(
        self,
        flydsl_decode,
        q: torch.Tensor,
        k_buffer: torch.Tensor,
        v_buffer: torch.Tensor,
        layer,
        forward_batch,
        metadata,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        """gfx950 sparse decode straight from the pool: no gather, KV split across CTAs.

        Each query row is its own length-one sequence, so speculative verify rows
        need nothing extra.
        """
        batch, topk = topk_indices.shape
        num_kv_heads = k_buffer.shape[1]
        num_splits = flydsl_decode.recommended_num_splits(
            batch, num_kv_heads, topk, q.device
        )
        workspace = self._get_flydsl_decode_workspace(
            flydsl_decode,
            batch * q.shape[1] * num_splits,
            q.shape[1],
            num_kv_heads,
            k_buffer.shape[2],
            topk,
            q.device,
        )
        output = flydsl_decode.flydsl_qsa_sparse_decode(
            q.contiguous(),
            k_buffer,
            v_buffer,
            self.req_to_token_pool.req_to_token,
            (
                metadata.row_req_pool_indices
                if metadata.row_req_pool_indices is not None
                else forward_batch.req_pool_indices
            ),
            topk_indices,
            metadata.sequence_lengths,
            layer.scaling,
            num_splits=num_splits,
            workspace=workspace,
        )
        return output.reshape(q.shape[0], -1)

    def _get_flydsl_decode_workspace(
        self, flydsl_decode, partials, num_q_heads, num_kv_heads, head_dim, topk, device
    ):
        # Sized once for every captured batch: graphs keep raw pointers to it, so
        # it is never reallocated. A larger eager batch gets a per-call workspace.
        if self._flydsl_decode_workspace is None:
            capacity = max(
                partials,
                flydsl_decode.workspace_partials(
                    self._cuda_graph_max_tokens, num_q_heads, num_kv_heads, topk, device
                ),
            )
            self._flydsl_decode_workspace = (
                torch.empty(capacity, dtype=torch.float32, device=device),
                torch.empty(capacity, dtype=torch.float32, device=device),
                torch.empty(capacity * head_dim, dtype=torch.float32, device=device),
            )
        if self._flydsl_decode_workspace[0].numel() < partials:
            return None
        return self._flydsl_decode_workspace

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch,
        save_kv_cache: bool = True,
        topk_indices: Optional[torch.Tensor] = None,
        output_gate: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        output = self._forward_decode(
            q, k, v, layer, forward_batch, save_kv_cache, topk_indices, **kwargs
        )
        return self._finish_output(output, q.dtype, output_gate)

    def _forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch,
        save_kv_cache: bool = True,
        topk_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if topk_indices is None:
            raise ValueError("QSA sparse attention requires topk_indices")
        q_3d = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        kv_views, use_fp8_decode = self._resolve_fused_pool_decode_views(q_3d, layer)
        if save_kv_cache:
            if not use_fp8_decode:
                fused_output = self._try_fused_kv_attention(
                    q_3d,
                    k,
                    v,
                    layer,
                    forward_batch,
                    topk_indices,
                    kv_views=kv_views,
                    fp8_decode_supported=use_fp8_decode,
                )
                if fused_output is not None:
                    return fused_output
            self.kv_layers.layer(layer.layer_id).store(
                layer, forward_batch.out_cache_loc, k, v
            )
        return self._forward_paged_attention(
            q_3d,
            layer,
            forward_batch,
            topk_indices,
            kv_views=kv_views,
            fp8_decode_supported=use_fp8_decode,
        )

    def _get_fp8_decode_workspace(
        self,
        num_rows: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        selection_width: int,
        device: torch.device,
    ) -> Optional[QSAFP8DecodeWorkspace]:
        if selection_width <= 0:
            return None
        max_slot_cols = ((selection_width + 63) // 64) * 64
        key = (num_q_heads, num_kv_heads, head_dim, device)
        capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        ws = self._fp8_decode_workspaces.get(key)
        needs_alloc = (
            ws is None or num_rows > ws.max_rows or max_slot_cols > ws.max_slot_cols
        )
        if needs_alloc:
            if capturing:
                return None
            capacity = max(
                num_rows,
                self._cuda_graph_max_tokens,
                ws.max_rows if ws is not None else 0,
            )
            slot_cols = max(max_slot_cols, ws.max_slot_cols if ws is not None else 0)
            ws = QSAFP8DecodeWorkspace(
                max_rows=capacity,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                max_slot_cols=slot_cols,
                device=device,
            )
            self._fp8_decode_workspaces[key] = ws
        if capturing:
            self._fp8_graph_workspaces[id(ws)] = ws
        return ws

    def _forward_paged_attention(
        self,
        q: torch.Tensor,
        layer,
        forward_batch,
        topk_indices: torch.Tensor,
        *,
        kv_views: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        fp8_decode_supported: Optional[bool] = None,
    ) -> torch.Tensor:
        if kv_views is not None:
            k_buffer, v_buffer = kv_views
            kv_scales = None
        else:
            layer_kv = self.token_to_kv_pool.layer_router.read(layer.layer_id)
            fp4_kv = self._fp4_kv(layer.layer_id, layer_kv)
            if fp4_kv is None:
                k_buffer = layer_kv.key()
                v_buffer = layer_kv.value()
                kv_scales = None
            else:
                k_buffer, v_buffer, kv_scales = fp4_kv
        metadata = self._resolve_metadata(forward_batch)
        if fp8_decode_supported is None:
            fp8_decode_supported = kv_scales is None and is_qsa_fp8_decode_supported(
                q, k_buffer, v_buffer
            )
        if fp8_decode_supported:
            is_blk = self._uses_block_indices(topk_indices)
            token_topk = (
                self.qsa_profile.budget
                if self.qsa_profile is not None
                else topk_indices.shape[1] * self.compress_ratio
            )
            selection_width = (
                token_topk + self.compress_ratio - 1
                if is_blk
                else int(topk_indices.shape[1])
            )
            workspace = self._get_fp8_decode_workspace(
                q.shape[0],
                q.shape[1],
                k_buffer.shape[1],
                k_buffer.shape[2],
                selection_width,
                q.device,
            )
            row_requests = (
                metadata.row_req_pool_indices
                if metadata.row_req_pool_indices is not None
                else forward_batch.req_pool_indices
            )
            output = qsa_sparse_fp8_decode_sm100(
                q,
                k_buffer,
                v_buffer,
                self.req_to_token_pool.req_to_token,
                row_requests,
                topk_indices,
                metadata.sequence_lengths,
                layer.scaling,
                is_block_indices=is_blk,
                compress_ratio=self.compress_ratio,
                token_topk=token_topk,
                query_positions=(
                    metadata.indexer_metadata.decode_logical_positions
                    if is_blk
                    else None
                ),
                # QSA stores K/V unscaled across all paths.
                k_scale=1.0,
                v_scale=1.0,
                workspace=workspace,
            )
            return output.reshape(q.shape[0], -1)

        if (
            _is_npu
            and self._uses_block_indices(topk_indices)
            and metadata.npu_attention is not None
        ):
            from sglang.srt.hardware_backend.npu.attention.qsa import (
                forward_npu_qsa_block_path,
            )

            # [NPU QSA block path] GBSA reads block IDs directly for decode and verify.
            return forward_npu_qsa_block_path(
                q,
                k_buffer,
                v_buffer,
                topk_indices,
                layer.scaling,
                metadata.npu_attention,
            ).flatten(1)
        topk_indices = self._expand_block_indices(topk_indices, metadata)
        if _is_npu or not q.is_cuda:
            slots = self._logical_to_physical(topk_indices, metadata)
            if _is_npu:
                attention = _npu_sparse_attention
            else:
                attention = qsa_sparse_attention
            output = attention(q, k_buffer, v_buffer, slots, layer.scaling)
            return output.reshape(q.shape[0], -1)

        topk_indices = topk_indices.to(torch.int32).contiguous()
        if (
            _sm120_fp4_sparse_decode()
            # One request's rows (a decode token or its verify tokens); larger
            # batches keep the shared paths below.
            and q.shape[0] <= sm120_qwen_request_rows()
            and q.dtype == torch.bfloat16
            # FP4 pools are token-major; a BF16 pool may also be HND [pages, heads, page, D].
            and (k_buffer.dim() == 3 or (kv_scales is None and k_buffer.dim() == 4))
            and (
                kv_scales is not None
                or (k_buffer.dtype == torch.bfloat16 and k_buffer.shape[-1] == 256)
            )
        ):
            from sglang.kernels.ops.attention.qsa_fp4_sparse_decode import (
                qsa_fp4_sparse_decode,
            )
            from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

            row_requests = metadata.row_req_pool_indices
            if row_requests is None:
                row_requests = forward_batch.req_pool_indices
            output = qsa_fp4_sparse_decode(
                q.contiguous(),
                k_buffer,
                v_buffer,
                None if kv_scales is None else kv_scales[0],
                None if kv_scales is None else kv_scales[1],
                self.req_to_token_pool.req_to_token,
                row_requests,
                topk_indices,
                metadata.sequence_lengths,
                layer.scaling,
                batch_invariant=is_batch_invariant_mode_enabled(),
            )
            return output.reshape(q.shape[0], -1)
        trtllm_decode = _resolve_trtllm_sparse_decode()
        if trtllm_decode is not None:
            logger.info_once("QSA sparse decode runs on trtllm-gen paged decode")
            return self._forward_trtllm_sparse(
                q,
                k_buffer,
                v_buffer,
                layer,
                forward_batch,
                metadata,
                topk_indices,
                trtllm_decode,
                kv_scales=kv_scales,
            )

        flydsl_decode = _resolve_flydsl_sparse_decode()
        if (
            kv_scales is None
            and flydsl_decode is not None
            and flydsl_decode.can_use_flydsl_qsa_sparse_decode(q, k_buffer, v_buffer)
        ):
            logger.info_once("QSA sparse decode runs on FlyDSL fused decode")
            return self._forward_flydsl_fused_sparse(
                flydsl_decode,
                q,
                k_buffer,
                v_buffer,
                layer,
                forward_batch,
                metadata,
                topk_indices,
            )

        row_req_pool_indices = (
            metadata.row_req_pool_indices
            if metadata.row_req_pool_indices is not None
            else forward_batch.req_pool_indices
        )
        if is_hip():
            output = sparse_gqa_decode_splitk_triton(
                q.contiguous(),
                k_buffer,
                v_buffer,
                self.req_to_token_pool.req_to_token,
                row_req_pool_indices,
                topk_indices,
                metadata.sequence_lengths,
                layer.scaling,
            )
            return output.reshape(q.shape[0], -1)

        fa3_decode = _resolve_fa3_sparse_decode()
        if (
            fa3_decode is not None
            and k_buffer.dtype == torch.bfloat16
            and q.dtype == torch.bfloat16
            and q.shape[0] == topk_indices.shape[0]
        ):
            logger.info_once(
                "QSA sparse decode runs on FA3 paged decode over the KV pool"
            )
            return self._forward_fa3_paged(
                fa3_decode,
                q,
                k_buffer,
                v_buffer,
                layer,
                forward_batch,
                metadata,
                topk_indices,
            )

        logger.info_once("QSA sparse decode runs on the packed K/V fallback")
        batch, topk = topk_indices.shape
        sequence_lens = metadata.sequence_lengths
        if metadata.is_cuda_graph:
            valid_counts = metadata.topk_valid_counts
            cu_seqlens_k = metadata.fa2_cu_seqlens_k
            cu_seqlens_q = metadata.fa2_cu_seqlens_q
            if valid_counts is None or cu_seqlens_k is None or cu_seqlens_q is None:
                raise RuntimeError("QSA CUDA graph FA2 metadata is incomplete")
        else:
            valid_counts = torch.empty(batch, dtype=torch.int32, device=q.device)
            cu_seqlens_k = torch.empty(batch + 1, dtype=torch.int32, device=q.device)
            cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32, device=q.device)
        qwen_sparse_fa2_cu_seqlens_triton(
            sequence_lens,
            topk_indices,
            valid_counts,
            cu_seqlens_k,
            batch,
            topk,
        )
        scratch_capacity = (
            self._cuda_graph_max_tokens * topk
            if metadata.is_cuda_graph
            else batch * topk
        )
        packed_k, packed_v = self._get_fa2_scratch(
            scratch_capacity,
            k_buffer.shape[1],
            k_buffer.shape[2] * (1 if kv_scales is None else 2),
            q.dtype,
            k_buffer.device,
            in_graph=metadata.is_cuda_graph,
        )
        qwen_sparse_kv_extraction_compact_triton(
            k_buffer,
            v_buffer,
            self.req_to_token_pool.req_to_token,
            row_req_pool_indices,
            topk_indices,
            sequence_lens,
            cu_seqlens_k,
            packed_k,
            packed_v,
            batch,
            topk,
            k_scales=None if kv_scales is None else kv_scales[0],
            v_scales=None if kv_scales is None else kv_scales[1],
        )
        if _use_triton_packed_decode(q.device):
            relative_indices = torch.arange(
                topk, dtype=torch.int32, device=q.device
            ).expand(batch, -1)
            relative_indices = relative_indices.masked_fill(
                relative_indices >= valid_counts[:, None], -1
            ).contiguous()
            output = sparse_gqa_packed_decode_triton(
                q.contiguous(),
                packed_k,
                packed_v,
                relative_indices,
                cu_seqlens_q,
                cu_seqlens_k,
                valid_counts,
                layer.scaling,
            )
            return output.reshape(q.shape[0], -1)

        flash_attn_varlen_func = _resolve_flash_attn_varlen_func()
        output = flash_attn_varlen_func(
            q=q,
            k=packed_k,
            v=packed_v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=1,
            max_seqlen_k=topk,
            softmax_scale=layer.scaling,
            causal=True,
        )
        return output.reshape(q.shape[0], -1)

    def _get_fa3_page_table(self, rows: int, topk: int, device) -> torch.Tensor:
        # The cached table covers the largest CUDA-graph batch, whose replays keep
        # its pointer; a larger batch gets a per-call table.
        width = -(-topk // _FA3_PAGE_TABLE_ALIGN) * _FA3_PAGE_TABLE_ALIGN
        table = self._fa3_page_tables.get(width)
        if table is None:
            # No zero fill: the page-table kernel writes every column of its rows.
            table = torch.empty(
                (max(self._cuda_graph_max_tokens, rows), width),
                dtype=torch.int32,
                device=device,
            )
            self._fa3_page_tables[width] = table
        if table.shape[0] < rows:
            return torch.empty((rows, width), dtype=torch.int32, device=device)
        return table[:rows]

    def _forward_fa3_paged(
        self,
        fa3_decode,
        q: torch.Tensor,
        k_buffer: torch.Tensor,
        v_buffer: torch.Tensor,
        layer,
        forward_batch,
        metadata,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Every top-k row is a one-query FA3 sequence whose page table (page
        size 1) lists the pool slots of its valid entries."""
        rows, topk = topk_indices.shape
        if metadata.is_cuda_graph:
            if metadata.topk_valid_counts is None:
                raise RuntimeError("QSA CUDA graph FA3 metadata is incomplete")
            cache_seqlens = metadata.topk_valid_counts[:rows]
        else:
            cache_seqlens = torch.empty(rows, dtype=torch.int32, device=q.device)
        page_table = self._get_fa3_page_table(rows, topk, q.device)
        qwen_sparse_fa3_page_table_triton(
            req_to_token=self.req_to_token_pool.req_to_token,
            req_indices=(
                metadata.row_req_pool_indices
                if metadata.row_req_pool_indices is not None
                else forward_batch.req_pool_indices
            ),
            indices=topk_indices,
            seq_lens=metadata.sequence_lengths,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
        )
        num_kv_heads = k_buffer.shape[1]
        output = fa3_decode(
            q=q.reshape(rows, 1, layer.tp_q_head_num, layer.head_dim),
            k_cache=k_buffer.view(-1, 1, num_kv_heads, k_buffer.shape[2]),
            v_cache=v_buffer.view(-1, 1, num_kv_heads, v_buffer.shape[2]),
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            softmax_scale=layer.scaling,
            causal=False,
            # The split heuristic follows the batch size; one split keeps rows batch-invariant.
            num_splits=1 if is_batch_invariant_mode_enabled() else 0,
        )
        return output.reshape(q.shape[0], -1)


class QwenSparseMultiStepDraftBackend:
    """Per-step QSA metadata for consecutive Qwen4-Exp MTP draft decoding."""

    needs_cpu_seq_lens: bool = False

    def __init__(self, model_runner, topk: int, speculative_num_steps: int):
        if topk != 1:
            raise NotImplementedError(
                "Qwen4-Exp QSA MTP currently supports speculative_eagle_topk=1"
            )
        self.model_runner = model_runner
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self._draft_graph_metadata_args = {}
        self.attn_backends = [
            QwenSparseAttnBackend(model_runner)
            for _ in range(speculative_num_steps - 1)
        ]
        if _is_npu:
            self.use_npu_qsa_block_path = (
                bool(self.attn_backends)
                and self.attn_backends[0].use_npu_qsa_block_path
            )

    @staticmethod
    def _as_cpu_lengths(seq_lens_cpu, seq_lens: torch.Tensor) -> torch.Tensor:
        if seq_lens_cpu is None:
            return seq_lens.detach().cpu().to(torch.int32)
        if isinstance(seq_lens_cpu, torch.Tensor):
            return seq_lens_cpu.to(dtype=torch.int32)
        return torch.tensor(seq_lens_cpu, dtype=torch.int32)

    def _step_out_cache_loc(self, forward_batch, step: int):
        """Mirror EagleDraftWorker.draft_forward's per-step out_cache_loc slice;
        a mismatch makes every QSA step write into the first ``batch_size`` slots."""

        out_cache_loc = getattr(forward_batch, "out_cache_loc", None)
        steps = self.speculative_num_steps
        batch_rows = int(
            getattr(
                forward_batch,
                "batch_size",
                forward_batch.seq_lens.numel(),
            )
        )
        if out_cache_loc is None or steps <= 1:
            return out_cache_loc
        if out_cache_loc.numel() != batch_rows * self.topk * steps:
            # Idle/zero-row and non-draft batches do not use the interleaved layout.
            return out_cache_loc
        # Same expression chain as EagleDraftWorker.draft_forward (views only).
        return (
            out_cache_loc.reshape(batch_rows, self.topk, steps)
            .permute(2, 0, 1)
            .reshape(steps, -1)[step]
        )

    def _make_step_forward_batch(self, forward_batch, step: int, num_padding: int = 0):
        step_forward_batch = copy(forward_batch)
        step_forward_batch.forward_mode = ForwardMode.DECODE
        step_forward_batch.seq_lens = (forward_batch.seq_lens + step + 1).to(
            torch.int32
        )
        if forward_batch.seq_lens_cpu is None:
            # GPU-only serving: downstream metadata paths derive host bounds
            # from batch shape; do not force a per-step D2H here.
            step_forward_batch.seq_lens_cpu = None
        else:
            step_forward_batch.seq_lens_cpu = self._as_cpu_lengths(
                forward_batch.seq_lens_cpu, forward_batch.seq_lens
            ) + (step + 1)
        num_padding = max(
            0,
            min(int(num_padding), int(step_forward_batch.seq_lens.numel())),
        )
        if num_padding:
            step_forward_batch.seq_lens = step_forward_batch.seq_lens.clone()
            step_forward_batch.seq_lens[-num_padding:] = 1
            if step_forward_batch.seq_lens_cpu is not None:
                step_forward_batch.seq_lens_cpu = (
                    step_forward_batch.seq_lens_cpu.clone()
                )
                step_forward_batch.seq_lens_cpu[-num_padding:] = 1
        step_forward_batch.batch_size = int(step_forward_batch.seq_lens.numel())
        step_forward_batch.out_cache_loc = self._step_out_cache_loc(forward_batch, step)
        return step_forward_batch

    def set_mtp_shared_sparse_indices(self, state) -> None:
        for backend in self.attn_backends:
            backend.set_mtp_shared_sparse_indices(state)

    def init_forward_metadata(self, forward_batch):
        for step, backend in enumerate(self.attn_backends):
            backend.init_forward_metadata(
                self._make_step_forward_batch(forward_batch, step)
            )

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        self._draft_graph_metadata_args = {}
        for backend in self.attn_backends:
            backend.init_cuda_graph_state(max_bs, max_num_tokens)

    def init_forward_metadata_out_graph(self, forward_batch, in_capture: bool = False):
        if in_capture:
            self._draft_graph_metadata_args = {}
            for step, backend in enumerate(self.attn_backends):
                # Warmup must not write via shared req_pool_idx 0;
                # pad every capture row to stay below the first compression boundary.
                step_batch = self._make_step_forward_batch(
                    forward_batch,
                    step,
                    num_padding=forward_batch.batch_size,
                )
                backend._capture_cuda_graph_metadata(
                    bs=step_batch.batch_size,
                    num_tokens=step_batch.batch_size,
                    req_pool_indices=step_batch.req_pool_indices,
                    seq_lens=step_batch.seq_lens,
                    forward_mode=ForwardMode.DECODE,
                    spec_info=step_batch.spec_info,
                )
            return

        num_padding = getattr(forward_batch, "num_padding", None)
        num_padding = num_padding if num_padding is not None else 0
        # NPU refreshes each step's GBSA schedule after its page table is ready.
        if not _is_npu and forward_batch.seq_lens.is_cuda and self.attn_backends:
            from sglang.srt.layers.attention.qsa.graph_metadata import (
                launch_draft_graph_metadata,
                prepare_draft_graph_metadata,
            )

            bs = forward_batch.batch_size
            cached = self._draft_graph_metadata_args.get(bs)
            if cached is None:
                metadata = tuple(
                    backend._cuda_graph_metadata[(ForwardMode.DECODE, bs)]
                    for backend in self.attn_backends
                )
                first = self.attn_backends[0]
                if all(
                    backend.req_to_token is first.req_to_token
                    and backend._can_replay_with_gpu_kernels(m, forward_batch.seq_lens)
                    and m.indexer_metadata.token_to_kv_pool
                    is metadata[0].indexer_metadata.token_to_kv_pool
                    and m.sequence_lengths.numel() == bs
                    and m.indexer_metadata.graph_compressed_page_table.shape
                    == metadata[0].indexer_metadata.graph_compressed_page_table.shape
                    for backend, m in zip(self.attn_backends, metadata)
                ):
                    args = prepare_draft_graph_metadata(
                        metadata,
                        first.req_to_token,
                        metadata[0].indexer_metadata.token_to_kv_pool,
                    )
                    cached = (metadata, args)
                    self._draft_graph_metadata_args[bs] = cached
            if cached is not None:
                metadata, args = cached
                launch_draft_graph_metadata(
                    args,
                    forward_batch.seq_lens,
                    forward_batch.req_pool_indices,
                    bs,
                    num_padding,
                )
                for backend, m in zip(self.attn_backends, metadata):
                    backend.forward_metadata = m
                return
        for step, backend in enumerate(self.attn_backends):
            metadata = (
                backend._cuda_graph_metadata[
                    (ForwardMode.DECODE, forward_batch.batch_size)
                ]
                if forward_batch.seq_lens.is_cuda
                else None
            )
            if metadata is not None and backend._can_replay_with_gpu_kernels(
                metadata, forward_batch.seq_lens
            ):
                backend._replay_cuda_graph_metadata_gpu(
                    metadata,
                    bs=forward_batch.batch_size,
                    req_pool_indices=forward_batch.req_pool_indices,
                    seq_lens=forward_batch.seq_lens,
                    forward_mode=ForwardMode.DECODE,
                    spec_info=forward_batch.spec_info,
                    num_padding=num_padding,
                    seq_offset=step + 1,
                )
                backend.forward_metadata = metadata
                continue
            step_batch = self._make_step_forward_batch(
                forward_batch, step, num_padding=num_padding
            )
            backend._replay_cuda_graph_metadata(
                bs=step_batch.batch_size,
                req_pool_indices=step_batch.req_pool_indices,
                seq_lens=step_batch.seq_lens,
                forward_mode=ForwardMode.DECODE,
                spec_info=step_batch.spec_info,
                seq_lens_cpu=step_batch.seq_lens_cpu,
                num_padding=num_padding,
            )

    def init_forward_metadata_in_graph(self, forward_batch) -> None:
        pass


def prewarm_qsa_prefill_kernels(
    *, attn_backend: AttentionBackend, model: torch.nn.Module
) -> None:
    """Prewarm QSA prefill Triton/TileLang kernels across config buckets so
    serving-time chunked/prefix prefills incur zero JIT compilation stalls."""
    import time

    from sglang.srt.layers.attention.qsa.kernel import gather_qsa_compressed_keys
    from sglang.srt.layers.attention.qsa.mqa import (
        HAS_TILELANG,
        qsa_mqa_prefill_relative,
    )
    from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
    from sglang.srt.layers.attention.qsa.sparse_attn import _get_best_config
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.utils.log_utils import rank0_log

    if _is_npu or not torch.cuda.is_available() or attn_backend is None:
        return
    sparse_backend = attn_backend.resolve(ForwardMode.EXTEND)
    if not isinstance(sparse_backend, QwenSparseAttnBackend):
        return
    pool = getattr(sparse_backend, "token_to_kv_pool", None)
    if pool is None or not hasattr(pool, "qsa_token_topk"):
        return
    _require_supported_kv_pool_layout(pool)

    tic = time.perf_counter()
    device = torch.device(sparse_backend.device or "cuda")
    # Collect unique QSA attention layer geometries directly from RadixAttention
    # modules without calling layer_router.read(id).key()/value(), which would
    # dequantize whole layers under --kv-cache-dtype fp4_mx_block16.
    router = getattr(pool, "layer_router", None)
    routed_layer_ids = (
        set(router.layer_ids())
        if router is not None and hasattr(router, "layer_ids")
        else None
    )
    attn_geoms: dict[tuple[int, int, int], int] = {}
    for module in model.modules():
        if isinstance(module, RadixAttention) and module.layer_id >= 0:
            if routed_layer_ids is not None and module.layer_id not in routed_layer_ids:
                continue
            geom = (module.tp_q_head_num, module.tp_k_head_num, module.head_dim)
            attn_geoms.setdefault(geom, module.layer_id)

    final_topk = pool.qsa_token_topk + pool.qsa_compress_ratio - 1
    req_pool = getattr(sparse_backend, "req_to_token_pool", None)
    req_to_token = (
        getattr(req_pool, "req_to_token", None)
        if req_pool is not None
        else getattr(sparse_backend, "req_to_token", None)
    )
    slot_width = (
        max(16, int(req_to_token.shape[1]))
        if req_to_token is not None and req_to_token.ndim == 2
        else 16
    )
    slot_dtype = req_to_token.dtype if req_to_token is not None else torch.int32
    kv_dtype = _resolve_prewarm_kv_dtype(pool)
    raw_q_dtype = getattr(sparse_backend, "dtype", None) or getattr(
        getattr(sparse_backend, "runner", None), "dtype", None
    )
    q_dtype = (
        raw_q_dtype
        if raw_q_dtype in (torch.bfloat16, torch.float16)
        else torch.bfloat16
    )

    def _unique_qs(is_fp8: bool) -> list[int]:
        seen, qs = set(), []
        for q_len in (16, 48, 96, 256, 2048):
            cfg = _get_best_config(q_len, is_fp8=is_fp8)
            if cfg not in seen:
                seen.add(cfg)
                qs.append(q_len)
        return qs

    def _q_and_idx(tq: int, nq: int, hd: int):
        q = torch.zeros((tq, nq, hd), dtype=q_dtype, device=device)
        idx = torch.full((tq, final_topk), -1, dtype=torch.int32, device=device)
        idx[:, 0] = 0
        return q, idx

    runs = 0
    for (nq, nkv, hd), _ in attn_geoms.items():
        scale = hd**-0.5
        cu_1 = torch.tensor([0, 1], dtype=torch.int32, device=device)
        for tq in _unique_qs(False):
            q, idx = _q_and_idx(tq, nq, hd)
            kf = torch.zeros((tq, nkv, hd), dtype=q_dtype, device=device)
            sparse_gqa_fwd_interface_triton(
                q, kf, torch.zeros_like(kf), 1, idx, cu_1, scale
            )
            runs += 1
        # 2-slot NHD scratch warms paged-prefix without touching/dequantizing full pool.
        ks = torch.zeros((2, nkv, hd), dtype=kv_dtype, device=device)
        vs = torch.zeros_like(ks)
        st = torch.zeros((2, slot_width), dtype=slot_dtype, device=device)
        sl = torch.ones((2,), dtype=torch.int32, device=device)
        cu_2 = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
        for tq in _unique_qs(ks.element_size() == 1):
            q, idx = _q_and_idx(tq, nq, hd)
            sparse_gqa_paged_prefill_triton(
                q, ks, vs, st, idx, cu_2, sl, scale, max_q=1
            )
            runs += 1

    if attn_geoms and hasattr(pool, "get_qsa_compressed_k_buffer"):
        try:
            comp_buf = pool.get_qsa_compressed_k_buffer(next(iter(attn_geoms.values())))
        except Exception:
            comp_buf = None
        if comp_buf is not None:
            cst = torch.zeros(
                (1, max(16, pool.qsa_compress_ratio * 4)),
                dtype=slot_dtype,
                device=device,
            )
            cu_b = torch.tensor([0, 2], dtype=torch.int32, device=device)
            gather_qsa_compressed_keys(
                comp_buf, cst, cu_b, 2, 2, pool.qsa_compress_ratio
            )
            runs += 1

    if HAS_TILELANG:
        from sglang.srt.layers.attention.qsa.mqa import _prefill_key_splits

        idx_geoms = {
            (m.index_n_heads, m.index_head_dim, m.block_topk)
            for m in model.modules()
            if isinstance(m, QSAIndexer)
        }
        sdt = pool.qsa_compressed_dtype
        for nh, hd, btopk in idx_geoms:
            kc = torch.zeros((64, 1, hd), dtype=sdt, device=device)
            bq = max(1, 128 // nh)
            msl = QSAIndexer.prefill_min_scored_len(btopk)
            seen_s = set()
            shapes = [(bq * m, 4096) for m in (1, 4, 16, 32, 64, 128, 256)] + [(bq, 64)]
            for rows, w in shapes:
                ks = _prefill_key_splits((rows + bq - 1) // bq, w, 64, device)
                if ks in seen_s:
                    continue
                seen_s.add(ks)
                qi = torch.zeros((rows, nh, hd), dtype=sdt, device=device)
                z = torch.zeros(rows, dtype=torch.int32, device=device)
                o = torch.ones(rows, dtype=torch.int32, device=device)
                qsa_mqa_prefill_relative(qi, kc, z, o, w, None, msl)
                runs += 1

    if runs:
        rank0_log(
            f"Prewarmed QSA prefill kernels with {runs} runs in "
            f"{time.perf_counter() - tic:.1f} s."
        )


__all__ = [
    "is_qwen_qsa",
    "QwenSparseAttnMetadata",
    "QwenSparseAttnBackend",
    "QwenSparseMultiStepDraftBackend",
    "prewarm_qsa_prefill_kernels",
]
