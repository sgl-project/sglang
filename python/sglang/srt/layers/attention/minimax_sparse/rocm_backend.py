# SPDX-License-Identifier: Apache-2.0
"""ROCm MiniMax sparse attention backend (packed NVFP4 KV + grouped verify + top-k reuse)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache
from sglang.srt.environ import envs
from sglang.srt.layers.attention.minimax_sparse.bf16_backend import (
    MiniMaxBF16SparseAttnBackend,
)
from sglang.srt.layers.moe.utils import is_tbo_enabled
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_gfx95_supported, is_gfx942_supported

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner


def init_sparse_backend(backend, spec) -> None:
    """The ROCm state of MiniMaxROCmSparseAttnBackend.__init__."""
    from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import MiniMaxM3Nvfp4KVPool

    backend.kv_is_nvfp4 = isinstance(backend.kv_pool, MiniMaxM3Nvfp4KVPool)
    # ROCm verify scores each draft row as a decode row;
    # the grouped kernel scores max only. Measured on gfx950 and gfx942.
    backend._use_grouped_verify_indexer = (
        (is_gfx95_supported() or is_gfx942_supported())
        and spec.speculative_algorithm is not None
        and backend.score_type == "max"
    )


def nvfp4_layer_caches(
    pool, layer_id: int, k_cache, v_cache, idx_k_cache
) -> tuple[Nvfp4Cache, Nvfp4Cache, Nvfp4Cache]:
    """One layer's main K/V and index K payloads of the packed NVFP4 pool, paired with
    their block scales as the kernels take them."""
    return (
        Nvfp4Cache(
            payload=k_cache,
            scales=pool.get_main_k_scale_buffer(layer_id).view(torch.uint8),
        ),
        Nvfp4Cache(
            payload=v_cache,
            scales=pool.get_main_v_scale_buffer(layer_id).view(torch.uint8),
        ),
        Nvfp4Cache(
            payload=idx_k_cache,
            scales=pool.get_index_k_scale_buffer(layer_id).view(torch.uint8),
        ),
    )


def verify_num_draft(backend, forward_batch: ForwardBatch) -> Optional[int]:
    """Drafts per request for the grouped verify indexer, which minimax_sparse_decode
    runs only for K-only layers off the dense-main path."""
    if (
        backend._use_grouped_verify_indexer
        and forward_batch.forward_mode.is_target_verify()
    ):
        return backend.speculative_num_draft_tokens
    return None


def dense_metadata_unused(sparse_backend) -> bool:
    # With every layer sparse (M3.1) the dense backend serves no layer, so its
    # per-forward metadata is dead work; validated on gfx950 only.
    return is_gfx95_supported() and not sparse_backend.dense_layer_ids


def _warmup_cache_store(attn, caches):
    """Compile both index formats before the first prefill waits on peers.

    ROCm Triton specializes on the storage range of each pointer. Small
    scratch pages miss the wide-address variants of the live KV slabs.
    Compile against their views without issuing stores.
    """
    from sglang.kernels.ops.attention.minimax_m3_qk_norm_rope import (
        sparse_qk_index_gemma_rmsnorm_rope_cache,
    )

    device = attn.q_norm.weight.device
    qkv = torch.empty((512, 2560), dtype=torch.bfloat16, device=device)
    slots = torch.empty(512, dtype=torch.int64, device=device)
    # The tiled kernel changes its wave count above 256 tokens.
    for n in (16, 512):
        for fp8 in (False, True):
            sparse_qk_index_gemma_rmsnorm_rope_cache(
                *qkv[:n].split((2048, 128, 128, 128, 128), dim=1),
                *caches,
                slots[:n],
                attn.q_norm.weight,
                attn.k_norm.weight,
                attn.index_q_norm.weight,
                attn.index_k_norm.weight,
                slots[:n],
                attn.rotary_emb.cos_sin_cache,
                attn.q_norm.variance_epsilon,
                attn.head_dim,
                attn.rotary_dim,
                attn.rotary_emb.is_neox_style,
                idx_q_fp8=fp8,
                fp32_norm_rope=True,
                compile_only=True,
            )


class MiniMaxROCmSparseAttnBackend(MiniMaxBF16SparseAttnBackend):
    """ROCm sparse attention backend extending the Triton pipeline for gfx950 and gfx942."""

    _amd_index_pool = None

    def __init__(self, runner: ModelRunner):
        super().__init__(runner)
        from sglang.srt.kernel_plugins.amd.minimax_m31 import tp4_enabled

        if not (
            self.kv_is_nvfp4
            and self.indexer_cp is not None
            and self._linear_verify
            and self._use_grouped_verify_indexer
            and self.speculative_num_draft_tokens in (4, 8)
            and not self.index_cache_enabled
            and not self.fp8_attn_gemm
            and not self._use_msa_decode
            and self.kv_pool.main_pool.head_num == 1
            and self.page_size == self.block_size_k == 128
            and self.topk_blocks == 16
            and self.hisparse_coordinator is None
            and not self.use_dense_sparse_decode
            and not is_tbo_enabled()
            and tp4_enabled(runner.server_args)
        ):
            return

        from sglang.kernels.plugin_kernels.amd import minimax_m31 as mono

        attn = runner.model.model.layers[0].self_attn
        caches = self._get_layer_caches(attn.attn.layer_id, disable_value=True)
        _warmup_cache_store(attn, caches[:3])
        group = self.indexer_cp.group
        self._tp4_batches = {}
        self._m31_sparse = mono.prepare("sparse_attention", group.device, Nvfp4Cache)
        self._m31_sparse.warm_up()
        self._amd_index_pool = mono.prepare(
            "verify_index",
            group.cpu_group,
            group.device,
            self.max_kv_len,
            self.speculative_num_draft_tokens,
            self._m31_sparse,
        )
        group.on_destroy(self._amd_index_pool.close)
        self._amd_index_pool.warm_up()
        # The linear verifier reads accepted lengths from device memory.
        self.needs_cpu_seq_lens = False

    def _init_platform_extensions(self, spec) -> None:
        init_sparse_backend(self, spec)
        if spec.speculative_algorithm is not None and spec.speculative_eagle_topk != 1:
            raise NotImplementedError(
                "MiniMax-M3 ROCm speculative attention requires a linear "
                "draft chain (--speculative-eagle-topk 1)."
            )

        self.index_topk_freq = (
            max(int(envs.SGLANG_MINIMAX_M3_INDEX_TOPK_FREQ.get()), 1)
            if is_gfx95_supported() and not is_tbo_enabled()
            else 1
        )
        self.index_cache_enabled = self.index_topk_freq > 1
        # topk_index_reduce widens the last dim to idx_group_size * topk_blocks
        # (union of the group's selections), so the shared decode buffer must be
        # that wide. Head split mirrors MiniMaxM3 sparse attention's.
        self._idx_group_size = 1
        if self.index_cache_enabled:
            _num_idx_heads = max(
                self._sparse_cfg["sparse_num_index_heads"]
                // get_parallel().attn_tp_size,
                1,
            )
            self._idx_group_size = max(
                _num_idx_heads // self.kv_pool.main_pool.head_num, 1
            )
        # Persistent per-bs device buffer for decode top-k reuse. Allocated eagerly
        # outside CUDA-graph capture; the captured graph only copies into and reads
        # from a fixed address.
        self._decode_topk_buf: dict = {}
        self._topk_group_of_layer: dict[int, int] = {}
        self._topk_is_source: dict[int, bool] = {}
        for ordinal, lid in enumerate(
            lid for lid in self.sparse_layer_ids if lid in self.disable_value_layer_ids
        ):
            group = ordinal // self.index_topk_freq
            self._topk_group_of_layer[lid] = group
            self._topk_is_source[lid] = (ordinal % self.index_topk_freq) == 0
        self._topk_cache: dict = {}
        self._topk_cache_owner: Optional[ForwardBatch] = None

    def skips_unused_dense_metadata(self) -> bool:
        return dense_metadata_unused(self)

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ):
        if self._amd_index_pool is not None:
            self._tp4_batches.clear()
            self._tp4_workspace = None
            self._prefill_indexer = None
            self._verify_indexer = None
        # New forward -> drop the per-forward index-cache top-k (prefill only).
        if self.index_cache_enabled:
            self._topk_cache = {}
            self._topk_cache_owner = None
        super().init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)
        # Decode top-k reuse: pre-allocate the per-bs persistent buffer so graph
        # capture never allocates. num_kv_heads == 1 at TP>=4 for M3.
        if self.index_cache_enabled and (
            forward_batch.forward_mode.is_decode_or_idle()
            or (self._linear_verify and forward_batch.forward_mode.is_target_verify())
        ):
            bs = forward_batch.seq_lens.shape[0]
            if forward_batch.forward_mode.is_target_verify():
                bs *= self.speculative_num_draft_tokens
            if bs > 0 and bs not in self._decode_topk_buf:
                _nkv = self.kv_pool.main_pool.head_num
                self._decode_topk_buf[bs] = torch.empty(
                    (_nkv, bs, self.topk_blocks * self._idx_group_size),
                    dtype=torch.int32,
                    device=forward_batch.seq_lens.device,
                )

    def _init_linear_verify_metadata(self, forward_batch: ForwardBatch):
        super()._init_linear_verify_metadata(forward_batch)
        if self._amd_index_pool is None or not forward_batch.seq_lens.numel():
            return

        args = (
            self.req_to_token,
            forward_batch.req_pool_indices,
            self._linear_verify_meta.seq_lens,
            self._max_seqlen_k,
        )
        # Choose the ordinary scorer before projecting or writing any query.
        pool = self._amd_index_pool
        self._verify_indexer = pool(*args) if pool.blocker(*args) is None else None

    def uses_fp8_index_query(self, forward_batch: ForwardBatch) -> bool:
        """Whether the sparse indexer consumes an E4M3 projection on this step."""
        if self._amd_index_pool is None:
            return False

        mode = forward_batch.forward_mode
        if mode.is_target_verify():
            return self._verify_indexer is not None
        if not mode.is_extend():
            return False

        # The first projection precedes attention. Use only host metadata
        # there, then reuse the indexer's decision for all remaining layers.
        cached = self._tp4_batches.get(id(forward_batch))
        if cached is not None:
            return cached[1] is not None
        ext = forward_batch.extend_seq_lens_cpu
        if ext is None or not 0 < sum(ext) <= 32768:
            return False
        return 4096 < self._prefill_bound(forward_batch) <= 1048576

    def _prefill_bound(self, forward_batch: ForwardBatch) -> int:
        seq = forward_batch.seq_lens_cpu
        return (
            int(seq.max().item())
            if seq is not None and seq.numel()
            else self._max_seqlen_k
        )

    def _get_prefill_meta(self, forward_batch: ForwardBatch) -> tuple:
        if self._amd_index_pool is None:
            return super()._get_prefill_meta(forward_batch)

        # Sequence parallelism can interleave two microbatches of different
        # lengths. Each must keep its own page table, scores and launch bounds.
        key = id(forward_batch)
        if key not in self._tp4_batches:
            from sglang.kernels.ops.attention.minimax_sparse.prefill.m31_batch_packed import (
                PrefillWorkspace,
            )

            ext = forward_batch.extend_seq_lens_cpu
            if ext:
                self._max_seqlen_q = int(max(ext))
            self._max_seqlen_k = self._prefill_bound(forward_batch)
            meta = self._build_prefill_meta(forward_batch)
            _, cu_seqlens, lengths, prefix_lens, rows, _, _ = meta
            indexer = None
            if self.uses_fp8_index_query(forward_batch):
                indexer = self._m31_sparse.prefill_index(
                    self.req_to_token,
                    forward_batch.req_pool_indices,
                    cu_seqlens,
                    lengths,
                    prefix_lens,
                    rows,
                    self._max_seqlen_q,
                    self._max_seqlen_k,
                )
            self._tp4_batches[key] = (
                meta,
                indexer,
                PrefillWorkspace(self._m31_sparse),
                self._max_seqlen_q,
                self._max_seqlen_k,
            )
        (
            meta,
            self._prefill_indexer,
            self._tp4_workspace,
            self._max_seqlen_q,
            self._max_seqlen_k,
        ) = self._tp4_batches[key]
        return meta

    def _should_skip_extend_kv_store(
        self, forward_batch: ForwardBatch, layer_id: int, save_kv_cache: bool
    ) -> bool:
        # ROCm: save_kv_cache=False means the fused QK-norm/RoPE store already wrote K/V
        return (not save_kv_cache) or super()._should_skip_extend_kv_store(
            forward_batch, layer_id, save_kv_cache
        )

    def _get_layer_caches(self, layer_id: int, disable_value: bool):
        k_cache, v_cache, idx_k_cache, idx_v_cache = super()._get_layer_caches(
            layer_id, disable_value
        )
        if self.kv_is_nvfp4:
            k_cache, v_cache, idx_k_cache = nvfp4_layer_caches(
                self.kv_pool, layer_id, k_cache, v_cache, idx_k_cache
            )
        return k_cache, v_cache, idx_k_cache, idx_v_cache

    def _prepare_prefill_topk_reuse(
        self, forward_batch: ForwardBatch, layer_id: int, disable_value: bool
    ) -> tuple[Optional[torch.Tensor], bool, Optional[int]]:
        # Index cache: only for disable_value layers (idx_o is None,
        # so skipping the indexer has no output side effect). A group's source
        # layer computes + stores the reduced top-k; the other layers reuse it.
        if not (self.index_cache_enabled and disable_value):
            return None, False, None
        if self._topk_cache_owner is not forward_batch:
            self._topk_cache = {}
            self._topk_cache_owner = forward_batch
        group = self._topk_group_of_layer[layer_id]
        if self._topk_is_source[layer_id]:
            return None, True, group
        # Miss (e.g. source layer chunked differently) -> recompute safely.
        return self._topk_cache.get(group), False, group

    def _store_prefill_topk_reuse(
        self, group: Optional[int], reduced_topk_idx: torch.Tensor
    ) -> None:
        if group is not None:
            self._topk_cache[group] = reduced_topk_idx

    def _prepare_decode_topk_reuse(
        self,
        num_q_rows: int,
        layer_id: int,
        disable_value: bool,
        has_dense_attn_fn: bool,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        _use_reuse = (
            self.index_cache_enabled and disable_value and not has_dense_attn_fn
        )
        if not _use_reuse:
            return None, None
        _topk_buf = self._decode_topk_buf.get(num_q_rows)
        if _topk_buf is None:
            return None, None
        if self._topk_is_source.get(layer_id, True):
            return None, _topk_buf
        return _topk_buf, None

    def _verify_num_draft(self, forward_batch: ForwardBatch) -> Optional[int]:
        return verify_num_draft(self, forward_batch)
