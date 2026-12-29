# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3 and M3.1 Flash sparse attention on SAIL."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from sglang.srt.hardware_backend.sail.attention import msa
from sglang.srt.hardware_backend.sail.attention.msa_jit import (
    install_msa_jit_cross_process_lock,
)
from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.layers.attention.minimax_sparse.bf16_backend import (
    MiniMaxBF16SparseAttnBackend,
)
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


class SailMiniMaxSparseAttnBackend(MiniMaxBF16SparseAttnBackend):
    """Use the SAIL planner for K-only layers, keeping the inherited Triton path."""

    def __init__(self, runner: ModelRunner):
        super().__init__(runner)
        if self.kv_pool.main_pool.use_hnd:
            raise NotImplementedError(
                "MiniMax sparse attention on SAIL requires NHD KV"
            )
        self.num_kv_heads = self.kv_pool.main_pool.head_num
        index_pool = self.kv_pool.index_k_pool or self.kv_pool.index_kv_pool
        self._has_sparse_layers = index_pool is not None
        self._fp8_index = self._has_sparse_layers and index_pool.dtype in (
            torch.float8_e4m3fn,
            torch.float8_e5m2,
        )
        self.use_msa_ppu = False
        self._verify_meta = None
        if not self._has_sparse_layers:
            # Pipeline stages containing only dense layers never run MSA.
            return
        reason = msa.configure_msa(self, runner)
        if reason is None:
            try:
                install_msa_jit_cross_process_lock()
                msa.init_msa_ppu_state(self, runner)
                msa.msa_ppu_warmup(self)
            except Exception:
                if self._fp8_index:
                    raise
                logger.exception("SAIL MSA initialization failed, using Triton")
                self._ppu_msa_shared = self._ppu_msa_dec = self._ppu_msa_ver = None
                self._ppu_msa_state = None
                return
            self.use_msa_ppu = True
            self._linear_verify = False
        else:
            self._check_triton_fallback(reason)
            logger.info("SAIL MSA disabled (%s), using Triton", reason)

    @property
    def requires_eager_prefill(self) -> bool:
        # Triton cannot read FP8 index K. Full graphs also freeze the BF16
        # score width before the cached prefix length is known.
        return self._fp8_index or (
            self._has_sparse_layers
            and check_cuda_graph_backend(Phase.PREFILL, Backend.FULL)
        )

    def shared_read_ends(self, fm: ForwardMode) -> SharedReadEnds:
        # Both MSA and the Triton fallback read req_to_token inside the layers.
        if self._has_sparse_layers and (fm.is_decode() or fm.is_target_verify()):
            return SharedReadEnds.POST_REPLAY
        return super().shared_read_ends(fm)

    def _check_triton_fallback(self, reason: str):
        if self._fp8_index:
            raise RuntimeError(
                f"SAIL MSA cannot use Triton with an FP8 index-K cache ({reason}). "
                "Set SGLANG_SAIL_MINIMAX_M3_MSA_INDEXER_FP8=0."
            )

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ):
        if not self.use_msa_ppu:
            return super().init_forward_metadata_out_graph(forward_batch, in_capture)
        self._ppu_msa_state = None
        self._msa_extend_meta = None
        self._verify_meta = None
        self._ppu_msa_dec.need_build = True
        # A layer with non-unit scales may still use Triton during decode.
        self._max_seqlen_k = self.max_kv_len
        if self._ppu_msa_ver is not None:
            self._ppu_msa_ver.need_build = True
        if (
            forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_target_verify()
        ):
            super().init_forward_metadata_out_graph(forward_batch, in_capture)

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        if not self.use_msa_ppu:
            return super().init_forward_metadata_in_graph(forward_batch)
        if forward_batch.forward_mode.is_target_verify():
            # Capture the addition so each replay uses the live committed prefix.
            if self._ppu_msa_ver is None:
                raise RuntimeError("SAIL MSA verify requires a fixed draft width")
            width = self._ppu_msa_ver.qo_len
            prefix = forward_batch.seq_lens.to(torch.int32)
            offsets = torch.arange(
                prefix.shape[0] + 1, dtype=torch.int32, device=prefix.device
            )
            self._verify_meta = (prefix, prefix + width, offsets * width)

    def _can_run_msa(self, layer, out_quant):
        if not self.use_msa_ppu:
            return False
        if (
            out_quant
            or layer.scaling != self._ppu_msa_scale
            or any(
                value not in (None, 1.0)
                for value in (
                    layer.q_scale_float,
                    layer.k_scale_float,
                    layer.v_scale_float,
                    layer.idx_q_scale_float,
                    layer.idx_k_scale_float,
                    layer.idx_v_scale_float,
                )
            )
        ):
            self._check_triton_fallback("unsupported quantization or scale")
            return False
        return True

    def _msa_caches(self, layer, batch, save_kv_cache, k, v, idx_k):
        if save_kv_cache and not self._is_sparse_kv_cached_by_fusion(
            batch, layer.layer_id
        ):
            self.kv_pool.set_fused_kv_index_buffer(
                layer, batch.out_cache_loc, k, v, idx_k, None
            )
        k_cache, v_cache, idx_k_cache, _ = self._get_layer_caches(
            layer.layer_id, disable_value=True
        )
        return idx_k_cache, k_cache, v_cache

    def forward_decode(
        self,
        q,
        k,
        v,
        layer,
        forward_batch,
        save_kv_cache=True,
        *,
        idx_q,
        idx_k,
        idx_v,
        out_quant="",
        **kwargs,
    ):
        if (
            not self._can_run_msa(layer, out_quant)
            or kwargs
            or forward_batch.forward_mode.is_target_verify()
        ):
            self._check_triton_fallback("unsupported decode arguments")
            return super().forward_decode(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache,
                idx_q=idx_q,
                idx_k=idx_k,
                idx_v=idx_v,
                out_quant=out_quant,
                **kwargs,
            )
        caches = self._msa_caches(layer, forward_batch, save_kv_cache, k, v, idx_k)
        return msa.msa_ppu_forward_decode(self, q, idx_q, *caches, forward_batch)

    def forward_extend(
        self,
        q,
        k,
        v,
        layer,
        forward_batch,
        save_kv_cache=True,
        *,
        idx_q,
        idx_k,
        idx_v,
        out_quant="",
    ):
        verify = forward_batch.forward_mode.is_target_verify()
        if not self._can_run_msa(layer, out_quant) or (
            not verify and torch.cuda.is_current_stream_capturing()
        ):
            self._check_triton_fallback("captured prefill or unsupported extend")
            if verify and self.use_msa_ppu:
                # The inherited linear verify path requires per-token metadata.
                self._init_linear_verify_metadata(forward_batch)
                self._max_seqlen_k = self.max_kv_len
                fallback = self._forward_linear_verify_funnel
            else:
                fallback = super().forward_extend
            return fallback(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache,
                idx_q=idx_q,
                idx_k=idx_k,
                idx_v=idx_v,
                out_quant=out_quant,
            )

        if verify and (
            self._verify_meta is None
            or q.shape[0] != forward_batch.seq_lens.shape[0] * self._ppu_msa_ver.qo_len
        ):
            raise ValueError("SAIL MSA requires uniform TARGET_VERIFY batches")
        caches = self._msa_caches(layer, forward_batch, save_kv_cache, k, v, idx_k)
        if verify:
            return msa.msa_ppu_forward_decode(
                self, q, idx_q, *caches, forward_batch, verify_meta=self._verify_meta
            )

        cached = self._msa_extend_meta
        if cached is None or cached[0] is not forward_batch:
            cached = (forward_batch, *self._resolve_extend_meta(forward_batch))
            self._msa_extend_meta = cached
        _, cu_seqlens, lengths, prefix = cached
        _, out = msa.msa_ppu_forward_extend(
            self,
            q,
            idx_q,
            *caches,
            forward_batch,
            cu_seqlens=cu_seqlens,
            seq_lens=lengths,
            prefix_lens=prefix,
            extend_seq_lens=forward_batch.extend_seq_lens,
            extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            max_seqlen_q=self._max_seqlen_q,
        )
        # The KV store consumes all padded rows. Only real queries reach MSA.
        out = out.flatten(1)
        if out.shape[0] < q.shape[0]:
            out = torch.nn.functional.pad(out, (0, 0, 0, q.shape[0] - out.shape[0]))
        return None, out.contiguous()
