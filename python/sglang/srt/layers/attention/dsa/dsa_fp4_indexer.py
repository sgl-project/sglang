from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple, Type

import torch

from sglang.kernels.ops.attention.dsa.head_gate import indexer_head_gate
from sglang.kernels.ops.attention.dsa.litetopk_prefill import halops_fp4_indexer_topk
from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache import store_fp4_index_k_cache
from sglang.kernels.ops.quantization.fp4_indexer_quant import (
    quantize_fp4_indexer_tensor,
)
from sglang.srt.layers.attention.dsa.dsa_indexer import (
    Indexer,
    _index_k_dcp,
    _index_k_write_targets,
)
from sglang.srt.layers.dcp.layout import dsa_shards_index_k
from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
from sglang.srt.utils import is_cuda
from sglang.srt.layers.attention.dsa.paged_mqa_logits_backend import (
    DSAPagedMQALogitsBackend,
)
from sglang.srt.runtime_context import get_exec

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class Fp4Indexer(Indexer):
    """DSA indexer scoring E2M1 queries against E2M1 index keys, each 32 values
    sharing a UE8M0 exponent (DeepGEMM fp8_fp4 MQA kernels, SM100).

    The query stays BF16 until a logits call quantizes the rows it scores, so
    no query scale reaches the head gates.
    """

    # 64 bytes of packed E2M1 values and four exponent bytes per token.
    _HEAD_DIM_WITH_SF = 68
    _INDEX_K_DTYPE = "mxfp4"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The CuTe DSL paged MQA kernel has no FP4 variant.
        self.paged_mqa_logits_backend = DSAPagedMQALogitsBackend.DEEPGEMM

    def _can_use_dsa_indexer_fusion(self, config, is_neox_style: bool) -> bool:
        # FP4 writes its own fused K norm/rope/store kernel and a bf16 fused Q
        # kernel that the FP4 logits path quantizes; both cover the same RoPE
        # layouts as the FP8 fused kernels.
        if not super()._can_use_dsa_indexer_fusion(config, is_neox_style):
            return False
        return bool(
            is_cuda()
            and config is not None
            and self.head_dim == 128
            and self.rope_head_dim == 64
            and getattr(config, "index_k_norm_type", "layer") != "rms"
            and self.apply_hadamard == self.fused_indexer_hadamard
        )

    def _quantize_query(self, query: torch.Tensor, act_quant):
        return query, None

    def _fused_q_quant(
        self, q: torch.Tensor, weights_raw: torch.Tensor, positions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.skip_rope:
            # Reached from the merged no-RoPE K / head-gate GEMM only, whose gate is BF16.
            return q, indexer_head_gate(weights_raw, self.softmax_scale)
        from sglang.kernels.ops.attention.dsa.indexer_q import (
            fused_q_indexer_rope_first_bf16,
        )

        return fused_q_indexer_rope_first_bf16(
            q.contiguous(),
            weights_raw,
            self.softmax_scale * self.n_heads**-0.5,
            self._indexer_cos_sin_cache,
            positions,
            hadamard=self.fused_indexer_hadamard,
            neox_style=self.is_neox_style,
        )

    def _fused_k_prepare_and_store(
        self,
        key_raw: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        act_quant,
        out_cache_loc: torch.Tensor | None = None,
    ) -> None:
        if out_cache_loc is None:
            out_cache_loc = forward_batch.out_cache_loc
        if self.skip_rope:
            self._store_index_k_cache(
                forward_batch=forward_batch,
                layer_id=layer_id,
                key=self.k_norm(key_raw),
                act_quant=act_quant,
                out_cache_loc=out_cache_loc,
            )
            return
        from sglang.kernels.ops.attention.dsa.indexer_k import (
            fused_k_indexer_norm_rope,
            fused_k_indexer_norm_rope_store_fp4,
        )

        pool = get_token_to_kv_pool()
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        if hasattr(pool, "_is_layer_owned") and not pool._is_layer_owned(layer_id):
            return
        page_size = pool.index_page_size
        can_fused_store = (
            is_cuda()
            and out_cache_loc is not None
            and not dsa_shards_index_k()
            and out_cache_loc.dtype == torch.int64
            and page_size > 0
            and (page_size & (page_size - 1)) == 0
            and self.k_norm.weight.dtype == torch.float32
            and getattr(self.k_norm, "bias", None) is not None
            and self.k_norm.bias.dtype == torch.float32
        )
        if can_fused_store:
            targets = list(_index_k_write_targets(pool, layer_id, out_cache_loc))
            can_fused_store = bool(targets) and all(
                loc.dtype == torch.int64 and loc.is_contiguous() for _, loc, _ in targets
            )
            if can_fused_store:
                for buf, loc, rows in targets:
                    key = key_raw if rows is None else key_raw.index_select(0, rows)
                    pos = positions if rows is None else positions.index_select(0, rows)
                    fused_k_indexer_norm_rope_store_fp4(
                        key,
                        buf,
                        loc,
                        self.k_norm.weight,
                        self.k_norm.bias,
                        self.k_norm.variance_epsilon,
                        self._indexer_cos_sin_cache,
                        pos,
                        page_size,
                        hadamard=self.fused_indexer_hadamard,
                        neox_style=self.is_neox_style,
                    )
                return
        key = fused_k_indexer_norm_rope(
            key_raw,
            self.k_norm.weight,
            self.k_norm.bias,
            self.k_norm.variance_epsilon,
            self._indexer_cos_sin_cache,
            positions,
            hadamard=self.fused_indexer_hadamard,
            neox_style=self.is_neox_style,
        )
        self._store_index_k_cache(
            forward_batch=forward_batch,
            layer_id=layer_id,
            key=key,
            act_quant=act_quant,
            out_cache_loc=out_cache_loc,
        )

    @torch.compile(dynamic=True)
    def _get_logits_head_gate_fp32(self, x, q_scale):
        weights = self._project_head_gates(x)
        weights = weights * self.n_heads**-0.5
        return weights.unsqueeze(-1).float() * self.softmax_scale

    @torch.compile(dynamic=True)
    def _apply_q_scale_and_softmax_scale(self, weights: torch.Tensor, q_scale):
        return weights.unsqueeze(-1).float() * self.softmax_scale

    def _scale_head_gates(
        self, weights_raw: torch.Tensor, q_scale: torch.Tensor | None
    ) -> torch.Tensor:
        # FP4 query quantization carries its own block scale; the head gate has
        # only the n_heads**-0.5 and softmax scale factors.
        return (
            weights_raw.float() * self.n_heads**-0.5
        ).unsqueeze(-1) * self.softmax_scale

    def _quantize_fp4(self, q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q_fp4, q_sf = quantize_fp4_indexer_tensor(q, rne=True)
        return q_fp4.view(*q.shape[:-1], self.head_dim // 2), q_sf.view(q.shape[:-1])

    def _paged_mqa_logits(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        weights: torch.Tensor,
        context_lens: torch.Tensor,
        block_table: torch.Tensor,
        schedule_metadata: torch.Tensor,
        max_len: int,
        clean_logits: bool = False,
    ) -> torch.Tensor:
        from deep_gemm import fp8_fp4_paged_mqa_logits

        return fp8_fp4_paged_mqa_logits(
            self._quantize_fp4(q),
            kv_cache,
            weights,
            context_lens,
            block_table,
            schedule_metadata,
            max_len,
            clean_logits=clean_logits,
        )

    def _mqa_logits(
        self,
        q: torch.Tensor,
        kv: Tuple[torch.Tensor, torch.Tensor],
        weights: torch.Tensor,
        ks: torch.Tensor,
        ke: torch.Tensor,
    ) -> torch.Tensor:
        from deep_gemm import fp8_fp4_mqa_logits

        q_fp4, q_sf = self._quantize_fp4(q)
        q_fp4, weights, num_heads = self._pad_heads_for_deep_gemm(q_fp4, weights)
        if q_fp4.shape[1] > num_heads:
            q_sf = torch.nn.functional.pad(q_sf, (0, q_fp4.shape[1] - num_heads))
        k, k_scale = kv
        return fp8_fp4_mqa_logits(
            (q_fp4, q_sf),
            (k.view(torch.int8), k_scale.view(torch.int32)),
            weights,
            ks,
            ke,
            clean_logits=False,
        )

    def _halops_prefill_topk(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        kv: Tuple[torch.Tensor, torch.Tensor],
        ks: torch.Tensor,
        ke: torch.Tensor,
        *,
        out_offsets: Optional[torch.Tensor],
        out: torch.Tensor,
    ) -> None:
        q_fp4, q_sf = self._quantize_fp4(q)
        k, k_scale = kv
        halops_fp4_indexer_topk(
            q_fp4,
            q_sf,
            weights,
            k.view(torch.uint8),
            k_scale.view(torch.int32),
            ks,
            ke,
            self.index_topk,
            num_sms=self.sm_count,
            out_offsets=out_offsets,
            out=out,
        )

    def _write_index_k_cache(
        self,
        forward_batch: ForwardBatch,
        pool: DSATokenToKVPool,
        layer_id: int,
        key: torch.Tensor,
        act_quant,
        out_cache_loc: torch.Tensor,
    ) -> None:
        dcp_size, dcp_rank = _index_k_dcp()
        if dcp_size > 1:
            store_fp4_index_k_cache(
                key,
                pool.get_index_k_with_scale_buffer(layer_id=layer_id),
                out_cache_loc.contiguous(),
                page_size=pool.index_page_size,
                rne=True,
                dcp_size=dcp_size,
                dcp_rank=dcp_rank,
            )
            return
        for buf, loc, rows in _index_k_write_targets(pool, layer_id, out_cache_loc):
            store_fp4_index_k_cache(
                key if rows is None else key.index_select(0, rows),
                buf,
                loc.contiguous(),
                page_size=pool.index_page_size,
                rne=True,
            )


def dsa_indexer_cls() -> Type[Indexer]:
    return Fp4Indexer if get_exec().kernel.enable_fp4_indexer else Indexer
