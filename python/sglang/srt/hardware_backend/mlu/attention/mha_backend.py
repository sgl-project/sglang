"""Paged MHA and GQA attention for Cambricon MLUs.

Uses ragged flash attention for extend and cached single-query attention for
decode. Mixed batches preserve the shared scheduler's prefill-then-decode order;
the boundary comes from scheduler request identity, so even a one-token prefill
uses the prefill kernel.
"""

from typing import TYPE_CHECKING

import torch
import torch_mlu_ops

from sglang.srt.hardware_backend.mlu.attention.base_backend import MLUAttentionBackend
from sglang.srt.hardware_backend.mlu.attention.metadata import ForwardMetadata
from sglang.srt.hardware_backend.mlu.attention.utils import validate_attention
from sglang.srt.hardware_backend.mlu.memory_pool import MLUMHATokenToKVPool

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


# Page sizes supported by torch_mlu_ops.flash_attention with paged K/V.
_FLASH_ATTN_SUPPORTED_PAGE_SIZES = (4, 8, 16, 32, 64, 128)


class MLUMHABackend(MLUAttentionBackend):
    int8_pool_cls = MLUMHATokenToKVPool

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: "RadixAttention",
        forward_batch: "ForwardBatch",
        save_kv_cache: bool = True,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        validate_attention(layer, kwargs.get("sinks"))
        return_lse = kwargs.get("return_lse", False)
        forward_metadata = self.forward_metadata
        if save_kv_cache:
            self.token_to_kv_pool.set_kv_buffer(
                layer,
                forward_batch.out_cache_loc,
                k.view(-1, layer.tp_k_head_num, layer.qk_head_dim),
                v.view(-1, layer.tp_v_head_num, layer.v_head_dim),
            )
        out = forward_batch._attn_output
        num_prefill_reqs = forward_metadata.mixed_prefill_reqs
        mode = forward_batch.forward_mode
        if (
            mode.is_target_verify()
            or mode.is_draft_extend_v2()
            or num_prefill_reqs == 0  # MIXED batch with only decode requests.
        ):
            return self._forward_decode(
                q, layer, forward_metadata, out=out, return_lse=return_lse
            )

        q = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        if 0 < num_prefill_reqs < forward_batch.batch_size:
            if out is None:
                out = q.new_empty((q.shape[0], layer.tp_q_head_num * layer.v_head_dim))
            split = forward_metadata.mixed_prefill_tokens
            prefill_result = self._forward_prefill(
                q[:split],
                k[:split] if k is not None else None,
                v[:split] if v is not None else None,
                layer,
                out=out[:split],
                return_lse=return_lse,
            )
            decode_result = self._forward_decode(
                q[split:],
                layer,
                forward_metadata,
                num_prefill_reqs,
                out=out[split:],
                return_lse=return_lse,
            )
            if return_lse:
                return out, torch.cat((prefill_result[1], decode_result[1]), dim=0)
            return out
        return self._forward_prefill(q, k, v, layer, out=out, return_lse=return_lse)

    def _forward_prefill_group(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        layer: "RadixAttention",
        forward_metadata: ForwardMetadata,
        out: torch.Tensor | None = None,
        return_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.kv_cache_dtype == torch.int8:
            k, v = self._dequantize_prefill_kv(layer, forward_metadata, q.dtype)
            block_tables = None
        elif forward_metadata.is_uncached_prefill and k is not None and v is not None:
            k = k.view(-1, layer.tp_k_head_num, layer.qk_head_dim)
            v = v.view(-1, layer.tp_v_head_num, layer.v_head_dim)
            block_tables = None
        else:
            k = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
            v = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
            block_tables = forward_metadata.prefill_block_tables
            if self.page_size not in _FLASH_ATTN_SUPPORTED_PAGE_SIZES:
                # Pack only prefill requests, including their cached prefixes.
                num_prefill_reqs = block_tables.shape[0]
                num_kv_tokens = forward_metadata.num_prefill_kv_tokens
                k_dense = k.new_empty((num_kv_tokens, k.shape[1], k.shape[-1]))
                v_dense = v.new_empty((num_kv_tokens, v.shape[1], v.shape[-1]))
                torch_mlu_ops.reshape_from_cache(
                    key=k_dense,
                    value=v_dense,
                    key_cache=k,
                    value_cache=v,
                    context_lengths=forward_metadata.seq_lens[:num_prefill_reqs],
                    max_context_len=forward_metadata.max_seq_len_kv,
                    block_tables=block_tables,
                )
                k, v = k_dense, v_dense
                block_tables = None
        window = layer.sliding_window_size
        out = torch_mlu_ops.flash_attention(
            q=q,
            k=k,
            v=v,
            out=out.view(-1, layer.tp_q_head_num, layer.v_head_dim)
            if out is not None
            else None,
            cu_seq_lens_q=forward_metadata.cu_seqlens_q,
            cu_seq_lens_kv=forward_metadata.cu_seqlens_kv,
            alibi_slope=None,
            attn_bias=None,
            max_seq_len_q=forward_metadata.max_seq_len_q,
            max_seq_len_kv=forward_metadata.max_seq_len_kv,
            softmax_scale=layer.scaling,
            is_causal=True,
            compute_dtype=torch.float16,
            return_lse=return_lse,
            block_tables=block_tables,
            out_dtype=q.dtype,
            window_size_left=window if window is not None and window > 0 else -1,
            window_size_right=0 if window is not None and window > 0 else -1,
        )
        if return_lse:
            out, lse = out
            # Convert [num_heads, num_tokens] to [num_tokens, num_heads].
            return out.flatten(1), lse.transpose(0, 1)
        return out.view(-1, layer.tp_q_head_num * layer.v_head_dim)

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: "RadixAttention",
        forward_batch: "ForwardBatch",
        save_kv_cache: bool = True,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        validate_attention(layer, kwargs.get("sinks"))
        return_lse = kwargs.get("return_lse", False)
        forward_metadata = self.forward_metadata
        if save_kv_cache:
            self.token_to_kv_pool.set_kv_buffer(
                layer,
                forward_batch.out_cache_loc,
                k.view(-1, layer.tp_k_head_num, layer.qk_head_dim),
                v.view(-1, layer.tp_v_head_num, layer.v_head_dim),
            )
        return self._forward_decode(q, layer, forward_metadata, return_lse=return_lse)

    def _forward_decode(
        self,
        q: torch.Tensor,
        layer: "RadixAttention",
        forward_metadata: ForwardMetadata,
        start_req: int = 0,
        out: torch.Tensor | None = None,
        return_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        block_tables = forward_metadata.block_tables[start_req:]
        q = q.view(block_tables.shape[0], -1, layer.tp_q_head_num, layer.qk_head_dim)
        if out is not None:
            out = out.view(*q.shape[:-1], layer.v_head_dim)
        window = layer.sliding_window_size
        k_scale, v_scale = None, None
        kv_cache_quant_bit_size = -1
        # Include speculative headroom, including on draft decode steps.
        max_context_len = forward_metadata.block_tables.shape[1] * self.page_size
        if self.kv_cache_dtype == torch.int8:
            k_scale, v_scale = self.token_to_kv_pool.get_kv_scale_buffer(layer.layer_id)
            kv_cache_quant_bit_size = 8
            # TODO(chenxb002): Remove this workaround once CNNL Extra fixes the
            # SmallKV issue where one request's V scales can affect the attention
            # output of an adjacent request with int8 KV cache.
            max_context_len = 0
        out = torch_mlu_ops.single_query_cached_kv_attn(
            q=q,
            k_cache=self.token_to_kv_pool.get_key_buffer(layer.layer_id),
            v_cache=self.token_to_kv_pool.get_value_buffer(layer.layer_id),
            out=out,
            block_tables=block_tables,
            context_lens=forward_metadata.seq_lens[start_req:],
            k_cache_quant_scale=k_scale,
            v_cache_quant_scale=v_scale,
            alibi_slopes=None,
            max_context_len=max_context_len,
            windows_size_left=window if window is not None and window > 0 else -1,
            windows_size_right=-1,
            softmax_scale=layer.scaling,
            return_lse=return_lse,
            kv_cache_quant_bit_size=kv_cache_quant_bit_size,
            head_size_v=layer.v_head_dim,
            compute_dtype=torch.float16,
            q_quant_scale=None,
            out_quant_scale=None,
        )
        if return_lse:
            out, lse = out
            # Convert LSE from [rows, heads, query_width] to [tokens, heads].
            lse = lse.transpose(1, 2).reshape(-1, layer.tp_q_head_num)
            return out.reshape(-1, layer.tp_q_head_num * layer.v_head_dim), lse
        return out.view(-1, layer.tp_q_head_num * layer.v_head_dim)
