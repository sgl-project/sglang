"""MLA with full decode graphs and breakable prefill graphs."""

from typing import TYPE_CHECKING

import torch
import torch_mlu_ops

from sglang.kernels.ops.attention.kv_indices import (
    create_flashinfer_kv_indices_triton as create_kv_indices_triton,
)
from sglang.kernels.ops.attention.kv_indices import (
    kv_indices_num_token_blocks,
)
from sglang.srt.hardware_backend.mlu.attention.base_backend import MLUAttentionBackend
from sglang.srt.hardware_backend.mlu.attention.metadata import ForwardMetadata
from sglang.srt.hardware_backend.mlu.attention.utils import validate_attention
from sglang.srt.hardware_backend.mlu.memory_pool import MLUMLATokenToKVPool
from sglang.srt.model_executor.cuda_graph_buffer_registry import same_tensor_view
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner


class MLAForwardMetadata(ForwardMetadata):
    # Physical token slots in packed prefill request order, shared across layers.
    prefill_kv_indices: torch.Tensor | None = None
    # The Indexer and main MLA path consume the same active token rows.
    rope_positions: tuple[torch.Tensor, torch.Tensor] | None = None
    slot_mapping: tuple[torch.Tensor, torch.Tensor] | None = None

    # Prefill uses a fixed active prefix for the lifetime of this metadata.
    def get_rope_positions(
        self, positions: torch.Tensor, num_tokens: int, *, is_prefill: bool = False
    ) -> torch.Tensor:
        if not is_prefill or self.rope_positions is None:
            self.rope_positions = _int32_prefix(
                self.rope_positions, positions, num_tokens
            )
        return self.rope_positions[1]

    def get_slot_mapping(
        self, out_cache_loc: torch.Tensor, num_tokens: int, *, is_prefill: bool = False
    ) -> torch.Tensor:
        if not is_prefill or self.slot_mapping is None:
            self.slot_mapping = _int32_prefix(
                self.slot_mapping, out_cache_loc, num_tokens
            )
        return self.slot_mapping[1]


def _int32_prefix(
    cached: tuple[torch.Tensor, torch.Tensor] | None,
    source: torch.Tensor,
    num_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cached is not None and cached[1].shape[0] == num_tokens:
        previous = cached[0]
        if previous is source or same_tensor_view(
            previous[:num_tokens], source[:num_tokens]
        ):
            return cached
    return source, source[:num_tokens].to(torch.int32).contiguous()


class MLUMhaChunkKVRunner:
    """Run dense MHA phases using the backend's shared forward metadata."""

    def __init__(self, attn_backend: "MLUMLABackend") -> None:
        self.attn_backend = attn_backend

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: "RadixAttention",
        forward_batch: "ForwardBatch",
        return_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        forward_metadata = self.attn_backend.forward_metadata
        attend_prefix_cache = bool(forward_batch.attn_attend_prefix_cache)
        if attend_prefix_cache:
            chunk_idx = forward_batch.prefix_chunk_idx
            cu_seqlens_kv = forward_batch.prefix_chunk_cu_seq_lens[chunk_idx]
            max_seq_len_kv = forward_batch.prefix_chunk_max_seq_lens[chunk_idx]
        elif forward_batch.mha_one_shot:
            cu_seqlens_kv, max_seq_len_kv = (
                forward_metadata.cu_seqlens_kv,
                forward_metadata.max_seq_len_kv,
            )
        else:
            cu_seqlens_kv, max_seq_len_kv = (
                forward_metadata.cu_seqlens_q,
                forward_metadata.max_seq_len_q,
            )
        return_lse = bool(
            return_lse or attend_prefix_cache or forward_batch.mha_return_lse
        )
        result = torch_mlu_ops.flash_attention(
            q=q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim),
            k=k.reshape(-1, layer.tp_k_head_num, layer.qk_head_dim),
            v=v.reshape(-1, layer.tp_v_head_num, layer.v_head_dim),
            out=None,
            cu_seq_lens_q=forward_metadata.cu_seqlens_q,
            cu_seq_lens_kv=cu_seqlens_kv,
            alibi_slope=None,
            attn_bias=None,
            max_seq_len_q=forward_metadata.max_seq_len_q,
            max_seq_len_kv=max_seq_len_kv,
            softmax_scale=layer.scaling,
            is_causal=not attend_prefix_cache,
            compute_dtype=torch.float16,
            return_lse=return_lse,
            block_tables=None,
            out_dtype=q.dtype,
        )
        if return_lse:
            output, lse = result
            # Convert LSE from the operator's [num_heads, num_tokens] layout
            # to [num_tokens, num_heads] for shared attention state merging.
            return output, lse.transpose(0, 1)
        return result


class MLUMLABackend(MLUAttentionBackend):
    metadata_cls = MLAForwardMetadata
    int8_pool_cls = MLUMLATokenToKVPool

    def __init__(self, model_runner: "ModelRunner") -> None:
        super().__init__(model_runner)
        self.req_to_token_pool = model_runner.req_to_token_pool
        if self.kv_cache_dtype not in (torch.bfloat16, torch.int8):
            raise NotImplementedError("MLU MLA requires a bf16 or int8 kv cache.")
        if get_parallel().attn_dcp_size != 1 or get_parallel().attn_cp_size != 1:
            raise NotImplementedError("MLU MLA does not support context parallelism.")
        self.kv_lora_rank = model_runner.model_config.kv_lora_rank
        self.mha_chunk_kv_runner = MLUMhaChunkKVRunner(self)

    def init_forward_metadata(self, forward_batch: "ForwardBatch") -> None:
        super().init_forward_metadata(forward_batch)
        if not forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed(
            include_draft_extend_v2=False
        ):
            return

        if self.kv_cache_dtype == torch.int8:
            # Bound MHA one-shot and chunked KV reads by the dequantization workspace.
            forward_batch.mha_kv_workspace_size = self.dequant_workspace_size
            return
        forward_metadata = self.forward_metadata
        if forward_metadata.is_uncached_prefill:
            return
        num_prefill_reqs = forward_metadata.cu_seqlens_kv.numel() - 1
        forward_metadata.prefill_kv_indices = torch.empty(
            forward_metadata.num_prefill_kv_tokens,
            dtype=torch.int64,
            device=self.device,
        )
        num_blocks = kv_indices_num_token_blocks(
            forward_metadata.max_seq_len_kv, num_prefill_reqs
        )
        create_kv_indices_triton[(num_prefill_reqs, num_blocks)](
            self.req_to_token,
            forward_batch.req_pool_indices,
            forward_metadata.seq_lens,
            forward_metadata.cu_seqlens_kv,
            None,
            forward_metadata.prefill_kv_indices,
            self.req_to_token.stride(0),
            TOKEN_BLOCK_PARALLEL=True,
        )

    def init_forward_metadata_in_graph(self, forward_batch: "ForwardBatch") -> None:
        super().init_forward_metadata_in_graph(forward_batch)
        if forward_batch.forward_mode.is_decode():
            # Capture conversions from static inputs instead of retaining warmup values.
            self.forward_metadata.rope_positions = None
            self.forward_metadata.slot_mapping = None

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
        if save_kv_cache:
            loc = forward_batch.out_cache_loc
            if not self.is_draft_worker:
                loc = self.forward_metadata.get_slot_mapping(loc, k.shape[0])
            self.token_to_kv_pool.set_kv_buffer(layer, loc, k, None)
        return self._forward_mla_decode(q, layer, return_lse=return_lse)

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
        # MHA expands the latent cache in the model and has already stored KV.
        is_latent = (
            layer.tp_k_head_num == 1
            and layer.qk_head_dim == self.token_to_kv_pool.kv_cache_dim
            and layer.v_head_dim == self.kv_lora_rank
        )
        if not is_latent:
            if save_kv_cache:
                raise ValueError(
                    "MLU MHA prefill expects latent KV stored by the model."
                )
            result = self.mha_chunk_kv_runner.forward(
                q, k, v, layer, forward_batch, return_lse=return_lse
            )
            if isinstance(result, tuple):
                return result
            return result.flatten(1)
        if save_kv_cache:
            self.token_to_kv_pool.set_kv_buffer(
                layer, forward_batch.out_cache_loc, k, None
            )
        forward_metadata = self.forward_metadata
        num_prefill_reqs = forward_metadata.mixed_prefill_reqs
        mode = forward_batch.forward_mode
        if (
            mode.is_target_verify()
            or mode.is_draft_extend_v2()
            or num_prefill_reqs == 0  # MIXED batch with only decode requests.
        ):
            return self._forward_mla_decode(
                q, layer, return_lse=return_lse, out=forward_batch._attn_output
            )
        q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
        num_prefill_tokens = (
            forward_metadata.mixed_prefill_tokens
            if num_prefill_reqs >= 0
            else q.shape[0]
        )
        if num_prefill_tokens == q.shape[0]:
            return self._forward_prefill(q, k, None, layer, return_lse=return_lse)
        output = q.new_empty((q.shape[0], layer.tp_q_head_num, layer.v_head_dim))
        prefill = self._forward_prefill(
            q[:num_prefill_tokens],
            k,
            None,
            layer,
            return_lse=return_lse,
            out=output[:num_prefill_tokens],
        )
        decode = self._forward_mla_decode(
            q[num_prefill_tokens:],
            layer,
            num_prefill_reqs,
            return_lse=return_lse,
            out=output[num_prefill_tokens:],
        )
        if return_lse:
            return output.flatten(1), torch.cat((prefill[1], decode[1]), dim=0)
        return output.flatten(1)

    def _forward_prefill_group(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        layer: "RadixAttention",
        forward_metadata: MLAForwardMetadata,
        out: torch.Tensor | None = None,
        return_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.kv_cache_dtype == torch.int8:
            prefill_k, _ = self._dequantize_prefill_kv(layer, forward_metadata, q.dtype)
        elif forward_metadata.is_uncached_prefill:
            if k is None:
                raise NotImplementedError(
                    "MLU MLA prefill without a cached prefix requires explicit K; "
                    "reading prewritten KV cache without K is not supported yet."
                )
            prefill_k = k.reshape(-1, layer.tp_k_head_num, layer.qk_head_dim)[
                : q.shape[0]
            ]
        else:
            prefill_k = self.token_to_kv_pool.get_key_buffer(layer.layer_id)[
                forward_metadata.prefill_kv_indices
            ]
        result = torch_mlu_ops.flash_attention(
            q=q,
            k=prefill_k,
            v=prefill_k[..., : self.kv_lora_rank],
            out=out,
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
            block_tables=None,
            out_dtype=q.dtype,
        )
        if return_lse:
            output, lse = result
            # Convert [num_heads, num_tokens] to [num_tokens, num_heads].
            return output.flatten(1), lse.transpose(0, 1)
        return result.flatten(1)

    def _forward_mla_decode(
        self,
        q: torch.Tensor,
        layer: "RadixAttention",
        start_req: int = 0,
        return_lse: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        forward_metadata = self.forward_metadata
        cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id).view(
            -1, 1, self.page_size, layer.qk_head_dim
        )
        k_scale = None
        if self.kv_cache_dtype == torch.int8:
            k_scale = self.token_to_kv_pool.get_kv_scale_buffer(layer.layer_id)
        return self._forward_mla_cached_kv_attention(
            q=q,
            layer=layer,
            k_cache=cache,
            k_scale=k_scale,
            block_tables=forward_metadata.block_tables[start_req:],
            context_lens=forward_metadata.seq_lens[start_req:],
            # Include speculative headroom, including on draft decode steps.
            max_context_len=forward_metadata.block_tables.shape[1] * self.page_size,
            return_lse=return_lse,
            out=out,
        )

    @staticmethod
    def _forward_mla_cached_kv_attention(
        q: torch.Tensor,
        layer: "RadixAttention",
        k_cache: torch.Tensor,
        *,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        max_context_len: int,
        k_scale: torch.Tensor | None = None,
        return_lse: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run latent MLA over the supplied dense or sparse cache entries."""
        q = q.reshape(block_tables.shape[0], -1, layer.tp_q_head_num, layer.qk_head_dim)
        if out is not None:
            out = out.view(*q.shape[:-1], layer.v_head_dim)
        result = torch_mlu_ops.single_query_cached_kv_attn(
            q=q,
            k_cache=k_cache,
            v_cache=None,
            out=out,
            block_tables=block_tables,
            context_lens=context_lens,
            k_cache_quant_scale=k_scale,
            v_cache_quant_scale=None,
            kv_cache_quant_bit_size=8 if k_scale is not None else -1,
            alibi_slopes=None,
            max_context_len=max_context_len,
            windows_size_left=-1,
            windows_size_right=-1,
            softmax_scale=layer.scaling,
            return_lse=return_lse,
            head_size_v=layer.v_head_dim,
            compute_dtype=torch.float16,
            q_quant_scale=None,
            out_quant_scale=None,
        )
        if return_lse:
            output, lse = result
            # Convert LSE from [rows, heads, query_width] to [tokens, heads].
            lse = lse.transpose(1, 2).reshape(-1, layer.tp_q_head_num)
            return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim), lse
        return result.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)
