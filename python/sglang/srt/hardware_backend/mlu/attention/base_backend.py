"""Shared functionality for MLU attention backends."""

from typing import TYPE_CHECKING

import torch
import torch_mlu_ops

from sglang.srt.hardware_backend.mlu.attention.metadata import ForwardMetadata
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner


class MLUAttentionBackend(AttentionBackend):
    metadata_cls: type[ForwardMetadata] = ForwardMetadata
    int8_pool_cls: type

    def __init__(self, model_runner: "ModelRunner") -> None:
        self.device = model_runner.device
        self.page_size = model_runner.page_size
        self.max_context_len = model_runner.model_config.context_len
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.req_to_token = self.req_to_token_pool.req_to_token
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.kv_cache_dtype = model_runner.kv_cache_dtype
        self.forward_metadata = None

        if self.kv_cache_dtype == torch.int8:
            pool = self.token_to_kv_pool
            kv_view = pool.layer_router.wrapped_view() or pool
            if not isinstance(kv_view, self.int8_pool_cls):
                raise ValueError(
                    f"MLU int8 kv cache requires {self.int8_pool_cls.__name__}, "
                    f"got {type(kv_view).__name__}."
                )

    @staticmethod
    def _dequantize_prefill_kv(
        meta: ForwardMetadata,
        *,
        dst_dtype: torch.dtype,
        k_cache: torch.Tensor,
        k_scale: torch.Tensor,
        v_cache: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Dequantize the int8 prefill KV cache to the query dtype.

        MLA uses just the K arguments for its combined latent and RoPE row.
        """
        tables = meta.prefill_block_tables
        dense_k = k_cache.new_empty(
            (meta.prefill_kv_tokens, k_cache.shape[1], k_cache.shape[-1]),
            dtype=dst_dtype,
        )
        dense_v = torch.empty_like(dense_k) if v_cache is not None else None
        torch_mlu_ops.dequant_from_paged_cache(
            key=dense_k,
            value=dense_v,
            key_cache=k_cache,
            value_cache=v_cache,
            key_cache_quant_scale=k_scale,
            value_cache_quant_scale=v_scale,
            context_lengths=meta.seq_lens[: tables.shape[0]],
            max_context_len=meta.max_seq_len_kv,
            context_seq_offset=meta.cu_seqlens_kv[:-1],
            block_tables=tables,
            quant_mode=1,
            quant_bit=8,
        )
        return dense_k, dense_v

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        # Decode graphs run serially and can share these buffers across sizes.
        # Allocate outside capture; recapture replaces buffers and their views.
        self.decode_cuda_graph_metadata = {
            "block_tables": torch.empty(
                (max_bs, (self.max_context_len + self.page_size - 1) // self.page_size),
                dtype=self.req_to_token.dtype,
                device=self.device,
            ),
            "seq_lens": torch.empty(max_bs, dtype=torch.int32, device=self.device),
        }

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        # Eager DP attention also uses this value when padding requests.
        return 1

    def init_forward_metadata_out_graph(
        self,
        forward_batch: "ForwardBatch",
        in_capture: bool = False,
    ) -> None:
        """Bind persistent metadata for full decode graph capture/replay."""
        mode = forward_batch.forward_mode
        if mode.is_idle():
            return
        if not mode.is_decode():
            raise NotImplementedError(
                f"MLU full graph attention only supports decode, got {mode}"
            )
        bs = forward_batch.batch_size
        if in_capture:
            # Capture-time binding: cache views of the persistent graph buffers.
            self.decode_cuda_graph_metadata[bs] = self.metadata_cls(
                block_tables=self.decode_cuda_graph_metadata["block_tables"][:bs],
                seq_lens=self.decode_cuda_graph_metadata["seq_lens"][:bs],
                max_seq_len_kv=self.max_context_len,
            )
        self.forward_metadata = self.decode_cuda_graph_metadata[bs]

    def init_forward_metadata_in_graph(self, forward_batch: "ForwardBatch") -> None:
        """Record fixed-shape metadata updates before attention."""
        if forward_batch.forward_mode.is_idle():
            return

        meta = self.forward_metadata
        torch.index_select(
            self.req_to_token[:, : self.max_context_len : self.page_size],
            0,
            forward_batch.req_pool_indices,
            out=meta.block_tables,
        )
        meta.block_tables.div_(self.page_size, rounding_mode="floor")
        meta.seq_lens.copy_(forward_batch.seq_lens)
