"""Shared functionality for MLU attention backends."""

from typing import TYPE_CHECKING

import torch
import torch_mlu_ops

from sglang.srt.hardware_backend.mlu.attention.metadata import (
    ForwardMetadata,
    build_forward_metadata,
)
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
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
        self.dequant_workspace_size = None

        if self.kv_cache_dtype == torch.int8:
            pool = self.token_to_kv_pool
            kv_view = pool.layer_router.wrapped_view() or pool
            if not isinstance(kv_view, self.int8_pool_cls):
                raise ValueError(
                    f"MLU int8 kv cache requires {self.int8_pool_cls.__name__}, "
                    f"got {type(kv_view).__name__}."
                )
            self.dequant_workspace_size = kv_view.size
            self.prefill_cuda_graph_max_tokens = self.dequant_workspace_size

    def init_forward_metadata(self, forward_batch: "ForwardBatch") -> None:
        if forward_batch.forward_mode.is_idle():
            return
        self.forward_metadata = build_forward_metadata(
            forward_batch,
            self.req_to_token,
            self.page_size,
            self.max_context_len,
            metadata_cls=self.metadata_cls,
            dequant_workspace_size=self.dequant_workspace_size,
        )

    def _forward_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        layer: "RadixAttention",
        *,
        out: torch.Tensor | None = None,
        return_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run prefill in request groups that fit the dequantization workspace."""
        forward_metadata = self.forward_metadata
        if not forward_metadata.prefill_groups:
            return self._forward_prefill_group(
                q, k, v, layer, forward_metadata, out=out, return_lse=return_lse
            )

        # Each group reads the cache and writes directly into its query rows.
        if out is None:
            out = q.new_empty((q.shape[0], layer.tp_q_head_num, layer.v_head_dim))
        lse_parts = []
        for query_slice, group in forward_metadata.prefill_groups:
            result = self._forward_prefill_group(
                q[query_slice],
                None,
                None,
                layer,
                group,
                out=out[query_slice],
                return_lse=return_lse,
            )
            if return_lse:
                lse_parts.append(result[1])
        output = out.flatten(1)
        return (output, torch.cat(lse_parts)) if return_lse else output

    def _dequantize_prefill_kv(
        self,
        layer: "RadixAttention",
        forward_metadata: ForwardMetadata,
        dst_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Dequantize one prefill group into the pool's shared workspace."""
        kv_layer = self.kv_layers.read(layer.layer_id)
        k_out, v_out = kv_layer.dequant_workspace()
        if v_out is None:
            # MLA stores a single latent KV row and scale per token.
            k_cache = kv_layer.key().view(-1, 1, self.page_size, layer.qk_head_dim)
            k_scale = kv_layer.kv_scales()
            v_cache = v_scale = None
        else:
            k_cache, v_cache = kv_layer.kv()
            k_scale, v_scale = kv_layer.kv_scales()

        # FP16 and BF16 use the same storage. The operator overwrites every row.
        num_tokens = forward_metadata.num_prefill_kv_tokens
        k_out = k_out[:num_tokens].view(dst_dtype)
        if v_out is not None:
            v_out = v_out[:num_tokens].view(dst_dtype)
        block_tables = forward_metadata.prefill_block_tables
        torch_mlu_ops.dequant_from_paged_cache(
            key=k_out,
            value=v_out,
            key_cache=k_cache,
            value_cache=v_cache,
            key_cache_quant_scale=k_scale,
            value_cache_quant_scale=v_scale,
            context_lengths=forward_metadata.seq_lens[: block_tables.shape[0]],
            max_context_len=forward_metadata.max_seq_len_kv,
            context_seq_offset=forward_metadata.cu_seqlens_kv[:-1],
            block_tables=block_tables,
            quant_mode=1,
            quant_bit=8,
        )
        return k_out, v_out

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
