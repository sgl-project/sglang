"""Shared functionality for MLU attention backends."""

from collections import defaultdict
from functools import cached_property, partial
from typing import TYPE_CHECKING

import torch

from sglang.srt.hardware_backend.mlu.attention.metadata import (
    ForwardMetadata,
    build_forward_metadata,
    get_graph_page_table_builder,
)
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.graph_utils import (
    _attention_on_real_rows,
    _new_attention_output,
)
from sglang.srt.layers.attention.verify_mask import VerifyMask, maybe_create_verify_mask
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.runtime_context import get_spec

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.spec_info import SpecInput


class MLUAttentionBackend(AttentionBackend):
    metadata_cls: type[ForwardMetadata] = ForwardMetadata
    int8_pool_cls: type
    graph_tokens_per_req: int = 1
    needs_cpu_seq_lens: bool = False

    def __init__(self, model_runner: "ModelRunner") -> None:
        super().__init__()
        self.device = model_runner.device
        self.is_draft_worker = model_runner.is_draft_worker
        self.page_size = model_runner.page_size
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.kv_cache_dtype = model_runner.kv_cache_dtype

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

        # On MLU, torch_mlu_ops.single_query_cached_kv_attn requires
        # query_width * (local_q_heads // local_kv_heads) <= 256 for BF16 KV
        # caches and <= 128 for other KV cache dtypes. All layers share one
        # verify layout, so its query width must satisfy every layer's limit.
        limit = 256 if self.kv_cache_dtype == torch.bfloat16 else 128
        layers = () if self.is_draft_worker else model_runner.model.modules()
        self.max_grouped_verify_width = min(
            (
                limit * layer.tp_k_head_num // layer.tp_q_head_num
                for layer in layers
                if isinstance(layer, RadixAttention)
            ),
            default=1,
        )

    def _use_grouped_verify(self, forward_batch: "ForwardBatch") -> bool:
        return (
            forward_batch.forward_mode.is_target_verify()
            and forward_batch.spec_info.num_tokens_per_req
            <= self.max_grouped_verify_width
        )

    def init_forward_metadata(self, forward_batch: "ForwardBatch") -> None:
        if forward_batch.forward_mode.is_idle():
            return
        self.forward_metadata = build_forward_metadata(
            forward_batch,
            self.req_to_token,
            self.page_size,
            grouped_verify=self._use_grouped_verify(forward_batch),
            metadata_cls=self.metadata_cls,
            dequant_workspace_size=self.dequant_workspace_size,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: "ForwardBatch",
        save_kv_cache: bool = True,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        mode = forward_batch.forward_mode
        is_verify = mode.is_target_verify()
        if is_verify or (
            self.is_draft_worker and (mode.is_decode() or mode.is_draft_extend_v2())
        ):
            # DP padding can leave a partial verify chain. Draft metadata is
            # planned before padding with one row per query token.
            num_tokens = (
                forward_batch.batch_size * forward_batch.spec_info.num_tokens_per_req
                if is_verify
                else self.forward_metadata.block_tables.shape[0]
            )
            if 0 < num_tokens < q.shape[0]:
                if is_verify and not kwargs.get("return_lse"):
                    return self._forward_padded_verify(
                        q,
                        k,
                        v,
                        layer,
                        forward_batch,
                        num_tokens,
                        save_kv_cache,
                        **kwargs,
                    )
                return _attention_on_real_rows(
                    layer, num_tokens, q, k, v, forward_batch, save_kv_cache, **kwargs
                )
        return super().forward(q, k, v, layer, forward_batch, save_kv_cache, **kwargs)

    def _forward_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        layer: RadixAttention,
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
        layer: RadixAttention,
        forward_metadata: ForwardMetadata,
        dst_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Dequantize one prefill group into the pool's shared workspace."""
        import torch_mlu_ops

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

    def _forward_padded_verify(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        layer: RadixAttention,
        forward_batch: "ForwardBatch",
        num_tokens: int,
        save_kv_cache: bool,
        **kwargs,
    ) -> torch.Tensor:
        # Both native verify paths write directly into the live output rows.
        output = _new_attention_output(layer, q, v)
        cache_loc = forward_batch.out_cache_loc
        attn_output = forward_batch._attn_output
        try:
            forward_batch.out_cache_loc = cache_loc[:num_tokens]
            forward_batch._attn_output = output[:num_tokens]
            self.forward_extend(
                q[:num_tokens],
                k[:num_tokens] if k is not None else None,
                v[:num_tokens] if v is not None else None,
                layer,
                forward_batch,
                save_kv_cache=save_kv_cache,
                **kwargs,
            )
        finally:
            forward_batch._attn_output = attn_output
            forward_batch.out_cache_loc = cache_loc
        output[num_tokens:].zero_()
        return output.view(q.shape[0], -1)

    @cached_property
    def verify_mask(self) -> VerifyMask | None:
        # Cached attention handles chain causality in both verify layouts.
        # The target worker also asks for this layout when graphs are disabled.
        max_bs, max_kv_len = self.req_to_token.shape
        return maybe_create_verify_mask(
            is_draft_runner=False,
            skip_prefill=False,
            max_bs=max_bs,
            max_kv_len=max_kv_len,
            num_draft_tokens=get_spec().speculative_num_draft_tokens,
            device=self.device,
            is_read=False,
        )

    def update_verify_buffers_to_fill_after_draft(
        self, spec_info: "SpecInput", cuda_graph_bs: int | None
    ) -> None:
        pass

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        # The last speculative verify step can need KV slots beyond the model's
        # context limit.
        self.graph_context_len = self.req_to_token.shape[1]
        max_pages = (self.graph_context_len + self.page_size - 1) // self.page_size
        self.graph_tokens_per_req = max_num_tokens // max_bs
        self._build_graph_page_table = get_graph_page_table_builder(
            self.req_to_token, self.page_size
        )
        # Graphs run serially and share buffers across captured batch sizes.
        request_block_tables = torch.zeros(
            (max_bs, max_pages),
            dtype=self.req_to_token.dtype,
            device=self.device,
        )
        self.decode_cuda_graph_metadata = {
            # Key by KV rows per request. Allocate the expanded table on first use.
            "block_tables": defaultdict(
                partial(request_block_tables.new_zeros, (max_num_tokens, max_pages)),
                {1: request_block_tables},
            ),
            "seq_lens": torch.empty(
                max_num_tokens, dtype=torch.int32, device=self.device
            ),
            "token_offsets": torch.arange(
                1, self.graph_tokens_per_req + 1, dtype=torch.int32, device=self.device
            ),
        }

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        """Use the per-request query width as the sequence length for padding rows."""
        return self.graph_tokens_per_req

    def init_forward_metadata_out_graph(
        self,
        forward_batch: "ForwardBatch",
        in_capture: bool = False,
    ) -> None:
        """Bind persistent metadata for full decode graph capture/replay."""
        mode = forward_batch.forward_mode
        if mode.is_idle():
            return
        if not (
            mode.is_decode() or mode.is_target_verify() or mode.is_draft_extend_v2()
        ):
            raise NotImplementedError(f"Unsupported MLU graph attention mode: {mode}")
        bs = forward_batch.batch_size
        key = (mode, bs)
        state = self.decode_cuda_graph_metadata
        if in_capture and key not in state:
            # Decode and grouped verify use one KV metadata row per request.
            # Draft extend and ungrouped verify use one row per query token.
            uses_expanded_kv_rows = not (
                mode.is_decode() or self._use_grouped_verify(forward_batch)
            )
            rows_per_req = self.graph_tokens_per_req if uses_expanded_kv_rows else 1
            num_rows = bs * rows_per_req
            block_tables = state["block_tables"][rows_per_req]
            state[key] = self.metadata_cls(
                block_tables=block_tables[:num_rows],
                seq_lens=state["seq_lens"][:num_rows],
                max_seq_len_kv=self.graph_context_len,
                uses_expanded_kv_rows=uses_expanded_kv_rows,
            )
        self.forward_metadata = state[key]

    def init_forward_metadata_in_graph(self, forward_batch: "ForwardBatch") -> None:
        """Record fixed-shape metadata updates before attention."""
        mode = forward_batch.forward_mode
        if mode.is_idle():
            return

        meta = self.forward_metadata
        bs = forward_batch.batch_size
        width = self.graph_tokens_per_req
        seq_lens = forward_batch.seq_lens
        if meta.uses_expanded_kv_rows:
            torch.add(
                seq_lens[:, None],
                self.decode_cuda_graph_metadata["token_offsets"],
                out=meta.seq_lens.view(bs, width),
            )
            if mode.is_draft_extend_v2():
                meta.seq_lens.sub_(width)
                page_table_seq_lens = seq_lens
            else:
                # Verify receives prefix lengths. The table covers the full chain.
                page_table_seq_lens = seq_lens + width
        elif mode.is_target_verify():
            torch.add(seq_lens, width, out=meta.seq_lens)
            page_table_seq_lens = meta.seq_lens
        else:
            meta.seq_lens.copy_(seq_lens)
            page_table_seq_lens = seq_lens

        request_tables = self.decode_cuda_graph_metadata["block_tables"][1][:bs]
        self._build_graph_page_table(
            forward_batch.req_pool_indices, page_table_seq_lens, request_tables
        )
        if meta.uses_expanded_kv_rows and width > 1:
            meta.block_tables.view(bs, width, -1).copy_(request_tables[:, None, :])
